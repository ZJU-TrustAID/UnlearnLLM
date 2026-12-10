"""Normalize public parameters into the existing experiment schema, before defaults."""
from copy import deepcopy
from pathlib import Path
from .loss_configs import loss_config, RMULossConfig, DPOLossConfig, IDKLossConfig, finite

UNSET = object()
ROOT = Path(__file__).resolve().parent.parent
TRAINING_FIELDS = {'learning_rate','epochs','batch_size','max_steps','gradient_accumulation_steps','max_length',
    'seed','save_steps','weight_decay','max_grad_norm','lr_scheduler_type','warmup_ratio','warmup_steps','mixed_precision'}
PUBLIC_FIELDS = TRAINING_FIELDS | {'forget_loss','retain_loss','retain_weight','gpus','dtype','output_dir','forget_split','retain_split'}


def method_name(loss):
    return 'rmu' if isinstance(loss,RMULossConfig) else loss.name


def model_mapping(value, directory=None):
    if isinstance(value,dict):return deepcopy(value)
    if not isinstance(value,str) or not value.strip():raise ValueError('model must be a nonempty path/Hub ID or model mapping')
    local = value.startswith(('/', '~', '.')) or (Path(directory or Path.cwd()) / value).is_dir()
    return {'source':'local' if local else 'huggingface','name_or_path':value}


def normalize_public_config(config, directory=None):
    result = deepcopy(config)
    public = {key:result.pop(key) for key in PUBLIC_FIELDS if key in result}
    if isinstance(result.get('model'),str):result['model']=model_mapping(result['model'], directory)
    if isinstance(result.get('update'),str):result['update']={'mode':result['update']}
    if isinstance(result.get('evaluation'),bool):result['evaluation']={'enabled':result['evaluation'],'after_training':result['evaluation']}
    if isinstance(result.get('method'),str):result['method']={'name':result['method']}
    if isinstance(result.get('benchmark'),str):
        result['benchmark']={'name':result['benchmark'],'registry':str(ROOT/'configs/benchmarks.yaml')}
    benchmark=result.get('benchmark')
    if isinstance(benchmark,dict) and 'registry' not in benchmark and 'adapter' not in benchmark and benchmark.get('name') in {'tofu','muse','wmdp'}:
        benchmark['registry']=str(ROOT/'configs/benchmarks.yaml')
    for key in TRAINING_FIELDS & public.keys():result.setdefault('training',{})[key]=public[key]
    for key in ('dtype',):
        if key in public:result.setdefault('model',{})[key]=public[key]
    if 'gpus' in public:result.setdefault('model',{})['visible_devices']=public['gpus']
    if 'output_dir' in public:
        result.setdefault('output',{}).update(root=public['output_dir'],layout='direct')
    for role in ('forget','retain'):
        if role+'_split' in public:
            result.setdefault('benchmark',{}).setdefault('splits',{})[role]=public[role+'_split']
    method = result.setdefault('method',{})
    forget = loss_config(public['forget_loss'],'forget') if 'forget_loss' in public else None
    if forget is not None:
        inferred=method_name(forget)
        if method.get('name') and method['name'] != inferred:
            raise ValueError('method.name conflicts with forget_loss')
        method['name']=inferred
        method.setdefault('objective',{})['forget']=[forget.to_spec()]
        if isinstance(forget,RMULossConfig):
            result.setdefault('update',{}).setdefault('rmu',{}).update(layers=list(forget.layers),steering_coeff=forget.steering_coeff)
            # A loss object carries its own fixed RMU retain weight.
            public.setdefault('retain_weight',forget.retain_weight)
        if isinstance(forget,DPOLossConfig):
            method['preference']={'chosen':{'path':forget.chosen_path or str(ROOT/'configs/data/idk_refusals.jsonl')}}
        if isinstance(forget,IDKLossConfig):
            method['refusal']={'path':forget.refusal_path or str(ROOT/'configs/data/idk_refusals.jsonl')}
    if 'retain_loss' in public:
        retain = loss_config(public['retain_loss'],'retain')
        if method.get('name')=='rmu' and retain is not None:
            raise ValueError('RMU retain_loss is fixed; omit it or set retain_loss=null/None')
        method.setdefault('objective',{})['retain']=[] if retain is None else [retain.to_spec()]
    if 'retain_weight' in public:
        weight=public['retain_weight'];finite(weight,'retain_weight')
        objective=method.setdefault('objective',{})
        if 'retain' not in objective:
            objective['retain']=[{'name':'activation_mse' if method.get('name')=='rmu' else 'ce','weight':weight,'params':{}}]
        elif objective['retain'] and isinstance(objective['retain'],list):
            if len(objective['retain']) != 1:raise ValueError('retain_weight requires one retain loss')
            objective['retain'][0]['weight']=weight
    return result


def validate_compatibility(definition, objective, update):
    retain=[loss for loss in objective.retain if loss.name != 'none']
    if definition.name=='rmu':
        if any(loss.name!='activation_mse' for loss in retain) or len(retain)>1:
            raise ValueError('RMU has a fixed activation MSE retain objective; use retain_loss=null to disable it')
        if any(loss.name!='rmu_steering' for loss in objective.forget) or len(objective.forget)!=1:
            raise ValueError('RMU requires exactly its steering forget objective')
        if update.get('mode') not in {None,'native_local'}:
            raise ValueError('RMU requires native_local updates; it does not support LoRA or full updates')
    elif any(loss.name=='activation_mse' for loss in retain):
        raise ValueError('Activation MSE retain loss is reserved for RMU')
