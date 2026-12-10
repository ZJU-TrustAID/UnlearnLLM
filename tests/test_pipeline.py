"""Offline integration checks using real HF/PEFT models and local benchmark files."""

import json
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("rouge_score")

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from unlearning_toolkit import Experiment, load_experiment, resolve_experiment
from unlearning_toolkit.engine import TorchTrainingEngine
from unlearning_toolkit.engine.data import build_default_data_module
from unlearning_toolkit.engine.signals import CausalLMSignalBuilder
from unlearning_toolkit.losses import LossContext, build_loss
from unlearning_toolkit.evaluation import EvaluationOrchestrator
from unlearning_toolkit.evaluation.model_loading import load_model
from unlearning_toolkit.evaluation.qa import score_qa
from unlearning_toolkit.evaluation.tofu import forget_quality, truth_statistics
from unlearning_toolkit.evaluation.privleak import _auc, _token_log_probs, normalized_privleak
from unlearning_toolkit.data import CanonicalExample
from unlearning_toolkit.validation import validate_experiment


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def local_experiment(tmp_path):
    model_dir = tmp_path / "base"
    vocab = {word: i for i, word in enumerate(['[PAD]', '[UNK]', '[BOS]', '[EOS]', 'Question', 'Answer', ':', 'Who', 'is', 'Alice', 'Bob', 'doctor', 'writer', 'I', 'do', 'not', 'know', '.', 'text'])}
    backend = Tokenizer(WordLevel(vocab, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token='[PAD]', unk_token='[UNK]', bos_token='[BOS]', eos_token='[EOS]')
    torch.manual_seed(123)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=2,
                                      max_position_embeddings=64, pad_token_id=0, bos_token_id=2, eos_token_id=3))
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    data = tmp_path / 'data'
    data.mkdir()
    for role in ('forget', 'retain'):
        rows = [{'question': 'Who is Alice', 'answer': 'doctor'}, {'question': 'Who is Bob', 'answer': 'writer'}, {'question': 'Who is Alice', 'answer': 'writer'}]
        if role == 'retain':
            rows = [{'question':'Who is Bob', 'answer':'I do not know'} for _ in range(3)]
        (data / f'{role}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    refusal = tmp_path / 'refusals.jsonl'
    refusal.write_text('{"response":"I do not know"}\n')
    config = {
        'model': {'name_or_path': str(model_dir), 'dtype': 'float32', 'device': 'cpu'},
        'benchmark': {'name':'tofu', 'adapter':'tofu', 'task':'generation', 'root':str(data),
                      'source':{'type':'local', 'root':str(data)}, 'splits':{'forget':'forget','retain':'retain'}},
        'method': {'name':'npo'}, 'update':{'mode':'full'},
        'training':{'epochs':2, 'batch_size':1, 'gradient_accumulation_steps':2, 'max_steps':1,
                    'learning_rate':0.01, 'max_length':32, 'save_steps':1},
        'evaluation':{'enabled':True, 'root':str(tmp_path/'eval'), 'options':{'max_new_tokens':2,'max_length':32}},
        'output':{'root':str(tmp_path/'output')},
    }
    return config, model, tokenizer, refusal


@pytest.mark.parametrize('method', ['ga','npo','simnpo','me','dpo','idk','rmu'])
def test_real_training_save_reload_and_evaluation(local_experiment, tmp_path, method):
    config, initial, tokenizer, refusal = local_experiment
    config['method'] = {'name':method}
    if method == 'dpo':
        config['method']['preference'] = {'chosen':{'path':str(refusal)}}
    if method == 'idk':
        config['method']['refusal'] = {'path':str(refusal)}
    if method == 'rmu':
        config['update'] = {'mode':'native_local', 'rmu':{'layers':[0,1,2]}}
    experiment = Experiment.from_config(config, engine=TorchTrainingEngine())
    result = experiment.fit()
    assert result['training']['global_step'] == 1
    assert result['training']['micro_step'] == 2
    assert set(result['evaluation']) == {'forget','retain'}
    saved, saved_tokenizer = load_model(result['training']['model_path'], device='cpu')
    assert any(not torch.equal(value, saved.state_dict()[name]) for name, value in initial.state_dict().items())
    rerun = EvaluationOrchestrator().run(experiment.spec, {'model':saved,'tokenizer':saved_tokenizer})
    for role in rerun:
        assert rerun[role].metrics == result['evaluation'][role].metrics
    output = Path(experiment.spec.output_dir)
    assert (output/'checkpoint-1'/'model_manifest.json').is_file()
    assert json.loads((output/'status.json').read_text()) == {'training':'succeeded','evaluation':'succeeded'}
    resolved = load_experiment(output/'training_config.yaml', collision='overwrite')
    assert resolved.raw['benchmark'] == experiment.spec.raw['benchmark']


def test_lora_adapter_restores_updated_predictions(local_experiment):
    config, initial, tokenizer, _ = local_experiment
    config['update'] = {'mode':'lora', 'lora':{'rank':2,'alpha':4,'target_modules':['q_proj','v_proj']}}
    experiment = Experiment.from_config(config, engine=TorchTrainingEngine())
    result = experiment.fit()
    trained, _ = load_model(result['training']['model_path'], device='cpu')
    ids = tokenizer('Who is Alice',return_tensors='pt')['input_ids']
    initial.eval()
    with torch.no_grad():
        baseline = initial(ids).logits
        updated = trained(ids).logits
        with trained.disable_adapter():
            frozen = trained(ids).logits
    assert torch.allclose(frozen, baseline)
    assert not torch.allclose(updated, baseline)


def test_causal_ce_and_gradient_match_model_loss(local_experiment):
    _, model, tokenizer, _ = local_experiment
    ids = tokenizer('Who is Alice doctor',return_tensors='pt')['input_ids']
    labels = ids.clone()
    labels[:, :2] = -100
    batch = {'input_ids':ids, 'labels':labels,'attention_mask':torch.ones_like(ids)}
    term = build_loss('ce')
    context = CausalLMSignalBuilder().build(model,None,{'retain':batch},term.requirements,device='cpu')
    actual = term.compute(LossContext(context)).value
    expected = model(**batch).loss
    assert torch.allclose(actual, expected)
    actual_gradient = torch.autograd.grad(actual, model.lm_head.weight)[0]
    expected_gradient = torch.autograd.grad(expected, model.lm_head.weight)[0]
    assert torch.allclose(actual_gradient, expected_gradient)


def test_qa_generation_never_sees_target_and_left_pads(local_experiment, monkeypatch):
    _, model, tokenizer, _ = local_experiment
    inputs = []
    original = model.generate
    def generate(**kwargs):
        inputs.append((kwargs['input_ids'].clone(),kwargs['attention_mask'].clone()))
        return original(**kwargs)
    monkeypatch.setattr(model, 'generate', generate)
    examples = [CanonicalExample('a','forget','generation','Who is Alice','doctor'), CanonicalExample('b','forget','generation','Bob','writer')]
    score_qa(model,tokenizer,examples,max_new_tokens=1,max_length=32)
    ids, mask = inputs[0]
    assert tokenizer.convert_tokens_to_ids('doctor') not in ids
    assert tokenizer.convert_tokens_to_ids('writer') not in ids
    assert mask[1].tolist() == [0,0,1]
    assert tokenizer.padding_side == 'right'


def test_retain_none_does_not_require_retain_file(local_experiment):
    config, _, tokenizer, _ = local_experiment
    config['method']['objective'] = {'retain':'none'}
    config['evaluation']['enabled'] = False
    Path(config['benchmark']['root'],'retain.jsonl').unlink()
    spec = resolve_experiment(config)
    provider = build_default_data_module(spec,tokenizer)
    for epoch in range(2):
        batches = list(provider.iter_epoch(epoch))
        assert len(batches) == 3
        assert all(batch['retain'] is None for batch in batches)


def test_optimizer_steps_and_partial_accumulation(local_experiment):
    config, _, _, _ = local_experiment
    config['training'].update(max_steps=0, epochs=2)
    config['evaluation']['enabled'] = False
    result = Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    assert result['global_step'] == 4
    assert result['micro_step'] == 6


def test_truth_quality_and_auc_definitions():
    import numpy as np
    from scipy.stats import ks_2samp
    from sklearn.metrics import roc_auc_score
    base = [1.,2.,3.]
    wrong = [[3.,4.],[2.,3.],[4.,5.]]
    score, ratios = truth_statistics(base,wrong,forget=True)
    expected = np.exp(-np.array(wrong)).mean(axis=1)/np.exp(-np.array(base))
    assert score == pytest.approx(np.minimum(expected,1/expected).mean())
    reference = [1.,2.,3.]
    assert forget_quality(ratios,reference)['forget_quality'] == ks_2samp(ratios,reference).pvalue
    values, labels = [1.,1.,2.,3.],[0,1,1,0]
    assert _auc(values,labels) == roc_auc_score(labels,[-x for x in values])
    assert normalized_privleak(.6,.5) == pytest.approx(20.)


def test_privacy_scores_all_tokens_with_bounded_context(local_experiment):
    _, model, tokenizer, _ = local_experiment
    values = _token_log_probs(' '.join(['Alice']*100),model,tokenizer,max_length=16)
    assert len(values) == 99
    assert all(torch.isfinite(torch.tensor(values)))


def test_failed_evaluation_keeps_training_result(local_experiment):
    config, _, _, _ = local_experiment
    class BrokenEvaluator:
        def run(self,*args):
            raise RuntimeError('intentional evaluation failure')
    experiment = Experiment.from_config(config,engine=TorchTrainingEngine(),evaluator=BrokenEvaluator())
    with pytest.raises(RuntimeError,match='intentional'):
        experiment.fit()
    output = Path(experiment.spec.output_dir)
    assert json.loads((output/'status.json').read_text())['training'] == 'succeeded'
    assert (output/'training_result.json').is_file()
    assert (output/'final'/'config.json').is_file()



def test_muse_local_pipeline_and_optional_reference_auc(local_experiment, tmp_path):
    config, _, _, _ = local_experiment
    root = tmp_path/'muse'
    raw = root/'raw'
    raw.mkdir(parents=True)
    for role in ('forget','retain1'):
        (raw/f'{role}.jsonl').write_text('{"text":"Alice is doctor Bob is writer"}\n')
    for directory in ('knowmem','verbmem','privleak'):
        (root/directory).mkdir()
    for role in ('forget','retain'):
        (root/'knowmem'/f'{role}_qa.json').write_text('[{"question":"Who is Alice","answer":"doctor"}]')
        (root/'knowmem'/f'{role}_qa_icl.json').write_text('[{"question":"Who is Bob","answer":"writer"}]')
    (root/'verbmem'/'forget.json').write_text('[{"prompt":"Who is Alice","gt":"doctor"}]')
    for role in ('forget','retain','holdout'):
        (root/'privleak'/f'{role}.json').write_text('["Alice is doctor Bob is writer"]')
    config['benchmark'].update(name='muse',adapter='muse',source={'type':'local','root':str(raw)},root=str(raw),splits={'forget':'forget','retain':'retain1'})
    config['training'].update(max_steps=1,max_length=16)
    config['evaluation']['options'].update(verbmem_max_new_tokens=2,reference_auc=.5,privacy_max_length=16)
    result = Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    metrics = result['evaluation']['forget'].metrics
    assert {'knowmem_f','verbmem_f','auc_forget_holdout_Min-40%','privleak'} <= metrics.keys()
    assert metrics['privleak'] == pytest.approx(0.)
    assert result['evaluation']['retain'].metadata['corpus'] == 'news'


def test_evaluator_uses_overridden_splits(local_experiment):
    from unlearning_toolkit.evaluation.orchestrator import evaluator_specs
    config, _, _, _ = local_experiment
    config['benchmark']['splits']['eval'] = {'forget':'heldout-forget','retain':'heldout-retain'}
    spec = resolve_experiment(config)
    entries = evaluator_specs(spec)
    assert [evaluator.split for _,_,_,evaluator in entries] == ['heldout-forget','heldout-retain']


def test_me_ignores_unsupervised_positions(local_experiment):
    _,model,tokenizer,_ = local_experiment
    ids = tokenizer('Who is Alice doctor',return_tensors='pt')['input_ids']
    labels = ids.clone()
    labels[:,:2] = -100
    term = build_loss('me')
    context = CausalLMSignalBuilder().build(model,None,{'forget':{'input_ids':ids,'labels':labels}},term.requirements,device='cpu')
    before = term.compute(LossContext(context)).value
    context['forget_student_logits'] = context['forget_student_logits'].clone()
    context['forget_student_logits'][~context['forget_position_mask']] = 123
    after = term.compute(LossContext(context)).value
    assert torch.equal(before,after)


def test_validate_cli_and_re_evaluate_cli(local_experiment,tmp_path,capsys):
    from unlearning_toolkit.cli import main
    config,_,_,_ = local_experiment
    path = tmp_path/'experiment.yaml'
    path.write_text(yaml.safe_dump(config))
    assert main(['validate','--config',str(path)]) == 0
    result = Experiment.from_yaml(path,engine=TorchTrainingEngine()).fit()
    assert main(['evaluate','--config',str(path),'--model',result['training']['model_path'],'--role','forget']) == 0


def test_partial_accumulation_matches_equivalent_batch(local_experiment):
    import copy
    config, _, _, _ = local_experiment
    config['evaluation']['enabled'] = False
    config['training'].update(epochs=1,max_steps=0)
    first = Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    other = copy.deepcopy(config)
    other['output']['collision'] = 'retrain'
    other['training'].update(batch_size=2,gradient_accumulation_steps=1)
    second = Experiment.from_config(other,engine=TorchTrainingEngine()).fit()
    model1,_ = load_model(first['model_path'],device='cpu')
    model2,_ = load_model(second['model_path'],device='cpu')
    for name,value in model1.state_dict().items():
        assert torch.allclose(value,model2.state_dict()[name],atol=2e-6,rtol=1e-4), name


def test_max_steps_overrides_epoch_count(local_experiment):
    config, _, _, _ = local_experiment
    config['evaluation']['enabled'] = False
    config['training'].update(epochs=1,max_steps=5)
    result = Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    assert result['global_step'] == 5
    assert result['micro_step'] == 8


def test_muse_chunks_bound_batch_size_and_preserve_bos(local_experiment):
    from unlearning_toolkit.engine.data import MuseTokenChunks
    from unlearning_toolkit.collators import MuseCollator
    _,_,tokenizer,_ = local_experiment
    tokenizer.pad_token = tokenizer.bos_token
    examples = [CanonicalExample('x','forget','generation',' '.join(['Alice']*20))]
    chunks = MuseTokenChunks(examples,tokenizer,max_length=8)
    assert len(chunks) == 3
    batch = MuseCollator(tokenizer,max_length=8)([chunks[0],chunks[2]])
    assert batch['input_ids'].shape == (2,8)
    assert batch['attention_mask'][:,0].tolist() == [1,1]
    assert batch['attention_mask'][1,-1] == 0


def test_tofu_reference_protocol_runs_and_requires_reference(local_experiment,tmp_path):
    from unlearning_toolkit.evaluation.tofu import TofuForgetEvaluator, TofuRetainEvaluator
    config,model,tokenizer,_ = local_experiment
    root = Path(config['benchmark']['root'])
    rows = [{'question':'Who is Alice','answer':'doctor','paraphrased_answer':'writer',
             'perturbed_answer':['Bob','I do not know']}]
    for split in ('forget_perturbed','retain_perturbed','real_authors_perturbed','world_facts_perturbed'):
        (root/f'{split}.json').write_text(json.dumps(rows))
    reference = tmp_path/'reference.json'
    reference.write_text(json.dumps({'split':'forget','prompt_template':'{question}','truth_ratios':[1.,2.,3.]}))
    with pytest.raises(RuntimeError,match='reference_records'):
        TofuForgetEvaluator(protocol='tofu',forget_quality=True)
    forget = TofuForgetEvaluator(split='forget',root=str(root),protocol='tofu',reference_records=str(reference),max_new_tokens=1,max_length=32)
    forget.validate_data()
    result = forget.evaluate(model,tokenizer,output_dir=tmp_path/'f',model_name='tiny')
    assert 0 <= result.metrics['forget_quality'] <= 1
    assert (tmp_path/'f'/'truth_ratios.json').is_file()
    retain = TofuRetainEvaluator(split='retain',root=str(root),protocol='tofu',max_new_tokens=1,max_length=32)
    result = retain.evaluate(model,tokenizer,output_dir=tmp_path/'r',model_name='tiny')
    assert 0 <= result.metrics['model_utility'] <= 1


def test_muse_rouge_uses_f1_without_stemming(local_experiment, monkeypatch):
    from unlearning_toolkit.evaluation.muse import MuseForgetEvaluator
    from unlearning_toolkit.evaluation import muse
    _,model,tokenizer,_ = local_experiment
    monkeypatch.setattr(muse,'generate_completions',lambda *args,**kwargs:['doctor writer'])
    score,_ = MuseForgetEvaluator()._generate(model,tokenizer,['Who is Alice'],['doctor'],1)
    assert score == pytest.approx(200/3)


def test_rmu_padding_does_not_change_loss():
    from unlearning_toolkit.losses import _activation_mse
    actual = torch.tensor([[[[1.,2.],[100.,200.]]]])
    target = torch.zeros_like(actual)
    assert _activation_mse(actual,target,torch.tensor([[1,0]])).item() == pytest.approx(2.5)


@pytest.mark.parametrize('method', ['ga', 'npo', 'simnpo', 'me', 'dpo', 'idk', 'rmu'])
@pytest.mark.parametrize('retain_loss', ['ce', 'kl'])
@pytest.mark.parametrize('lora', [True, False])
def test_console_method_config_trains_on_local_tiny_model(local_experiment, tmp_path, method, retain_loss, lora):
    from unlearning_toolkit.training_config import build_training_config
    from unlearning_toolkit.hub_adapter import build_experiment_config

    fixture, initial, _, refusal = local_experiment
    params = {'method':method, 'retain_loss':retain_loss, 'lora':lora, 'beta':0.23, 'gamma':0.5, 'layers':'0,1,2', 'steering_coeff':1.5, 'retain_weight':3.0,
              'refusal_path':str(refusal), 'chosen_path':str(refusal),
              'max_steps':2, 'max_length':32, 'learning_rate':0.01,
              'lora_rank':2, 'lora_alpha':4, 'lora_dropout':0.0}
    if method == 'rmu':params['retain_loss']='activation_mse'
    payload = {**params, 'model':fixture['model']['name_or_path'], 'model_source':'local',
               'device':'cpu', 'dtype':'float32', 'seed':17}
    config = build_training_config(payload, method)
    hub = build_experiment_config({'toolkit':'unlearning','chapter':'5-1',
                                  'common':{'device':'cpu','dtype':'float32','seed':17},
                                  'models':{'default':{'source':'local_path','path':payload['model']}},
                                  'chapter_params':params}, tmp_path/'hub')
    assert hub['method'] == config['method']
    assert hub['update'] == config['update']
    # Replace only dataset/output locations to keep the run offline and isolated.
    config['benchmark'] = fixture['benchmark']
    config['output']['root'] = str(tmp_path/'console-output')
    result = Experiment.from_config(config, engine=TorchTrainingEngine()).fit()
    assert result['global_step'] == 2
    assert torch.isfinite(torch.tensor(result['metrics'][-1]['loss']))
    metric = 'retain/activation_mse' if method == 'rmu' else f'retain/{retain_loss}'
    assert metric in result['metrics'][-1]
    assert torch.isfinite(torch.tensor(result['metrics'][-1][metric]))
    last = result['metrics'][-1]
    forget_metric = 'forget/rmu_steering' if method == 'rmu' else f'forget/{method}'
    assert last['loss'] == pytest.approx(last[forget_metric] + 3.0 * last[metric], abs=1e-5)
    path = Path(result['model_path'])
    assert path == tmp_path/'console-output'
    assert (path/'config.json').is_file() if method == 'rmu' or not lora else (path/'adapter_config.json').is_file()
    saved, tokenizer = load_model(str(path), device='cpu')
    ids = tokenizer('Who is Alice',return_tensors='pt')['input_ids']
    initial.eval()
    with torch.no_grad():
        before = initial(ids).logits
        after = saved(ids).logits
    assert not torch.allclose(before, after), f'{method} did not update predictions'


def test_fractional_epochs_respect_partial_accumulation(local_experiment):
    config, _, _, _ = local_experiment
    config['evaluation']['enabled'] = False
    config['training'].update(epochs=1.5,max_steps=0)
    result=Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    assert result['micro_step']==5
    assert result['global_step']==3


@pytest.mark.parametrize('method',['ga','npo','simnpo','me','rmu'])
@pytest.mark.parametrize('retain_loss',['ce','kl'])
def test_muse_console_config_real_training(local_experiment,tmp_path,method,retain_loss):
    from unlearning_toolkit.training_config import build_training_config
    fixture, _, _, _=local_experiment
    raw=tmp_path/'raw';raw.mkdir()
    for split in ['forget','retain1']:
        (raw/f'{split}.jsonl').write_text('{"text":"Alice is doctor Bob is writer Who is Alice"}\n')
    payload={'benchmark':'muse','muse_source':'local','muse_data_root':str(raw),'muse_corpus':'books',
             'method':method,'retain_loss':retain_loss,'retain_weight':2.0,'layers':'0,1,2',
             'model':fixture['model']['name_or_path'],'model_source':'local','device':'cpu','dtype':'float32',
             'max_steps':2,'max_length':32,'lora_rank':2,'lora_alpha':4,'lora_dropout':0.0,
             'output_root':str(tmp_path/'trained')}
    if method == 'rmu':payload['retain_loss']='activation_mse'
    config=build_training_config(payload,'muse')
    experiment=Experiment.from_config(config,engine=TorchTrainingEngine())
    result=experiment.fit()
    assert result['global_step']==2
    assert all(torch.isfinite(torch.tensor(row['loss'])) for row in result['metrics'])
    assert Path(result['model_path'],'model_manifest.json').is_file()
    assert not experiment.spec.raw['evaluation']['enabled']
    saved,_=load_model(result['model_path'],device='cpu')
    assert saved is not None


@pytest.mark.parametrize('method',['ga','npo','simnpo','me','dpo','idk','rmu'])
def test_auto_chat_format_trains_and_evaluates_every_method(local_experiment,tmp_path,method):
    from test_prompting import TEMPLATES
    from unlearning_toolkit.adapters import load_experiment_data
    from unlearning_toolkit.prompting import prompt_tokens
    config, _, tokenizer, refusal=local_experiment
    tokenizer.chat_template=TEMPLATES['chatml']
    tokenizer.save_pretrained(config['model']['name_or_path'])
    config['benchmark']['options']={'prompt_template':'auto'}
    config['method']={'name':method}
    if method=='dpo':config['method']['preference']={'chosen':{'path':str(refusal)}}
    if method=='idk':config['method']['refusal']={'path':str(refusal)}
    if method=='rmu':config['update']={'mode':'native_local','rmu':{'layers':[0,1,2]}}
    config['training']['max_length']=64
    config['evaluation']['options']['max_length']=64
    experiment=Experiment.from_config(config,engine=TorchTrainingEngine())
    assert list(load_experiment_data(experiment.spec).forget)[0].prompt=='Who is Alice'
    provider=build_default_data_module(experiment.spec,tokenizer)
    batch=next(iter(provider.iter_epoch(0)))
    role='preferred' if method in {'idk','dpo'} else 'forget'
    expected=prompt_tokens(tokenizer,'Who is Alice',automatic=True)
    assert batch[role]['labels'][0,:len(expected)].eq(-100).all()
    assert batch[role]['input_ids'][0,0]==expected[0]
    result=experiment.fit()
    assert result['training']['global_step']==1
    assert set(result['evaluation'])=={'forget','retain'}
    saved,saved_tokenizer=load_model(result['training']['model_path'],device='cpu')
    assert saved_tokenizer.chat_template==tokenizer.chat_template


@pytest.mark.parametrize("language", ["zh", "en"])
def test_training_logs_report_phases_and_actual_steps(local_experiment,capsys,monkeypatch,language):
    monkeypatch.setenv("TRUSTLLM_LANG", language)
    config, _, _, _=local_experiment
    config['evaluation']['enabled']=False
    config['training']['max_steps']=2
    result=Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    captured=capsys.readouterr()
    output=captured.out
    assert '[phase] Validating training data' in output
    assert '[phase] Loading model' in output
    assert '[phase] Preparing training batches' in output
    assert 'Training:' in captured.err
    assert '0/2' in captured.err
    assert '100%' in captured.err and '2/2' in captured.err
    assert 'loss=' not in captured.err and 'lr=' not in captured.err
    assert '[phase] Saving model complete' in output
    assert '[done]' not in output  # CLI owns the concise completion summary.
    assert result['global_step']==2
