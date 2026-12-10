"""Public configuration precedence and loss compatibility without model loading."""
from copy import deepcopy
import json
import subprocess
import sys
from pathlib import Path
import pytest
import yaml

from unlearning_toolkit import Unlearner, resolve_experiment
from unlearning_toolkit.losses import (GALossConfig,NPOLossConfig,SimNPOLossConfig,MELossConfig,
    DPOLossConfig,IDKLossConfig,RMULossConfig,CELossConfig,KLLossConfig)
from unlearning_toolkit.training_config import build_training_config


def base():
    return {'model':{'name_or_path':'Org/Model'},'benchmark':'tofu','method':{'name':'npo'},
            'training':{'learning_rate':2e-5,'seed':42},'output':{'root':'outputs/test'}}


@pytest.mark.parametrize('loss',[GALossConfig(),NPOLossConfig(),SimNPOLossConfig(),MELossConfig(),DPOLossConfig(),IDKLossConfig()])
@pytest.mark.parametrize('retain',[CELossConfig(weight=2),KLLossConfig(temperature=2),None])
def test_public_combinations(loss,retain):
    u=Unlearner(model='Org/Model',forget_loss=loss,retain_loss=retain)
    spec=u.resolve()
    assert spec.objective.forget[0].name==loss.name
    assert bool(spec.objective.retain)==(retain is not None)
    if retain:assert spec.objective.retain[0].name==retain.name
    assert spec.raw['method']['requires_reference']==(loss.name in {'npo','dpo'} or isinstance(retain,KLLossConfig))


def test_yaml_overrides_explicit_zero_none_and_false(tmp_path):
    cfg=base();cfg.update(retain_loss={'name':'kl','temperature':3},evaluation={'enabled':True},gpus=[5])
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(cfg))
    u=Unlearner(config=path,learning_rate=1e-5,seed=0,retain_loss=None,evaluation=False,gpus=[])
    assert u.config['training']['learning_rate']==1e-5
    assert u.config['training']['seed']==0 and u.config['model']['visible_devices']==[]
    assert u.config['method']['objective']['retain']==[]
    assert not u.config['evaluation']['enabled']
    assert Unlearner(config=path).config['method']['objective']['retain'][0]['name']=='kl'


def test_loss_object_replaces_whole_yaml_forget_group():
    cfg=base();cfg['method']['objective']={'forget':[{'name':'npo','params':{'beta':.9}}]}
    u=Unlearner(config=cfg,forget_loss=NPOLossConfig(weight=2))
    assert u.config['method']['objective']['forget']==[{'name':'npo','weight':2,'params':{'beta':.1}}]


def test_rmu_default_weight_none_and_explicit_conflicts():
    loss=RMULossConfig(layers=[0,1],retain_weight=3,steering_coeff=2)
    u=Unlearner(model='Org/Model',forget_loss=loss)
    assert u.config['method']['objective']['retain'][0]['weight']==3
    assert u.config['update']=={'mode':'native_local','rmu':{'layers':[0,1],'steering_coeff':2}}
    pure=Unlearner(model='Org/Model',forget_loss=loss,retain_loss=None)
    assert pure.config['method']['objective']['retain']==[]
    assert not pure.config['method']['requires_reference']
    assert Unlearner(model='Org/Model',forget_loss=loss,retain_weight=0).config['method']['objective']['retain'][0]['weight']==0
    for retain in [CELossConfig(),KLLossConfig(),{'name':'activation_mse'}]:
        with pytest.raises(ValueError):Unlearner(model='Org/Model',forget_loss=loss,retain_loss=retain)
    for update in ['lora','full']:
        with pytest.raises(ValueError,match='native_local'):Unlearner(model='Org/Model',forget_loss=loss,update=update)
    inherited=base();inherited['method']['objective']={'retain':[{'name':'ce'}]}
    with pytest.raises(ValueError,match='fixed'):Unlearner(config=inherited,forget_loss=loss)


@pytest.mark.parametrize('none',[None,'none'])
def test_public_yaml_none(none):
    cfg={'model':'Org/Model','benchmark':'tofu','forget_loss':{'name':'rmu','layers':[0],'retain_weight':2},'retain_loss':none}
    spec=resolve_experiment(cfg)
    assert spec.raw['method']['name']=='rmu' and not spec.objective.retain


def test_public_yaml_and_python_resolve_identically(tmp_path):
    cfg={'model':'Org/Model','benchmark':'tofu','learning_rate':1e-5,'gpus':[4,5],
         'forget_loss':{'name':'npo','beta':.2},'retain_loss':{'name':'kl','temperature':2,'weight':3},'output_dir':str(tmp_path/'out')}
    left=Unlearner(config=cfg).config
    right=Unlearner(model='Org/Model',benchmark='tofu',learning_rate=1e-5,gpus=[4,5],forget_loss=NPOLossConfig(beta=.2),retain_loss=KLLossConfig(temperature=2,weight=3),output_dir=str(tmp_path/'out')).config
    assert left==right
    saved=tmp_path/'resolved.yaml';Unlearner(config=cfg).save_config(saved)
    assert Unlearner(config=saved).config==left


def test_web_rmu_and_none_and_hf_directory_rules():
    for method in ['ga','npo','rmu']:
        cfg=build_training_config({'model':'Org/Model','model_source':'huggingface','method':method,'retain_loss':None,'layers':[0]},'x')
        assert not resolve_experiment(cfg).objective.retain
        assert 'local_dir' in cfg['model']
    with pytest.raises(ValueError,match='RMU retain_loss'):
        build_training_config({'model':'Org/Model','method':'rmu','retain_loss':'kl'},'x')
    assert 'local_dir' not in Unlearner(model='Org/Model').config['model']


def test_training_cli_rejects_hyperparameter_overrides():
    result=subprocess.run([sys.executable,'-m','unlearning_toolkit.cli','train','--config','not-read.yaml','--learning-rate','1e-5'],capture_output=True,text=True)
    assert result.returncode==2 and 'unrecognized arguments' in result.stderr


@pytest.mark.parametrize('construct',[lambda:NPOLossConfig(beta=0),lambda:KLLossConfig(temperature=0),lambda:RMULossConfig(layers=[2,1]),lambda:RMULossConfig(retain_weight=-1)])
def test_invalid_loss_objects_fail_early(construct):
    with pytest.raises(ValueError):construct()


def test_explicit_rmu_object_weight_overrides_yaml_weight():
    cfg=base();cfg['method']={'name':'rmu'};cfg['retain_weight']=9
    u=Unlearner(config=cfg,forget_loss=RMULossConfig(layers=[0],retain_weight=2))
    assert u.config['method']['objective']['retain'][0]['weight']==2
    u=Unlearner(config=cfg,forget_loss=RMULossConfig(layers=[0],retain_weight=2),retain_weight=0)
    assert u.config['method']['objective']['retain'][0]['weight']==0


def test_non_web_evaluation_defaults_to_hf_cache(monkeypatch,tmp_path):
    from unlearning_toolkit.evaluation import model_loading
    import transformers
    calls=[]
    class Model:
        def to(self,device):return self
        def eval(self):return self
    class Tokenizer:
        pad_token_id=0
    monkeypatch.setattr(transformers.AutoModelForCausalLM,'from_pretrained',lambda path,**kw:(calls.append(('model',path,kw)) or Model()))
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda path,**kw:(calls.append(('tokenizer',path,kw)) or Tokenizer()))
    monkeypatch.setattr(model_loading,'resolve_model_path',lambda *a,**kw:pytest.fail('No shared-directory download by default'))
    model_loading.load_model('Org/Model',device='cpu',dtype='float32')
    assert all(path=='Org/Model' for _,path,_ in calls)
    assert all('local_dir' not in kw for _,_,kw in calls)
