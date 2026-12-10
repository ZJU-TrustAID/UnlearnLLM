"""Opt-in two-GPU backward checks; run with UNLEARNING_GPU_TEST=1.
Use CUDA_VISIBLE_DEVICES to choose two available GPUs before pytest starts.
"""
import os
from pathlib import Path
import pytest

if os.environ.get('UNLEARNING_GPU_TEST') != '1':
    pytest.skip('Set UNLEARNING_GPU_TEST=1 for real GPU tests',allow_module_level=True)

from test_pipeline import local_experiment, cpu_threads, torch
from unlearning_toolkit import Experiment
from unlearning_toolkit.engine import TorchTrainingEngine
from unlearning_toolkit.engine.huggingface import HuggingFaceModelFactory

pytestmark=pytest.mark.skipif(torch.cuda.device_count()<2,reason='Requires two visible GPUs')


@pytest.mark.parametrize('method',['ga','npo','simnpo','me','dpo','idk','rmu'])
@pytest.mark.parametrize('lora',[True,False])
def test_multi_gpu_forward_backward_and_save(local_experiment, method, lora):
    config, _, _, refusal=local_experiment
    config['model'].update(device='auto', device_map={
        'model.embed_tokens':0,'model.layers.0':0,'model.layers.1':1,
        'model.layers.2':1,'model.norm':1,'lm_head':0})
    config['method']={'name':method,'objective':{'retain':[{'name':'activation_mse' if method=='rmu' else 'kl','weight':2.5}]}}
    if method=='dpo':config['method']['preference']={'chosen':{'path':str(refusal)}}
    if method=='idk':config['method']['refusal']={'path':str(refusal)}
    config['update']={'mode':'native_local','rmu':{'layers':[0,1,2]}} if method=='rmu' else {'mode':'lora' if lora else 'full'}
    config['training'].update(max_steps=2,batch_size=1,gradient_accumulation_steps=1)
    config['evaluation']['enabled']=False
    result=Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    assert result['global_step']==2
    assert all(torch.isfinite(torch.tensor(m['loss'])) for m in result['metrics'])
    assert Path(result['model_path'],'model_manifest.json').is_file()
    torch.cuda.empty_cache()


def test_auto_is_passed_to_hf_without_moving_model(local_experiment, monkeypatch):
    from transformers import AutoModelForCausalLM
    config, _, _, _=local_experiment
    config['model'].update(device='auto',device_map='auto')
    seen=[]
    original=AutoModelForCausalLM.from_pretrained
    def load(*args, **kwargs):
        seen.append(kwargs.get('device_map'))
        model=original(*args, **kwargs)
        def forbidden(*args, **kwargs):
            raise AssertionError('Do not collapse a dispatched model using .to()')
        model.to=forbidden
        return model
    monkeypatch.setattr(AutoModelForCausalLM,'from_pretrained',load)
    model=HuggingFaceModelFactory().load(Experiment.from_config(config).spec).model
    assert seen==['auto']
    assert model.hf_device_map


@pytest.mark.parametrize('method',['npo','rmu'])
def test_bfloat16_auto_training(local_experiment,method):
    config, _, _, _=local_experiment
    config['model'].update(device='auto',device_map='auto',dtype='bfloat16')
    config['method']={'name':method}
    config['update']={'mode':'native_local','rmu':{'layers':[0,1,2]}} if method=='rmu' else {'mode':'lora'}
    config['training'].update(max_steps=2,mixed_precision='bf16')
    config['evaluation']['enabled']=False
    result=Experiment.from_config(config,engine=TorchTrainingEngine()).fit()
    assert result['global_step']==2
    assert all(torch.isfinite(torch.tensor(m['loss'])) for m in result['metrics'])
