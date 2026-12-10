import pytest
import yaml

from unlearning_toolkit.training_config import build_training_config
from unlearning_toolkit.hub_adapter import build_experiment_config, main
from unlearning_toolkit.config import resolve_experiment
from unlearning_toolkit.adapters import load_experiment_data


@pytest.mark.parametrize('corpus', ['news','books'])
@pytest.mark.parametrize('source', ['huggingface','local'])
def test_muse_console_hub_configuration_and_loading(tmp_path, monkeypatch, corpus, source):
    root=tmp_path/'raw';root.mkdir()
    for split in ['forget','retain1']:
        (root/f'{split}.jsonl').write_text('{"text":"A short article about the world."}\n')
    params={'benchmark':'muse','muse_corpus':corpus,'muse_source':source,'muse_data_root':str(root),'method':'ga'}
    payload={**params,'model':'org/model','model_source':'huggingface'}
    online=build_training_config(payload,'test')
    config={'toolkit':'unlearning','chapter':'5-1','models':{'default':{'source':'hf','repo':'org/model'}},'chapter_params':params}
    hub=build_experiment_config(config,tmp_path/'out')
    assert hub['benchmark']==online['benchmark']
    spec=resolve_experiment(online)
    assert spec.raw['benchmark']['options']['corpus']==corpus
    assert 'prompt_template' not in spec.raw['benchmark']['options']
    assert spec.raw['benchmark']['supervision']['forget']=='full_sequence'
    calls=[]
    if source=='huggingface':
        import datasets
        def load(repo, name, **kwargs):
            calls.append((repo,name,kwargs['split']))
            return [{'text':'A short article about the world.'}]
        monkeypatch.setattr(datasets,'load_dataset',load)
    data=load_experiment_data(spec)
    assert list(data.forget)[0].target is None
    assert list(data.retain)[0].prompt=='A short article about the world.'
    if source=='huggingface':
        assert calls==[(f'muse-bench/MUSE-{corpus.title()}','raw','forget'),(f'muse-bench/MUSE-{corpus.title()}','raw','retain1')]
    path=tmp_path/'hub.yaml';path.write_text(yaml.safe_dump(config))
    assert main(['--config',str(path),'--output-dir',str(tmp_path/'out'),'--dry-run'])==0
    assert 'MUSE/GA' in (tmp_path/'out'/'report.md').read_text()


@pytest.mark.parametrize('params', [
    {'method':'dpo'}, {'method':'idk'}, {'muse_corpus':'invalid'}, {'muse_source':'invalid'},
    {'muse_source':'local'}, {'muse_forget_split':'../forget'},
    {'muse_forget_split':'retain1'}, {'muse_retain_split':''},
])
def test_invalid_muse_configuration_rejected(params):
    with pytest.raises(ValueError):
        build_training_config({'model':'org/model','benchmark':'muse',**params},'bad')


def test_muse_ignores_tofu_splits_and_inactive_local_path():
    config=build_training_config({'model':'org/model','benchmark':'muse','forget_split':'forget10',
                                 'retain_split':'retain90','muse_data_root':'/stale'},'muse')
    assert config['benchmark']['splits']=={'forget':'forget','retain':'retain1'}
    assert 'root' not in config['benchmark']['source']
