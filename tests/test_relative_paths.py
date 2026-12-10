"""Real CPU training and evaluation survive moving a relative-path deployment."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from unlearning_toolkit import Unlearner, load_experiment
from unlearning_toolkit.cli import main
from unlearning_toolkit.evaluation import BenchmarkEvaluator
from unlearning_toolkit.loss_configs import IDKLossConfig
from unlearning_toolkit.paths import local_path
from test_pipeline import local_experiment, cpu_threads


@pytest.mark.parametrize('benchmark,update', [('tofu','full'),('tofu','lora'),('tofu','rmu'),('muse','full')])
def test_real_training_and_evaluation_after_two_directory_moves(
        local_experiment, tmp_path, monkeypatch, capsys, benchmark, update):
    original, _, _, _ = local_experiment
    project = tmp_path/'original deployment'
    (project/'models').mkdir(parents=True)
    shutil.move(str(tmp_path/'base'), project/'models/base')
    (project/'data').mkdir()
    shutil.move(str(tmp_path/'data'), project/'data/tofu')
    (project/'configs').mkdir()
    raw = deepcopy(original)
    raw['model'].update(source='local',name_or_path='../models/base')
    if benchmark=='tofu' and update=='full':
        raw['model']['reference']={'mode':'path','path':'../models/base'}
    raw['benchmark'].update(root='../data/tofu',source={'type':'local','root':'../data/tofu'})
    raw['evaluation'] = {'enabled':False,'protocol':'basic',
                         'options':{'max_length':32,'max_new_tokens':2}}
    raw['output'] = {'root':'../runs/trained','layout':'direct'}
    raw['update'] = ({'mode':'lora','lora':{'rank':2,'alpha':4,'target_modules':['q_proj','v_proj']}}
                     if update=='lora' else {'mode':'native_local','rmu':{'layers':[0,1,2]}}
                     if update=='rmu' else {'mode':'full'})
    if update=='rmu':raw['method']={'name':'rmu'}
    if benchmark=='muse':
        muse = project/'data/muse'
        (muse/'raw').mkdir(parents=True)
        (muse/'knowmem').mkdir()
        for split in ('forget','retain1'):
            (muse/'raw'/f'{split}.jsonl').write_text('{"text":"Alice is doctor Bob is writer"}\n')
        for role in ('forget','retain'):
            (muse/'knowmem'/f'{role}_qa.json').write_text('[{"question":"Who is Alice","answer":"doctor"}]')
            (muse/'knowmem'/f'{role}_qa_icl.json').write_text('[{"question":"Who is Bob","answer":"writer"}]')
        raw['benchmark'].update(name='muse',adapter='muse',root='../data/muse/raw',
                                source={'type':'local','root':'../data/muse/raw'},
                                splits={'forget':'forget','retain':'retain1'})
        raw['evaluation']={'enabled':False,'metrics':['knowmem_f','knowmem_r'],
                           'options':{'data_root':'../data/muse','max_length':32,'max_new_tokens':2}}
    (project/'configs/train.yaml').write_text(yaml.safe_dump(raw))
    moved = tmp_path/'renamed deployment'
    project.rename(moved)
    elsewhere = tmp_path/'unrelated cwd'; elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv('USE_TF','0')
    monkeypatch.setenv('OMP_NUM_THREADS','1')
    monkeypatch.setenv('MKL_NUM_THREADS','1')
    config = moved/'configs/train.yaml'
    if update=='lora':
        with Unlearner(config=config) as unlearner:
            result = unlearner.train()
            assert Path(result.model_path)==moved/'runs/trained'
    else:
        assert main(['train','--config',str(config)])==0
    run = moved/'runs/trained'
    saved = yaml.safe_load((run/'evaluation_config.yaml').read_text())
    assert not Path(saved['output']['model_path']).is_absolute()
    assert not Path(saved['model']['name_or_path']).is_absolute()
    if update=='lora':
        manifest = json.loads((run/'model_manifest.json').read_text())
        assert not Path(manifest['base_model']).is_absolute()
    final = tmp_path/'moved again'
    moved.rename(final)
    run = final/'runs/trained'
    spec=load_experiment(run/'evaluation_config.yaml',collision='overwrite')
    assert spec.raw['output']['model_path']==str(run)
    evaluator = BenchmarkEvaluator.from_output(run)
    options = {'metrics':['probability']} if benchmark=='tofu' else {}
    report = evaluator.evaluate(**options)
    assert report.benchmark==benchmark and report.model==str(run)
    assert set(report.results)=={'forget','retain'}
    capsys.readouterr()
    args=['evaluate','--config',str(run/'evaluation_config.yaml'),'--overwrite','--format','json']
    if benchmark=='tofu':args+=['--metrics','probability']
    assert main(args)==0
    assert json.loads(capsys.readouterr().out)['model']==str(run)


def test_python_overrides_keep_their_own_path_base(tmp_path, monkeypatch):
    yaml_dir=tmp_path/'yaml';yaml_dir.mkdir()
    caller=tmp_path/'caller';caller.mkdir()
    config=yaml_dir/'train.yaml'
    config.write_text(yaml.safe_dump({'model':{'source':'local','name_or_path':'./yaml-model'},
                                    'benchmark':'tofu','method':'ga','output_dir':'./yaml-output'}))
    monkeypatch.chdir(caller)
    with Unlearner(config=config,forget_loss=IDKLossConfig(refusal_path='./refusals.jsonl'),
                   output_dir='./python-output') as unlearner:
        frozen=unlearner.config
        assert frozen['model']['name_or_path']==str(yaml_dir/'yaml-model')
        assert frozen['method']['refusal']['path']==str(caller/'refusals.jsonl')
        assert frozen['output']['root']==str(caller/'python-output')
        monkeypatch.chdir(tmp_path)
        assert unlearner.resolve().raw==frozen


def test_web_and_hub_paths_use_the_toolkit_root(tmp_path, monkeypatch):
    from unlearning_toolkit import training_config
    from unlearning_toolkit.hub_adapter import build_experiment_config
    monkeypatch.setattr(training_config,'ROOT',tmp_path)
    elsewhere=tmp_path/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    payload={'model':'./models/base','model_source':'local','output_root':'./outputs/test',
             'output_auto':False,'method':'ga','muse_data_root':'./data/muse'}
    config=training_config.build_training_config(payload,'paths')
    assert config['model']['name_or_path']==str(tmp_path/'models/base')
    assert config['output']['root']==str(tmp_path/'outputs/test')
    snapshot=training_config.hub_snapshot(payload,config)
    assert snapshot['models']['default']['path']==str(tmp_path/'models/base')
    assert snapshot['chapter_params']['muse_data_root']==str(tmp_path/'data/muse')
    hub=build_experiment_config(snapshot,tmp_path/'job')
    assert hub['model']==config['model'] and hub['output']==config['output']


@pytest.mark.parametrize('integrated',[False,True])
def test_http_model_scan_and_snapshot_follow_deployment_layout(tmp_path, monkeypatch, integrated):
    from threading import Thread
    from urllib.request import ProxyHandler, Request, build_opener
    from unlearning_toolkit import online_server, training_config
    root=tmp_path/'renamed toolkit';root.mkdir()
    if integrated:(tmp_path/'hub').mkdir()
    models=(tmp_path if integrated else root)/'models'
    directory=models/'org/local-model';directory.mkdir(parents=True)
    (directory/'config.json').write_text('{"model_type":"test"}')
    monkeypatch.setattr(online_server,'ROOT',root)
    monkeypatch.setattr(training_config,'ROOT',root)
    monkeypatch.chdir(tmp_path)
    server=online_server.ThreadingHTTPServer(('127.0.0.1',0),online_server.Handler)
    thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    opener=build_opener(ProxyHandler({}))
    url=f'http://127.0.0.1:{server.server_port}'
    try:
        with opener.open(url+'/api/models/local') as response:
            assert [entry['path'] for entry in json.load(response)]==[str(directory)]
        relative='../models/org/local-model' if integrated else './models/org/local-model'
        payload={'model':relative,'model_source':'local','method':'ga','output_auto':False,
                 'output_root':'./outputs/test'}
        request=Request(url+'/api/train/paths',data=json.dumps(payload).encode(),
                        headers={'Content-Type':'application/json'})
        with opener.open(request) as response:result=json.load(response)
        assert result['hub_config']['models']['default']['path']==str(directory)
        assert result['output_dir']==str(root/'outputs/test')
    finally:
        server.shutdown();server.server_close();thread.join()


def test_missing_local_model_and_tokenizer_never_download(tmp_path, monkeypatch):
    import huggingface_hub
    from unlearning_toolkit.model_paths import resolve_model_path
    from unlearning_toolkit.evaluation.model_loading import resolve_tokenizer
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub,'snapshot_download',lambda **kwargs:pytest.fail('unexpected download'))
    with pytest.raises(FileNotFoundError):resolve_model_path('./missing/model',source='local')
    with pytest.raises(FileNotFoundError):resolve_tokenizer('./missing/tokenizer')


def test_shipped_yaml_outputs_stay_inside_toolkit_outputs(tmp_path, monkeypatch):
    root=Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for folder in ('configs/experiments','configs/evaluation','examples','docs/book_practice'):
        for path in (root/folder).rglob('*.yaml'):
            spec=load_experiment(path,collision='overwrite')
            assert Path(spec.raw['output']['root']).is_relative_to(root/'outputs'),path
