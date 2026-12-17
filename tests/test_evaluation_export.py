"""Evaluation YAML follows actual run provenance; CLI overrides are isolated."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
import yaml
from unlearnllm import Experiment, resolve_experiment, load_experiment
from unlearnllm.cli import main
from unlearnllm.evaluation import EvaluationResult
from unlearnllm.evaluation.orchestrator import EvaluationOrchestrator, evaluator_specs
from unlearnllm.evaluation.config_export import build_evaluation_config, export_from_output, set_tofu_split
from test_pipeline import local_experiment, cpu_threads
from test_complete_evaluation import tofu_data


def _official(benchmark, tmp_path):
    root=Path(__file__).parents[1]
    filename='tofu_npo.yaml' if benchmark=='tofu' else 'muse_npo.yaml'
    # Use the actual registry without allocating model weights.
    if benchmark=='tofu':spec=load_experiment(root/'configs/experiments'/filename,collision='overwrite')
    else:
        raw=yaml.safe_load((root/'configs/evaluation/muse_books_full.yaml').read_text())
        spec=__import__('unlearnllm').config.resolve_experiment(raw,config_path=root/'configs/evaluation/muse_books_full.yaml',collision='overwrite')
    raw=deepcopy(spec.raw);raw['output']['directory']=str(tmp_path/'run');raw['output']['root']=str(tmp_path)
    return resolve_experiment(raw,collision='overwrite')


@pytest.mark.parametrize('split,retain',[('forget01','retain99'),('forget05','retain95'),('forget10','retain90')])
def test_export_official_tofu_uses_actual_split(tmp_path,split,retain):
    spec=_official('tofu',tmp_path);spec.raw['benchmark']['splits'].update(forget=split,retain=retain)
    original=deepcopy(spec.raw)
    config=build_evaluation_config(spec,tmp_path/'run/final')
    assert config['evaluation']['forget']['options']['split']==split+'_perturbed'
    assert config['evaluation']['protocol']=='tofu'
    assert config['evaluation']['metrics']==['probability','rouge_l','truth_ratio','model_utility']
    assert config['output']['model_path']==str(tmp_path/'run/final')
    assert config['model']['name_or_path']==original['model']['name_or_path']
    assert spec.raw==original
    assert config['evaluation']['after_training'] is False


def test_training_saves_evaluation_config_and_existing_run_export(local_experiment,tmp_path):
    config,_,_,_=local_experiment;config['evaluation'].update(enabled=False,after_training=False)
    class Engine:
        def fit(self,spec):
            path=Path(spec.output_dir)/'final';path.mkdir();(path/'config.json').write_text('{}')
            return {'model_path':str(path)}
    experiment=Experiment.from_config(config,engine=Engine());result=experiment.fit()
    run=Path(experiment.spec.output_dir)
    generated=run/'evaluation_config.yaml'
    assert generated.is_file()
    assert '# - forget_quality' in generated.read_text()
    uncommented=generated.read_text().replace('# - forget_quality','- forget_quality')
    assert 'forget_quality' in yaml.safe_load(uncommented)['evaluation']['metrics']
    raw=yaml.safe_load(generated.read_text())
    assert raw['output']['model_path']=='./final'
    assert load_experiment(generated,collision='overwrite').raw['benchmark']['source']==experiment.spec.raw['benchmark']['source']
    with pytest.raises(FileExistsError):export_from_output(run)
    export_from_output(run,overwrite=True)
    assert load_experiment(generated,collision='overwrite').raw['output']['model_path']==result['model_path']


def test_export_config_can_evaluate_without_model_arg(local_experiment,tmp_path,monkeypatch,capsys):
    config,_,_,_=local_experiment;tofu_data(config);config['evaluation']['reference']={}
    spec=resolve_experiment(config,collision='overwrite')
    raw=build_evaluation_config(spec,config['model']['name_or_path'])
    path=tmp_path/'evaluation_config.yaml';path.write_text(yaml.safe_dump(raw))
    def run(self,spec,result):
        assert result['model_path']==config['model']['name_or_path']
        assert spec.raw['benchmark']['splits']['forget']=='forget01'
        assert spec.raw['benchmark']['splits']['retain']=='retain99'
        assert spec.raw['evaluation']['forget']['options']['split']=='forget01_perturbed'
        assert spec.raw['evaluation']['metrics']==['probability']
        return {'forget':EvaluationResult('tofu',result['model_path'],'forget',{'forget_Q_A_Prob':.5})}
    monkeypatch.setattr(EvaluationOrchestrator,'run',run)
    # No data from the requested override are present: skip validation here,
    # and assert the resolved config passed to the evaluator instead.
    monkeypatch.setattr('unlearnllm.validation.validate_experiment',lambda *a,**kw:{})
    assert main(['evaluate','--config',str(path),'--task','tofu','--split','forget01','--metrics','probability','--format','json'])==0
    assert json.loads(capsys.readouterr().out)['benchmark']=='tofu'


def test_wrong_task_and_split_fail_before_model_load(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',lambda *a,**kw:pytest.fail('model loaded'))
    for args in [['--task','muse'],['--split','bad']]:
        with pytest.raises(SystemExit) as exc:
            main(['evaluate','--config',str(path),'--model','unused',*args])
        assert exc.value.code==2


def test_official_muse_export_preserves_actual_corpus_and_default_metrics(tmp_path):
    root=Path(__file__).parents[1]
    raw=yaml.safe_load((root/'configs/experiments/muse_npo.yaml').read_text())
    raw['benchmark']['registry']=str(root/'configs/benchmarks.yaml')
    raw['benchmark']['source']={'type':'huggingface','id':'muse-bench/MUSE-Books','config':'raw'}
    raw['benchmark']['options']['corpus']='books'
    raw['model']['source']='huggingface';raw['model']['name_or_path']='muse-bench/MUSE-Books_target'
    raw['evaluation']={'enabled':False}
    raw['output']={'root':str(tmp_path)}
    spec=resolve_experiment(raw,collision='overwrite')
    exported=build_evaluation_config(spec,tmp_path/'final')
    assert exported['benchmark']['options']['corpus']=='books'
    assert exported['evaluation']['options']['data_root'].endswith('/muse/books')
    assert exported['evaluation']['reference']['published']=='auto'
    assert exported['evaluation']['dtype']=='bfloat16'
    assert exported['evaluation']['tokenizer']=='meta-llama/Llama-2-7b-hf'
    assert exported['evaluation']['metrics']==['knowmem_f','knowmem_r','verbmem_f','privacy_auc']


def test_eval_config_cli_backfills_without_loading_models(local_experiment,tmp_path,monkeypatch,capsys):
    config,_,_,_=local_experiment;spec=resolve_experiment(config,collision='overwrite')
    run=Path(spec.output_dir);run.mkdir(parents=True)
    (run/'training_config.yaml').write_text(yaml.safe_dump(spec.raw))
    (run/'training_result.json').write_text(json.dumps({'model_path':config['model']['name_or_path']}))
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',lambda *a,**kw:pytest.fail('model loaded'))
    assert main(['eval-config','--from-output',str(run)])==0
    assert (run/'evaluation_config.yaml').is_file()
    assert 'Evaluation config saved to:' in capsys.readouterr().out


def test_generated_custom_config_python_uses_recorded_model(local_experiment,tmp_path):
    from unlearnllm.evaluation import TofuEvaluator
    config,_,_,_=local_experiment
    config['evaluation']['protocol']='basic'
    spec=resolve_experiment(config,collision='overwrite')
    exported=build_evaluation_config(spec,config['model']['name_or_path'])
    report=TofuEvaluator(exported).evaluate()
    assert report.model==config['model']['name_or_path']
    assert 'forget_Q_A_Prob' in report.results['forget'].metrics
    assert 'forget_quality' not in report.results['forget'].metrics


def test_generated_yaml_preserves_explicit_metrics(local_experiment):
    config,_,_,_=local_experiment
    config['evaluation']['metrics']=['probability']
    spec=resolve_experiment(config,collision='overwrite')
    exported=build_evaluation_config(spec,config['model']['name_or_path'])
    assert exported['evaluation']['metrics']==['probability']


def test_cli_uses_yaml_metrics_when_not_overridden(local_experiment,tmp_path,capsys):
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation']['metrics']=['probability']
    path=tmp_path/'eval.yaml';path.write_text(yaml.safe_dump(config))
    assert main(['evaluate','--config',str(path),'--model',config['model']['name_or_path'],'--format','json'])==0
    report=json.loads(capsys.readouterr().out)
    assert set(report['results']['forget']['metrics'])=={'forget_Q_A_Prob'}
    assert 'model_utility' not in report['results']['retain']['metrics']


@pytest.mark.parametrize('task', ['tofu', 'muse_news', 'muse_books'])
def test_example_reads_edited_yaml_only_on_explicit_evaluation(task, tmp_path, monkeypatch):
    import runpy

    root = Path(__file__).resolve().parents[1]
    yaml_path = root / 'examples/benchmarks' / f'{task}_npo.yaml'
    config = yaml.safe_load(yaml_path.read_text())
    run = tmp_path / 'outputs' / f'{task}_npo'
    config['output']['root'] = str(run)
    config['evaluation'] = {'enabled': True, 'after_training': True}
    requested = 'probability' if task == 'tofu' else 'knowmem_f'
    calls = []

    class Engine:
        def fit(self, spec):
            return {'model_path': spec.output_dir}

    def evaluate(self, spec, result):
        assert Path(result['model_path']) == run
        assert spec.raw['evaluation']['metrics'] == [requested]
        calls.append(spec.raw['benchmark']['name'])
        return {}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(EvaluationOrchestrator, 'run', evaluate)
    Experiment.from_config(config, engine=Engine()).fit()
    assert not calls
    assert json.loads((run / 'status.json').read_text())['evaluation'] == 'not_run'
    path = run / 'evaluation_config.yaml'
    exported = yaml.safe_load(path.read_text())
    assert exported['output']['model_path'] == '.'
    assert exported['evaluation']['after_training'] is False
    exported['evaluation']['metrics'] = [requested]
    path.write_text(yaml.safe_dump(exported))
    runpy.run_path(str(root / 'examples/evaluation' / f'evaluate_{task}.py'), run_name='__main__')
    assert calls == [task.split('_')[0]]
    report = json.loads((run.parent / f'{task}_evaluation.json').read_text())
    assert report['benchmark'] == calls[0] and Path(report['model']) == run


def test_failed_export_keeps_completed_training_status(local_experiment, monkeypatch):
    config, *_ = local_experiment

    class Engine:
        def fit(self, spec):
            return {'model_path': spec.output_dir}

    def fail(*args):
        raise OSError('cannot save YAML')

    monkeypatch.setattr('unlearnllm.evaluation.config_export.save_evaluation_config', fail)
    experiment = Experiment.from_config(config, engine=Engine())
    with pytest.raises(RuntimeError, match='Training succeeded'):
        experiment.fit()
    run = Path(experiment.spec.output_dir)
    assert (run / 'training_result.json').is_file()
    status = json.loads((run / 'status.json').read_text())
    assert status == {'training': 'succeeded', 'evaluation': 'not_run', 'evaluation_config_error': 'cannot save YAML'}
