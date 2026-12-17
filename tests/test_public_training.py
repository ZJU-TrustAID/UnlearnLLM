"""Real CPU worker training and cancellation; no external models or datasets."""
import json
from pathlib import Path
import pytest
from test_pipeline import local_experiment, cpu_threads
from unlearnllm import Unlearner, TrainingCancelled
from unlearnllm.losses import RMULossConfig


def test_owned_worker_trains_and_returns_only_artifact_summary(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment
    config['evaluation']={'enabled':False};config['training']['max_steps']=1
    monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('OMP_NUM_THREADS','1');monkeypatch.setenv('MKL_NUM_THREADS','1')
    events=[]
    with Unlearner(config=config,output_dir=str(tmp_path/'trained')) as u:
        result=u.train(on_event=events.append)
        assert Path(result.model_path,'config.json').is_file()
        assert Path(result.config_path).is_file() and Path(result.log_path).is_file()
        assert Path(result.evaluation_config_path).is_file()
        assert str(result)=='Training complete\nModel artifacts: '+result.model_path
        assert events and all(event['type']=='log' for event in events)
        assert u._process is None
        assert u.config['training']['max_steps']==1
    assert json.loads((tmp_path/'trained/training_result.json').read_text())['global_step']==1


def test_worker_cancel_and_callback_failure_clear_process(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment
    config['evaluation']={'enabled':False}
    monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('OMP_NUM_THREADS','1')
    u=Unlearner(config=config,output_dir=str(tmp_path/'cancel'))
    pids=[]
    def cancel(event):
        pids.append(u._process.pid);u.cancel()
    with pytest.raises(TrainingCancelled):u.train(on_event=cancel)
    assert pids and all(not Path('/proc',str(pid)).exists() for pid in pids)
    assert u._process is None and not u._running
    u=Unlearner(config=config,output_dir=str(tmp_path/'fail'))
    with pytest.raises(RuntimeError,match='callback'):
        u.train(on_event=lambda event:(_ for _ in ()).throw(RuntimeError('callback')))
    assert u._process is None


def test_rmu_without_retain_skips_reference_and_retain_data(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment
    config['evaluation']={'enabled':False};config['method']={'name':'rmu'};config['update']={'mode':'native_local'}
    config['model'].pop('reference',None)
    config['benchmark']['splits']['retain']='missing-retain-data'
    monkeypatch.setenv('USE_TF','0');monkeypatch.setenv('OMP_NUM_THREADS','1');monkeypatch.setenv('MKL_NUM_THREADS','1')
    with Unlearner(config=config,forget_loss=RMULossConfig(layers=[0,1,2]),retain_loss=None,output_dir=str(tmp_path/'rmu')) as u:
        assert not u.config['method']['requires_reference']
        result=u.train()
        assert Path(result.model_path,'config.json').is_file()


def test_evaluator_infers_benchmark_from_saved_output(local_experiment,tmp_path):
    from unlearnllm import Experiment
    from unlearnllm.evaluation import BenchmarkEvaluator
    config,_,_,_=local_experiment
    config['evaluation']={'enabled':False}
    output=tmp_path/'saved';output.mkdir()
    import yaml
    spec=Unlearner(config=config).config
    (output/'training_config.yaml').write_text(yaml.safe_dump(spec))
    evaluator=BenchmarkEvaluator.from_output(output)
    assert evaluator.spec.raw['benchmark']['name']=='tofu'
    assert evaluator._output_model==str(output)
