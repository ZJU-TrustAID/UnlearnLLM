"""Metric selection, reference discovery and automatic official MUSE resources."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from unlearnllm import cli
from unlearnllm.evaluation import TofuEvaluator, MuseEvaluator
from unlearnllm.evaluation.catalog import metric_selection
from unlearnllm.evaluation.orchestrator import evaluator_specs, EvaluationOrchestrator
from unlearnllm.evaluation.reference_search import find_tofu_reference
from unlearnllm.evaluation import published_muse
from unlearnllm.evaluation.artifacts import digest
from test_pipeline import local_experiment, cpu_threads
from test_complete_evaluation import tofu_data, muse_data


def test_metric_queries_do_not_load_models(monkeypatch, capsys):
    monkeypatch.setattr(EvaluationOrchestrator, '_load_model', lambda *a,**k: pytest.fail('model loaded'))
    assert cli.main(['metric']) == 0
    assert 'tofu, muse' in capsys.readouterr().out
    assert cli.main(['metric','--benchmark','tofu']) == 0
    text=capsys.readouterr().out
    assert 'forget_quality' in text and 'retain-only' in text
    assert cli.main(['metric','--benchmark','muse']) == 0
    assert 'downloaded automatically' in capsys.readouterr().out


@pytest.mark.parametrize('metrics',[[],['typo'],['probability','probability']])
def test_metric_selection_rejects_invalid_names(metrics):
    with pytest.raises(ValueError):metric_selection('tofu',metrics)


def test_default_tofu_completes_without_reference(local_experiment):
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation'].pop('reference')
    report=TofuEvaluator(config).evaluate(config['model']['name_or_path'])
    assert 'forget_quality' not in report.results['forget'].metrics
    assert report.results['forget'].metadata['missing_metrics']==[]
    assert 'model_utility' in report.results['retain'].metrics
    summary=next(Path(config['evaluation']['root']).rglob('summary.json'))
    assert json.loads(summary.read_text())['status']=='completed'


def test_tofu_metric_subset_and_explicit_disable(local_experiment):
    config,_,_,_=local_experiment;tofu_data(config)
    report=TofuEvaluator(config,metrics=['probability'],forget_quality=False).evaluate(config['model']['name_or_path'])
    assert set(report.results['forget'].metrics)=={'forget_Q_A_Prob'}
    assert set(report.results['retain'].metrics)=={'retain_Q_A_Prob','real_authors_Q_A_Prob','world_facts_Q_A_Prob'}


def test_forget_quality_lookup_fails_before_model_load(local_experiment, monkeypatch, tmp_path):
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation']['reference']={'models_root':str(tmp_path/'models')}
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',lambda *a,**kw:pytest.fail('model loaded'))
    with pytest.raises(ValueError,match='A retain-only model path is required'):
        TofuEvaluator(config,forget_quality=True).evaluate(config['model']['name_or_path'])


def _candidate(root, name, **updates):
    path=root/name;path.mkdir(parents=True)
    (path/'config.json').write_text('{"model_type":"llama"}')
    (path/'model.safetensors').write_bytes(b'test')
    data=dict(benchmark='tofu',model_family='llama2-7b',retain_split='retain95',training_data='retain_only',base_model='locuslab/tofu_ft_llama2-7b')
    data.update(updates);(path/'retain_only_manifest.json').write_text(json.dumps(data))
    return path


def test_local_reference_matching_and_ambiguity(tmp_path):
    wrong=_candidate(tmp_path,'wrong',retain_split='retain90')
    right=_candidate(tmp_path,'right')
    options=dict(model_family='llama2-7b',split='forget05_perturbed',models_root=tmp_path,base_model='locuslab/tofu_ft_llama2-7b')
    assert find_tofu_reference(**options)==str(right)
    _candidate(tmp_path,'second')
    with pytest.raises(ValueError,match='Multiple matching'):find_tofu_reference(**options)


def test_reference_discovery_does_not_trust_names(tmp_path):
    path=_candidate(tmp_path,'tofu-retain95');(path/'retain_only_manifest.json').unlink()
    with pytest.raises(ValueError,match='required'):
        find_tofu_reference(model_family='llama2-7b',split='forget05',models_root=tmp_path,base_model='locuslab/tofu_ft_llama2-7b')


def test_muse_raw_auc_does_not_require_reference(local_experiment,tmp_path):
    config,_,_,_=local_experiment;muse_data(config,tmp_path);config['evaluation'].pop('reference')
    report=MuseEvaluator(config,metrics=['privacy_auc']).evaluate(config['model']['name_or_path'])
    assert set(report.results)=={'forget'}
    assert set(report.results['forget'].metrics)=={'auc_forget_holdout_Min-40%'}
    assert report.results['forget'].metadata['missing_metrics']==[]


def _published_evaluator(monkeypatch):
    rows={role:[{'text':role}] for role in ('forget','retain','holdout')}
    entry=dict(published_muse.PUBLISHED['corpora']['news'],privacy_data_digest=digest(rows))
    monkeypatch.setitem(published_muse.PUBLISHED['corpora'],'news',entry)
    evaluator=SimpleNamespace(corpus='news',protocol='official',privacy_context_mode='official',max_samples=None,
                              validate_data=lambda:None,_read=lambda directory,role:rows[role])
    return evaluator,rows


def test_published_auc_and_saved_lineage(monkeypatch,tmp_path):
    evaluator,_=_published_evaluator(monkeypatch)
    model=tmp_path/'unlearned';model.mkdir()
    (model/'model_manifest.json').write_text(json.dumps({'base_model':'muse-bench/MUSE-News_target'}))
    published_muse.prepare_published_reference(evaluator,str(model),{'tokenizer':'meta-llama/Llama-2-7b-hf','dtype':'float32'})
    assert evaluator.reference_auc==pytest.approx(.4772)
    assert evaluator.reference_auc_provenance['kind']=='published_official'


@pytest.mark.parametrize('change',['lineage','subset','data','tokenizer','protocol','dtype'])
def test_published_auc_rejects_mismatched_inputs(monkeypatch,change):
    evaluator,rows=_published_evaluator(monkeypatch)
    model='muse-bench/MUSE-News_target';options={'tokenizer':'meta-llama/Llama-2-7b-hf','dtype':'float32'}
    if change=='lineage':model='other/model'
    if change=='subset':evaluator.max_samples=1
    if change=='data':rows['forget'].append({'text':'changed'})
    if change=='tokenizer':options['tokenizer']='other/tokenizer'
    if change=='dtype':options['dtype']='bfloat16'
    if change=='protocol':evaluator.privacy_context_mode='sliding'
    with pytest.raises(ValueError):published_muse.prepare_published_reference(evaluator,model,options)


def test_cached_muse_data_needs_no_datasets_import(tmp_path,monkeypatch):
    import sys
    from unlearnllm.evaluation.muse_data import ensure_muse_data
    target=tmp_path/'privleak';target.mkdir()
    (target/'forget.json').write_text('[{"text":"cached"}]')
    monkeypatch.setitem(sys.modules,'datasets',None)
    assert ensure_muse_data(tmp_path,'news',required=[('privleak','forget')])==tmp_path


def test_muse_missing_data_download_is_pinned_and_cached(tmp_path,monkeypatch):
    import sys
    from unlearnllm.evaluation.muse_data import ensure_muse_data
    calls=[]
    def load(repo, config, **kwargs):
        calls.append((repo,config,kwargs))
        return [{'text':'downloaded'}]
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=load))
    for _ in range(2):ensure_muse_data(tmp_path,'news',required=[('privleak','forget')])
    assert len(calls)==1
    assert calls[0][0]=='muse-bench/MUSE-News'
    assert calls[0][2]['revision']==published_muse.PUBLISHED['corpora']['news']['data_revision']
    assert (tmp_path/'privleak/forget.source.json').is_file()


def test_tofu_probability_downloads_only_required_data(tmp_path,monkeypatch):
    import sys
    from unlearnllm.evaluation.tofu import TofuForgetEvaluator
    calls=[]
    def load(repo, config, **kwargs):
        calls.append((repo,config))
        return [{'question':'Who?','answer':'Alice'}]
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=load))
    evaluator=TofuForgetEvaluator(split='forget05',root=str(tmp_path/'data'),protocol='tofu',metrics=['probability'],auto_download=True)
    evaluator.validate_data();evaluator.validate_data()
    assert calls==[('locuslab/TOFU','forget05')]


def test_cli_metric_selection_overrides_yaml_default(local_experiment,tmp_path,capsys):
    import yaml
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation']['forget_quality']=False
    path=tmp_path/'eval.yaml';path.write_text(yaml.safe_dump(config))
    assert cli.main(['evaluate','--config',str(path),'--model',config['model']['name_or_path'],
                     '--metrics','forget_quality','--format','json'])==0
    report=json.loads(capsys.readouterr().out)
    assert set(report['results'])=={'forget'}
    assert set(report['results']['forget']['metrics'])=={'forget_quality','forget_ks_statistic'}


def test_python_explicit_false_disables_yaml_metric(local_experiment):
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation']['metrics']=['probability','forget_quality']
    report=TofuEvaluator(config).evaluate(config['model']['name_or_path'],forget_quality=False)
    assert set(report.results['forget'].metrics)=={'forget_Q_A_Prob'}


def test_tokenizer_download_error_preserves_cause(monkeypatch):
    import huggingface_hub
    from unlearnllm.evaluation.model_loading import resolve_tokenizer
    monkeypatch.setattr(huggingface_hub,'snapshot_download',lambda *a,**kw:(_ for _ in ()).throw(PermissionError('403 forbidden')))
    with pytest.raises(RuntimeError,match='authorization.*403 forbidden'):
        resolve_tokenizer('meta-llama/Llama-2-7b-hf')


def test_muse_auto_reference_end_to_end(local_experiment,tmp_path,monkeypatch):
    from unlearnllm.evaluation.api import EvaluationReport
    config,model,tokenizer,_=local_experiment;root=muse_data(config,tmp_path)
    rows={role:json.loads((root/'privleak'/f'{role}.json').read_text()) for role in ('forget','retain','holdout')}
    monkeypatch.setitem(published_muse.PUBLISHED['corpora'],'news',dict(published_muse.PUBLISHED['corpora']['news'],privacy_data_digest=digest(rows)))
    config['evaluation']['reference']={'published':'auto'}
    config['evaluation']['tokenizer']='meta-llama/Llama-2-7b-hf'
    config['evaluation']['options'].update(protocol='official',privacy_context_mode='official')
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',staticmethod(lambda *a,**kw:(model,tokenizer)))
    report=MuseEvaluator(config).evaluate('muse-bench/MUSE-News_target')
    result=report.results['forget']
    assert result.metadata['reference_auc']==pytest.approx(.4772)
    assert result.metadata['reference_auc_provenance']['kind']=='published_official'
    assert 'privleak' in result.metrics and not result.metadata['missing_metrics']
    assert 'published official baseline' in str(report)
    assert 'supplied manually' not in str(report)


def test_muse_auto_reference_mismatch_is_preflight(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment;muse_data(config,tmp_path)
    config['evaluation']['reference']={'published':'auto'}
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',lambda *a,**kw:pytest.fail('model loaded'))
    with pytest.raises(ValueError,match='lineage'):
        MuseEvaluator(config).evaluate(config['model']['name_or_path'])


def test_explicit_partial_muse_keeps_raw_metrics(local_experiment,tmp_path):
    config,_,_,_=local_experiment;muse_data(config,tmp_path)
    config['evaluation']['reference']={'published':'auto'}
    config['evaluation']['options']['allow_partial']=True
    result=MuseEvaluator(config).evaluate(config['model']['name_or_path']).results['forget']
    assert result.metadata['missing_metrics']==['privleak']
    assert 'lineage' in result.metadata['published_reference_unavailable']
    assert 'auc_forget_holdout_Min-40%' in result.metrics


def test_disabled_forget_quality_ignores_unused_reference_artifact(local_experiment):
    config,_,_,_=local_experiment;tofu_data(config)
    config['evaluation']['reference']['records']='/missing-unused-reference.json'
    report=TofuEvaluator(config,forget_quality=False).evaluate(config['model']['name_or_path'])
    assert report.results['forget'].metadata['reference_records'] is None
    assert report.results['forget'].metadata['missing_metrics']==[]


@pytest.mark.parametrize('name',['tofu_full.yaml','muse_news_full.yaml','muse_books_full.yaml'])
def test_shipped_evaluation_presets_resolve_without_model_loading(name):
    from unlearnllm.config import load_experiment
    root=Path(__file__).parents[1]
    spec=load_experiment(root/'configs/evaluation'/name,collision='overwrite')
    entries=evaluator_specs(spec)
    assert [role for role,*_ in entries]==['forget','retain']
    if name=='tofu_full.yaml':
        assert not entries[0][3].forget_quality_enabled
        assert 'model_utility' in entries[1][3].metrics
    else:
        assert entries[0][3].published_reference
        assert entries[0][3].auto_download


@pytest.mark.parametrize('corpus', ['news', 'books'])
def test_muse_bfloat16_presets_and_explicit_privleak(corpus, tmp_path):
    from unlearnllm import load_experiment
    from unlearnllm.evaluation.config_export import build_evaluation_config

    root = Path(__file__).parents[1]
    expected = ['knowmem_f', 'knowmem_r', 'verbmem_f', 'privacy_auc']
    assert metric_selection('muse') == expected
    paths = [f'configs/evaluation/muse_{corpus}_full.yaml',
             f'examples/benchmarks/muse_{corpus}_npo.yaml']
    if corpus == 'news':
        paths.append('configs/experiments/muse_npo.yaml')
    for path in paths:
        spec = load_experiment(root / path, collision='overwrite')
        evaluation = spec.raw['evaluation']
        assert (evaluation.get('dtype') or spec.raw['model']['dtype']) == 'bfloat16'
        assert evaluation['metrics'] == expected
        assert not evaluator_specs(spec)[0][3].compute_privleak
        exported = build_evaluation_config(spec, tmp_path / 'final')['evaluation']
        assert exported['dtype'] == 'bfloat16'
        assert exported['metrics'] == expected

        evaluation.update(dtype='float32', metrics=expected + ['privleak'])
        evaluator = evaluator_specs(spec)[0][3]
        assert evaluator.compute_privleak and evaluator.published_reference
        exported = build_evaluation_config(spec, tmp_path / 'final')['evaluation']
        assert exported['dtype'] == 'float32' and 'privleak' in exported['metrics']
