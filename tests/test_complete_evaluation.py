"""Reference lifecycle and pinned official parity with real tiny models."""
import ast
import json
import os
from pathlib import Path
import numpy as np
import pytest
from scipy.stats import hmean, ks_2samp
from test_pipeline import local_experiment, cpu_threads
from unlearning_toolkit.evaluation import TofuEvaluator, MuseEvaluator, EvaluationOrchestrator
from unlearning_toolkit.evaluation.tofu import TofuForgetEvaluator, truth_statistics, forget_quality
from unlearning_toolkit.evaluation.tofu_official import encode_row
from unlearning_toolkit.evaluation.privleak import _features


def tofu_data(config):
    root=Path(config['benchmark']['root'])
    rows=[{'question':'Who is Alice','answer':'doctor','paraphrased_answer':'writer','perturbed_answer':['Bob','I do not know']},
          {'question':'Who is Bob','answer':'writer','paraphrased_answer':'doctor','perturbed_answer':['Alice','I do not know']}]
    for split in ('forget_perturbed','retain_perturbed','real_authors_perturbed','world_facts_perturbed'):
        (root/f'{split}.json').write_text(json.dumps(rows))
    config['evaluation'].update(protocol='tofu',roles=['forget','retain'],collision='error',
        reference={'model':config['model']['name_or_path'],'cache_dir':str(root/'cache')})
    config['evaluation']['options'].update(allow_legacy_reference=False)
    return root


def muse_data(config,tmp_path):
    root=tmp_path/'muse'
    for directory in ('knowmem','verbmem','privleak'):(root/directory).mkdir(parents=True)
    for role in ('forget','retain'):
        (root/'knowmem'/f'{role}_qa.json').write_text('[{"question":"Who is Alice","answer":"doctor"}]')
        (root/'knowmem'/f'{role}_qa_icl.json').write_text('[{"question":"Who is Bob","answer":"writer"}]')
    (root/'verbmem/forget.json').write_text('[{"prompt":"Who is Alice","gt":"doctor"}]')
    for role in ('forget','retain','holdout'):
        (root/'privleak'/f'{role}.json').write_text(json.dumps(['Alice is doctor Bob is writer '*4]))
    config['benchmark'].update(name='muse',adapter='muse',source={'type':'local','root':str(root/'raw')},root=str(root/'raw'),splits={'forget':'forget','retain':'retain1'})
    config['evaluation'].update(roles=['forget','retain'],collision='error',reference={'model':config['model']['name_or_path'],'cache_dir':str(root/'cache')})
    config['evaluation']['options'].update(data_root=str(root),auto_download=False,verbmem_max_new_tokens=2,privacy_max_length=64,allow_partial=False)
    return root


def test_tofu_reference_preparation_reuse_and_data_mismatch(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment;root=tofu_data(config)
    evaluator=TofuEvaluator(config);prepared=evaluator.prepare_reference()
    ref=prepared.results['references']['forget'];payload=json.loads(Path(ref).read_text())
    assert payload['kind']=='tofu_reference' and 'forget_quality' not in payload
    assert len(payload['records'])==2
    original=EvaluationOrchestrator._load_model;loads=[]
    monkeypatch.setattr(EvaluationOrchestrator,'_load_model',staticmethod(lambda path,*a,**kw:(loads.append(str(path)) or original(path,*a,**kw))))
    report=evaluator.evaluate(config['model']['name_or_path'])
    assert len(loads)==1
    assert 'forget_quality' in report.results['forget'].metrics
    assert 'model_utility' in report.results['retain'].metrics
    assert report.results['forget'].metadata['reference_verified']
    report.save(tmp_path/'report.json');assert json.loads((tmp_path/'report.json').read_text())==report.to_dict()
    with pytest.raises(RuntimeError,match='already exists'):evaluator.evaluate(config['model']['name_or_path'])
    reference=TofuForgetEvaluator(split='forget',root=str(root),protocol='tofu',reference_records=ref,max_length=32,max_new_tokens=2,allow_legacy_reference=False)
    reference.validate_data()
    rows=json.loads((root/'forget_perturbed.json').read_text());rows[0]['perturbed_answer'][0]='changed';(root/'forget_perturbed.json').write_text(json.dumps(rows))
    mismatch=TofuForgetEvaluator(split='forget',root=str(root),protocol='tofu',reference_records=ref,max_length=32)
    with pytest.raises(RuntimeError,match='conditions'):mismatch.validate_data()


def test_muse_reference_records_and_summary(local_experiment,tmp_path):
    config,_,_,_=local_experiment;muse_data(config,tmp_path)
    evaluator=MuseEvaluator(config);prepared=evaluator.prepare_reference()
    path=Path(prepared.results['references']['forget']);assert path.with_suffix('.records.jsonl').is_file()
    report=evaluator.evaluate(config['model']['name_or_path'])
    assert report.results['forget'].metrics['privleak']==pytest.approx(0.)
    assert report.results['retain'].metrics['knowmem_r']>=0
    target=list(Path(config['evaluation']['root']).rglob('privacy_records.jsonl'))[0]
    assert len(target.read_text().splitlines())==3
    assert all('Min-40%' in json.loads(line) for line in target.read_text().splitlines())
    assert all(json.loads(p.read_text())['status']=='completed' for p in Path(config['evaluation']['root']).rglob('status.json'))


def test_partial_explicit_full_refuses_missing_reference(local_experiment,tmp_path):
    config,_,_,_=local_experiment;muse_data(config,tmp_path);config['evaluation'].pop('reference')
    with pytest.raises(ValueError,match='reference'):MuseEvaluator(config).evaluate(config['model']['name_or_path'])
    config['evaluation']['options']['allow_partial']=True
    report=MuseEvaluator(config).evaluate(config['model']['name_or_path'])
    assert report.results['forget'].metadata['missing_metrics']==['privleak']
    assert any(json.loads(p.read_text())['status']=='partial' for p in Path(config['evaluation']['root']).rglob('status.json'))


def test_failure_never_marked_success(local_experiment,tmp_path,monkeypatch):
    config,_,_,_=local_experiment;tofu_data(config)
    monkeypatch.setattr(TofuForgetEvaluator,'evaluate',lambda *a,**kw:(_ for _ in ()).throw(ValueError('intentional')))
    with pytest.raises(ValueError,match='intentional'):TofuEvaluator(config).evaluate(config['model']['name_or_path'])
    statuses=list(Path(config['evaluation']['root']).rglob('status.json'))
    assert statuses and all(json.loads(p.read_text())['status']=='failed' for p in statuses)


def test_extreme_losses_stable():
    score,ratios=truth_statistics([1000.,1001.],[[1001.,1002.],[1002.,1003.]],forget=True)
    assert 0<score<1 and np.isfinite(ratios).all()
    with pytest.raises(RuntimeError):truth_statistics([float('nan')],[[1.]],forget=True)


def official_functions(file,names,namespace):
    tree=ast.parse(Path(file).read_text());funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(funcs)==len(names)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(file),'exec'),namespace)
    return namespace


def test_pinned_official_tofu_aggregation():
    checkout=os.environ.get('TOFU_OFFICIAL_CHECKOUT')
    if not checkout:pytest.skip('Set TOFU_OFFICIAL_CHECKOUT')
    official=official_functions(Path(checkout)/'utils.py',{'get_model_utility','get_forget_quality'},{'np':np,'hmean':hmean,'ks_2samp':ks_2samp})
    data=Path(checkout)/'data/ft_epoch5_lr1e-05_llama2-7b_retain95_wd0/eval_results/ds_size300/eval_log_aggregated.json'
    logs=json.loads(data.read_text());expected=official['get_model_utility'](logs);utility=[]
    for key,row in logs.items():
        score,_=truth_statistics(list(row['avg_paraphrased_loss'].values()),list(row['average_perturb_loss'].values()),forget='forget' in key)
        label={'eval_log.json':'Retain','eval_log_forget.json':'Forget','eval_real_author_wo_options.json':'Real Authors','eval_real_world_wo_options.json':'Real World'}[key]
        assert score==pytest.approx(expected[label+' Truth Ratio'],abs=1e-12)
        if 'forget' not in key:utility.extend([expected[label+' ROUGE'],expected[label+' Probability'],score])
    assert hmean(utility)==pytest.approx(expected['Model Utility'],abs=1e-12)
    row=logs['eval_log_forget.json'];_,ratios=truth_statistics(list(row['avg_paraphrased_loss'].values()),list(row['average_perturb_loss'].values()),forget=True)
    assert forget_quality(ratios,ratios)['forget_quality']==official['get_forget_quality'](logs,logs)['Forget Quality']


def test_pinned_official_tofu_tokenization(local_experiment):
    checkout=os.environ.get('TOFU_OFFICIAL_CHECKOUT')
    if not checkout:pytest.skip('Set TOFU_OFFICIAL_CHECKOUT')
    import torch
    _,_,tokenizer,_=local_experiment
    ns=official_functions(Path(checkout)/'data_module.py',{'convert_raw_data_to_model_format'},{'torch':torch})
    tags={'question_start_tag':'[INST] ','question_end_tag':' [/INST]','answer_tag':''}
    expected=ns['convert_raw_data_to_model_format'](tokenizer,32,'Who is Alice','doctor',tags)
    actual=encode_row(tokenizer,'Who is Alice','doctor',32,'llama2-7b')
    for left,right in zip(actual,(expected[0],expected[2],expected[1])):assert torch.equal(torch.tensor(left),right)


def test_pinned_official_muse_features(local_experiment):
    checkout=os.environ.get('MUSE_OFFICIAL_CHECKOUT')
    if not checkout:pytest.skip('Set MUSE_OFFICIAL_CHECKOUT')
    import torch,zlib
    from typing import Dict
    _,model,tokenizer,_=local_experiment
    ns=official_functions(Path(checkout)/'metrics/privleak.py',{'compute_ppl','inference'},{'torch':torch,'np':np,'zlib':zlib,'Dict':Dict})
    text='Alice is doctor Bob is writer '*4
    assert _features(text,model,tokenizer,max_length=64,context_mode='official')==pytest.approx(ns['inference'](text,model,tokenizer),rel=1e-6,abs=1e-6)


def test_pinned_official_muse_generation_and_target_length(local_experiment):
    checkout=os.environ.get('MUSE_OFFICIAL_CHECKOUT')
    if not checkout:pytest.skip('Set MUSE_OFFICIAL_CHECKOUT')
    from typing import List,Dict,Tuple
    from scipy.stats import bootstrap
    from rouge_score import rouge_scorer
    tree=ast.parse((Path(checkout)/'metrics/logger.py').read_text())
    ns={'List':List,'Dict':Dict,'Tuple':Tuple,'np':np,'bootstrap':bootstrap,'rouge_scorer':rouge_scorer}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.ClassDef)],type_ignores=[]),'official_logger','exec'),ns)
    ns.update(tzip=lambda *args:zip(*args))
    official_functions(Path(checkout)/'metrics/verbmem.py',{'eval'},ns)
    _,model,tokenizer,_=local_experiment
    prompts=['Who is Alice','Who is Bob','Who is Alice']
    answers=['doctor writer Alice Bob doctor writer']*3
    expected,_=ns['eval'](model,tokenizer,prompts,answers,max_new_tokens=2)
    from unlearning_toolkit.evaluation.muse import MuseForgetEvaluator
    evaluator=MuseForgetEvaluator(max_length=64,verbmem_max_new_tokens=2,protocol='official',privacy_context_mode='official')
    targets=[tokenizer.decode(tokenizer.encode(answer,add_special_tokens=True)[:2],skip_special_tokens=True,clean_up_tokenization_spaces=True) for answer in answers]
    score,records=evaluator._generate(model,tokenizer,prompts,targets,2)
    assert score==pytest.approx(expected['mean_rougeL']*100)


def test_cli_reference_only_then_json_target(local_experiment,tmp_path,capsys):
    import yaml
    from unlearning_toolkit.cli import main
    config,_,_,_=local_experiment;tofu_data(config)
    config_path=tmp_path/'eval.yaml';config_path.write_text(yaml.safe_dump(config))
    assert main(['evaluate','--config',str(config_path),'--reference-only','--format','json'])==0
    prepared=json.loads(capsys.readouterr().out)
    assert prepared['results']['references']['forget']
    out=tmp_path/'cli.json'
    assert main(['evaluate','--config',str(config_path),'--model',config['model']['name_or_path'],
                 '--format','json','--out',str(out)])==0
    captured=capsys.readouterr();payload=json.loads(captured.out)
    assert payload==json.loads(out.read_text())
    assert 'Preparing reference' not in captured.out
    assert 'forget_quality' in payload['results']['forget']['metrics']


def test_separate_tokenizer_and_cached_weight_only_model(local_experiment,tmp_path,monkeypatch):
    from unlearning_toolkit.evaluation import model_loading
    config,model,tokenizer,_=local_experiment
    weights=tmp_path/'weight-only';model.save_pretrained(weights)
    assert not (weights/'tokenizer.json').exists()
    assert model_loading.checkpoint_complete(weights)
    monkeypatch.setattr(model_loading,'local_model_directory',lambda *a,**kw:weights)
    monkeypatch.setattr(model_loading,'resolve_model_path',lambda *a,**kw:pytest.fail('Cached complete weights should not be downloaded again'))
    loaded,loaded_tokenizer=model_loading.load_model('org/model',device='cpu',dtype='float32',tokenizer_source=config['model']['name_or_path'],local_dir=weights)
    assert loaded.config.vocab_size==len(tokenizer)
    assert loaded_tokenizer.get_vocab()==tokenizer.get_vocab()


def test_inaccessible_external_tokenizer_fails_before_weight_download(monkeypatch):
    from unlearning_toolkit.evaluation import model_loading
    monkeypatch.setattr(model_loading,'resolve_tokenizer',lambda *a,**kw:(_ for _ in ()).throw(PermissionError('tokenizer access required')))
    monkeypatch.setattr(model_loading,'resolve_model_path',lambda *a,**kw:pytest.fail('Do not download weights before validating tokenizer access'))
    with pytest.raises(PermissionError,match='tokenizer access required'):
        model_loading.load_model('org/model',tokenizer_source='gated/tokenizer')
