"""Run real CPU training/reload with only the HF network transport replaced."""
import json
from pathlib import Path
import shutil

from test_pipeline import local_experiment, cpu_threads
from unlearnllm import Experiment
from unlearnllm.engine import TorchTrainingEngine
from unlearnllm.evaluation.model_loading import load_model


def test_web_hf_training_and_adapter_reload_use_download_directory(local_experiment, tmp_path, monkeypatch):
    import huggingface_hub

    config, _, _, _ = local_experiment
    original_model = config['model']['name_or_path']
    destination = tmp_path / 'models/org/tiny'
    config['model'].update(source='huggingface', name_or_path='org/tiny', revision='v1', local_dir=str(destination))
    config['update'] = {'mode': 'lora', 'lora': {'rank': 2, 'alpha': 4, 'target_modules': ['q_proj', 'v_proj']}}
    config['evaluation']['enabled'] = False
    downloaded = []
    def snapshot(**kwargs):
        downloaded.append(kwargs)
        shutil.copytree(original_model, kwargs['local_dir'], dirs_exist_ok=True)
        return kwargs['local_dir']
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', snapshot)
    result = Experiment.from_config(config, engine=TorchTrainingEngine()).fit()
    assert result['global_step'] == 1
    manifest = json.loads(Path(result['model_path'], 'model_manifest.json').read_text())
    assert (Path(result['model_path']) / manifest['base_model_local_dir']).resolve() == destination
    model, tokenizer = load_model(result['model_path'], device='cpu')
    assert (destination / 'config.json').is_file()
    assert len(downloaded) == 1, 'Adapter reload must reuse the complete local base without contacting HF'
    assert all(item == {'repo_id': 'org/tiny', 'revision': 'v1', 'local_dir': str(destination)} for item in downloaded)
    assert model.config._name_or_path == str(destination)
    assert tokenizer is not None


def test_muse_web_download_and_reuse_in_one_directory(local_experiment, tmp_path, monkeypatch):
    from unlearnllm import resolve_experiment
    from unlearnllm.engine.huggingface import HuggingFaceModelFactory
    from unlearnllm.model_paths import shared_tokenizers

    config, model, tokenizer, _ = local_experiment
    repo = 'muse-bench/MUSE-Books_target'
    directory = tmp_path / 'models' / repo
    config['model'].update(source='huggingface', name_or_path=repo, local_dir=str(directory))
    spec = resolve_experiment(config)
    downloads = []

    def download(repo_id, local_dir, **options):
        assert Path(local_dir) == directory
        downloads.append(repo_id)
        if repo_id == repo:
            model.save_pretrained(local_dir)
        else:
            assert 'config.json' not in options['allow_patterns']
            tokenizer.save_pretrained(local_dir)
        return local_dir

    monkeypatch.setenv('TRUSTLLM_MODELS_ROOT', str(tmp_path / 'models'))
    monkeypatch.setattr('huggingface_hub.snapshot_download', download)
    with shared_tokenizers():
        factory = HuggingFaceModelFactory()
        factory.load(spec)
        factory.load(spec)
        (directory / 'tokenizer_config.json').unlink()
        factory.load(spec)
    assert downloads == ['meta-llama/Llama-2-7b-hf', repo, 'meta-llama/Llama-2-7b-hf']


def test_muse_weights_and_separate_tokenizer_load_offline(local_experiment, tmp_path, monkeypatch):
    from unlearnllm import resolve_experiment
    from unlearnllm.engine.huggingface import HuggingFaceModelFactory
    from unlearnllm.model_paths import shared_tokenizers

    config, model, tokenizer, _ = local_experiment
    root = tmp_path / 'models'
    monkeypatch.setenv('TRUSTLLM_MODELS_ROOT', str(root))
    repo = 'muse-bench/MUSE-News_target'
    weights = root / repo
    model.save_pretrained(weights)
    tokenizer.save_pretrained(root / 'meta-llama/Llama-2-7b-hf')
    config['model'].update(source='huggingface', name_or_path=repo, local_dir=str(weights))
    config['benchmark'].update(name='muse', adapter='muse')
    spec = resolve_experiment(config)

    def no_network(*args, **kwargs):
        raise AssertionError('Unexpected download')

    monkeypatch.setattr('huggingface_hub.snapshot_download', no_network)
    with shared_tokenizers():
        bundle = HuggingFaceModelFactory().load(spec)
        _, eval_tokenizer = load_model(repo, device='cpu', local_dir=weights,
                                       tokenizer_source=spec.raw['evaluation']['tokenizer'])
    assert bundle.tokenizer.get_vocab() == eval_tokenizer.get_vocab() == tokenizer.get_vocab()
    assert (weights / 'tokenizer.json').is_file()
    config['model'].update(source='local', name_or_path=str(weights))
    config['model'].pop('local_dir')
    local = HuggingFaceModelFactory().load(resolve_experiment(config))
    assert local.tokenizer.get_vocab() == tokenizer.get_vocab()
