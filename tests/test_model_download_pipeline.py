"""Run real CPU training/reload with only the HF network transport replaced."""
import json
from pathlib import Path
import shutil

from test_pipeline import local_experiment, cpu_threads
from unlearning_toolkit import Experiment
from unlearning_toolkit.engine import TorchTrainingEngine
from unlearning_toolkit.evaluation.model_loading import load_model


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
