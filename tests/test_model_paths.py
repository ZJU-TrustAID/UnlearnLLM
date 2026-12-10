from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from unlearning_toolkit import model_paths, training_config


def test_preview_and_download_use_same_shared_directory(tmp_path, monkeypatch):
    (tmp_path / 'hub').mkdir()
    monkeypatch.setattr(training_config, 'ROOT', tmp_path / 'unlearning_toolkit')
    seen = []
    def download(**kwargs):
        seen.append(kwargs)
        return kwargs['local_dir']
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=download))
    for revision in ['main', 'refs/pr/2']:
        config = training_config.build_training_config({
            'model': 'org/model', 'model_source': 'huggingface', 'revision': revision}, 'job')
        model = config['model']
        target = Path(model['local_dir'])
        assert target.is_relative_to(tmp_path / 'models')
        assert config['output']['root'] == str(target / 'unlearn/npo')
        assert not target.exists(), 'Preview must not download or create directories'
        result = model_paths.resolve_model_path(model['name_or_path'], revision,
            source=model['source'], local_dir=model['local_dir'])
        assert result == model['local_dir']
    assert seen[0]['local_dir'] == str(tmp_path / 'models/org/model')
    assert seen[1]['local_dir'] != seen[0]['local_dir']
    assert seen[1]['revision'] == 'refs/pr/2'


def test_cli_keeps_default_cache_and_local_paths_bypass_download(tmp_path, monkeypatch):
    def forbidden(**kwargs):
        pytest.fail('No explicit download destination: leave loading to Transformers')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=forbidden))
    assert model_paths.resolve_model_path('org/model', source='huggingface') == 'org/model'
    with pytest.raises(FileNotFoundError):model_paths.resolve_model_path('./missing/model')
    with pytest.raises(FileNotFoundError):model_paths.resolve_model_path('org/model', source='local', local_dir=tmp_path)
    assert model_paths.resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_standalone_root_and_revision_collisions(tmp_path, monkeypatch):
    monkeypatch.setattr(model_paths, 'ROOT', tmp_path)
    assert model_paths.local_model_directory('org/model') == tmp_path / 'models/org/model'
    assert model_paths.local_model_directory('org/model', 'refs/pr/2') != model_paths.local_model_directory('org/model', 'refs-pr-2')


@pytest.mark.parametrize('repo_id', ['../model', 'org/..', '/tmp/model', 'org/model/extra'])
def test_hf_directory_cannot_escape_models(repo_id):
    with pytest.raises(ValueError):
        model_paths.local_model_directory(repo_id)
