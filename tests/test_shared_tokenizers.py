"""Independent tokenizers use models/ only during Web and Hub jobs."""
from pathlib import Path

import pytest

from unlearnllm import Experiment, cli, hub_adapter, online_server
from unlearnllm.model_paths import local_model_directory, resolve_tokenizer, shared_tokenizers
from unlearnllm.model_snapshot import is_complete_model, is_complete_tokenizer


TOKENIZER = "meta-llama/Llama-2-7b-hf"
MODEL = "muse-bench/MUSE-News_target"


def write_tokenizer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tokenizer_config.json").write_text("{}")
    (directory / "tokenizer.json").write_text('{"model": {"type": "BPE"}}')


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / "models"
    monkeypatch.setenv("TRUSTLLM_MODELS_ROOT", str(root))
    calls = []

    def download(repo_id, **kwargs):
        assert repo_id == TOKENIZER
        calls.append(kwargs)
        directory = Path(kwargs.get("local_dir", tmp_path / "hf-cache"))
        write_tokenizer(directory)
        return str(directory)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    return root, calls


def test_tokenizer_only_download_and_reuse(store):
    root, calls = store
    destination = root / TOKENIZER
    with shared_tokenizers():
        assert resolve_tokenizer(TOKENIZER) == str(destination)
        assert resolve_tokenizer(TOKENIZER) == str(destination)
    assert len(calls) == 1
    assert calls[0]["local_dir"] == str(destination)
    assert set(calls[0]["allow_patterns"]) <= {
        "tokenizer_config.json", "tokenizer.model", "tokenizer.json", "added_tokens.json",
        "special_tokens_map.json", "vocab.json", "vocab.txt", "merges.txt", "spiece.model", "chat_template.jinja",
    }
    assert "tokenizer.model" in calls[0]["allow_patterns"]
    assert is_complete_tokenizer(destination)
    assert not is_complete_model(destination, require_tokenizer=False)


def test_precedence_and_revision_isolation(store):
    root, calls = store
    canonical = root / TOKENIZER
    legacy = root / "Llama-2-7b-hf"
    write_tokenizer(legacy)
    write_tokenizer(canonical)
    with shared_tokenizers():
        assert resolve_tokenizer(TOKENIZER) == str(canonical)
        (canonical / "tokenizer.json").write_text("{")
        assert resolve_tokenizer(TOKENIZER) == str(legacy)
        assert resolve_tokenizer(str(legacy)) == str(legacy)
        assert not calls
        other = local_model_directory(TOKENIZER, "v2")
        assert resolve_tokenizer(TOKENIZER, "v2") == str(other)
        assert resolve_tokenizer(TOKENIZER, "v2") == str(other)
        assert len(calls) == 1 and calls[0]["revision"] == "v2"


def test_partial_download_reports_failure_and_resets_scope(store, monkeypatch):
    root, calls = store
    with monkeypatch.context() as patch:
        patch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: kw["local_dir"])
        with pytest.raises(RuntimeError, match="Incomplete tokenizer files"), shared_tokenizers():
            resolve_tokenizer(TOKENIZER)
    write_tokenizer(root / TOKENIZER)
    resolve_tokenizer(TOKENIZER)
    assert "local_dir" not in calls[0]


def test_web_and_hub_use_shared_files_but_cli_replay_and_python_use_hf(store, tmp_path, monkeypatch):
    root, calls = store
    write_tokenizer(root / TOKENIZER)
    paths = []

    def fit(self):
        model = self.spec.raw["model"]
        assert model["local_dir"] == str(root / MODEL)
        assert model["tokenizer"] == self.spec.raw["evaluation"]["tokenizer"] == TOKENIZER
        paths.append(resolve_tokenizer(model["tokenizer"], model=model))
        return {"global_step": 1, "model_path": "output"}

    monkeypatch.setattr(Experiment, "fit", fit)
    monkeypatch.setattr(online_server, "ROOT", tmp_path)
    command = []

    class Captured(Exception):
        pass

    def capture(argv, **kwargs):
        command.extend(argv[argv.index("train"):])
        raise Captured

    with monkeypatch.context() as patch:
        patch.setattr(online_server.subprocess, "Popen", capture)
        with pytest.raises(Captured):
            online_server.TrainingManager().start({"model": MODEL, "model_source": "huggingface", "benchmark": "muse"})
    assert cli.main(command) == 0
    assert hub_adapter.run({
        "chapter": "5-1", "toolkit": "unlearning", "chapter_params": {"benchmark": "muse"},
        "models": {"default": {"source": "hf", "repo": MODEL}},
    }, tmp_path) == 0
    assert paths == [str(root / MODEL)] * 2
    assert is_complete_tokenizer(root / MODEL) and is_complete_tokenizer(root / TOKENIZER)
    assert not calls
    config = command[command.index("--config") + 1]
    assert cli.main(["train", "--config", config]) == 0
    Experiment.from_yaml(config).fit()
    assert paths[2:] == [str(tmp_path / "hf-cache")] * 2
    assert all("local_dir" not in call for call in calls)


@pytest.mark.parametrize('repo', [MODEL, 'muse-bench/MUSE-Books_target'])
def test_web_muse_tokenizer_downloads_only_into_model_directory(store, repo):
    root, calls = store
    destination = root / repo
    model = {'source': 'huggingface', 'name_or_path': repo, 'local_dir': str(destination), 'tokenizer': TOKENIZER}
    with shared_tokenizers():
        assert resolve_tokenizer(TOKENIZER, model=model) == str(destination)
        assert resolve_tokenizer(TOKENIZER, model=model) == str(destination)
    assert len(calls) == 1 and calls[0]['local_dir'] == str(destination)
    assert 'config.json' not in calls[0]['allow_patterns']
    assert not (root / TOKENIZER).exists()
    assert is_complete_tokenizer(destination)


def test_web_muse_reuses_legacy_weights_and_copies_only_tokenizer_files(store):
    root, calls = store
    legacy = root / 'MUSE-News_target'
    legacy.mkdir(parents=True)
    (legacy / 'config.json').write_text('{"model_type":"llama"}')
    (legacy / 'model.safetensors').write_bytes(b'muse')
    source = root / 'Llama-2-7b-hf'
    write_tokenizer(source)
    (source / 'config.json').write_text('{}')
    (source / 'model.safetensors').write_bytes(b'llama')
    model = {'source': 'huggingface', 'name_or_path': MODEL, 'local_dir': str(root / MODEL), 'tokenizer': TOKENIZER}
    with shared_tokenizers():
        assert resolve_tokenizer(TOKENIZER, model=model) == str(legacy)
    assert not calls and not (root / MODEL).exists()
    assert is_complete_model(legacy)
    assert (legacy / 'model.safetensors').read_bytes() == b'muse'
    assert (legacy / 'config.json').read_text() == '{"model_type":"llama"}'


def test_web_other_models_keep_independent_tokenizers(store):
    root, calls = store
    model = {'source': 'huggingface', 'name_or_path': 'org/other', 'local_dir': str(root / 'org/other')}
    with shared_tokenizers():
        assert resolve_tokenizer(TOKENIZER, model=model) == str(root / TOKENIZER)
    assert len(calls) == 1 and not (root / 'org/other').exists()


def test_web_muse_tokenizer_permission_failure(store, monkeypatch):
    root, calls = store
    model = {'source': 'huggingface', 'name_or_path': MODEL, 'local_dir': str(root / MODEL), 'tokenizer': TOKENIZER}

    def denied(repo_id, **options):
        assert repo_id == TOKENIZER
        raise PermissionError('gated')

    monkeypatch.setattr('huggingface_hub.snapshot_download', denied)
    with shared_tokenizers(), pytest.raises(RuntimeError, match='repository authorization'):
        resolve_tokenizer(TOKENIZER, model=model)
