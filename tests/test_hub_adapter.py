import json
import pytest
import yaml

from unlearning_toolkit.hub_adapter import _write_result, build_experiment_config, main


@pytest.fixture(autouse=True)
def isolated_models_root(tmp_path, monkeypatch):
    from unlearning_toolkit import training_config
    monkeypatch.setattr(training_config, 'default_models_root', lambda root: tmp_path / 'models')


def _hub_config():
    return {
        "version": 1,
        "chapter": "5-1",
        "toolkit": "unlearning",
        "common": {"device": "auto", "dtype": "bfloat16", "seed": 17},
        "models": {"default": {"source": "hf", "repo": "locuslab/tofu_ft_llama2-7b"}},
        "chapter_params": {"forget_split": "forget05", "max_steps": 2, "evaluate": False},
    }


def test_hub_config_uses_tofu_training_contract(tmp_path):
    config = build_experiment_config(_hub_config(), tmp_path)
    assert config["model"]["name_or_path"] == "locuslab/tofu_ft_llama2-7b"
    assert config["benchmark"]["splits"] == {"forget": "forget05", "retain": "retain95"}
    assert config["benchmark"]["options"]["prompt_template"] == "auto"
    assert config["training"]["seed"] == 17
    assert config["training"]["mixed_precision"] == "bf16"


@pytest.mark.parametrize("chapter", ["5-1", "4-1"])
def test_hub_adapter_dry_run_writes_result(tmp_path, chapter):
    config_path = tmp_path / "hub.yaml"
    config = {**_hub_config(), "chapter": chapter}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "result"
    assert main(["--config", str(config_path), "--output-dir", str(output), "--dry-run"]) == 0
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "succeeded"
    assert result["data"]["dry_run"] is True
    assert (output / "experiment.yaml").is_file()


def test_hub_result_keeps_evaluation_metrics_structured(tmp_path):
    from unlearning_toolkit.evaluation.base import EvaluationResult

    evaluation = EvaluationResult("tofu", "model", "forget", {"truth_ratio": 0.4}, ["metrics.json"])
    _write_result(tmp_path, status="succeeded", summary="done", data={"evaluation": {"forget": evaluation}})
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["data"]["evaluation"]["forget"]["metrics"]["truth_ratio"] == 0.4
    assert "truth_ratio: 0.4" in (tmp_path / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("source,model", [("hf", "locuslab/tofu_ft_llama2-7b"), ("local_path", "/tmp/tofu-model")])
def test_console_and_hub_preserve_the_same_training_settings(tmp_path, source, model):
    from unlearning_toolkit.online_server import build_training_config
    from unlearning_toolkit.config import load_experiment

    params = {"method": "npo", "forget_split": "forget10", "retain_split": "retain90",
              "epochs": 3, "batch_size": 2, "max_steps": 12, "gradient_accumulation_steps": 4,
              "max_length": 256, "learning_rate": 2e-5, "lr_scheduler_type": "cosine",
              "warmup_ratio": 0.15, "lora_rank": 8, "lora_alpha": 64, "lora_dropout": 0.1,
              "output_root": str(tmp_path / "checkpoints")}
    common = {"device": "auto", "dtype": "auto", "seed": 19}
    hub = build_experiment_config({"toolkit": "unlearning", "chapter": "5-1", "common": common,
                                  "models": {"default": {"source": source, "repo" if source == "hf" else "path": model}},
                                  "chapter_params": params}, tmp_path / "job")
    online = build_training_config({**params, **common, "model": model,
                                    "model_source": "huggingface" if source == "hf" else "local"}, "job")
    for name, config in (("online", online), ("hub", hub)):
        file = tmp_path / f"{name}.yaml"
        file.write_text(yaml.safe_dump(config))
        resolved = load_experiment(file)
        assert resolved.raw["training"]["lr_scheduler_type"] == "cosine"
        assert resolved.raw["training"]["gradient_accumulation_steps"] == 4
        assert resolved.raw["update"]["lora"]["dropout"] == 0.1
        assert not resolved.raw["evaluation"]["enabled"]
        assert not resolved.raw["evaluation"]["after_training"]
    for key in ("model", "benchmark", "method", "update", "training", "output"):
        assert hub[key] == online[key], key


def test_manifest_defaults_match_console_defaults(tmp_path):
    from pathlib import Path
    from unlearning_toolkit.online_server import build_training_config

    manifest = yaml.safe_load((Path(__file__).parents[1] / "chapter.yaml").read_text())
    params = {param["key"]: param["default"] for param in manifest["params"]}
    assert "evaluate" not in params
    config = _hub_config()
    config["chapter_params"] = params
    config["common"] = {}
    hub = build_experiment_config(config, tmp_path)
    online = build_training_config({"model": "locuslab/tofu_ft_llama2-7b", "model_source": "huggingface"}, "job")
    for key in ("model", "benchmark", "method", "update", "training"):
        assert hub[key] == online[key], key
    assert hub["model"]["device"] == hub["model"]["device_map"] == "auto"
    assert hub["model"]["dtype"] == "bfloat16"


@pytest.mark.parametrize('method', ['ga', 'npo', 'simnpo', 'me', 'dpo', 'idk', 'rmu'])
@pytest.mark.parametrize('retain_loss', ['ce', 'kl'])
def test_every_method_matches_console_and_runs_hub_preflight(tmp_path, method, retain_loss):
    from unlearning_toolkit.training_config import build_training_config
    from unlearning_toolkit.config import load_experiment

    params = {'method': method, 'retain_loss':retain_loss, 'beta': 0.25, 'gamma': 0.6,
              'layers': '0, 1, 2', 'steering_coeff': 2.5, 'retain_weight':3.0}
    if method == 'rmu':params['retain_loss']='activation_mse'
    config = {**_hub_config(), 'chapter_params': params}
    direct = build_training_config({**params, **config['common'], 'model':'locuslab/tofu_ft_llama2-7b',
                                    'model_source':'huggingface'}, 'run')
    hub = build_experiment_config(config, tmp_path / 'run')
    for key in ('model', 'benchmark', 'method', 'update', 'training'):
        assert hub[key] == direct[key], key
    path = tmp_path / 'hub.yaml'
    path.write_text(yaml.safe_dump(config))
    assert main(['--config', str(path), '--output-dir', str(tmp_path/'run'), '--dry-run']) == 0
    spec = load_experiment(tmp_path / 'run' / 'experiment.yaml')
    assert spec.method.name == method
    assert spec.raw['model']['reference']['mode'] == ('initial_model' if method in {'npo','dpo','rmu'} or retain_loss == 'kl' else 'none')
    if method in {'npo', 'simnpo', 'dpo'}:
        assert spec.objective.forget[0].params['beta'] == 0.25
    if method == 'simnpo':
        assert spec.objective.forget[0].params['gamma'] == 0.6
    if method == 'rmu':
        assert spec.raw['update'] == {'mode':'native_local', 'rmu':{'layers':[0,1,2], 'steering_coeff':2.5}}
        assert spec.objective.retain[0].name == 'activation_mse'
        assert spec.objective.retain[0].weight == 3.0
    else:
        assert spec.raw['update']['mode'] == 'lora'
        assert spec.objective.retain[0].name == retain_loss
        assert spec.objective.retain[0].weight == 3.0
    report = json.loads((tmp_path/'run'/'result.json').read_text())
    assert method.upper() in report['summary']


def test_hub_missing_preference_data_reports_failure_before_training(tmp_path):
    config = _hub_config()
    config['chapter_params'] = {'method':'dpo', 'chosen_path':str(tmp_path/'missing.jsonl')}
    path = tmp_path/'hub.yaml'
    path.write_text(yaml.safe_dump(config))
    assert main(['--config', str(path), '--output-dir', str(tmp_path/'run'), '--dry-run']) == 2
    assert json.loads((tmp_path/'run'/'result.json').read_text())['status'] == 'failed'


def test_manifest_advertises_supported_training_methods():
    from pathlib import Path
    from unlearning_toolkit.training_config import TRAINING_METHODS

    manifest = yaml.safe_load((Path(__file__).parents[1] / 'chapter.yaml').read_text())
    method = next(param for param in manifest['params'] if param['key'] == 'method')
    assert method['options'] == list(TRAINING_METHODS)
