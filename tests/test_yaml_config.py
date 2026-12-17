from pathlib import Path

import pytest
import yaml

from unlearnllm import Config, Unlearner

METHODS = Path(__file__).resolve().parents[1] / "examples" / "methods"


@pytest.mark.parametrize("method", ["ga", "npo", "simnpo", "me", "dpo", "idk", "rmu"])
def test_yaml_only_matches_existing_path_api(method):
    path = METHODS / f"{method}.yaml"
    assert Unlearner(config=Config(yaml_path=path)).config == Unlearner(config=path).config


def test_partial_objectives_and_training_overrides(tmp_path, monkeypatch):
    path = METHODS / "npo.yaml"
    original = path.read_bytes()
    patch = {"beta": 0.2}
    monkeypatch.chdir(tmp_path)
    config = Config(yaml_path=path, forget_loss=patch, retain_loss={"weight": 0.5},
                    learning_rate=1e-5, epochs=3, gpus=[0], output_dir="result")
    patch["beta"] = 0.7
    config.to_dict()["retain_loss"].clear()
    monkeypatch.chdir(METHODS)
    trainer = Unlearner(config=config)
    spec = trainer.resolve()
    assert spec.objective.forget[0].params["beta"] == 0.2
    assert spec.objective.forget[0].weight == 1
    assert spec.objective.retain[0].name == "kl"
    assert spec.objective.retain[0].params["temperature"] == 1
    assert spec.objective.retain[0].weight == 0.5
    assert spec.raw["training"]["learning_rate"] == 1e-5 and spec.raw["training"]["epochs"] == 3
    assert spec.raw["model"]["visible_devices"] == [0]
    assert spec.output_dir == str(tmp_path / "result")
    assert path.read_bytes() == original


def test_relative_paths_falsey_values_and_independent_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = METHODS / "dpo.yaml"
    config = Config(path, forget_loss={"beta": 0.3}, retain_loss=None,
                    training={"epochs": 2, "seed": 0}, update={"lora": {"rank": 8}}, gpus=[])
    spec = Unlearner(config=config).resolve()
    assert not spec.objective.retain
    assert spec.raw["method"]["preference"]["chosen"]["path"] == str(METHODS.parent / "data/refusals.jsonl")
    assert spec.raw["update"]["lora"]["alpha"] == yaml.safe_load(path.read_text())["update"]["lora"]["alpha"]
    assert spec.raw["update"]["lora"]["rank"] == 8
    assert spec.raw["training"]["epochs"] == 2 and spec.raw["training"]["seed"] == 0
    assert spec.raw["model"]["visible_devices"] == []
    assert Unlearner(config=config, epochs=4).config["training"]["epochs"] == 4
    assert Unlearner(config=config).config["training"]["epochs"] == 2


def test_invalid_loss_keyword_fails_before_training():
    with pytest.raises((ValueError, TypeError), match="btea"):
        Unlearner(config=Config(METHODS / "npo.yaml", forget_loss={"btea": 0.2}))


@pytest.mark.parametrize("path", sorted(METHODS.glob("train_*.py")), ids=lambda p: p.stem)
def test_yaml_examples_work_outside_repository(path, tmp_path, monkeypatch):
    import runpy

    monkeypatch.chdir(tmp_path)
    calls = []

    def train(self, *, on_event):
        calls.append(self.resolve().method.name)
        from types import SimpleNamespace
        return SimpleNamespace(model_path=self.resolve().output_dir)

    monkeypatch.setattr(Unlearner, 'train', train)
    runpy.run_path(str(path), run_name='__main__')
    assert calls == [path.stem.removeprefix('train_')]
