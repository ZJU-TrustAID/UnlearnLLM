from pathlib import Path

import pytest
import yaml

from unlearnllm import load_experiment, resolve_experiment


def _files(tmp_path: Path):
    registry = tmp_path / "benchmarks.yaml"
    registry.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "benchmarks": {
                    "tofu": {
                        "adapter": "tofu",
                        "root": "data/tofu",
                        "splits": {"forget": "forget05", "retain": "retain90", "eval": ["test"]},
                        "task": "generation",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {
                "model": {"name_or_path": str(tmp_path / "model")},
                "benchmark": {"registry": str(registry), "name": "tofu"},
                "method": {"name": "npo"},
                "training": {"seed": 7, "epochs": 3, "learning_rate": 1e-5},
            }
        ),
        encoding="utf-8",
    )
    return experiment, registry


def test_method_defaults_and_output_name(tmp_path):
    experiment, _ = _files(tmp_path)
    spec = load_experiment(experiment)
    assert spec.raw["method"]["objective"]["forget"][0]["name"] == "npo"
    assert spec.raw["method"]["objective"]["retain"][0]["name"] == "ce"
    assert spec.raw["benchmark"]["supervision"]["forget"] == "completion"
    assert spec.run_name == "model_tofu_m-npo_f-npo_r-ce_u-lora-r16-a32_ep3_lr1e-5_s7"


def test_builtin_registry_path_resolves_outside_project_directory(monkeypatch, tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    config = project_root / "configs/experiments/tofu_npo.yaml"
    monkeypatch.chdir(tmp_path)

    spec = load_experiment(config)

    assert spec.raw["benchmark"]["name"] == "tofu"
    assert Path(spec.output_dir).is_relative_to(project_root / "outputs")


def test_builtin_model_uses_huggingface_revision():
    project_root = Path(__file__).resolve().parents[1]
    config = project_root / "configs/experiments/tofu_npo.yaml"
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))

    assert raw["model"]["source"] == "huggingface"
    assert raw["model"]["name_or_path"] == "locuslab/tofu_ft_llama2-7b"
    assert raw["model"]["revision"] == "main"


def test_objective_override_and_retain_none(tmp_path):
    experiment, _ = _files(tmp_path)
    config = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    config["method"]["objective"] = {
        "forget": [{"name": "npo", "params": {"beta": 0.2}}],
        "retain": "none",
    }
    spec = resolve_experiment(config, config_path=experiment)
    objective = spec.raw["method"]["objective"]
    assert objective["forget"][0]["params"]["beta"] == 0.2
    assert objective["retain"] == []
    assert "r-none" in spec.run_name


def test_retrain_collision(tmp_path):
    experiment, _ = _files(tmp_path)
    first = load_experiment(experiment)
    Path(first.output_dir).mkdir(parents=True)
    second = load_experiment(experiment, collision="retrain")
    assert second.output_dir.endswith("_v2")


def test_overwrite_prepares_current_run_directory(tmp_path):
    experiment, _ = _files(tmp_path)
    spec = load_experiment(experiment, collision="overwrite")
    output = Path(spec.output_dir)
    output.mkdir(parents=True)
    (output / "old-checkpoint.bin").write_text("old", encoding="utf-8")

    from unlearnllm import Experiment

    Experiment(spec).prepare_output()
    assert not (output / "old-checkpoint.bin").exists()
    assert (output / "training_config.yaml").exists()


def test_legacy_after_training_requires_explicit_evaluation(tmp_path):
    experiment, _ = _files(tmp_path)
    config = yaml.safe_load(experiment.read_text(encoding="utf-8"))
    config["evaluation"] = {"enabled": True, "after_training": True}
    calls = []

    class Engine:
        def fit(self, spec):
            return {"model_path": str(tmp_path / "checkpoint")}

    class Evaluator:
        def run(self, spec, training_result):
            calls.append((spec.raw["benchmark"]["name"], training_result["model_path"]))
            return {"forget": {"ok": True}}

    experiment = __import__("unlearnllm").Experiment.from_config(
        config, engine=Engine(), evaluator=Evaluator()
    )
    result = experiment.fit()
    assert calls == []
    assert experiment.spec.raw["evaluation"]["after_training"] is False
    assert not (Path(experiment.spec.output_dir) / "evaluation_result.json").exists()
    evaluation = experiment.evaluate(result["model_path"])

    assert calls == [("tofu", str(tmp_path / "checkpoint"))]
    assert evaluation["forget"]["ok"] is True


def _config(experiment: Path) -> dict:
    return yaml.safe_load(experiment.read_text(encoding="utf-8"))


def test_reference_method_defaults_to_initial_model(tmp_path):
    experiment, _ = _files(tmp_path)
    spec = load_experiment(experiment)
    assert spec.raw["model"]["reference"] == {"mode": "initial_model"}


def test_reference_none_rejected_for_reference_method(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["model"]["reference"] = {"mode": "none"}
    with pytest.raises(ValueError, match="requires a reference model"):
        resolve_experiment(config, config_path=experiment)


def test_reference_path_requires_path(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["model"]["reference"] = {"mode": "path"}
    with pytest.raises(ValueError, match="model.reference.path"):
        resolve_experiment(config, config_path=experiment)


def test_lora_rejected_for_method_without_lora_support(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["method"] = {"name": "rmu"}
    config["update"] = {"mode": "lora"}
    with pytest.raises(ValueError, match="does not support LoRA"):
        resolve_experiment(config, config_path=experiment)


def test_unknown_update_mode_is_rejected(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["update"] = {"mode": "banana"}
    with pytest.raises(ValueError, match="Unknown update.mode"):
        resolve_experiment(config, config_path=experiment)


def test_default_update_mode_is_lora(tmp_path):
    experiment, _ = _files(tmp_path)
    spec = load_experiment(experiment)
    assert spec.raw["update"]["mode"] == "lora"
    assert spec.raw["update"]["lora"] == {
        "rank": 16,
        "alpha": 32,
        "dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    }


def test_partial_lora_block_is_completed_with_defaults(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["update"] = {"mode": "lora", "lora": {"rank": 8}}
    spec = resolve_experiment(config, config_path=experiment)
    lora = spec.raw["update"]["lora"]
    assert lora["rank"] == 8
    assert lora["alpha"] == 32
    assert "-r8-a32" in spec.run_name


def test_rmu_keeps_native_local_default(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["method"] = {"name": "rmu"}
    spec = resolve_experiment(config, config_path=experiment)
    assert spec.raw["update"]["mode"] == "native_local"
    assert spec.raw["update"]["rmu"]["layers"] == [5, 6, 7]


def test_idk_method_is_registered():
    spec = load_experiment(Path(__file__).resolve().parents[1] / "configs/experiments/tofu_idk.yaml")
    assert spec.method.name == "idk"
    assert spec.raw["method"]["refusal"]["path"].endswith("idk_refusals.jsonl")


def test_dpo_preference_config_is_preserved():
    spec = load_experiment(Path(__file__).resolve().parents[1] / "configs/experiments/tofu_dpo.yaml")
    assert spec.method.name == "dpo"
    assert spec.raw["method"]["preference"]["chosen"]["path"].endswith("idk_refusals.jsonl")


def test_explicit_full_update_is_preserved(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config["update"] = {"mode": "full"}
    spec = resolve_experiment(config, config_path=experiment)
    assert spec.raw["update"]["mode"] == "full"
    assert "lora" not in spec.raw["update"]
    assert "lora" not in spec.raw["update"]


def test_nested_overrides_and_paths_resolve_at_declaring_file(tmp_path, monkeypatch):
    experiment, registry = _files(tmp_path)
    directory = tmp_path / 'experiments'
    directory.mkdir()
    config = _config(experiment)
    config['benchmark'].update(source={'type':'local','root':'../new-data'}, splits={'forget':'custom-forget'})
    config['method'] = {'name':'idk','refusal':{'path':'../refusals.jsonl'}}
    config['evaluation'] = {'enabled':True}
    path = directory/'idk.yaml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir('/')
    spec = load_experiment(path)
    assert spec.raw['benchmark']['splits']['forget'] == 'custom-forget'
    assert spec.raw['benchmark']['splits']['retain'] == 'retain90'
    assert spec.raw['benchmark']['source']['root'] == str(tmp_path/'new-data')
    assert spec.raw['benchmark']['root'] == str(tmp_path/'data/tofu')
    assert spec.raw['method']['refusal']['path'] == str(tmp_path/'refusals.jsonl')
    assert spec.raw['evaluation']['after_training'] is False


def test_objective_override_controls_reference_requirement(tmp_path):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config['method'] = {'name':'ga','objective':{'retain':[{'name':'kl'}]}}
    spec = resolve_experiment(config, config_path=experiment)
    assert spec.raw['model']['reference']['mode'] == 'initial_model'
    assert spec.raw['method']['requires_reference']
    config['model']['reference'] = {'mode':'none'}
    with pytest.raises(ValueError,match='requires a reference'):
        resolve_experiment(config,config_path=experiment)


@pytest.mark.parametrize('key,value', [('batch_size',0),('epochs',0),('max_steps',-1),('gradient_accumulation_steps',0),('lr_scheduler_type','unknown')])
def test_invalid_training_values_fail_early(tmp_path,key,value):
    experiment, _ = _files(tmp_path)
    config = _config(experiment)
    config['training'][key] = value
    with pytest.raises(ValueError,match=key):
        resolve_experiment(config,config_path=experiment)


@pytest.mark.parametrize('path,bad_key,suggestion', [
    ((), 'trainning', 'training'),
    (('training',), 'learning_ratee', 'learning_rate'),
    (('model',), 'dytpe', 'dtype'),
    (('model','reference'), 'modde', 'mode'),
    (('benchmark',), 'spltis', 'splits'),
    (('benchmark','source'), 'revison', 'revision'),
    (('benchmark','splits'), 'retian', 'retain'),
    (('method',), 'objectve', 'objective'),
    (('method','objective'), 'retian', 'retain'),
    (('update','lora'), 'rnak', 'rank'),
    (('update','rmu'), 'steering_coef', 'steering_coeff'),
    (('evaluation',), 'after_trainning', 'after_training'),
    (('output',), 'collison', 'collision'),
])
def test_unknown_fields_fail_before_reading_registry(tmp_path,path,bad_key,suggestion):
    experiment, registry = _files(tmp_path)
    config = _config(experiment)
    node = config
    for key in path:
        node = node.setdefault(key,{})
    node[bad_key] = 0.01
    registry.unlink()  # A typo should be reported before any registry/data access.
    with pytest.raises(ValueError) as error:
        resolve_experiment(config,config_path=experiment)
    assert '.'.join((*path,bad_key)) in str(error.value)
    assert f"Did you mean '{suggestion}'?" in str(error.value)


def test_loss_parameter_typo_is_not_replaced_by_default(tmp_path):
    experiment,_ = _files(tmp_path)
    config = _config(experiment)
    config['method']['objective'] = {'forget':[{'name':'npo','params':{'betaa':.2}}]}
    with pytest.raises(ValueError,match=r"method.objective.forget\[0\].params.betaa.*Did you mean 'beta'"):
        resolve_experiment(config,config_path=experiment)


def test_registry_fields_are_checked_before_being_discarded(tmp_path):
    experiment,registry = _files(tmp_path)
    contents = yaml.safe_load(registry.read_text())
    contents['benchmarks']['tofu']['spltis'] = {'forget':'forget10'}
    registry.write_text(yaml.safe_dump(contents))
    with pytest.raises(ValueError,match='benchmark.spltis'):
        load_experiment(experiment)


def test_unknown_field_without_suggestion_still_fails(tmp_path):
    experiment,_ = _files(tmp_path)
    config = _config(experiment)
    config['training']['xyz'] = 42
    with pytest.raises(ValueError,match='training.xyz'):
        resolve_experiment(config,config_path=experiment)


def test_cli_rejects_learning_rate_typo(tmp_path):
    from unlearnllm.cli import main
    experiment,_ = _files(tmp_path)
    config = _config(experiment)
    config['training']['learning_ratee'] = .01
    experiment.write_text(yaml.safe_dump(config))
    for command in ('resolve','validate','train'):
        with pytest.raises(ValueError,match='training.learning_ratee'):
            main([command,'--config',str(experiment)])


@pytest.mark.parametrize('path',sorted((Path(__file__).resolve().parents[1] / 'configs/experiments').glob('*.yaml')))
def test_existing_examples_and_resolved_configs_remain_valid(path):
    spec = load_experiment(path,collision='retrain')
    again = resolve_experiment(spec.raw,collision='retrain')
    assert again.raw['training'] == spec.raw['training']
    assert again.raw['benchmark'] == spec.raw['benchmark']


def test_rmu_accepts_coefficient_but_rejects_explicit_vector(tmp_path):
    experiment,_ = _files(tmp_path)
    config = _config(experiment)
    config['method'] = {'name':'rmu'}
    config['update'] = {'mode':'native_local','rmu':{'steering_coeff':6.5}}
    spec = resolve_experiment(config,config_path=experiment)
    assert spec.raw['update']['rmu'] == {'layers':[5,6,7],'steering_coeff':6.5}
    config['update']['rmu']['control_vector'] = [1.,2.]
    with pytest.raises(ValueError,match='control_vector.*steering_coeff'):
        resolve_experiment(config,config_path=experiment)


@pytest.mark.parametrize('coefficient',[-1,float('nan'),float('inf')])
def test_rmu_rejects_invalid_coefficient(tmp_path,coefficient):
    experiment,_ = _files(tmp_path)
    config = _config(experiment)
    config['method'] = {'name':'rmu'}
    config['update'] = {'mode':'native_local','rmu':{'steering_coeff':coefficient}}
    with pytest.raises(ValueError,match='steering_coeff'):
        resolve_experiment(config,config_path=experiment)
