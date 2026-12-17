"""YAML loading and resolution into a self-contained experiment spec."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

from .benchmarks import parse_profile
from .config_fields import validate_experiment_fields
from .methods import objective_to_mapping, resolve_method
from .naming import build_run_name, resolve_output_dir
from .runtime.reference import REFERENCE_MODES
from .specs import ExperimentSpec
from .updates import DEFAULT_LORA, UPDATE_STRATEGIES, resolve_rmu_layers


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("YAML support requires PyYAML") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"YAML file {path} must contain a mapping")
    return value


def _find_path(value: str | Path, config_path: Path) -> Path:
    path = Path(value)
    if path.is_absolute() and path.exists():
        return path

    # Resolve registry references relative to the experiment file first. Keep
    # the working-directory fallback for older repository-root references, and
    # search parent directories so absolute config paths work from anywhere.
    config_file = Path(config_path)
    candidates = [config_file.parent / path]
    candidates.extend(parent / path for parent in config_file.parents)
    candidates.append(Path.cwd() / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def _load_benchmark(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    selected = config.get("benchmark")
    if isinstance(selected, str):
        name, registry_path = selected, "configs/benchmarks.yaml"
    elif isinstance(selected, dict):
        name = str(selected.get("name", ""))
        registry_path = selected.get("registry", "configs/benchmarks.yaml")
    else:
        raise ValueError("benchmark must be a name or a mapping with name")
    if not name:
        raise ValueError("benchmark.name is required")
    # Saved resolved configurations are self-contained and need no registry.
    if isinstance(selected, dict) and "registry" not in selected and "adapter" in selected and "splits" in selected:
        return parse_profile(name, _profile_paths(selected, config_path.parent)).as_dict()
    registry_file = _find_path(registry_path, config_path).resolve()
    registry = load_yaml(registry_file)
    profiles = registry.get("benchmarks")
    if not isinstance(profiles, dict) or name not in profiles:
        raise ValueError(f"Benchmark {name!r} is not defined in {registry_path}")
    base = _profile_paths(profiles[name], registry_file.parent)
    overrides = _profile_paths({key: value for key, value in selected.items() if key not in {"name", "registry"}}, config_path.parent) if isinstance(selected, dict) else {}
    profile = parse_profile(name, _merge(base, overrides))
    return profile.as_dict()


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def _absolute(value, directory):
    path = Path(value).expanduser()
    return str((directory / path).resolve()) if not path.is_absolute() else str(path)


def _profile_paths(profile, directory):
    from .paths import config_paths
    return config_paths({'benchmark':profile}, directory)['benchmark']


def _resolve_update(resolved: dict[str, Any], definition) -> None:
    update = resolved.setdefault("update", {})
    if not isinstance(update, dict):
        raise ValueError("update must be a mapping")
    mode = update.get("mode")
    if mode is None:
        # LoRA is the toolkit default; methods without LoRA support (e.g. rmu)
        # fall back to their native update mode.
        mode = "lora" if definition.supports_lora else definition.default_update_mode
    mode = str(mode).strip().lower()
    if mode not in UPDATE_STRATEGIES:
        available = ", ".join(sorted(UPDATE_STRATEGIES))
        raise ValueError(f"Unknown update.mode {mode!r}; available: {available}")
    update["mode"] = mode
    if mode == "lora":
        lora = update.get("lora")
        if lora is not None and not isinstance(lora, dict):
            raise ValueError("update.lora must be a mapping")
        resolved_lora = {
            key: list(value) if isinstance(value, list) else value
            for key, value in DEFAULT_LORA.items()
        }
        resolved_lora.update(lora or {})
        update["lora"] = resolved_lora
    UPDATE_STRATEGIES[mode]().validate(definition, update)
    if mode == "native_local":
        local = dict(update.get("rmu") or update.get("native_local") or {})
        local["layers"] = resolve_rmu_layers(layers=local.get("layers"), layer=local.get("layer"))
        local.pop("layer", None)
        update.pop("native_local", None)
        update["rmu"] = local


def _resolve_reference(resolved: dict[str, Any], definition) -> None:
    model = resolved["model"]
    reference = model.get("reference")
    required = resolved["method"]["requires_reference"]
    if reference is None:
        if required:
            model["reference"] = {"mode": "initial_model"}
        return
    if not isinstance(reference, dict):
        raise ValueError("model.reference must be a mapping")
    default_mode = "initial_model" if required else "none"
    mode = str(reference.get("mode", default_mode)).strip().lower()
    if mode not in REFERENCE_MODES:
        available = ", ".join(REFERENCE_MODES)
        raise ValueError(f"Unknown model.reference.mode {mode!r}; available: {available}")
    if mode == "none" and required:
        raise ValueError(
            f"Method {definition.name!r} requires a reference model; "
            "set model.reference.mode to 'initial_model' or 'path'"
        )
    if mode == "path" and not reference.get("path"):
        raise ValueError("model.reference.path is required when model.reference.mode is 'path'")
    reference["mode"] = mode


def resolve_experiment(config: dict[str, Any], *, config_path: str | Path = "<memory>", collision: str | None = None) -> ExperimentSpec:
    from .public_config import normalize_public_config, validate_compatibility
    from .paths import config_paths
    directory = Path(config_path).resolve().parent
    config = config_paths(normalize_public_config(config, directory=directory), directory)
    validate_experiment_fields(config)
    resolved = copy.deepcopy(config)
    if "model" not in resolved or "name_or_path" not in resolved["model"]:
        raise ValueError("model.name_or_path is required")
    resolved["benchmark"] = _load_benchmark(resolved, Path(config_path).resolve())

    method_config = resolved.get("method")
    definition, objective = resolve_method(method_config)
    from .objectives import build_objective

    validate_compatibility(definition, objective, resolved.get("update") or {})
    requirements = build_objective(objective).requirements
    if not (objective.forget or objective.retain or objective.regularizers):
        raise ValueError("The training objective must contain at least one loss")
    resolved["method"] = {
        "name": definition.name,
        "backend": definition.backend,
        "objective": objective_to_mapping(objective),
        "requires_reference": requirements.needs_reference,
    }
    if isinstance(method_config, dict) and method_config.get("refusal") is not None:
        resolved["method"]["refusal"] = copy.deepcopy(method_config["refusal"])
    if isinstance(method_config, dict) and method_config.get("preference") is not None:
        resolved["method"]["preference"] = copy.deepcopy(method_config["preference"])

    directory = Path(config_path).resolve().parent
    if resolved["model"].get("source") == "local":
        resolved["model"]["name_or_path"] = _absolute(resolved["model"]["name_or_path"], directory)
    for mapping in (resolved["method"].get("refusal") or {}, (resolved["method"].get("preference") or {}).get("chosen") or {}):
        if mapping.get("path"):
            mapping["path"] = _absolute(mapping["path"], directory)

    _resolve_update(resolved, definition)
    _resolve_reference(resolved, definition)
    training = resolved.setdefault("training", {})
    training.setdefault("seed", 42)
    training.setdefault("epochs", 1)
    training.setdefault("learning_rate", 1e-5)
    training.setdefault("lr_scheduler_type", "constant")
    training.setdefault("warmup_ratio", 0.0)
    training.setdefault("warmup_steps", 0)
    for key, path_key in (("idk", "refusal_path"), ("dpo", "chosen_path")):
        if (training.get(key) or {}).get(path_key):
            training[key][path_key] = _absolute(training[key][path_key], directory)
    evaluation = resolved.setdefault("evaluation", {"enabled": False})
    # Accept legacy YAML without scheduling an evaluation during training.
    evaluation["after_training"] = False
    model = resolved["model"]
    # Official MUSE target repositories contain weights only.
    if model.get("source") != "local" and model["name_or_path"] in (
        "muse-bench/MUSE-News_target", "muse-bench/MUSE-Books_target"
    ):
        model.setdefault("tokenizer", "meta-llama/Llama-2-7b-hf")
    if model.get("tokenizer") and not evaluation.get("tokenizer"):
        evaluation["tokenizer"] = model["tokenizer"]
        if model.get("tokenizer_revision"):
            evaluation.setdefault("tokenizer_revision", model["tokenizer_revision"])
    resolved["evaluation"] = _profile_paths({"evaluation": evaluation}, directory)["evaluation"]
    from .runtime.devices import normalize_gpus
    if "visible_devices" in resolved["model"]:
        resolved["model"]["visible_devices"] = normalize_gpus(resolved["model"]["visible_devices"])
    device_map = resolved["model"].get("device_map")
    if device_map is not None and device_map != "auto" and not isinstance(device_map, dict):
        raise ValueError("model.device_map must be auto, a mapping, or null")
    epochs = training["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, (int, float)) or not math.isfinite(epochs) or epochs <= 0:
        raise ValueError("training.epochs must be positive and finite")
    for key in ("batch_size", "gradient_accumulation_steps", "max_length"):
        value = training.get(key, 512 if key == "max_length" else 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < (2 if key == "max_length" else 1):
            raise ValueError(f"training.{key} must be a positive integer")
    if float(training["learning_rate"]) <= 0:
        raise ValueError("training.learning_rate must be positive")
    for key in ("max_steps", "save_steps", "warmup_steps"):
        value = training.get(key, 0)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"training.{key} must be a nonnegative integer")
    if training["lr_scheduler_type"] not in {"constant", "linear", "cosine"}:
        raise ValueError("training.lr_scheduler_type must be constant, linear, or cosine")
    if not 0 <= float(training["warmup_ratio"]) <= 1:
        raise ValueError("training.warmup_ratio must be between 0 and 1")
    if str(training.get("mixed_precision", "no")).lower() not in {"no", "bf16", "bfloat16", "fp16", "float16"}:
        raise ValueError("Unknown training.mixed_precision")
    run_name = build_run_name(resolved)
    output = resolved.setdefault("output", {})
    policy = collision or str(output.get("collision", "error")).lower()
    output["collision"] = policy
    output_dir = resolve_output_dir(resolved, run_name, collision=policy, base_dir=directory)
    output["directory"] = str(output_dir)
    resolved["run_name"] = run_name
    return ExperimentSpec(
        raw=resolved,
        run_name=run_name,
        output_dir=str(output_dir),
        method=definition,
        objective=objective,
    )


def load_experiment(path: str | Path, *, collision: str | None = None) -> ExperimentSpec:
    path = Path(path)
    return resolve_experiment(load_yaml(path), config_path=path, collision=collision)
