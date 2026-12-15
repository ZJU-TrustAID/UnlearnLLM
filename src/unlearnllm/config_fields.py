"""Reject misspelled configuration keys before defaults can conceal them.

This validates field names, not all values. Adapter/evaluator options and
custom loss parameters belong to their implementations.
"""

from difflib import get_close_matches


_SOURCE = {key: None for key in ("type", "id", "root", "revision", "cache_dir", "config", "options")}
_ROLE_EVALUATION = {key: None for key in ("options", "data_root", "corpus", "runtime_dir", "runtime_source")}
_EVALUATION = {
    **{key: None for key in ("enabled", "after_training", "root", "device", "roles", "protocol", "options", "metrics", "retain_only", "dtype", "collision", "reference_only", "tokenizer", "tokenizer_revision", "forget_quality")},
    "reference": {key: None for key in ("model", "records", "cache_dir", "device", "dtype", "revision", "local_dir", "tokenizer", "tokenizer_revision", "models_root", "published")},
    "forget": _ROLE_EVALUATION,
    "retain": _ROLE_EVALUATION,
}
_BENCHMARK = {
    **{key: None for key in ("name", "registry", "adapter", "root", "task", "options")},
    "source": _SOURCE,
    "splits": {key: None for key in ("forget", "retain", "auxiliary", "eval")},
    "supervision": {key: None for key in ("forget", "retain", "auxiliary")},
    "evaluation": _EVALUATION,
}
_RMU = {key: None for key in ("layers", "layer", "steering_coeff")}
_EXPERIMENT = {
    "version": None,
    "run_name": None,  # Written by the resolver; accepted when reloading a run.
    "experiment": {"name": None},
    "plugins": {"modules": None},
    "model": {
        **{key: None for key in ("source", "name_or_path", "revision", "local_dir", "tokenizer", "tokenizer_revision", "dtype", "device", "device_map", "visible_devices")},
        "reference": {"mode": None, "path": None},
    },
    "benchmark": None,  # May be a name or a profile.
    "method": {
        **{key: None for key in ("name", "backend", "requires_reference")},
        "objective": {"forget": None, "retain": None, "regularizers": None},
        "refusal": {"path": None},
        "preference": {"chosen": {"path": None}},
    },
    "update": {
        "mode": None,
        "lora": {key: None for key in ("rank", "alpha", "dropout", "target_modules", "bias", "task_type")},
        "rmu": _RMU,
        "native_local": _RMU,
    },
    "training": {
        **{key: None for key in (
            "seed", "epochs", "batch_size", "gradient_accumulation_steps", "max_steps",
            "learning_rate", "weight_decay", "max_length", "mixed_precision", "max_grad_norm",
            "lr_scheduler_type", "warmup_ratio", "warmup_steps", "save_steps",
        )},
        "idk": {"refusal_path": None},
        "dpo": {"chosen_path": None},
    },
    "evaluation": _EVALUATION,
    "output": {key: None for key in ("root", "collision", "directory", "model_path", "layout")},
}
_BUILTIN_LOSS_PARAMS = {
    "none": (), "ga": (), "ce": (), "me": (), "idk": (),
    "npo": ("beta",), "simnpo": ("beta", "gamma"), "dpo": ("beta",),
    "kl": ("temperature",), "ap": ("beta",), "rmu_steering": (), "activation_mse": (),
}


def check_fields(value, schema, path=""):
    if value is None and path:
        return
    if not isinstance(value, dict):
        raise ValueError(f"{path or 'Experiment config'} must be a mapping")
    for key in value:
        if key not in schema:
            location = f"{path}.{key}" if path else str(key)
            candidates = get_close_matches(str(key), sorted(schema), n=1, cutoff=0.6)
            hint = f" Did you mean '{candidates[0]}'?" if candidates else ""
            if path in {"update.rmu", "update.native_local"} and key == "control_vector":
                hint = " RMU generates its random vector internally; configure steering_coeff instead."
            raise ValueError(f"Unknown configuration field '{location}'.{hint}")
    for key, child_schema in schema.items():
        if key in value and child_schema is not None:
            check_fields(value[key], child_schema, f"{path}.{key}" if path else key)


def validate_benchmark_fields(profile):
    check_fields(profile, _BENCHMARK, "benchmark")


def validate_experiment_fields(config):
    check_fields(config, _EXPERIMENT)
    if isinstance(config.get("benchmark"), dict):
        validate_benchmark_fields(config["benchmark"])
    method = config.get("method") or {}
    objective = method.get("objective") or {}
    for scope, items in objective.items():
        if not isinstance(items, list):
            continue  # The objective parser checks list/none semantics.
        for index, item in enumerate(items):
            path = f"method.objective.{scope}[{index}]"
            check_fields(item, {"name": None, "weight": None, "params": None}, path)
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).lower()
            if name in _BUILTIN_LOSS_PARAMS:
                check_fields(item.get("params"), dict.fromkeys(_BUILTIN_LOSS_PARAMS[name]), f"{path}.params")
