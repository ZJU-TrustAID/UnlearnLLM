"""Shared configuration builder for the training console and Hub adapter."""

from .lang import tr
from pathlib import Path
import math
import re
import sys

from .updates import resolve_rmu_layers
from .runtime.devices import normalize_gpus
from .model_paths import default_models_root, local_model_directory, web_model_location
from .paths import PROJECT_ROOT as ROOT, local_path

TRAINING_METHODS = ("npo", "ga", "simnpo", "me", "dpo", "idk", "rmu")


def _number(payload, key, default, *, minimum=None, positive=False):
    value = float(payload.get(key, default))
    if not math.isfinite(value) or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"Invalid {key}: expected a finite {'positive' if positive else 'nonnegative' if minimum == 0 else 'numeric'} value")
    return value


def _supervision_path(value):
    path = Path(str(value or "configs/data/idk_refusals.jsonl")).expanduser()
    return str((ROOT / path).resolve())


def training_output_directory(payload, model, method):
    if payload.get("model_source", "local") == "local":
        model_dir = (ROOT / Path(model).expanduser()).resolve()
    else:
        parts = model.split("/")
        if len(parts) != 2 or any(not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} for part in parts):
            raise ValueError(tr("validation.hf_model"))
        model_dir = local_model_directory(model, payload.get("revision"), models_root=default_models_root(ROOT))
    requested = str(payload.get("output_root") or "").strip()
    auto = payload.get("output_auto", not bool(requested))
    if not isinstance(auto, bool):
        raise ValueError("output_auto must be a boolean")
    if not auto and not requested:
        raise ValueError("output_root is required for a custom output directory")
    output = model_dir / "unlearn" / method if auto else (ROOT / Path(requested).expanduser()).resolve()
    if output == model_dir or output in model_dir.parents:
        raise ValueError("Output directory cannot be the base model or its parent")
    return str(output)


def model_checks(model):
    if model['source'] == 'huggingface':
        directory, complete = web_model_location(model)
        if complete:
            message = tr('validation.snapshot_local', path=directory)
        elif directory.is_dir() and any(directory.iterdir()):
            message = tr('validation.snapshot_partial', path=directory)
        else:
            message = tr('validation.snapshot_pending', path=directory)
        return [
            {'ok': True, 'name': tr('validation.repo_format', repo=model['name_or_path'])},
            {'ok': True, 'name': message},
        ]

    directory = Path(model['name_or_path'])
    if not directory.is_dir():
        return [{'ok': False, 'name': tr('validation.directory_missing', path=directory)}]
    checks = [{'ok': True, 'name': tr('validation.directory_exists', path=directory)}]
    for filename in ('config.json', 'tokenizer_config.json'):
        present = (directory / filename).is_file()
        checks.append({'ok': present, 'name': filename if present else tr('validation.file_missing', file=filename)})
    return checks


def require_local_model(model):
    if model['source'] == 'local':
        errors = [check['name'] for check in model_checks(model) if not check['ok']]
        if errors:
            raise ValueError('; '.join(errors))


def muse_training_profile(payload):
    corpus = str(payload.get("muse_corpus", "news"))
    if corpus not in {"news", "books"}:
        raise ValueError("muse_corpus must be news or books")
    source_type = str(payload.get("muse_source", "huggingface"))
    splits = {role: str(payload.get(f"muse_{role}_split", default)).strip()
              for role, default in (("forget", "forget"), ("retain", "retain1"))}
    if any(not re.fullmatch(r"[\w-]+", value) for value in splits.values()):
        raise ValueError("MUSE split names must contain letters, digits, underscores or hyphens")
    if splits["forget"] == splits["retain"]:
        raise ValueError("MUSE forget and retain splits must be different")
    result = {"splits": splits, "options": {"corpus": corpus}}
    if source_type == "huggingface":
        result["source"] = {"type": "huggingface", "id": f"muse-bench/MUSE-{corpus.title()}", "config": "raw", "revision": "main"}
    elif source_type == "local":
        directory = str(payload.get("muse_data_root") or "").strip()
        if not directory:
            raise ValueError(tr("msg.select.a.local.muse.raw.data.directory"))
        root = str((ROOT / Path(directory).expanduser()).resolve())
        result.update(root=root, source={"type": "local", "root": root, "id": None, "config": None})
    else:
        raise ValueError("muse_source must be huggingface or local")
    return result


def build_training_config(payload: dict, job_id: str) -> dict:
    benchmark = str(payload.get("benchmark", "tofu"))
    method = str(payload.get("method", "npo")).strip().lower()
    if method not in TRAINING_METHODS:
        raise ValueError(f"Unsupported training method: {method}; choose from {', '.join(TRAINING_METHODS)}")
    if benchmark == "muse" and method in {"dpo", "idk"}:
        raise ValueError(tr("validation.muse_qa"))
    raw_retain = payload.get("retain_loss", "default")
    raw_retain = "none" if raw_retain is None else str(raw_retain).strip().lower()
    if method == "rmu":
        if raw_retain not in {"default", "activation_mse", "none"}:
            raise ValueError("RMU retain_loss is fixed; omit it or use none")
        retain_loss = "none" if raw_retain == "none" else "activation_mse"
    else:
        retain_loss = "ce" if raw_retain == "default" else raw_retain
        if retain_loss not in {"ce", "kl", "none"}:
            raise ValueError(tr("validation.retain_loss"))
    lora = payload.get("lora", payload.get("update", "lora") == "lora")
    if not isinstance(lora, bool):
        raise ValueError(tr("validation.lora"))
    weight_key = "rmu_alpha" if method == "rmu" and "retain_weight" not in payload else "retain_weight"
    retain_weight = _number(payload, weight_key, 1.0, minimum=0)
    update_mode = "native_local" if method == "rmu" else "lora" if lora else "full"
    model = str(payload.get("model", "")).strip()
    if not model:
        raise ValueError(tr("validation.model_required"))
    if payload.get("model_source", "local") == "local":
        model = str(local_path(model, ROOT))
    if benchmark not in {"tofu", "wmdp", "muse"}:
        raise ValueError("benchmark must be tofu, wmdp, or muse")
    source = payload.get("model_source", "local")
    if source not in {"local", "huggingface"}:
        raise ValueError(tr("validation.model_source"))
    device = str(payload.get("device", "auto"))
    if device not in {"auto", "cpu", "mps"} and not re.fullmatch(r"cuda:\d+", device):
        raise ValueError("device must be auto, cpu, mps, or cuda:N")
    gpus = normalize_gpus(payload.get('gpus', []))
    if device in ('cpu', 'mps') and gpus:
        raise ValueError(tr('devices.conflict'))
    apple = device == 'mps' or (device == 'auto' and sys.platform == 'darwin')
    dtype = str(payload.get("dtype", "bfloat16"))
    if dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("unsupported dtype")
    if apple:
        dtype = 'float32'
    precision = {'auto': 'no', 'float32': 'no', 'float16': 'fp16', 'bfloat16': 'bf16'}[dtype]
    forget = str(payload.get("forget_split", "forget05"))
    retain = str(payload.get("retain_split", {"forget01": "retain99", "forget05": "retain95", "forget10": "retain90"}.get(forget, "retain95")))
    if benchmark == "tofu" and (forget not in {"forget01", "forget05", "forget10"} or retain not in {"retain99", "retain95", "retain90"}):
        raise ValueError("unsupported TOFU split")
    config = {
        "version": 1,
        "model": {
            "source": source,
            "name_or_path": model,
            "revision": payload.get("revision", "main"),
            "device": device,
            "device_map": None if apple else payload.get("device_map", "auto"),
            "visible_devices": gpus,
            "dtype": dtype,
            "reference": {"mode": "initial_model" if method in {"npo", "dpo"} or retain_loss in {"kl", "activation_mse"} else "none"},
        },
        "benchmark": {"registry": str(ROOT / "configs/benchmarks.yaml"), "name": benchmark,
                      **({"splits": {"forget": forget, "retain": retain},
                          "options": {"prompt_template": "auto"}} if benchmark == "tofu" else muse_training_profile(payload) if benchmark == "muse" else {})},
        "method": {"name": method},
        "update": {"mode": update_mode} if update_mode != "lora" else {
            "mode": update_mode,
            "lora": {
                "rank": int(payload.get("lora_rank", 16)),
                "alpha": int(payload.get("lora_alpha", 32)),
                "dropout": float(payload.get("lora_dropout", 0.05)),
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            },
        },
        "training": {
            "seed": int(payload.get("seed", 0)),
            "batch_size": int(payload.get("batch_size", 1)),
            "epochs": float(payload.get("epochs", 1)),
            "max_steps": int(payload.get("max_steps", 0)),
            "gradient_accumulation_steps": int(payload.get("gradient_accumulation_steps", 1)),
            "learning_rate": float(payload.get("learning_rate", 2e-5)),
            "lr_scheduler_type": str(payload.get("lr_scheduler_type", "constant")),
            "warmup_ratio": float(payload.get("warmup_ratio", 0.0)),
            "max_length": int(payload.get("max_length", 512)),
            "mixed_precision": "no" if apple else str(payload.get('mixed_precision', precision)),
        },
        "evaluation": {
            "enabled": bool(payload.get("evaluation", False)),
            "after_training": False,
        },
        "output": {"root": training_output_directory(payload, model, method), "layout": "direct", "collision": "error"},
    }
    if source == "huggingface":
        config["model"]["local_dir"] = str(local_model_directory(
            model, config["model"]["revision"], models_root=default_models_root(ROOT)))
    if method in {"npo", "simnpo", "dpo"}:
        params = {"beta": _number(payload, "beta", 0.1, positive=True)}
        if method == "simnpo":
            params["gamma"] = _number(payload, "gamma", 0.0)
        config["method"]["objective"] = {"forget": [{"name": method, "params": params}]}
    if method != "rmu":
        config["method"].setdefault("objective", {})["retain"] = [] if retain_loss == "none" else [{"name": retain_loss, "weight": retain_weight}]
    if method == "idk":
        config["method"]["refusal"] = {"path": _supervision_path(payload.get("refusal_path"))}
    if method == "dpo":
        config["method"]["preference"] = {"chosen": {"path": _supervision_path(payload.get("chosen_path"))}}
    if method == "rmu":
        config["method"]["objective"] = {
            "retain": [] if retain_loss == "none" else [{"name": "activation_mse", "weight": retain_weight}]
        }
        layers = payload.get("layers", [5, 6, 7])
        if isinstance(layers, str):
            if not re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)*\s*", layers):
                raise ValueError("RMU layers must be comma-separated nonnegative integers, e.g. 5,6,7")
            layers = [int(value.strip()) for value in layers.split(",")]
        config["update"] = {
            "mode": "native_local",
            "rmu": {
                "layers": resolve_rmu_layers(layers=layers),
                "steering_coeff": _number(payload, "steering_coeff", 1.0, minimum=0),
            },
        }
    config["experiment"] = {"name": f"online_{job_id}"}
    return config


def hub_snapshot(payload, config):
    """Resolve toolkit-relative form paths before handing them to the Hub."""
    params = {key:value for key,value in payload.items()
              if key not in {'lang','model','model_source','device','dtype','seed','evaluation','update'}}
    params['output_root'] = config['output']['root']
    for key in ('refusal_path','chosen_path','muse_data_root'):
        if params.get(key):
            params[key] = str(local_path(params[key], ROOT))
    model = config['model']
    entry = ({'source':'local_path','path':model['name_or_path']} if model['source']=='local'
             else {'source':'hf','repo':model['name_or_path']})
    return {'version':1,'chapter':'5-1','toolkit':'unlearning',
            'common':{'device':model['device'],'dtype':model['dtype'],
                      'seed':config['training']['seed'],'lang':payload.get('lang','zh')},
            'models':{'default':entry},'chapter_params':params}

