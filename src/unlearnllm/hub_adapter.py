"""Run a benchmark unlearning experiment from the TrustLLM hub YAML contract."""

from __future__ import annotations

from .lang import tr

import argparse
from dataclasses import asdict, is_dataclass
import json
import os
from pathlib import Path
import sys

import yaml

from .config import load_experiment
from .device_inventory import check_selection
from .training_config import build_training_config, require_local_model


def build_experiment_config(config: dict, output_dir: Path) -> dict:
    # Keep previously exported configurations usable after chapter renumbering.
    if config.get("toolkit") != "unlearning" or config.get("chapter") not in ("5-1", "4-1"):
        raise ValueError(tr("validation.chapter"))
    params = dict(config.get("chapter_params") or {})
    entry = (config.get("models") or {}).get("default") or {}
    source = entry.get("source")
    if source == "local_path":
        model = str(Path(entry["path"]).expanduser().resolve())
    elif source == "hf":
        model = str(entry["repo"])
    else:
        raise ValueError(tr("validation.base_model"))
    common = dict(config.get("common") or {})
    payload = {**params, **{key: common.get(key, default) for key, default in
                          (("device", "auto"), ("dtype", "bfloat16"), ("seed", 0))},
               "model": model, "model_source": "local" if source == "local_path" else "huggingface",
               "evaluation": bool(params.get("evaluate", False)),
               "output_root": params.get("output_root") or ""}
    result = build_training_config(payload, output_dir.name)
    result["evaluation"]["root"] = str((output_dir / "evaluation").resolve())
    return result


def _jsonable(value):
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_result(output_dir: Path, *, status: str, summary: str, data: dict | None = None) -> None:
    data = data or {}
    data = _jsonable(data)
    (output_dir / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [tr("msg.machine.unlearning.experiment"), "", summary]
    for role, result in (data.get("evaluation") or {}).items():
        lines.extend(["", f"## {role}", ""])
        for name, value in result.get("metrics", {}).items():
            lines.append(f"- {name}: {value}")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "result.json").write_text(json.dumps({
        "status": status, "summary": summary,
        "blocks": [{"type": "markdown", "title": tr("msg.run.results"), "content": summary}],
        "artifacts": [{"name": "report.md"}, {"name": "report.json"}], "data": data,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(config: dict, output_dir: Path, *, dry_run: bool = False) -> int:
    experiment_config = build_experiment_config(config, output_dir)
    require_local_model(experiment_config['model'])
    config_path = output_dir / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(experiment_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    spec = load_experiment(config_path)
    from .validation import validate_experiment

    validate_experiment(spec, check_data=False)
    selected = spec.raw['model'].get('visible_devices', [])
    check_selection(selected)
    if dry_run:
        _write_result(output_dir, status="succeeded", summary=tr("msg.configuration.parsed.successfully.no.training.was.run", p0=spec.raw['benchmark']['name'].upper(), p1=spec.method.name.upper()),
                      data={"dry_run": True, "run_name": spec.run_name})
        return 0
    from .engine import TorchTrainingEngine
    from .experiment import Experiment

    from .model_paths import shared_tokenizers

    if selected:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    with shared_tokenizers():
        result = Experiment(spec, engine=TorchTrainingEngine()).fit()
    training = result.get("training", result) if isinstance(result, dict) else result
    summary = tr("msg.training.complete.with.optimization.steps", p0=spec.raw['benchmark']['name'].upper(), p1=spec.method.name.upper(), p2=training['global_step'])
    evaluation = result.get("evaluation") if isinstance(result, dict) else None
    _write_result(output_dir, status="succeeded", summary=summary, data={
        "training": {key: training[key] for key in ("global_step", "micro_step", "model_path", "metrics_path") if key in training},
        "evaluation": evaluation,
    })
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TrustLLM hub adapter for unlearning")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        return run(config, output_dir, dry_run=args.dry_run)
    except Exception as exc:
        summary = f"{type(exc).__name__}: {exc}"
        _write_result(output_dir, status="failed", summary=summary)
        print(summary, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
