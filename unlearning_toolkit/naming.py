"""Human-readable experiment names and output directory collision handling."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def _slug(value: Any) -> str:
    value = re.sub(r"[^A-Za-z0-9+.-]+", "-", str(value).strip())
    return value.strip("-.") or "unknown"


def _loss_slug(items: list[dict[str, Any]], empty: str = "none") -> str:
    if not items:
        return empty
    values = []
    for item in items:
        name = _slug(item["name"])
        weight = float(item.get("weight", 1.0))
        values.append(name if weight == 1.0 else f"{name}{weight:g}")
    return "+".join(values)


def _format_lr(value: Any) -> str:
    text = f"{float(value):.0e}".replace("e-0", "e-").replace("e+0", "e+")
    return text


def build_run_name(resolved: dict[str, Any]) -> str:
    model_path = str(resolved["model"]["name_or_path"]).rstrip("/")
    model = _slug(Path(model_path).name or "model")
    benchmark = resolved["benchmark"]["name"]
    options = resolved["benchmark"].get("options") or {}
    if benchmark == "wmdp" and options.get("subset"):
        benchmark = f"{benchmark}-{options['subset']}"

    method = resolved["method"]["name"]
    objective = resolved["method"]["objective"]
    forget = _loss_slug(objective.get("forget", []))
    retain = _loss_slug(objective.get("retain", []))
    update = resolved.get("update", {})
    update_mode = str(update.get("mode", "full"))
    if update_mode == "lora":
        lora = update.get("lora") or {}
        if "rank" in lora:
            update_mode += f"-r{lora['rank']}"
        if "alpha" in lora:
            update_mode += f"-a{lora['alpha']}"
    training = resolved.get("training", {})
    return "_".join(
        (
            model,
            _slug(benchmark),
            f"m-{_slug(method)}",
            f"f-{_slug(forget)}",
            f"r-{_slug(retain)}",
            f"u-{_slug(update_mode)}",
            f"ep{training.get('epochs', 1):g}",
            f"lr{_format_lr(training.get('learning_rate', 1e-5))}",
            f"s{training.get('seed', 42)}",
        )
    )


def resolve_output_dir(resolved: dict[str, Any], run_name: str, collision: str | None = None, base_dir=None) -> Path:
    model_path = Path(str(resolved["model"]["name_or_path"]))
    output_config = resolved.get("output") or {}
    root = output_config.get("root")
    model_dir = Path(root) / model_path.name if root else model_path
    layout = output_config.get("layout", "named")
    if layout not in {"named", "direct"}:
        raise ValueError("output.layout must be named or direct")
    if layout == "direct" and not root:
        raise ValueError("output.root is required for direct layout")
    from .paths import local_path
    base = local_path(root, base_dir) if layout == "direct" else local_path(model_dir / "unlearn" / run_name, base_dir)
    policy = collision or str(output_config.get("collision", "error")).lower()
    if policy not in {"error", "retrain", "overwrite"}:
        raise ValueError("output collision must be error, retrain, or overwrite")
    if not base.exists() or policy == "overwrite":
        return base
    if policy == "error":
        raise FileExistsError(f"Output directory already exists: {base}")
    version = 2
    while True:
        candidate = base.with_name(f"{base.name}_v{version}")
        if not candidate.exists():
            return candidate
        version += 1
