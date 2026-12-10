"""Stable output layout for benchmark evaluation results."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return value.strip("-.") or "model"


def safe_model_name(model_name: str) -> str:
    """Convert a local path or Hub ID into a stable, safe directory name."""
    raw = str(model_name).rstrip("/")
    parts = [part for part in raw.split("/") if part]
    if len(parts) > 1:
        return _slug("--".join(parts[-2:]))
    return _slug(parts[-1] if parts else raw)


class EvaluationLayout:
    def __init__(self, root: str | Path = "outputs/evaluations"):
        self.root = Path(root)

    def role_dir(self, benchmark: str, model_name: str, role: str, *parts: str) -> Path:
        if role not in {"forget", "retain"}:
            raise ValueError("evaluation role must be 'forget' or 'retain'")
        path = self.root / _slug(benchmark) / safe_model_name(model_name) / role
        for part in parts:
            path /= _slug(part)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_manifest(self, directory: str | Path, values: dict[str, Any]) -> Path:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        manifest = path / "manifest.json"
        manifest.write_text(
            json.dumps(values, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        return manifest
