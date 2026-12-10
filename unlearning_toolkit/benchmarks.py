"""Benchmark profile loading and adapter protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .registry import BENCHMARKS
from .config_fields import validate_benchmark_fields


@dataclass(frozen=True)
class BenchmarkProfile:
    name: str
    adapter: str
    root: str | None
    splits: dict[str, Any]
    task: str
    evaluation: dict[str, Any]
    options: dict[str, Any]
    supervision: dict[str, str]
    source: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "adapter": self.adapter,
            "root": self.root,
            "source": self.source,
            "splits": self.splits,
            "task": self.task,
            "evaluation": self.evaluation,
            "options": self.options,
            "supervision": self.supervision,
        }


class BenchmarkAdapter(Protocol):
    def build_dataset(self, profile: BenchmarkProfile): ...

    def build_evaluator(self, profile: BenchmarkProfile): ...


def parse_profile(name: str, config: dict[str, Any]) -> BenchmarkProfile:
    if not isinstance(config, dict):
        raise ValueError(f"benchmark profile {name!r} must be a mapping")
    validate_benchmark_fields(config)
    for required in ("adapter", "splits", "task"):
        if required not in config:
            raise ValueError(f"benchmark {name!r} is missing required field {required!r}")
    if not config.get("root") and not config.get("source"):
        raise ValueError(f"benchmark {name!r} needs either root or source")
    return BenchmarkProfile(
        name=name,
        adapter=str(config["adapter"]),
        root=str(config["root"]) if config.get("root") else None,
        source=dict(config.get("source") or {}),
        splits=dict(config["splits"]),
        task=str(config["task"]),
        evaluation=dict(config.get("evaluation") or {}),
        options=dict(config.get("options") or {}),
        supervision=dict(
            config.get("supervision")
            or {"forget": "completion", "retain": "completion", "auxiliary": "completion"}
        ),
    )
