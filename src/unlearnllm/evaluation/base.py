"""Common evaluation result and evaluator contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class EvaluationError(RuntimeError):
    """Raised when an evaluation cannot be completed."""


@dataclass
class EvaluationResult:
    benchmark: str
    model_name: str
    role: str
    metrics: dict[str, float | int | str]
    artifacts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, output_dir: str | Path) -> Path:
        import json

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        path = destination / "metrics.json"
        path.write_text(
            json.dumps(
                {
                    "benchmark": self.benchmark,
                    "model_name": self.model_name,
                    "role": self.role,
                    "metrics": self.metrics,
                    "artifacts": self.artifacts,
                    "metadata": self.metadata,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        return path


class RoleEvaluator(ABC):
    benchmark: str
    role: str

    @abstractmethod
    def evaluate(self, model, tokenizer, *, output_dir: str | Path, model_name: str, **kwargs) -> EvaluationResult:
        ...
