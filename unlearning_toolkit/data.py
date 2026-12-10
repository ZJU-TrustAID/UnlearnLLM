"""Framework-neutral data contracts.

Benchmark adapters normalize their native rows into these records.  Model
tokenization belongs to a later collator integration and never occurs inside a
benchmark parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol

from .supervision import SupervisionSpec


@dataclass(frozen=True)
class CanonicalExample:
    example_id: str
    role: str  # forget, retain, auxiliary
    task: str  # generation, multiple_choice, classification
    prompt: str
    target: str | None = None
    chosen: str | None = None
    rejected: str | None = None
    choices: tuple[str, ...] = ()
    correct_choice: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    supervision: SupervisionSpec | None = None


@dataclass
class DatasetBundle:
    forget: Iterable[CanonicalExample]
    retain: Iterable[CanonicalExample] | None = None
    auxiliary: Iterable[CanonicalExample] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetAdapter(Protocol):
    name: str

    def load(self, profile) -> DatasetBundle:
        ...


class DataModule(Protocol):
    """A training-facing data provider independent of objective implementation."""

    def train_batches(self):
        ...

    def eval_data(self):
        ...


def default_sampling_mode(retain_loss_names: Iterable[str]) -> str:
    """Resolve the hidden default used by the public YAML interface."""
    return "none" if not tuple(retain_loss_names) else "paired"


def default_sampling_config(retain_loss_names: Iterable[str], seed: int) -> dict[str, Any]:
    names = tuple(retain_loss_names)
    return {
        "mode": default_sampling_mode(names),
        "strategy": "random" if names else None,
        "seed": int(seed),
    }
