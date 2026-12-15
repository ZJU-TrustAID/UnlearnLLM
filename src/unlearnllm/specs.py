"""Configuration and extension specifications.

These dataclasses contain no framework-specific model or dataset objects.  They
are deliberately serializable so a resolved experiment can be written back to
``training_config.yaml`` before training starts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class LossSpec:
    name: str
    weight: float = 1.0
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectiveSpec:
    forget: tuple[LossSpec, ...] = ()
    retain: tuple[LossSpec, ...] = ()
    regularizers: tuple[LossSpec, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        def encode(items: tuple[LossSpec, ...]) -> list[dict[str, Any]]:
            return [
                {
                    "name": item.name,
                    "weight": item.weight,
                    **({"params": item.params} if item.params else {}),
                }
                for item in items
            ]

        return {
            "forget": encode(self.forget),
            "retain": encode(self.retain),
            "regularizers": encode(self.regularizers),
        }


@dataclass(frozen=True)
class MethodDefinition:
    """A named method entry from the method registry."""

    name: str
    backend: str
    default_objective: ObjectiveSpec
    default_update_mode: str = "full"
    requires_reference: bool = False
    supports_objective_override: bool = True
    supports_full: bool = True
    supports_lora: bool = True
    supports_native_local: bool = False


@dataclass(frozen=True)
class ExperimentSpec:
    """A fully resolved, serializable experiment."""

    raw: dict[str, Any]
    run_name: str
    output_dir: str
    method: MethodDefinition
    objective: ObjectiveSpec

    def as_dict(self) -> dict[str, Any]:
        return self.raw
