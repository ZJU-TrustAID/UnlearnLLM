"""Semantic supervision scopes shared by benchmark adapters and collators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


VALID_SCOPES = {"completion", "full_sequence", "choice", "custom"}


@dataclass(frozen=True)
class SupervisionSpec:
    """Describe which semantic part of an example should receive loss."""

    scope: str = "completion"
    metadata: dict[str, Any] | None = None

    def __post_init__(self):
        if self.scope not in VALID_SCOPES:
            raise ValueError(f"Unknown supervision scope {self.scope!r}; available: {sorted(VALID_SCOPES)}")


class TokenMaskResolver(Protocol):
    """Convert semantic supervision into token-level masks after rendering."""

    def resolve(self, example, rendered, *, role: str) -> Any:
        ...


def resolve_scope(
    benchmark_supervision: dict[str, str] | None,
    role: str,
    loss_params: dict[str, Any] | None = None,
) -> SupervisionSpec:
    """Resolve a loss-specific scope over the benchmark's role default."""
    params = loss_params or {}
    scope = params.get("token_scope")
    if scope is None:
        scope = (benchmark_supervision or {}).get(role, "completion")
    return SupervisionSpec(str(scope), metadata={"role": role})
