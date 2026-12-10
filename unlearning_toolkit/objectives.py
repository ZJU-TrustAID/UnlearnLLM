"""Weighted objective composition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .losses import LossContext, LossRequirements, LossResult, build_loss
from .specs import LossSpec, ObjectiveSpec


@dataclass(frozen=True)
class WeightedLoss:
    term: Any
    weight: float


class CompositeObjective:
    def __init__(
        self,
        *,
        forget: Iterable[WeightedLoss],
        retain: Iterable[WeightedLoss],
        regularizers: Iterable[WeightedLoss],
    ):
        self.forget = tuple(forget)
        self.retain = tuple(retain)
        self.regularizers = tuple(regularizers)

    @property
    def terms(self) -> tuple[WeightedLoss, ...]:
        return self.forget + self.retain + self.regularizers

    @property
    def requirements(self) -> LossRequirements:
        signals: set[str] = set()
        needs_reference = False
        for weighted in self.terms:
            requirements = weighted.term.requirements
            signals.update(requirements.signals)
            needs_reference |= requirements.needs_reference
        return LossRequirements(frozenset(signals), needs_reference)

    def compute(self, context: LossContext) -> LossResult:
        total = None
        metrics: dict[str, float] = {}
        for weighted in self.terms:
            result = weighted.term.compute(context)
            value = result.value * weighted.weight
            total = value if total is None else total + (value.to(total.device) if hasattr(value, "to") and hasattr(total, "device") else value)
            metrics.update(result.metrics)
        if total is None:
            anchor = next(iter(context.values.values()), 0.0)
            total = anchor.sum() * 0.0 if hasattr(anchor, "sum") else 0.0
        return LossResult(total, metrics)


def _build(items: tuple[LossSpec, ...]) -> tuple[WeightedLoss, ...]:
    return tuple(
        WeightedLoss(
            term=build_loss(item.name, {"params": item.params}),
            weight=item.weight,
        )
        for item in items
    )


def build_objective(spec: ObjectiveSpec) -> CompositeObjective:
    return CompositeObjective(
        forget=_build(spec.forget),
        retain=_build(spec.retain),
        regularizers=_build(spec.regularizers),
    )
