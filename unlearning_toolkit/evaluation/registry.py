"""Factory for benchmark/role evaluator instances."""

from __future__ import annotations

from .base import EvaluationError
from .muse import MuseForgetEvaluator, MuseRetainEvaluator
from .tofu import TofuForgetEvaluator, TofuRetainEvaluator
from .wmdp import WmdpForgetEvaluator, WmdpRetainEvaluator


def build_evaluator(benchmark: str, role: str, **kwargs):
    key = (str(benchmark).lower(), str(role).lower())
    factories = {
        ("tofu", "forget"): TofuForgetEvaluator,
        ("tofu", "retain"): TofuRetainEvaluator,
        ("wmdp", "forget"): WmdpForgetEvaluator,
        ("wmdp", "retain"): WmdpRetainEvaluator,
        ("muse", "forget"): MuseForgetEvaluator,
        ("muse", "retain"): MuseRetainEvaluator,
    }
    try:
        return factories[key](**kwargs)
    except KeyError as exc:
        raise EvaluationError(f"No evaluator registered for benchmark={benchmark!r}, role={role!r}") from exc
