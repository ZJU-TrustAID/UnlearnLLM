"""Loss extension protocol and built-in loss metadata.

The compute methods use lazy PyTorch imports.  This keeps config resolution and
plugin discovery usable in environments that do not install PyTorch, while
training integrations can provide the actual tensors at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .registry import LOSSES, register_loss


@dataclass(frozen=True)
class LossRequirements:
    signals: frozenset[str] = frozenset()
    needs_reference: bool = False


@dataclass
class LossContext:
    values: dict[str, Any] = field(default_factory=dict)

    def require(self, name: str) -> Any:
        value = self.values.get(name)
        if value is None:
            raise ValueError(f"Loss requires signal {name!r}, but it was not prepared")
        return value


@dataclass(frozen=True)
class LossResult:
    value: Any
    metrics: dict[str, float] = field(default_factory=dict)


class LossTerm(Protocol):
    name: str
    scope: str
    requirements: LossRequirements

    def compute(self, context: LossContext) -> LossResult:
        ...


def _torch_modules():
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:  # pragma: no cover - exercised by integration envs
        raise RuntimeError("Runtime loss computation requires PyTorch") from exc
    return torch, functional


def _cross_entropy(logits, tokens):
    _, functional = _torch_modules()
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    tokens = tokens.reshape(-1)
    valid = tokens.ne(-100)
    if not valid.any():
        raise ValueError("Loss batch contains no valid target tokens")
    return functional.cross_entropy(logits.float()[valid], tokens[valid])


def _activation_mse(current, target, mask=None):
    _, functional = _torch_modules()
    if mask is None:
        return functional.mse_loss(current, target)
    mask = mask.bool().unsqueeze(-1)
    if current.ndim == 4:
        mask = mask.unsqueeze(0)
    mask = mask.expand_as(current)
    if not mask.any():
        raise ValueError("Activation loss batch contains only padding")
    return functional.mse_loss(current[mask].float(), target[mask].float())


class _NoOpLoss:
    name = "none"
    scope = "any"
    requirements = LossRequirements()

    def compute(self, context: LossContext) -> LossResult:
        anchor = next(iter(context.values.values()), 0.0)
        if hasattr(anchor, "sum"):
            return LossResult(value=anchor.sum() * 0.0)
        return LossResult(value=0.0)


class _BuiltinLoss:
    def __init__(self, name: str, scope: str, requirements: LossRequirements, params=None):
        self.name = name
        self.scope = scope
        self.requirements = requirements
        self.params = dict(params or {})

    def compute(self, context: LossContext) -> LossResult:
        if self.name == "ga":
            value = context.values.get("forget_ce")
            if value is None:
                value = _cross_entropy(
                    context.require("forget_student_logits"), context.require("forget_tokens")
                )
            value = -value
            return LossResult(value, {"forget/ga": float(value.detach().item())})

        if self.name == "npo":
            _, functional = _torch_modules()
            beta = float(self.params.get("beta", 0.1))
            if beta <= 0:
                raise ValueError("NPO beta must be positive")
            current = context.require("forget_nll_sum")
            reference = context.require("reference_forget_nll_sum")
            value = -functional.logsigmoid(beta * (current - reference)).mean() * (2.0 / beta)
            return LossResult(value, {"forget/npo": float(value.detach().item())})

        if self.name == "simnpo":
            _, functional = _torch_modules()
            beta = float(self.params.get("beta", 0.1))
            gamma = float(self.params.get("gamma", 0.0))
            if beta <= 0:
                raise ValueError("SimNPO beta must be positive")
            nll = context.require("forget_nll")
            value = -functional.logsigmoid(beta * (nll - gamma)).mean() * (2.0 / beta)
            return LossResult(value, {"forget/simnpo": float(value.detach().item())})

        if self.name == "me":
            torch, functional = _torch_modules()
            logits = context.require("forget_student_logits")
            mask = context.require("forget_position_mask").bool()
            logits = logits.reshape(-1, logits.shape[-1])
            mask = mask.reshape(-1)
            if not mask.any():
                raise ValueError("ME batch contains no selected forget positions")
            log_probs = functional.log_softmax(logits.float()[mask], dim=-1)
            vocab = log_probs.shape[-1]
            uniform = torch.full_like(log_probs, 1.0 / vocab)
            value = functional.kl_div(log_probs, uniform, reduction="batchmean")
            return LossResult(value, {"forget/me": float(value.detach().item())})

        if self.name == "dpo":
            _, functional = _torch_modules()
            beta = float(self.params.get("beta", 0.1))
            if beta <= 0:
                raise ValueError("DPO beta must be positive")
            # Answer-token sums give sequence log-probabilities. Only average
            # over preference pairs; no additional 2/beta scaling for DPO.
            current = -context.require("preferred_nll_sum") + context.require("forget_nll_sum")
            reference = -context.require("reference_preferred_nll_sum") + context.require("reference_forget_nll_sum")
            value = -functional.logsigmoid(beta * (current - reference)).mean()
            return LossResult(value, {"forget/dpo": float(value.detach().item())})

        if self.name == "idk":
            value = _cross_entropy(
                context.require("preferred_student_logits"), context.require("preferred_tokens")
            )
            return LossResult(value, {"forget/idk": float(value.detach().item())})

        if self.name == "ce":
            value = _cross_entropy(
                context.require("retain_student_logits"), context.require("retain_tokens")
            )
            return LossResult(value, {"retain/ce": float(value.detach().item())})

        if self.name == "kl":
            _, functional = _torch_modules()
            temperature = float(self.params.get("temperature", 1.0))
            if temperature <= 0:
                raise ValueError("KL temperature must be positive")
            student = context.require("retain_student_logits").float() / temperature
            reference = context.require("retain_reference_logits").float() / temperature
            mask = context.values.get("retain_position_mask")
            if mask is not None:
                student, reference = student[mask], reference[mask]
            value = functional.kl_div(
                functional.log_softmax(student, dim=-1),
                functional.log_softmax(reference, dim=-1),
                reduction="batchmean",
                log_target=True,
            ) * temperature**2
            return LossResult(value, {"retain/kl": float(value.detach().item())})

        if self.name == "ap":
            _, functional = _torch_modules()
            beta = float(self.params.get("beta", 0.1))
            if beta <= 0:
                raise ValueError("AP beta must be positive")
            retain = context.require("retain_nll")
            preferred = context.require("retain_preferred_nll")
            value = -functional.logsigmoid(beta * (preferred - retain)).mean() / beta
            return LossResult(value, {"retain/ap": float(value.detach().item())})

        if self.name == "rmu_steering":
            torch, functional = _torch_modules()
            activations = context.require("forget_hidden_states")
            control = context.require("control_vector").to(activations)
            if activations.ndim == 4 and control.ndim == 2:
                control = control[:, None, None, :]
            elif activations.ndim == 3 and control.ndim == 1:
                control = control[None, None, :]
            target = control.expand_as(activations)
            value = _activation_mse(activations, target, context.values.get("forget_attention_mask"))
            return LossResult(value, {"forget/rmu_steering": float(value.detach().item())})

        if self.name == "activation_mse":
            _, functional = _torch_modules()
            value = _activation_mse(
                context.require("retain_hidden_states"),
                context.require("reference_retain_hidden_states").detach(),
                context.values.get("retain_attention_mask"),
            )
            return LossResult(value, {"retain/activation_mse": float(value.detach().item())})

        raise NotImplementedError(f"No runtime implementation is registered for loss {self.name!r}")


def _metadata_factory(name: str, scope: str, requirements: LossRequirements):
    def factory(config: dict[str, Any] | None = None):
        return _BuiltinLoss(name, scope, requirements, (config or {}).get("params"))

    return factory


_BUILTIN_LOSS_REQUIREMENTS = {
    "ga": LossRequirements(frozenset({"forget_student_logits", "forget_tokens"})),
    "npo": LossRequirements(
        frozenset({"forget_nll_sum", "reference_forget_nll_sum"}), needs_reference=True
    ),
    "simnpo": LossRequirements(frozenset({"forget_nll"})),
    "me": LossRequirements(frozenset({"forget_student_logits", "forget_position_mask"})),
    "dpo": LossRequirements(
        frozenset({"forget_nll_sum", "preferred_nll_sum", "reference_forget_nll_sum", "reference_preferred_nll_sum"}),
        needs_reference=True,
    ),
    "idk": LossRequirements(frozenset({"preferred_student_logits", "preferred_tokens"})),
    "ce": LossRequirements(frozenset({"retain_student_logits", "retain_tokens"})),
    "kl": LossRequirements(
        frozenset({"retain_student_logits", "retain_reference_logits"}), needs_reference=True
    ),
    "ap": LossRequirements(
        frozenset({"retain_nll", "retain_preferred_nll"})
    ),
    "rmu_steering": LossRequirements(frozenset({"forget_hidden_states", "control_vector"})),
    "activation_mse": LossRequirements(
        frozenset({"retain_hidden_states", "reference_retain_hidden_states"}),
        needs_reference=True,
    ),
}

for _name, _requirements in _BUILTIN_LOSS_REQUIREMENTS.items():
    _scope = "forget" if _name in {"ga", "npo", "simnpo", "me", "dpo", "idk", "rmu_steering"} else "retain"
    register_loss(_name, _metadata_factory(_name, _scope, _requirements))
register_loss("none", lambda config=None: _NoOpLoss())


def build_loss(name: str, config: dict[str, Any] | None = None):
    factory = LOSSES.get(name)
    return factory(config or {}) if callable(factory) else factory

# Public model-free configuration objects; runtime loss computation is unchanged.
from .loss_configs import (GALossConfig, NPOLossConfig, SimNPOLossConfig, MELossConfig,
    DPOLossConfig, IDKLossConfig, RMULossConfig, CELossConfig, KLLossConfig)
