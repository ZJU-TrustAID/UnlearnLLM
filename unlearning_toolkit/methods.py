"""Built-in method definitions and method/objective resolution."""

from __future__ import annotations

import copy
from typing import Any

from .registry import METHODS, register_method
from .specs import LossSpec, MethodDefinition, ObjectiveSpec


def _loss(name: str, weight: float = 1.0, **params: Any) -> LossSpec:
    return LossSpec(name=name, weight=weight, params=params)


def _objective(forget=(), retain=(), regularizers=()) -> ObjectiveSpec:
    return ObjectiveSpec(tuple(forget), tuple(retain), tuple(regularizers))


def _register_builtins() -> None:
    definitions = [
        MethodDefinition(
            "ga",
            "supervised_lm",
            _objective((_loss("ga"),), (_loss("ce"),)),
            default_update_mode="lora",
        ),
        MethodDefinition(
            "npo",
            "supervised_lm",
            _objective((_loss("npo", beta=0.1),), (_loss("ce"),)),
            default_update_mode="lora",
            requires_reference=True,
        ),
        MethodDefinition(
            "simnpo",
            "supervised_lm",
            _objective((_loss("simnpo", beta=0.1, gamma=0.0),), (_loss("ce"),)),
            default_update_mode="lora",
        ),
        MethodDefinition(
            "me",
            "supervised_lm",
            _objective((_loss("me"),), (_loss("ce"),)),
            default_update_mode="lora",
        ),
        MethodDefinition(
            "dpo",
            "supervised_lm",
            _objective((_loss("dpo", beta=0.1),), (_loss("ce"),)),
            default_update_mode="lora",
            requires_reference=True,
        ),
        MethodDefinition(
            "idk",
            "supervised_lm",
            _objective((_loss("idk"),), (_loss("ce"),)),
            default_update_mode="lora",
        ),
        MethodDefinition(
            "supervised_lm",
            "supervised_lm",
            _objective(),
            default_update_mode="lora",
        ),
        MethodDefinition(
            "rmu",
            "activation_edit",
            _objective((_loss("rmu_steering"),), (_loss("activation_mse"),)),
            default_update_mode="native_local",
            requires_reference=True,
            supports_lora=False,
            supports_native_local=True,
        ),
    ]
    for definition in definitions:
        register_method(definition.name, definition)


_register_builtins()


def _parse_loss_items(value: Any, scope: str) -> tuple[LossSpec, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        if value.lower() == "none":
            return ()
        raise ValueError(f"{scope} objective must be a list or 'none'")
    if not isinstance(value, list):
        raise ValueError(f"method.objective.{scope} must be a list or 'none'")
    if any(not isinstance(item, dict) for item in value):
        raise ValueError(f"method.objective.{scope} entries must be mappings")
    if any(str(item.get("name", "")).lower() == "none" for item in value) and len(value) != 1:
        raise ValueError(f"{scope}: 'none' cannot be combined with another loss")
    return tuple(
        LossSpec(
            name=str(item["name"]).lower(),
            weight=float(item.get("weight", 1.0)),
            params=dict(item.get("params") or {}),
        )
        for item in value
    )


def objective_from_mapping(value: dict[str, Any]) -> ObjectiveSpec:
    return ObjectiveSpec(
        forget=_parse_loss_items(value.get("forget"), "forget"),
        retain=_parse_loss_items(value.get("retain"), "retain"),
        regularizers=_parse_loss_items(value.get("regularizers"), "regularizers"),
    )


def objective_to_mapping(objective: ObjectiveSpec) -> dict[str, Any]:
    return objective.as_dict()


def resolve_method(method_config: dict[str, Any]) -> tuple[MethodDefinition, ObjectiveSpec]:
    if not isinstance(method_config, dict):
        raise ValueError("method must be a mapping with a name")
    name = str(method_config.get("name", "")).strip().lower()
    if not name:
        raise ValueError("method.name is required")
    definition = METHODS.get(name)
    if not definition.supports_objective_override and method_config.get("objective") is not None:
        raise ValueError(f"Method {name!r} does not support objective overrides")

    objective = copy.deepcopy(definition.default_objective)
    override = method_config.get("objective")
    if override is not None:
        if not isinstance(override, dict):
            raise ValueError("method.objective must be a mapping")
        values = objective.as_dict()
        for scope in ("forget", "retain", "regularizers"):
            if scope in override:
                values[scope] = override[scope]
        objective = objective_from_mapping(values)
    return definition, objective
