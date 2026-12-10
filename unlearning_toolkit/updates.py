"""Parameter-update strategy contracts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Protocol


@dataclass(frozen=True)
class UpdateCapabilities:
    full: bool = True
    lora: bool = True
    native_local: bool = False


DEFAULT_LORA: dict[str, Any] = {
    "rank": 16,
    "alpha": 32,
    "dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


DEFAULT_RMU_LAYERS = (5, 6, 7)


def resolve_rmu_layers(*, layers=None, layer=None, layer_count=None):
    """Selected transformer blocks, in depth order, with zero-based indices."""
    if layers is not None and layer is not None:
        raise ValueError("Specify either RMU layers or the legacy single layer, not both")
    selected = list(layers) if isinstance(layers, (list, tuple)) else ([layer] if layer is not None else list(DEFAULT_RMU_LAYERS))
    if layers is not None and not isinstance(layers, (list, tuple)):
        raise ValueError("RMU layers must be a list of integer indices")
    if not selected or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in selected):
        raise ValueError("RMU layers must be a non-empty list of nonnegative integer indices")
    if selected != sorted(set(selected)):
        raise ValueError("RMU layers must be unique and in increasing depth order")
    if layer_count is not None and selected[-1] >= layer_count:
        raise ValueError(f"RMU layer {selected[-1]} is outside the model layer range [0, {layer_count - 1}]")
    return selected


class UpdateStrategy(Protocol):
    name: str

    def validate(self, method_definition, config: dict[str, Any]) -> None:
        ...

    def prepare(self, model, config: dict[str, Any]):
        ...


class FullUpdate:
    name = "full"

    def validate(self, method_definition, config: dict[str, Any]) -> None:
        del config
        if not method_definition.supports_full:
            raise ValueError(f"Method {method_definition.name!r} does not support full updates")

    def prepare(self, model, config: dict[str, Any]):
        del config
        return model


class LoraUpdate:
    """Wrap a causal LM with a PEFT LoRA adapter.

    The returned model keeps the base weights frozen and the adapter in the
    same module tree, which is what lets a reference/teacher pass reuse the
    base weights via ``model.disable_adapter()`` instead of loading a second
    copy (see :mod:`unlearning_toolkit.runtime.reference`).
    """

    name = "lora"

    def validate(self, method_definition, config: dict[str, Any]) -> None:
        del config
        if not method_definition.supports_lora:
            raise ValueError(f"Method {method_definition.name!r} does not support LoRA")

    def prepare(self, model, config: dict[str, Any]):
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "LoRA updates require the 'peft' package; install unlearning-toolkit[train]"
            ) from exc

        lora = {**DEFAULT_LORA, **dict(config.get("lora") or {})}
        peft_config = LoraConfig(
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=list(lora["target_modules"]),
            bias=str(lora.get("bias", "none")),
            task_type=str(lora.get("task_type", "CAUSAL_LM")),
        )
        return get_peft_model(model, peft_config)


class NativeLocalUpdate:
    name = "native_local"

    def validate(self, method_definition, config: dict[str, Any]) -> None:
        if not method_definition.supports_native_local:
            raise ValueError(
                f"Method {method_definition.name!r} does not support native local updates"
            )
        if config.get("rmu") and config.get("native_local"):
            raise ValueError("Specify only update.rmu or update.native_local")
        local = dict(config.get("rmu") or config.get("native_local") or {})
        resolve_rmu_layers(layers=local.get("layers"), layer=local.get("layer"))
        coefficient = float(local.get("steering_coeff", 1.0))
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("update.rmu.steering_coeff must be finite and nonnegative")

    def prepare(self, model, config: dict[str, Any]):
        local = dict(config.get("rmu") or config.get("native_local") or {})
        config_obj = getattr(model, "config", None)
        layer_count = next((getattr(config_obj, key, None) for key in ("num_hidden_layers", "n_layer", "num_layers") if getattr(config_obj, key, None) is not None), None)
        if layer_count is None:
            raise ValueError("native_local updates require a model layer count")
        layers = resolve_rmu_layers(layers=local.get("layers"), layer=local.get("layer"), layer_count=int(layer_count))
        suffixes = tuple(f".layers.{item}.mlp.down_proj." for item in layers)
        matches = {suffix: False for suffix in suffixes}
        for name, parameter in model.named_parameters():
            matched = [suffix for suffix in suffixes if suffix in f".{name}"]
            enabled = bool(matched)
            parameter.requires_grad_(enabled)
            for suffix in matched:
                matches[suffix] = True
        missing = [suffix for suffix, found in matches.items() if not found]
        if missing:
            raise ValueError(f"RMU target modules {missing!r} did not match model parameters")
        return model


UPDATE_STRATEGIES = {
    "full": FullUpdate,
    "lora": LoraUpdate,
    "native_local": NativeLocalUpdate,
}
