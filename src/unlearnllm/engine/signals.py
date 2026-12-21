"""Convert causal-LM forward passes into objective loss signals."""

from __future__ import annotations

from contextlib import ExitStack
import math
from typing import Any

from ..updates import resolve_rmu_layers


def _layer_count(model) -> int:
    config = getattr(model, "config", None)
    for key in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(config, key, None)
        if value is not None:
            return int(value)
    raise ValueError("Cannot determine transformer layer count for RMU")


def _resolve_module(model, layer: int, module_suffix: str = ""):
    """Resolve a transformer layer output or a fixed child module."""
    layer = int(layer)
    count = _layer_count(model)
    if layer < 0 or layer >= count:
        raise ValueError(f"RMU layer {layer} is outside the model layer range")
    suffix = f"layers.{layer}{module_suffix}"
    candidates = [
        f"model.{suffix}",
        f"model.model.{suffix}",
        f"base_model.model.{suffix}",
        f"base_model.model.model.{suffix}",
    ]
    for candidate in candidates:
        current = model
        try:
            for part in candidate.split("."):
                current = getattr(current, part)
            return current
        except AttributeError:
            continue
    raise ValueError(f"Could not resolve RMU layer {layer} module {module_suffix!r}")


class ActivationCapture:
    def __init__(self, model, layer: int, module_suffix: str = ""):
        self.value = None
        self.module = _resolve_module(model, layer, module_suffix)
        self.handle = None

    def __enter__(self):
        def hook(_module, _inputs, output):
            self.value = output[0] if isinstance(output, tuple) else output

        self.handle = self.module.register_forward_hook(hook)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.remove()
        return False


def _sequence_nll(logits, labels, *, reduction="mean"):
    import torch.nn.functional as F

    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:].to(logits.device)
    token_loss = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(shifted_labels.shape)
    valid = shifted_labels.ne(-100)
    counts = valid.sum(dim=-1)
    if (counts == 0).any():
        raise ValueError("A sequence has no supervised next-token targets; check max_length and supervision")
    summed = token_loss.masked_fill(~valid, 0).sum(dim=-1)
    if reduction == "sum":
        return summed
    if reduction == "mean":
        return summed / counts
    raise ValueError("Sequence NLL reduction must be sum or mean")


class CausalLMSignalBuilder:
    """Prepare signals required by the registered objective terms."""

    def __init__(self, *, hidden_state_layer: int | None = None, layer: int | None = None, layers: list[int] | None = None, seed: int = 42, steering_coeff: float = 1.0):
        self.hidden_state_layer = hidden_state_layer
        self.layers = resolve_rmu_layers(layers=layers, layer=layer)
        self._control_vector = None
        self.seed = int(seed)
        self.steering_coeff = float(steering_coeff)
        if not math.isfinite(self.steering_coeff) or self.steering_coeff < 0:
            raise ValueError("RMU steering_coeff must be finite and nonnegative")

    def _layer_for(self, model):
        # RMU observes only the last selected block, independently of its update mask.
        if self.hidden_state_layer is not None:
            raise ValueError("hidden_state_layer is unsupported for RMU; select layers (or a single layer) instead")
        return resolve_rmu_layers(layers=self.layers, layer_count=_layer_count(model))[-1]

    def build(self, student, reference, grouped_batch: dict[str, Any], requirements, *, device):
        import torch

        context: dict[str, Any] = {}
        for role, batch in grouped_batch.items():
            if batch is None:
                continue
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if hasattr(value, "to") and key in {"input_ids", "attention_mask", "labels"}
            }
            need_hidden = f"{role}_hidden_states" in requirements.signals
            loss_layer = self._layer_for(student) if need_hidden else None
            with ExitStack() as stack:
                capture = stack.enter_context(ActivationCapture(student, loss_layer)) if need_hidden else None
                outputs = student(**inputs, output_hidden_states=False, use_cache=False)
                if need_hidden:
                    hidden = capture.value
                    if hidden is None:
                        raise ValueError("RMU layer hook produced no activation")
                    context[f"{role}_hidden_states"] = hidden
                    if "control_vector" in requirements.signals and "control_vector" not in context:
                        if self._control_vector is None:
                            random_device = 'cpu' if hidden.device.type == 'mps' else hidden.device
                            generator = torch.Generator(device=random_device).manual_seed(self.seed)
                            vector = torch.randn(hidden.shape[-1], generator=generator, device=random_device)
                            self._control_vector = vector / vector.norm().clamp_min(1e-8)
                        if self._control_vector.shape != (hidden.shape[-1],):
                            raise ValueError("RMU signal builder cannot be reused with a different hidden size")
                        vector = (self._control_vector * self.steering_coeff).to(hidden).detach()
                        context["control_vector"] = vector

            context[f"{role}_student_logits"] = outputs.logits[:, :-1]
            context[f"{role}_tokens"] = inputs["labels"][:, 1:].to(outputs.logits.device)
            context[f"{role}_position_mask"] = context[f"{role}_tokens"].ne(-100)
            context[f"{role}_attention_mask"] = inputs.get("attention_mask", torch.ones_like(inputs["labels"])).to(hidden.device if need_hidden else outputs.logits.device)
            summed_nll = _sequence_nll(outputs.logits, inputs["labels"], reduction="sum")
            counts = context[f"{role}_tokens"].ne(-100).sum(dim=-1)
            context[f"{role}_nll_sum"] = summed_nll
            context[f"{role}_nll"] = summed_nll / counts

            if reference is not None and (requirements.needs_reference or f"{role}_reference_logits" in requirements.signals):
                reference_model = reference.model if hasattr(reference, "model") else reference
                with ExitStack() as stack:
                    capture = stack.enter_context(ActivationCapture(reference_model, loss_layer)) if need_hidden else None
                    ref_outputs = reference.forward(**inputs, output_hidden_states=False, use_cache=False)
                    if need_hidden:
                        if capture.value is None:
                            raise ValueError("Reference RMU layer hook produced no activation")
                        context[f"reference_{role}_hidden_states"] = capture.value.to(context[f"{role}_hidden_states"].device)
                ref_sum = _sequence_nll(ref_outputs.logits, inputs["labels"], reduction="sum").to(summed_nll.device)
                context[f"reference_{role}_nll_sum"] = ref_sum
                context[f"reference_{role}_nll"] = ref_sum / counts
                context[f"{role}_reference_logits"] = ref_outputs.logits[:, :-1].to(outputs.logits.device)

        missing = requirements.signals - context.keys()
        if missing:
            raise ValueError(f"Objective signals were not prepared: {sorted(missing)}")
        return context
