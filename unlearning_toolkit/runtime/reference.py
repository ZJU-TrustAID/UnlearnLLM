"""Reference (teacher) model management.

Methods such as NPO, SimPO-style DPO or KL regularization need the outputs of
a frozen reference model.  For a **LoRA** update the teacher is the *initial
model without the adapter*, and PEFT keeps the adapter in the same module tree
as the base weights.  The teacher can therefore be obtained by disabling the
adapter for the duration of one forward pass::

    with model.disable_adapter():
        teacher_logits = model(input_ids).logits

That means only **one** copy of the base model is ever loaded for LoRA runs.
A full fine-tune has no adapter to disable, so ``initial_model`` falls back to
a frozen deep copy and does need the extra memory; ``path`` loads a separate
checkpoint instead.

Shared-base teacher passes temporarily use eval mode and restore the student's
training mode afterwards, so base-model dropout does not randomize reference
signals.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator

REFERENCE_MODES = ("none", "initial_model", "path")


class ReferenceModelError(ValueError):
    """Raised when a reference model cannot be built from the experiment."""


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Reference forward passes require PyTorch") from exc
    return torch


def _freeze(model) -> Any:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model


def _load_pretrained(path: str) -> Any:
    try:
        from transformers import AutoModelForCausalLM
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Loading a reference checkpoint requires transformers") from exc
    return _freeze(AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto"))


@dataclass(eq=False)
class ReferenceModel:
    """Handle describing where teacher outputs come from.

    ``shared=True`` means ``model`` is the student itself and must only be used
    inside :meth:`teacher`, where the adapter is disabled.
    """

    model: Any | None = None
    mode: str = "none"
    shared: bool = False

    @property
    def enabled(self) -> bool:
        return self.model is not None

    def describe(self) -> str:
        if not self.enabled:
            return "none"
        return "shared_base" if self.shared else self.mode

    @classmethod
    def from_spec(cls, student, spec, *, loader: Callable[[str], Any] | None = None):
        """Build a reference handle for a resolved spec (or a raw mapping)."""
        raw = getattr(spec, "raw", spec)
        if not isinstance(raw, dict):
            raise TypeError("spec must be an ExperimentSpec or a mapping")

        update = raw.get("update") or {}
        update_mode = str(update.get("mode", "full")).strip().lower()
        method = raw.get("method") or {}
        requires_reference = bool(method.get("requires_reference"))
        method_name = str(method.get("name", "<unknown>"))

        model_config = raw.get("model") or {}
        reference = dict(model_config.get("reference") or {})
        default_mode = "initial_model" if requires_reference else "none"
        mode = str(reference.get("mode", default_mode)).strip().lower()

        if mode not in REFERENCE_MODES:
            raise ReferenceModelError(
                f"Unknown model.reference.mode {mode!r}; available: {', '.join(REFERENCE_MODES)}"
            )
        if mode == "none":
            if requires_reference:
                raise ReferenceModelError(
                    f"Method {method_name!r} requires a reference model; "
                    "set model.reference.mode to 'initial_model' or 'path'"
                )
            return cls()

        if mode == "path":
            path = reference.get("path")
            if not path:
                raise ReferenceModelError(
                    "model.reference.path is required when model.reference.mode is 'path'"
                )
            build = loader or _load_pretrained
            model = _freeze(build(str(path)))
            if student is not None:
                model.to(next(student.parameters()).device)
            return cls(model=model, mode="path", shared=False)

        # mode == "initial_model"
        if update_mode == "lora":
            if student is None or not hasattr(student, "disable_adapter"):
                raise ReferenceModelError(
                    "Sharing the base model for LoRA requires a PEFT model; "
                    "call LoraUpdate.prepare(model, config) first"
                )
            return cls(model=student, mode="initial_model", shared=True)

        if update_mode in {"full", "native_local"}:
            if student is None:
                raise ReferenceModelError("A student model is required to copy the initial model")
            import copy

            placement = getattr(student, "hf_device_map", None)
            if placement and len(set(map(str, placement.values()))) > 1:
                # Accelerate hooks close over their model: load an independent
                # teacher with the same map instead of copying bound hooks.
                from transformers import AutoModelForCausalLM
                from ..model_paths import resolve_model_path
                path = resolve_model_path(
                    model_config["name_or_path"], model_config.get("revision"),
                    source=model_config.get("source"), local_dir=model_config.get("local_dir"))
                teacher = AutoModelForCausalLM.from_pretrained(
                    path, revision=model_config.get("revision"),
                    torch_dtype=model_config.get("dtype", "auto"), device_map=placement,
                )
                return cls(model=_freeze(teacher), mode="initial_model", shared=False)
            return cls(model=_freeze(copy.deepcopy(student)), mode="initial_model", shared=False)

        raise ReferenceModelError(
            f"model.reference.mode 'initial_model' does not support update mode {update_mode!r}"
        )

    @contextmanager
    def teacher(self) -> Iterator[Any]:
        """Yield the teacher model in no-grad mode, adapter disabled if shared."""
        if self.model is None:
            raise ReferenceModelError("No reference model is configured for this experiment")
        torch = _torch()
        if self.shared:
            was_training = self.model.training
            self.model.eval()
            try:
                with torch.no_grad(), self.model.disable_adapter():
                    yield self.model
            finally:
                self.model.train(was_training)
            return

        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        try:
            with torch.no_grad():
                yield self.model
        finally:
            self.model.train(was_training)

    def forward(self, *args, **kwargs):
        """Forward through the teacher, sharing the base model for LoRA runs."""
        with self.teacher() as teacher:
            return teacher(*args, **kwargs)
