"""Runtime components that actually move tensors (optional PyTorch extras).

Nothing here is imported eagerly by :mod:`unlearning_toolkit` beyond light
protocol/handle modules, so configuration-only environments stay usable.
"""

from .reference import REFERENCE_MODES, ReferenceModel, ReferenceModelError

__all__ = ["REFERENCE_MODES", "ReferenceModel", "ReferenceModelError"]
