"""Training engine protocols.

Model/framework integrations implement this protocol.  The configuration and
objective layers do not import Transformers, PEFT, or PyTorch.
"""

from __future__ import annotations

from typing import Protocol

from .specs import ExperimentSpec


class TrainingEngine(Protocol):
    def fit(self, spec: ExperimentSpec): ...

    def evaluate(self, spec: ExperimentSpec): ...
