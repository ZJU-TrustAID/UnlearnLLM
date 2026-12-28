"""Composable machine-unlearning toolkit.

The public API intentionally stays small.  YAML experiments and programmatic
experiments are both normalized into the same :class:`ExperimentSpec`.
"""

from .config import load_experiment, load_yaml, resolve_experiment
from .adapters import (
    ADAPTERS,
    MuseAdapter,
    TofuAdapter,
    WmdpAdapter,
    build_training_adapter,
    load_experiment_data,
    load_training_data,
)
from .collators import MuseCollator, PreferenceCollator, QACollator, TextCollator, build_collator
from .data import CanonicalExample, DataModule, DatasetAdapter, DatasetBundle
from .data_sources import DatasetSource, HuggingFaceSource, LocalFileSource, SourceConfig
from .experiment import Experiment
from .evaluation import (
    EvaluationLayout,
    EvaluationOrchestrator,
    EvaluationResult,
    MuseForgetEvaluator,
    MuseRetainEvaluator,
    TofuForgetEvaluator,
    TofuRetainEvaluator,
    WmdpForgetEvaluator,
    WmdpRetainEvaluator,
)
from .engine import HuggingFaceModelFactory, TorchTrainingEngine
from .losses import LossContext, LossRequirements, LossResult, LossTerm, register_loss
from .objectives import CompositeObjective, build_objective
from .registry import (
    BENCHMARKS,
    LOSSES,
    METHODS,
    Registry,
    register_benchmark,
    register_method,
)
from .runtime.reference import ReferenceModel, ReferenceModelError
from .specs import ExperimentSpec, LossSpec, MethodDefinition, ObjectiveSpec
from .supervision import SupervisionSpec, TokenMaskResolver, resolve_scope
from .updates import FullUpdate, LoraUpdate, NativeLocalUpdate, UpdateStrategy

__all__ = [
    "BENCHMARKS",
    "ADAPTERS",
    "CanonicalExample",
    "DatasetSource",
    "CompositeObjective",
    "DataModule",
    "DatasetAdapter",
    "DatasetBundle",
    "HuggingFaceSource",
    "FullUpdate",
    "LoraUpdate",
    "LOSSES",
    "METHODS",
    "Experiment",
    "ExperimentSpec",
    "EvaluationLayout",
    "EvaluationOrchestrator",
    "EvaluationResult",
    "HuggingFaceModelFactory",
    "TorchTrainingEngine",
    "MuseForgetEvaluator",
    "MuseRetainEvaluator",
    "TofuForgetEvaluator",
    "TofuRetainEvaluator",
    "LossContext",
    "LossRequirements",
    "LossResult",
    "LossSpec",
    "LossTerm",
    "LocalFileSource",
    "MuseAdapter",
    "MethodDefinition",
    "ObjectiveSpec",
    "NativeLocalUpdate",
    "ReferenceModel",
    "ReferenceModelError",
    "Registry",
    "load_experiment",
    "load_experiment_data",
    "load_yaml",
    "register_benchmark",
    "register_loss",
    "register_method",
    "resolve_experiment",
    "UpdateStrategy",
    "SupervisionSpec",
    "SourceConfig",
    "TextCollator",
    "TofuAdapter",
    "WmdpAdapter",
    "WmdpForgetEvaluator",
    "WmdpRetainEvaluator",
    "QACollator",
    "PreferenceCollator",
    "MuseCollator",
    "build_training_adapter",
    "load_training_data",
    "TokenMaskResolver",
    "build_objective",
    "build_collator",
    "resolve_scope",
]

__version__ = "1.0.0"

from .yaml_config import Config
from .unlearner import Unlearner, TrainingResult, TrainingCancelled
__all__ += ["Config", "Unlearner", "TrainingResult", "TrainingCancelled"]
