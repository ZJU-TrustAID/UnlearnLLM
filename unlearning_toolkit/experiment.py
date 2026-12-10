"""High-level YAML and Python experiment facade."""

from __future__ import annotations

from .lang import tr

from pathlib import Path
import shutil
import json
from dataclasses import asdict, is_dataclass
from typing import Any

from .config import load_experiment, resolve_experiment
from .specs import ExperimentSpec


class Experiment:
    def __init__(self, spec: ExperimentSpec, *, engine=None, evaluator=None):
        self.spec = spec
        self.engine = engine
        self.evaluator = evaluator

    @classmethod
    def from_yaml(cls, path: str | Path, *, collision: str | None = None, engine=None, evaluator=None):
        return cls(load_experiment(path, collision=collision), engine=engine, evaluator=evaluator)

    @classmethod
    def from_config(cls, config: dict[str, Any], *, collision: str | None = None, engine=None, evaluator=None):
        return cls(resolve_experiment(config, collision=collision), engine=engine, evaluator=evaluator)

    def validate(self) -> ExperimentSpec:
        return self.spec

    def save_config(self, path: str | Path | None = None) -> Path:
        import yaml

        destination = Path(path or Path(self.spec.output_dir) / "training_config.yaml")
        destination.parent.mkdir(parents=True, exist_ok=True)
        from .paths import config_paths
        with destination.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config_paths(self.spec.raw, destination.parent, portable=True), handle, sort_keys=False)
        return destination

    def prepare_output(self) -> Path:
        """Prepare the run directory according to its collision policy.

        ``overwrite`` deliberately replaces every file in the selected run
        directory, including model files, checkpoints, configuration, and
        logs.  ``retrain`` is resolved to a new ``_vN`` directory before this
        method is called.
        """
        output_dir = Path(self.spec.output_dir)
        policy = str(self.spec.raw.get("output", {}).get("collision", "error"))
        if policy == "overwrite" and output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.save_config(output_dir / "training_config.yaml")
        return output_dir

    def fit(self):
        if self.engine is None:
            raise RuntimeError("No training engine was supplied; use Experiment(..., engine=...)")
        from .progress import phase
        with phase("msg.validating.training.data", self.spec.raw["benchmark"]["name"].upper()):
            if hasattr(self.engine, "validate"):
                self.engine.validate(self.spec)
        self.prepare_output()
        self._save_result("status.json", {"training": "running", "evaluation": "pending"})
        try:
            training_result = self.engine.fit(self.spec)
        except Exception as exc:
            self._save_result("status.json", {"training": "failed", "evaluation": "not_run", "error": str(exc)})
            raise
        self._save_result("training_result.json", training_result)
        if isinstance(training_result, dict) and training_result.get('model_path'):
            from .evaluation.config_export import save_evaluation_config
            save_evaluation_config(self.spec, training_result['model_path'])
        evaluation = self.spec.raw.get("evaluation") or {}
        if evaluation.get("enabled") and evaluation.get("after_training"):
            evaluator = self.evaluator
            if evaluator is None:
                from .evaluation import EvaluationOrchestrator

                evaluator = EvaluationOrchestrator()
            self._save_result("status.json", {"training": "succeeded", "evaluation": "running"})
            try:
                evaluation_result = evaluator.run(self.spec, training_result)
            except Exception as exc:
                self._save_result("status.json", {"training": "succeeded", "evaluation": "failed", "error": str(exc)})
                raise
            self._save_result("evaluation_result.json", evaluation_result)
            self._save_result("status.json", {"training": "succeeded", "evaluation": "succeeded"})
            return {"training": training_result, "evaluation": evaluation_result}
        self._save_result("status.json", {"training": "succeeded", "evaluation": "disabled"})
        return training_result

    def _save_result(self, filename, value):
        destination = Path(self.spec.output_dir) / filename
        destination.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                         default=lambda item: asdict(item) if is_dataclass(item) else str(item)) + "\n", encoding="utf-8")

    def evaluate(self, model_path=None):
        if model_path is not None:
            from .evaluation import EvaluationOrchestrator

            return (self.evaluator or EvaluationOrchestrator()).run(self.spec, {"model_path": str(model_path)})
        if self.engine is None or not hasattr(self.engine, "evaluate"):
            raise RuntimeError("The configured engine does not provide evaluation")
        return self.engine.evaluate(self.spec)
