"""Model-free preflight checks for the default training and evaluation pipeline."""

from pathlib import Path
import json


def validate_experiment(spec, *, check_data=True, evaluation_only=False):
    from .adapters import load_experiment_data
    from .evaluation.orchestrator import evaluator_specs
    from .objectives import build_objective

    raw = spec.raw
    report = {"benchmark": raw["benchmark"]["name"], "method": spec.method.name, "valid": True}
    if not evaluation_only:
        signals = build_objective(spec.objective).requirements.signals
        if "retain_preferred_nll" in signals:
            raise ValueError("AP requires a custom data/signal provider; the default training engine does not support it")
        if spec.method.name in {"idk", "dpo"}:
            method = raw["method"]
            training = raw.get("training") or {}
            path = ((method.get("refusal") or {}).get("path") or (training.get("idk") or {}).get("refusal_path")) if spec.method.name == "idk" else (((method.get("preference") or {}).get("chosen") or {}).get("path") or (training.get("dpo") or {}).get("chosen_path"))
            if not path:
                raise ValueError(f"{spec.method.name.upper()} requires a refusal/chosen path")
            with Path(path).open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            if not rows or any(not isinstance(row.get("response", row.get("answer")), str) or not row.get("response", row.get("answer")).strip() for row in rows):
                raise ValueError("Refusal/chosen data must contain non-empty response or answer strings")
        if check_data:
            bundle = load_experiment_data(spec)
            counts = {}
            for role in ("forget", "retain"):
                data = getattr(bundle, role)
                if data is None:
                    continue
                count = 0
                for example in data:
                    count += 1
                    if role == "forget" and spec.method.name in {"idk", "dpo"} and example.target is None:
                        raise ValueError(f"{spec.method.name.upper()} requires question/answer forget examples")
                if not count:
                    raise ValueError(f"The {role} dataset is empty")
                counts[role] = count
            report["training_examples"] = counts
    evaluation = raw.get("evaluation") or {}
    if evaluation_only or (evaluation.get("enabled") and evaluation.get("after_training")):
        entries = evaluator_specs(spec)
        report["evaluation_roles"] = [role for role, *_ in entries]
        if check_data:
            for _, _, _, evaluator in entries:
                if hasattr(evaluator, "validate_data"):
                    evaluator.validate_data()
    return report
