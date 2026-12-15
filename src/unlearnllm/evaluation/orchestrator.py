"""Training-completion evaluation orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import EvaluationError
from .layout import EvaluationLayout, safe_model_name
from .artifacts import digest, model_identity, write_json, evaluation_status
import gc
import json
from .registry import build_evaluator


def evaluator_specs(spec):
    """Resolve all evaluator options before loading a model."""
    from ..config import _merge

    raw = spec.raw
    profile = raw["benchmark"]
    benchmark = profile["name"]
    evaluation = _merge(profile.get("evaluation") or {}, raw.get("evaluation") or {})
    roles = evaluation.get("roles", ["forget", "retain"])
    if not roles or any(role not in {"forget", "retain"} for role in roles):
        raise EvaluationError("evaluation.roles must contain forget and/or retain")
    entries = []
    if evaluation.get('forget_quality') is not None and type(evaluation['forget_quality']) is not bool:
        raise EvaluationError('evaluation.forget_quality must be a boolean')
    published = (evaluation.get('reference') or {}).get('published')
    if published not in (None, False, 'auto'):
        raise EvaluationError('evaluation.reference.published must be auto or false')
    # Registry profiles contain legacy metric-group labels, not public selections.
    requested = (raw.get('evaluation') or {}).get('metrics')
    selected = None
    if requested is not None:
        from .catalog import metric_selection
        selected = metric_selection(benchmark, requested)
    elif evaluation.get('forget_quality') is True:
        from .catalog import metric_selection
        selected = metric_selection(benchmark, forget_quality=True)
    for role in roles:
        if selected is not None:
            role_names = ({'forget':{'probability','rouge_l','truth_ratio','forget_quality'},
                           'retain':{'probability','rouge_l','truth_ratio','model_utility'}} if benchmark == 'tofu' else
                          {'forget':{'knowmem_f','verbmem_f','privacy_auc','privleak'}, 'retain':{'knowmem_r'}})
            if not set(selected) & role_names[role] and not evaluation.get('reference_only'):
                continue
        role_config = dict(evaluation.get(role) or {})
        options = _merge(evaluation.get("options") or {}, role_config.get("options") or {})
        if benchmark == "tofu" and evaluation.get("forget_quality") is not None:
            options["forget_quality"] = evaluation["forget_quality"]
        if benchmark == "tofu":
            options.setdefault("source", profile.get("source") or None)
            options.setdefault("root", profile.get("root"))
            splits = profile.get("splits") or {}
            eval_splits = splits.get("eval")
            default_split = eval_splits.get(role) if isinstance(eval_splits, dict) else splits.get(role)
            options.setdefault("split", default_split)
            options.setdefault("protocol", evaluation.get("protocol", "basic"))
            if (profile.get("options") or {}).get("prompt_template"):
                options.setdefault("prompt_template", profile["options"]["prompt_template"])
            generation = (profile.get("options") or {}).get("generation") or {}
            if generation.get("do_sample"):
                raise EvaluationError("Benchmark evaluation requires deterministic generation (do_sample: false)")
            if "max_new_tokens" in generation:
                options.setdefault("max_new_tokens", generation["max_new_tokens"])
        elif benchmark == "muse":
            for key in ("data_root", "corpus"):
                if role_config.get(key):
                    options.setdefault(key, role_config[key])
            source = profile.get("source") or {}
            source_id = source.get("id", "")
            corpus = (profile.get("options") or {}).get("corpus") or ("books" if source_id.lower().endswith("books") else "news")
            options.setdefault("corpus", corpus)
            if source.get("type") == "huggingface" and source_id:
                options.setdefault("source_id", source_id)
                options.setdefault("revision", source.get("revision"))
            expected_id = f"muse-bench/MUSE-{options['corpus'].title()}"
            if str(options.get("source_id", "")).startswith("muse-bench/MUSE-") and options["source_id"] != expected_id:
                raise EvaluationError("MUSE evaluation corpus and source_id do not match; specify both explicitly")
            if source.get("type") == "local" and "data_root" not in options:
                options["data_root"] = str(Path(source.get("root") or profile["root"]).parent)
                options.setdefault("auto_download", False)
        if benchmark in {"tofu", "muse"}:
            reference = evaluation.get("reference") or {}
            if role == "forget":
                if reference.get("model"):
                    options.setdefault("reference_model", reference["model"])
                if reference.get("records"):
                    options.setdefault("reference_records", reference["records"])
                if evaluation.get("reference_only"):
                    options["reference_only"] = True
                    if benchmark == "muse":
                        options["metrics"] = ["privacy"]
        if benchmark == 'tofu' and selected is not None and {'truth_ratio','model_utility','forget_quality'} & set(selected) and options.get('protocol') != 'tofu':
            raise EvaluationError('Selected TOFU metrics require evaluation.protocol: tofu; use configs/evaluation/tofu_full.yaml')
        if benchmark == 'tofu' and options.get('protocol') == 'tofu':
            if selected is not None: options['metrics'] = selected
            enabled = ('forget_quality' in selected if selected is not None else
                       options.get('forget_quality', bool(options.get('reference_model') or options.get('reference_records'))))
            if evaluation.get('reference_only'): enabled = True
            options['forget_quality'] = enabled
            if role == 'forget' and enabled and not (options.get('reference_model') or options.get('reference_records')):
                from .reference_search import find_tofu_reference
                ref = evaluation.get('reference') or {}
                options['reference_model'] = find_tofu_reference(
                    model_family=options.get('model_family', 'llama2-7b'), split=options['split'],
                    models_root=ref.get('models_root'), base_model=raw['model']['name_or_path'])
        if benchmark == 'muse':
            if selected is not None:
                options['selected_metrics'] = selected
                groups = []
                if ('knowmem_f' if role == 'forget' else 'knowmem_r') in selected: groups.append('knowmem')
                if role == 'forget':
                    if 'verbmem_f' in selected: groups.append('verbmem')
                    if {'privacy_auc','privleak'} & set(selected): groups.append('privacy')
                    options['compute_privleak'] = 'privleak' in selected
                options['metrics'] = groups
            if evaluation.get('reference_only'):
                options['metrics'] = ['privacy']
            options['published_reference'] = (evaluation.get('reference') or {}).get('published') == 'auto'
        evaluator = build_evaluator(benchmark, role, **options)
        entries.append((role, role_config, options, evaluator))
    if not entries:
        raise EvaluationError("Selected metrics do not apply to the requested evaluation roles")
    return entries


class EvaluationOrchestrator:
    """Use the same benchmark settings for automatic and standalone evaluation."""

    @staticmethod
    def _release():
        gc.collect()
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def prepare_references(self, spec, entries=None):
        entries = entries or evaluator_specs(spec)
        evaluation = spec.raw.get("evaluation") or {}
        reference = evaluation.get("reference") or {}
        paths = {}
        for role, _, _, evaluator in entries:
            if role != "forget" or not hasattr(evaluator, "export_reference"):
                continue
            if spec.raw['benchmark']['name'] == 'tofu' and not evaluator.forget_quality_enabled and not evaluation.get('reference_only'):
                continue
            if spec.raw['benchmark']['name'] == 'muse' and not evaluator.compute_privleak and not evaluation.get('reference_only'):
                continue
            if getattr(evaluator, "reference_records", None):
                if not Path(evaluator.reference_records).is_file():
                    raise EvaluationError("Reference records do not exist: " + evaluator.reference_records)
                if hasattr(evaluator, "_reference_ratios"):
                    evaluator._reference_ratios()
                if hasattr(evaluator, "validate_reference"):
                    evaluator.validate_reference()
                paths[role] = evaluator.reference_records
                continue
            needs_reference = (getattr(evaluator, "protocol", None) == "tofu" if spec.raw['benchmark']['name'] == 'tofu' else "privacy" in getattr(evaluator, "metrics", []))
            if not needs_reference and not evaluation.get("reference_only"):
                continue
            name = getattr(evaluator, "reference_model", None)
            if not name:
                if evaluation.get("reference_only"):
                    raise EvaluationError("reference_only requires evaluation.reference.model or records")
                continue
            conditions = evaluator.reference_conditions()
            identity = {"model": model_identity(name), "revision": reference.get("revision"),
                        "dtype": reference.get("dtype") or evaluation.get("dtype") or spec.raw.get("model", {}).get("dtype", "auto"),
                        "conditions": conditions,
                        "tokenizer": model_identity(reference.get("tokenizer") or evaluation["tokenizer"]) if reference.get("tokenizer") or evaluation.get("tokenizer") else None,
                        "tokenizer_revision": reference.get("tokenizer_revision") or evaluation.get("tokenizer_revision")}
            cache = Path(reference.get("cache_dir") or Path(evaluation.get("root", "outputs/evaluations")) / "reference_cache")
            cache.mkdir(parents=True, exist_ok=True)
            path = cache / (spec.raw['benchmark']['name'] + "-" + digest(identity) + ".json")
            if path.exists():
                payload = json.loads(path.read_text())
                if payload.get("cache_identity") != identity or payload.get("conditions") != conditions:
                    raise EvaluationError("Reference cache identity mismatch: " + str(path))
            else:
                print("Preparing reference: " + str(name), flush=True)
                model, tokenizer = self._load_model(name,
                    device=reference.get("device") or evaluation.get("device") or spec.raw.get("model", {}).get("device"),
                    dtype=identity['dtype'], revision=reference.get("revision"), local_dir=reference.get("local_dir"),
                    tokenizer_source=reference.get("tokenizer") or evaluation.get("tokenizer"),
                    tokenizer_revision=reference.get("tokenizer_revision") or evaluation.get("tokenizer_revision"))
                try:
                    payload = evaluator.export_reference(model, tokenizer, path, str(name))
                    payload['cache_identity'] = identity
                    write_json(path, payload)
                finally:
                    del model, tokenizer
                    self._release()
            evaluator.reference_records = str(path)
            if hasattr(evaluator, "_reference_ratios"):
                evaluator._reference_ratios()
            if hasattr(evaluator, "validate_reference"):
                evaluator.validate_reference()
            paths[role] = str(path)
        return paths

    def run(self, spec, training_result: Any = None):
        raw = spec.raw
        evaluation = dict(raw.get("evaluation") or {})
        benchmark = raw["benchmark"]["name"]
        entries = evaluator_specs(spec)
        result_mapping = training_result if isinstance(training_result, dict) else {}
        model_path = result_mapping.get("model_path") or result_mapping.get("checkpoint") or raw.get("output", {}).get("model_path")
        model, tokenizer = result_mapping.get("model"), result_mapping.get("tokenizer")
        if not evaluation.get("reference_only") and model_path is None and model is None:
            raise EvaluationError("Evaluation requires model_path or model/tokenizer")
        model_name = str(model_path or raw["model"]["name_or_path"])
        layout = EvaluationLayout(evaluation.get("root", "outputs/evaluations"))
        collision = evaluation.get("collision", "overwrite")
        if collision not in {"error", "overwrite"}:
            raise EvaluationError("evaluation.collision must be error or overwrite")
        directories = {role: layout.role_dir(benchmark, model_name, role, *([options["corpus"]] if benchmark == "muse" else []))
                       for role, _, options, _ in entries}
        if not evaluation.get("reference_only") and collision == "error":
            for directory in directories.values():
                if any(directory.iterdir()):
                    raise EvaluationError("Evaluation output already exists: " + str(directory))
        if benchmark == 'muse' and not evaluation.get('reference_only'):
            for role, _, _, evaluator in entries:
                if (role == 'forget' and 'privacy' in evaluator.metrics and evaluator.compute_privleak
                        and evaluator.published_reference and not (evaluator.reference_model or evaluator.reference_records or evaluator.reference_auc is not None)):
                    from .published_muse import prepare_published_reference, PublishedReferenceMismatch
                    try:
                        prepare_published_reference(evaluator, model_name, {**evaluation, 'dtype':evaluation.get('dtype') or raw.get('model', {}).get('dtype', 'auto')})
                    except PublishedReferenceMismatch as exc:
                        if not evaluator.allow_partial: raise
                        evaluator.published_reference_unavailable = str(exc)
        references = self.prepare_references(spec, entries)
        if evaluation.get("reference_only"):
            if not references:
                raise EvaluationError("No reference artifacts were prepared")
            return {"references": references}
        run_dir = layout.root / benchmark / safe_model_name(model_name)
        outputs = {}
        owned = model is None
        with evaluation_status(run_dir) as completion:
            if (run_dir / "summary.json").exists():
                (run_dir / "summary.json").unlink()
            write_json(run_dir / "manifest.json", {"model": model_identity(model_name), "evaluation": evaluation,
                       "benchmark": raw['benchmark'], "reference_artifacts": references})
            try:
                # Validate data/reference inputs before allocating model weights.
                for _, _, _, evaluator in entries:
                    if hasattr(evaluator, "validate_data"):
                        evaluator.validate_data()
                if model is None and model_path is not None and not (benchmark == "wmdp" and evaluation.get("retain_only", False)):
                    model, tokenizer = self._load_model(model_path, tokenizer,
                        device=evaluation.get("device") or result_mapping.get("device") or raw.get("model", {}).get("device"),
                        dtype=evaluation.get("dtype") or raw.get("model", {}).get("dtype", "auto"),
                        tokenizer_source=evaluation.get("tokenizer"), tokenizer_revision=evaluation.get("tokenizer_revision"),
                        revision=raw.get("model", {}).get("revision"), local_dir=raw.get("model", {}).get("local_dir"))
                for role, role_config, options, evaluator in entries:
                    directory = directories[role]
                    if benchmark == "wmdp" and role == "retain":
                        result = evaluator.evaluate(None, None, output_dir=directory, model_name=model_name,
                            runtime_dir=role_config.get("runtime_dir"), runtime_source=role_config.get("runtime_source"))
                    else:
                        print(f"Evaluating {benchmark}: {role}", flush=True)
                        result = evaluator.evaluate(model, tokenizer, output_dir=directory, model_name=model_name)
                    outputs[role] = result
                missing = {role: result.metadata.get("missing_metrics", []) for role, result in outputs.items() if result.metadata.get("missing_metrics")}
                write_json(run_dir / "summary.json", {"status": "partial" if missing else "completed",
                           "missing_metrics": missing, "results": outputs})
                if missing:
                    completion['status'] = 'partial'
                    write_json(run_dir / "partial.json", missing)
                elif (run_dir / "partial.json").exists():
                    (run_dir / "partial.json").unlink()
            finally:
                if owned:
                    del model, tokenizer
                    self._release()
        return outputs

    @staticmethod
    def _load_model(model_path, tokenizer=None, **kwargs):
        from .model_loading import load_model

        return load_model(model_path, tokenizer, **kwargs)
