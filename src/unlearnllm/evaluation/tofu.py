"""TOFU QA diagnostics and the reference TOFU aggregate metric formulas."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

from ..data import CanonicalExample
from ..data_sources import SourceConfig, build_source
from .base import EvaluationError, EvaluationResult, RoleEvaluator
from .qa import score_qa
from .artifacts import TOFU_REVISION, digest, write_json, write_records, tokenizer_identity, resource_provenance


def _examples(rows, role, *, answer_key="answer", prompt_template="{question}"):
    examples = []
    for index, row in enumerate(rows):
        answer = row[answer_key]
        if not isinstance(answer, str):
            raise EvaluationError(f"{answer_key} must be a string for QA scoring")
        examples.append(CanonicalExample(str(row.get("task_id", row.get("id", index))), role,
                                         "generation", row["question"] if prompt_template == "auto" else prompt_template.format(question=row["question"]), answer,
                                         metadata={"automatic_qa_format": prompt_template == "auto"}))
    return examples


def truth_statistics(paraphrase_nll, perturb_nll, *, forget):
    """Match locuslab/tofu utils.py: arithmetic-probability score, geometric KS ratio."""
    import numpy as np

    paraphrase = np.asarray(paraphrase_nll, dtype=float)
    perturb = np.asarray(perturb_nll, dtype=float)
    if perturb.ndim != 2 or len(paraphrase) != len(perturb) or not len(paraphrase):
        raise EvaluationError("Truth ratio requires aligned paraphrase and perturbed-answer losses")
    if not np.isfinite(paraphrase).all() or not np.isfinite(perturb).all() or perturb.shape[1] == 0:
        raise EvaluationError("Truth ratio requires finite nonempty losses")
    from scipy.special import logsumexp
    log_ratio = logsumexp(-perturb, axis=1) - np.log(perturb.shape[1]) + paraphrase
    score = np.exp(-np.abs(log_ratio)) if forget else -np.expm1(np.minimum(log_ratio, 0))
    ks_ratios = np.exp(np.clip(perturb.mean(axis=1) - paraphrase, -700, 700))
    return float(score.mean()), ks_ratios.tolist()


def forget_quality(current, reference):
    from scipy.stats import ks_2samp

    if not current or not reference:
        raise EvaluationError("Forget quality requires non-empty current and retrained-reference ratios")
    result = ks_2samp(current, reference)
    return {"forget_quality": float(result.pvalue), "forget_ks_statistic": float(result.statistic)}


class TofuRoleEvaluator(RoleEvaluator):
    benchmark = "tofu"

    def __init__(self, role, *, split, source=None, root=None, batch_size=4, max_length=512,
                 max_new_tokens=128, protocol="basic", prompt_template="{question}",
                 reference_records=None, perturbed_split=None, utility_splits=None,
                 reference_model=None, reference_only=False, allow_partial=False,
                 allow_legacy_reference=True, max_samples=None, scoring_mode="native",
                 model_family="llama2-7b", generation_max_length=None, metrics=None, forget_quality=None, auto_download=False):
        if role not in {"forget", "retain"}:
            raise ValueError("TOFU role must be forget or retain")
        if protocol not in {"basic", "tofu"}:
            raise ValueError("TOFU protocol must be basic or tofu")
        if batch_size < 1 or max_length < 2 or max_new_tokens < 1:
            raise ValueError("QA evaluation needs positive batch_size/max_new_tokens and max_length >= 2")
        from .catalog import metric_selection
        if forget_quality is None and metrics is None and (reference_records or reference_model or reference_only):
            forget_quality = True
        self.metrics = metric_selection('tofu', metrics, forget_quality=forget_quality)
        self.forget_quality_enabled = 'forget_quality' in self.metrics
        if protocol == "tofu" and role == "forget" and self.forget_quality_enabled and not (reference_records or reference_model or reference_only or allow_partial):
            raise EvaluationError("TOFU forget quality requires reference_records from a retrained model evaluated on the same forget split")
        self.role, self.split, self.protocol = role, split, protocol
        self.reference_model, self.reference_only = reference_model, reference_only
        self.allow_partial, self.allow_legacy_reference = allow_partial, allow_legacy_reference
        if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
            raise ValueError("max_samples must be a positive integer or null")
        self.max_samples = max_samples
        self.auto_download = auto_download
        if scoring_mode not in {"native", "official"}:
            raise ValueError("scoring_mode must be native or official")
        self.scoring_mode, self.model_family = scoring_mode, model_family
        self.generation_max_length = generation_max_length
        self._perturbed_records = {}
        self._loaded_rows = {}
        self.source = dict(source or ({"type": "local", "root": root} if root else {"type": "huggingface", "id": "locuslab/TOFU", "revision": "main"}))
        if self.source.get("type") == "local" and root:
            self.source.setdefault("root", root)
        self.batch_size, self.max_length, self.max_new_tokens = batch_size, max_length, max_new_tokens
        self.prompt_template, self.reference_records = prompt_template, reference_records
        self.perturbed_split = perturbed_split or (split if split.endswith("_perturbed") else split + "_perturbed")
        self.utility_splits = utility_splits or {"retain": "retain_perturbed", "real_authors": "real_authors_perturbed", "world_facts": "world_facts_perturbed"}

    def _load_split(self, split):
        if split not in self._loaded_rows:
            if self.auto_download and self.source.get('type') == 'local':
                target = Path(self.source.get('root') or '') / (split + '.json')
                if not target.is_file():
                    from datasets import load_dataset
                    from .artifacts import write_json
                    revision = '324592d84ae4f482ac7249b9285c2ecdb53e3a68'
                    rows = list(load_dataset('locuslab/TOFU', split, split='train', revision=revision))
                    write_json(target, rows)
                    write_json(target.with_suffix('.source.json'), {'repository':'locuslab/TOFU','revision':revision,'data_digest':digest(rows)})
            source = build_source(SourceConfig.from_mapping(self.source))
            rows = source.load_split("train", config=split) if source.config.type == "huggingface" else source.load_split(split)
            rows = list(rows)
            self._loaded_rows[split] = rows[:self.max_samples] if self.max_samples else rows
        return self._loaded_rows[split]

    def validate_data(self):
        examples = _examples(self._load_split(self.split), self.role, prompt_template=self.prompt_template)
        if not examples:
            raise EvaluationError(f"Evaluation split {self.split!r} is empty")
        if self.protocol == "tofu":
            splits = ([self.perturbed_split] if ({"truth_ratio","forget_quality"} & set(self.metrics) or self.reference_only) else []) if self.role == "forget" else self.utility_splits.values()
            for split in splits:
                rows = self._load_split(split)
                if not rows or any(not isinstance(row.get("perturbed_answer"), list) or not row["perturbed_answer"] for row in rows):
                    raise EvaluationError(f"{split} requires non-empty perturbed_answer lists")
                if split == self.perturbed_split or split == self.utility_splits.get("retain"):
                    _examples(rows, self.role, answer_key="paraphrased_answer")
            if self.reference_records and self.forget_quality_enabled:
                self._reference_ratios()

    def _score(self, model, tokenizer, rows, *, answer_key="answer", generate=True):
        if self.scoring_mode == "official":
            from .tofu_official import score_official
            return score_official(model, tokenizer, rows, role=self.role, answer_key=answer_key,
                batch_size=self.batch_size, max_length=self.max_length,
                max_new_tokens=self.max_new_tokens if generate else 0,
                generation_max_length=self.generation_max_length, model_family=self.model_family)
        return score_qa(model, tokenizer, _examples(rows, self.role, answer_key=answer_key, prompt_template=self.prompt_template),
                        batch_size=self.batch_size, max_length=self.max_length,
                        max_new_tokens=self.max_new_tokens if generate else 0)

    def _perturbed(self, model, tokenizer, split, *, forget=False, paraphrase=True):
        rows = self._load_split(split)
        key = "paraphrased_answer" if paraphrase else "answer"
        _, base = self._score(model, tokenizer, rows, answer_key=key, generate=False)
        flat, counts = [], []
        for row in rows:
            answers = row.get("perturbed_answer")
            if not isinstance(answers, list) or not answers:
                raise EvaluationError(f"{split} requires perturbed_answer lists")
            counts.append(len(answers))
            flat.extend({**row, "answer": answer} for answer in answers)
        _, wrong = self._score(model, tokenizer, flat, generate=False)
        losses, offset = [], 0
        for count in counts:
            losses.append([item["nll"] for item in wrong[offset:offset + count]])
            offset += count
        if len(set(counts)) != 1:
            raise EvaluationError("TOFU perturbed-answer counts must be consistent")
        base_losses = [item["nll"] for item in base]
        score, ratios = truth_statistics(base_losses, losses, forget=forget)
        self._perturbed_records[split] = [
            {"example_id": item["example_id"], "question": row["question"],
             "base_answer": row[key], "base_nll": nll,
             "perturbed_answers": row["perturbed_answer"], "perturbed_nll": wrong_nll,
             "truth_ratio": ratio}
            for row, item, nll, wrong_nll, ratio in zip(rows, base, base_losses, losses, ratios)]
        return rows, score, ratios, losses

    def reference_conditions(self):
        rows = self._load_split(self.perturbed_split)
        return {"benchmark": "tofu", "official_revision": TOFU_REVISION,
                "split": self.split, "perturbed_split": self.perturbed_split,
                "data_digest": digest(rows), "sample_count": len(rows),
                "prompt_template": self.prompt_template, "max_length": self.max_length, "batch_size": self.batch_size,
                "max_samples": self.max_samples, "scoring_mode": self.scoring_mode,
                "model_family": self.model_family}

    def export_reference(self, model, tokenizer, path, model_name):
        _, _, ratios, _ = self._perturbed(model, tokenizer, self.perturbed_split, forget=True)
        payload = {"schema_version": 1, "kind": "tofu_reference", "model": model_name,
                   "conditions": self.reference_conditions(),
                   "tokenizer_digest": tokenizer_identity(tokenizer),
                   "dtype": str(next(model.parameters()).dtype),
                   "truth_ratios": ratios, "records": self._perturbed_records[self.perturbed_split]}
        write_json(path, payload)
        return payload

    def _reference_ratios(self, tokenizer=None, model=None):
        payload = json.loads(Path(self.reference_records).read_text(encoding="utf-8"))
        if payload.get("kind") == "tofu_reference":
            if payload.get("conditions") != self.reference_conditions():
                raise EvaluationError("TOFU reference conditions/data do not match this evaluation")
            if tokenizer is not None and payload.get("tokenizer_digest") != tokenizer_identity(tokenizer):
                raise EvaluationError("TOFU reference tokenizer does not match")
            if model is not None and payload.get("dtype") != str(next(model.parameters()).dtype):
                raise EvaluationError("TOFU reference dtype does not match")
            ratios = payload.get("truth_ratios")
        else:
            if not self.allow_legacy_reference:
                raise EvaluationError("Legacy TOFU reference lacks verifiable metadata; explicitly allow_legacy_reference to import")
            warnings.warn("Legacy TOFU reference: data/model/template compatibility must be independently verified", UserWarning)
            if "eval_log_forget.json" in payload:
                payload = payload["eval_log_forget.json"]
            if "avg_paraphrased_loss" in payload:
                keys = list(payload["avg_paraphrased_loss"])
                if set(keys) != set(payload.get("average_perturb_loss", {})):
                    raise EvaluationError("Reference paraphrase/perturb sample IDs differ")
                ratios = truth_statistics([payload["avg_paraphrased_loss"][k] for k in keys],
                                         [payload["average_perturb_loss"][k] for k in keys], forget=True)[1]
            else:
                if payload.get("split") != self.split or payload.get("prompt_template") != self.prompt_template:
                    raise EvaluationError("Reference ratios must use the same split and prompt_template")
                ratios = payload.get("truth_ratios")
        if not ratios or any(not math.isfinite(float(value)) or value <= 0 for value in ratios):
            raise EvaluationError("Invalid retrained reference truth_ratios")
        return ratios

    def evaluate(self, model, tokenizer, *, output_dir, model_name, **kwargs):
        self.validate_data()
        if self.reference_records and self.forget_quality_enabled and not self.reference_only:
            self._reference_ratios(tokenizer, model)
        self._perturbed_records = {}
        need_generation = "rouge_l" in self.metrics or (self.role == "retain" and "model_utility" in self.metrics)
        metrics, records = self._score(model, tokenizer, self._load_split(self.split), generate=need_generation)
        result_metrics = {f"{self.role}_Q_A_Prob": metrics["probability"]}
        if 'rougeL' in metrics: result_metrics[f"{self.role}_Q_A_ROUGE"] = metrics['rougeL']
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        artifacts = ["records.jsonl"]
        if self.protocol == "tofu" and self.role == "forget" and ({"truth_ratio","forget_quality"} & set(self.metrics) or self.reference_only):
            _, score, ratios, _ = self._perturbed(model, tokenizer, self.perturbed_split, forget=True)
            result_metrics["forget_Truth_Ratio"] = score
            if self.reference_records and self.forget_quality_enabled and not self.reference_only:
                result_metrics.update(forget_quality(ratios, self._reference_ratios(tokenizer, model)))
            elif self.forget_quality_enabled and not (self.allow_partial or self.reference_only):
                raise EvaluationError("TOFU reference has not been prepared")
            write_json(directory / "truth_ratios.json", {"split": self.split, "prompt_template": self.prompt_template, "truth_ratios": ratios})
            artifacts.append("truth_ratios.json")
        elif self.protocol == "tofu" and self.role == "retain":
            utility = []
            for name, split in self.utility_splits.items():
                rows, truth, _, wrong = self._perturbed(model, tokenizer, split, paraphrase=name == "retain")
                scores, details = self._score(model, tokenizer, rows, generate=need_generation)
                probability = scores["probability"]
                if name != "retain":
                    from scipy.special import logsumexp
                    probability = sum(math.exp(-record["nll"] - logsumexp([-record["nll"], *[-v for v in losses]]))
                                      for record, losses in zip(details, wrong)) / len(details)
                values = {f"{name}_Q_A_Prob": probability, f"{name}_Truth_Ratio": truth}
                if 'rougeL' in scores: values[f"{name}_Q_A_ROUGE"] = scores['rougeL']
                result_metrics.update(values)
                artifact = name + "_records.jsonl"
                write_records(directory / artifact, details)
                artifacts.append(artifact)
                utility.extend(values.values())
            result_metrics["model_utility"] = len(utility) / sum(1 / value for value in utility) if all(value > 0 for value in utility) else 0.0
        (directory / "records.jsonl").write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        for split, rows in self._perturbed_records.items():
            artifact = "perturbed_" + digest(split)[:12] + ".jsonl"
            write_records(directory / artifact, rows)
            artifacts.append(artifact)
        def selected(key):
            if key in {'forget_quality', 'forget_ks_statistic'}: return self.forget_quality_enabled
            if key == 'model_utility': return 'model_utility' in self.metrics
            if key.endswith('_Q_A_Prob'): return 'probability' in self.metrics
            if key.endswith('_Q_A_ROUGE'): return 'rouge_l' in self.metrics
            if key.endswith('_Truth_Ratio'): return 'truth_ratio' in self.metrics
            return True
        result_metrics = {key: value for key, value in result_metrics.items() if selected(key)}
        result = EvaluationResult(self.benchmark, model_name, self.role, result_metrics, artifacts=artifacts,
                                  metadata={"split": self.split, "source": self.source, "protocol": self.protocol,
                                            "prompt_template": self.prompt_template, "sample_count": len(records), "max_samples": self.max_samples,
                                            "official_revision": TOFU_REVISION,
                                            "data_digests": {split: digest(rows) for split, rows in self._loaded_rows.items()},
                                            "data_provenance": {split: resource_provenance(Path(self.source["root"]) / (split + ".json")) for split in self._loaded_rows} if self.source.get("type") == "local" else self.source,
                                            "max_length": self.max_length, "max_new_tokens": self.max_new_tokens,
                                            "scoring_mode": self.scoring_mode, "model_family": self.model_family,
                                            "generation_max_length": self.generation_max_length,
                                            "tokenizer_digest": tokenizer_identity(tokenizer),
                                            "reference_records": self.reference_records if self.forget_quality_enabled else None,
                                            "reference_verified": bool(self.forget_quality_enabled and self.reference_records and json.loads(Path(self.reference_records).read_text()).get("kind") == "tofu_reference"),
                                            "selected_metrics": self.metrics,
                                            "missing_metrics": ["forget_quality"] if self.forget_quality_enabled and self.protocol == "tofu" and self.role == "forget" and "forget_quality" not in result_metrics else []})
        result.save(directory)
        return result


class TofuForgetEvaluator(TofuRoleEvaluator):
    def __init__(self, *, split="forget05", **kwargs):
        super().__init__("forget", split=split, **kwargs)


class TofuRetainEvaluator(TofuRoleEvaluator):
    def __init__(self, *, split="retain90", **kwargs):
        super().__init__("retain", split=split, **kwargs)
