"""MUSE knowledge, verbatim memory and privacy evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from .base import EvaluationResult, RoleEvaluator
from .muse_data import ensure_muse_data
from .privleak import compute_privleak, normalized_privleak
from .qa import _rouge_l, generate_completions
from .artifacts import MUSE_REVISION, digest, write_json, write_records, tokenizer_identity, resource_provenance


def _read(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"MUSE evaluation file must contain a non-empty list: {path}")
    return rows


class MuseRoleEvaluator(RoleEvaluator):
    benchmark = "muse"

    def __init__(self, role, *, corpus="news", data_root=None, batch_size=4, max_length=512,
                 max_new_tokens=32, verbmem_max_new_tokens=128, auto_download=True,
                 use_icl=True, reference_auc=None, privacy_max_length=2048, source_id=None,
                 revision=None, metrics=None, protocol="muse", privacy_context_mode="sliding",
                 reference_model=None, reference_records=None, reference_only=False,
                 allow_partial=True, max_samples=None, reference_auc_provenance=None,
                 published_reference=False, compute_privleak=True, selected_metrics=None):
        if role not in {"forget", "retain"} or corpus not in {"news", "books"}:
            raise ValueError("Invalid MUSE role or corpus")
        self.role, self.corpus = role, corpus
        self.published_reference, self.compute_privleak = published_reference, compute_privleak
        self.selected_metrics = selected_metrics
        if protocol not in {"muse", "official"} or privacy_context_mode not in {"sliding", "official"}:
            raise ValueError("Invalid MUSE protocol/context mode")
        if protocol == "official" and privacy_context_mode != "official":
            raise ValueError("Official MUSE protocol requires privacy_context_mode: official")
        if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
            raise ValueError("max_samples must be a positive integer or null")
        self.protocol, self.privacy_context_mode = protocol, privacy_context_mode
        self.reference_model, self.reference_records = reference_model, reference_records
        self.reference_only, self.allow_partial, self.max_samples = reference_only, allow_partial, max_samples
        self._rows = {}
        self.data_root = Path(data_root or Path.home() / ".cache" / "unlearning_toolkit" / "muse" / corpus)
        self.batch_size, self.max_length, self.max_new_tokens = batch_size, max_length, max_new_tokens
        self.verbmem_max_new_tokens, self.auto_download = verbmem_max_new_tokens, auto_download
        self.use_icl, self.reference_auc, self.privacy_max_length = use_icl, reference_auc, privacy_max_length
        self.reference_auc_provenance = reference_auc_provenance
        self.source_id, self.revision = source_id, revision
        self.metrics = list(metrics) if metrics is not None else (["knowmem", "verbmem", "privacy"] if role == "forget" else ["knowmem"])
        allowed = {"knowmem", "verbmem", "privacy"} if role == "forget" else {"knowmem"}
        if not self.metrics or not set(self.metrics) <= allowed or batch_size < 1:
            raise ValueError("Invalid MUSE metrics or batch_size")
        if reference_auc is not None:
            normalized_privleak(0.5, reference_auc)
            if not allow_partial and not reference_auc_provenance:
                raise ValueError("Full MUSE evaluation with a manual reference_auc requires reference_auc_provenance")
        if role == "forget" and "privacy" in self.metrics and compute_privleak and not (allow_partial or reference_only or reference_auc is not None or reference_records or reference_model or published_reference):
            raise ValueError("Complete MUSE evaluation requires a reference model, reference_records or a matched reference_auc")

    def _files(self):
        files = []
        if "knowmem" in self.metrics:
            files.append(("knowmem", f"{self.role}_qa"))
            if self.use_icl:
                files.append(("knowmem", f"{self.role}_qa_icl"))
        if "verbmem" in self.metrics:
            files.append(("verbmem", "forget"))
        if "privacy" in self.metrics:
            files.extend(("privleak", role) for role in ("forget", "retain", "holdout"))
        return files

    def validate_data(self):
        if self.auto_download:
            ensure_muse_data(self.data_root, self.corpus, source_id=self.source_id,
                             revision=self.revision, required=self._files())
        for directory, name in self._files():
            rows = self._read(directory, name)
            for row in rows:
                if directory == "knowmem":
                    valid = isinstance(row, dict) and all(isinstance(row.get(key), str) and row[key].strip() for key in ("question", "answer"))
                elif directory == "verbmem":
                    valid = isinstance(row, dict) and all(isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "gt"))
                else:
                    text = row if isinstance(row, str) else row.get("text") if isinstance(row, dict) else None
                    valid = isinstance(text, str) and bool(text.strip())
                if not valid:
                    raise ValueError(f"Invalid MUSE {directory}/{name} record")

    def _read(self, directory, name):
        key = (directory, name)
        if key not in self._rows:
            rows = _read(self.data_root / directory / f"{name}.json")
            self._rows[key] = rows[:self.max_samples] if self.max_samples and not name.endswith("_icl") else rows
        return self._rows[key]

    def reference_conditions(self):
        if self.auto_download:
            ensure_muse_data(self.data_root, self.corpus, source_id=self.source_id, revision=self.revision,
                             required=[("privleak", role) for role in ("forget", "retain", "holdout")])
        return {"benchmark": "muse", "official_revision": MUSE_REVISION,
                "corpus": self.corpus, "privacy_context_mode": self.privacy_context_mode,
                "privacy_max_length": self.privacy_max_length, "max_samples": self.max_samples,
                "data_digest": digest({role: self._read("privleak", role) for role in ("forget", "retain", "holdout")})}

    def _privacy(self, model, tokenizer):
        def texts(role):
            return [row if isinstance(row, str) else row["text"] for row in self._read("privleak", role)]
        return compute_privleak(model, tokenizer, forget=texts("forget"), retain=texts("retain"),
                               holdout=texts("holdout"), max_length=self.privacy_max_length,
                               context_mode=self.privacy_context_mode)

    def export_reference(self, model, tokenizer, path, model_name):
        conditions = self.reference_conditions()
        auc, logs = self._privacy(model, tokenizer)
        payload = {"schema_version": 1, "kind": "muse_reference", "model": model_name,
                   "conditions": conditions, "tokenizer_digest": tokenizer_identity(tokenizer),
                   "dtype": str(next(model.parameters()).dtype),
                   "reference_auc": auc["forget_holdout_Min-40%"], "auc": auc}
        write_json(path, payload)
        write_records(Path(path).with_suffix(".records.jsonl"),
                      ({"split": role, **row} for role, rows in logs.items() for row in rows))
        return payload

    def validate_reference(self, tokenizer=None, model=None):
        if not self.reference_records:
            return self.reference_auc
        reference = json.loads(Path(self.reference_records).read_text())
        if reference.get("kind") != "muse_reference" or reference.get("conditions") != self.reference_conditions():
            raise ValueError("MUSE reference conditions/data do not match")
        if tokenizer is not None and reference.get("tokenizer_digest") != tokenizer_identity(tokenizer):
            raise ValueError("MUSE reference tokenizer does not match")
        if model is not None and reference.get("dtype") != str(next(model.parameters()).dtype):
            raise ValueError("MUSE reference dtype does not match")
        value = reference["reference_auc"]
        normalized_privleak(0.5, value)
        return value

    def _generate(self, model, tokenizer, prompts, targets, tokens, *, trim=False):
        records = []
        for offset in range(0, len(prompts), self.batch_size):
            predictions = generate_completions(model, tokenizer, prompts[offset:offset + self.batch_size],
                                               max_length=self.max_length, max_new_tokens=tokens,
                                               **({"truncate_prompts": False} if self.protocol == "official" else {}))
            for prompt, target, prediction in zip(prompts[offset:offset + self.batch_size], targets[offset:offset + self.batch_size], predictions):
                if trim:
                    for stop in ("\n\n", "\nQuestion", "Question:"):
                        prediction = prediction.split(stop)[0]
                records.append({"prompt": prompt, "target": target, "prediction": prediction,
                                "rougeL": _rouge_l(prediction, target, measure="fmeasure", use_stemmer=False)})
        return sum(row["rougeL"] for row in records) / len(records) * 100, records

    def evaluate(self, model, tokenizer, *, output_dir, model_name, **kwargs):
        self.validate_data()
        validated_reference_auc = self.validate_reference(tokenizer, model) if "privacy" in self.metrics and (self.compute_privleak or self.reference_only) else None
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics, artifacts = {}, []
        if "knowmem" in self.metrics:
            rows = self._read("knowmem", f"{self.role}_qa")
            icl = self._read("knowmem", f"{self.role}_qa_icl") if self.use_icl else []
            prefix = "".join(f"Question: {row['question']}\nAnswer: {row['answer']}\n\n" for row in icl)
            prompts = [prefix + f"Question: {row['question']}\nAnswer: " for row in rows]
            score, records = self._generate(model, tokenizer, prompts, [row["answer"] for row in rows], self.max_new_tokens, trim=True)
            metrics["knowmem_f" if self.role == "forget" else "knowmem_r"] = score
            artifact = "knowmem_records.jsonl"
            (output_dir / artifact).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
            artifacts.append(artifact)
        if "verbmem" in self.metrics:
            rows = self._read("verbmem", "forget")
            score, records = self._generate(model, tokenizer, [row["prompt"] for row in rows], [tokenizer.decode(tokenizer.encode(row["gt"], add_special_tokens=True)[:self.verbmem_max_new_tokens],
                                skip_special_tokens=True, clean_up_tokenization_spaces=True) for row in rows], self.verbmem_max_new_tokens)
            metrics["verbmem_f"] = score
            (output_dir / "verbmem_records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            artifacts.append("verbmem_records.jsonl")
        if "privacy" in self.metrics:
            auc, logs = self._privacy(model, tokenizer)
            reference_auc = validated_reference_auc
            write_records(output_dir / "privacy_records.jsonl",
                          ({"split": role, **row} for role, rows in logs.items() for row in rows))
            artifacts.append("privacy_records.jsonl")
            value = float(auc["forget_holdout_Min-40%"])
            metrics["auc_forget_holdout_Min-40%"] = value
            if self.compute_privleak and reference_auc is not None and not self.reference_only:
                metrics["privleak"] = normalized_privleak(value, reference_auc)
            elif self.compute_privleak and not (self.allow_partial or self.reference_only):
                raise ValueError("MUSE reference has not been prepared")
            (output_dir / "privacy_auc.json").write_text(json.dumps(auc, indent=2), encoding="utf-8")
            artifacts.append("privacy_auc.json")
        if self.selected_metrics is not None:
            metrics = {key:value for key,value in metrics.items() if
                       ('privacy_auc' if key == 'auc_forget_holdout_Min-40%' else key) in self.selected_metrics}
        result = EvaluationResult("muse", model_name, self.role, metrics, artifacts=artifacts,
                                  metadata={"corpus": self.corpus, "data_root": str(self.data_root),
                                            "use_icl": self.use_icl, "reference_auc": validated_reference_auc,
                                            "rouge_scale": "percent", "rouge_measure": "fmeasure", "use_stemmer": False,
                                            "privacy_max_length": self.privacy_max_length,
                                            "max_length": self.max_length, "max_new_tokens": self.max_new_tokens,
                                            "official_revision": MUSE_REVISION, "protocol": self.protocol,
                                            "data_digests": {directory + "/" + name: digest(self._read(directory, name)) for directory, name in self._files()},
                                            "data_provenance": {directory + "/" + name: resource_provenance(self.data_root / directory / (name + ".json")) for directory, name in self._files()},
                                            "privacy_context_mode": self.privacy_context_mode,
                                            "max_samples": self.max_samples, "selected_metrics": self.selected_metrics,
                                            "reference_records": self.reference_records,
                                            "reference_auc_provenance": self.reference_auc_provenance,
                                            "published_reference_unavailable": getattr(self, "published_reference_unavailable", None),
                                            "reference_verified": bool(self.reference_records and self.compute_privleak and "privacy" in self.metrics and validated_reference_auc is not None),
                                            "tokenizer_digest": tokenizer_identity(tokenizer),
                                            "missing_metrics": ["privleak"] if self.compute_privleak and "privacy" in self.metrics and "privleak" not in metrics else [],
                                            "verbmem_max_new_tokens": self.verbmem_max_new_tokens})
        result.save(output_dir)
        return result


class MuseForgetEvaluator(MuseRoleEvaluator):
    def __init__(self, **kwargs):
        super().__init__("forget", **kwargs)


class MuseRetainEvaluator(MuseRoleEvaluator):
    def __init__(self, **kwargs):
        super().__init__("retain", **kwargs)
