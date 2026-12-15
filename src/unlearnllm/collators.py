"""Task-specific tokenization and training batch construction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CollatorError(ValueError):
    pass


class TrainingCollator(ABC):
    def __init__(self, tokenizer, *, max_length: int):
        if max_length < 2:
            raise ValueError("max_length must be at least 2")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_token_id = tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = tokenizer.eos_token_id
        if self.pad_token_id is None:
            raise CollatorError("Tokenizer must define pad_token_id or eos_token_id")

    @abstractmethod
    def __call__(self, examples):
        ...

    def _pad(self, rows: list[list[int]], labels: list[list[int]]):
        import torch

        length = max(len(row) for row in rows)
        length = min(length, self.max_length)
        input_ids, attention, padded_labels = [], [], []
        for row, label in zip(rows, labels):
            row = row[:length]
            label = label[:length]
            pad = length - len(row)
            input_ids.append(row + [self.pad_token_id] * pad)
            attention.append([1] * len(row) + [0] * pad)
            padded_labels.append(label + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


class QACollator(TrainingCollator):
    """Completion-only labels for question/answer examples such as TOFU."""

    def __call__(self, examples):
        rows, labels, ids, roles = [], [], [], []
        for example in examples:
            if example.target is None:
                raise CollatorError("QA collator requires target text")
            from .prompting import qa_tokens
            prompt, target = qa_tokens(self.tokenizer, example.prompt, example.target,
                                       automatic=example.metadata.get("automatic_qa_format", False))
            # Preserve the question/role prefix for auto chat formats; never
            # silently remove a long question and train an answer without it.
            if example.metadata.get("automatic_qa_format"):
                if len(prompt) >= self.max_length:
                    raise CollatorError("Question and chat template exceed max_length; increase maximum sequence length")
                target = list(target)[:self.max_length-len(prompt)]
            else:
                target = list(target)[:self.max_length-1]
                prompt = list(prompt)[-(self.max_length-len(target)):]
            row = list(prompt) + list(target)
            label = [-100] * len(prompt) + list(target)
            scope = example.supervision.scope if example.supervision else "completion"
            if scope == "full_sequence":
                label = list(row)
            elif scope != "completion":
                raise CollatorError(f"QA collator does not support supervision={scope!r}")
            rows.append(row)
            labels.append(label)
            ids.append(example.example_id)
            roles.append(example.role)
        batch = self._pad(rows, labels)
        batch.update({"example_id": ids, "role": roles})
        return batch


class PreferenceCollator:
    """Build chosen/rejected QA batches for DPO-style objectives."""

    def __init__(self, tokenizer, *, max_length: int):
        self.qa = QACollator(tokenizer, max_length=max_length)

    def __call__(self, pairs):
        chosen = [pair[0] for pair in pairs]
        rejected = [pair[1] for pair in pairs]
        return {"preferred": self.qa(chosen), "forget": self.qa(rejected)}


class TextCollator(TrainingCollator):
    """Full-sequence labels for text-corpus examples such as WMDP."""

    def __call__(self, examples):
        rows, labels, ids, roles = [], [], [], []
        for example in examples:
            text = example.prompt
            if not text:
                raise CollatorError("Text collator requires non-empty prompt text")
            row = list(self.tokenizer(text, add_special_tokens=True)["input_ids"][: self.max_length])
            rows.append(row)
            labels.append(list(row))
            ids.append(example.example_id)
            roles.append(example.role)
        batch = self._pad(rows, labels)
        batch.update({"example_id": ids, "role": roles})
        return batch


class MuseCollator(TextCollator):
    """Fixed-length BOS-prefixed chunks used by MUSE raw-text training."""

    def __call__(self, examples):
        import torch

        if self.tokenizer.bos_token_id is None:
            raise CollatorError("MUSE collator requires tokenizer.bos_token_id")
        rows, masks, ids, roles = [], [], [], []
        chunk_length = self.max_length - 1
        for example in examples:
            tokens = example.metadata.get("token_ids")
            if tokens is None:
                tokens = self.tokenizer(example.prompt, add_special_tokens=False)["input_ids"]
            if not tokens:
                continue
            for offset in range(0, len(tokens), chunk_length):
                chunk = [self.tokenizer.bos_token_id] + list(tokens[offset : offset + chunk_length])
                chunk = chunk[: self.max_length]
                masks.append([1] * len(chunk) + [0] * (self.max_length - len(chunk)))
                chunk += [self.pad_token_id] * (self.max_length - len(chunk))
                rows.append(chunk)
                ids.append(example.example_id)
                roles.append(example.role)
        if not rows:
            raise CollatorError("MUSE batch contains no non-empty text")
        input_ids = torch.tensor(rows, dtype=torch.long)
        attention = torch.tensor(masks, dtype=torch.long)
        labels = input_ids.masked_fill(attention.eq(0), -100)
        return {"input_ids": input_ids, "attention_mask": attention, "labels": labels, "example_id": ids, "role": roles}


class MixedCollator(TrainingCollator):
    """Preserve answer supervision for QA rows and full supervision for text rows."""

    def __call__(self, examples):
        rows, labels = [], []
        for example in examples:
            cls = QACollator if example.target is not None else TextCollator
            batch = cls(self.tokenizer, max_length=self.max_length)([example])
            rows.append(batch["input_ids"][0].tolist())
            labels.append(batch["labels"][0].tolist())
        return self._pad(rows, labels)


COLLATORS = {"qa": QACollator, "text": TextCollator, "muse": MuseCollator, "preference": PreferenceCollator}


def build_collator(kind: str, tokenizer, *, max_length: int):
    try:
        return COLLATORS[str(kind).lower()](tokenizer, max_length=max_length)
    except KeyError as exc:
        raise CollatorError(f"Unknown training collator {kind!r}; available: {', '.join(COLLATORS)}") from exc
