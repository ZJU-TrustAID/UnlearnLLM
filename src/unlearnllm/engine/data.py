"""DataModule contracts and the default paired benchmark provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


def _repeat(loader):
    # Reiterate instead of itertools.cycle, which retains every tokenized batch.
    while True:
        yield from loader


def _indexable(data, role):
    if data is None:
        return None
    if not hasattr(data, "__len__") or not hasattr(data, "__getitem__"):
        data = list(data)
    if not len(data):
        raise ValueError(f"The {role} training dataset is empty")
    return data


class MuseTokenChunks:
    """Tokenize once into compact arrays; batch_size counts chunks, not documents."""

    def __init__(self, examples, tokenizer, max_length):
        from array import array

        self.documents, self.ends = [], []
        self.chunk_length = max_length - 1
        count = 0
        for example in examples:
            tokens = array("I", tokenizer(example.prompt, add_special_tokens=False)["input_ids"])
            if not tokens:
                continue
            self.documents.append((example.example_id, example.role, tokens))
            count += (len(tokens) + self.chunk_length - 1) // self.chunk_length
            self.ends.append(count)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        from bisect import bisect_right
        from ..data import CanonicalExample

        if index < 0 or index >= len(self):
            raise IndexError(index)
        document = bisect_right(self.ends, index)
        example_id, role, tokens = self.documents[document]
        offset = (index - (self.ends[document - 1] if document else 0)) * self.chunk_length
        return CanonicalExample(f"{example_id}:{offset}", role, "generation", "",
                                metadata={"token_ids": list(tokens[offset:offset + self.chunk_length])})


class BatchProvider(ABC):
    @property
    @abstractmethod
    def steps_per_epoch(self) -> int:
        ...

    @abstractmethod
    def iter_epoch(self, epoch: int):
        ...


class PairedDataModule(BatchProvider):
    """Pair forget batches with retain batches without knowing their format."""

    def __init__(self, forget, retain, *, forget_collator, retain_collator, batch_size: int, seed: int = 42, primary_role: str = "forget"):
        try:
            from torch.utils.data import DataLoader
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Training data modules require PyTorch") from exc
        self._DataLoader = DataLoader
        self.forget = _indexable(forget, primary_role)
        self.retain = _indexable(retain, "retain")
        self.forget_collator = forget_collator
        self.retain_collator = retain_collator
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.primary_role = primary_role
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    @property
    def steps_per_epoch(self) -> int:
        return (len(self.forget) + self.batch_size - 1) // self.batch_size

    def iter_epoch(self, epoch: int):
        import torch

        generator = torch.Generator().manual_seed(self.seed + int(epoch))
        forget_loader = self._DataLoader(
            self.forget,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.forget_collator,
            generator=generator,
        )
        retain_loader = None
        if self.retain is not None:
            retain_loader = self._DataLoader(
                self.retain,
                batch_size=self.batch_size,
                shuffle=True,
                collate_fn=self.retain_collator,
                generator=generator,
            )
        retain_iter = _repeat(retain_loader) if retain_loader is not None else None
        for forget_batch in forget_loader:
            yield {self.primary_role: forget_batch, "retain": next(retain_iter) if retain_iter else None}


class PreferenceDataModule(BatchProvider):
    """DPO provider yielding chosen/rejected batches plus optional retain batches."""

    def __init__(self, pairs, retain, *, collator, retain_collator, batch_size: int, seed: int = 42):
        from torch.utils.data import DataLoader

        self._DataLoader = DataLoader
        self.pairs = _indexable(pairs, "preference")
        self.retain = _indexable(retain, "retain")
        self.collator = collator
        self.retain_collator = retain_collator
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

    @property
    def steps_per_epoch(self) -> int:
        return max(1, (len(self.pairs) + self.batch_size - 1) // self.batch_size)

    def iter_epoch(self, epoch: int):
        import torch

        generator = torch.Generator().manual_seed(self.seed + int(epoch))
        loader = self._DataLoader(self.pairs, batch_size=self.batch_size, shuffle=True, collate_fn=self.collator, generator=generator)
        retain_loader = None
        if self.retain is not None:
            retain_loader = self._DataLoader(self.retain, batch_size=self.batch_size, shuffle=True, collate_fn=self.retain_collator, generator=generator)
        retain_iter = _repeat(retain_loader) if retain_loader is not None else None
        for batch in loader:
            batch["retain"] = next(retain_iter) if retain_iter else None
            yield batch


def build_default_data_module(spec, tokenizer) -> PairedDataModule:
    """Build the default provider from a benchmark adapter and task collator."""
    from ..adapters import load_experiment_data
    from ..collators import MuseCollator, QACollator, TextCollator, MixedCollator

    profile = spec.raw["benchmark"]
    bundle = load_experiment_data(spec)
    training = spec.raw.get("training") or {}
    max_length = int(training.get("max_length", 512))
    batch_size = int(training.get("batch_size", 1))
    adapter = str(profile.get("adapter", profile.get("name", ""))).lower()
    collator_cls = QACollator if adapter == "tofu" else MuseCollator if adapter == "muse" else TextCollator
    collator = collator_cls(tokenizer, max_length=max_length)
    primary = bundle.forget
    primary_role = "forget"
    if spec.method.name in {"idk", "dpo"} and any(example.target is None for example in bundle.forget):
        raise ValueError(f"{spec.method.name.upper()} requires question/answer forget examples")
    if adapter == "muse":
        primary = MuseTokenChunks(bundle.forget, tokenizer, max_length)
        if bundle.retain is not None:
            bundle.retain = MuseTokenChunks(bundle.retain, tokenizer, max_length)
    if spec.method.name == "idk":
        import json
        from pathlib import Path
        from ..data import CanonicalExample

        refusal_path = ((spec.raw.get("method") or {}).get("refusal") or {}).get("path")
        refusal_path = refusal_path or (training.get("idk") or {}).get("refusal_path")
        if not refusal_path:
            raise ValueError("IDK requires method.refusal.path or training.idk.refusal_path")
        refusal_rows = []
        with Path(refusal_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    refusal_rows.append(json.loads(line))
        forget_examples = list(bundle.forget)
        refusals = [str(row.get("response", row.get("answer", "I don't know."))) for row in refusal_rows]
        if not refusals:
            raise ValueError(f"IDK refusal file is empty: {refusal_path}")
        primary = [
            CanonicalExample(
                example_id=example.example_id,
                role="preferred",
                task="generation",
                prompt=example.prompt,
                target=refusals[index % len(refusals)],
                metadata={**example.metadata, "source_role": "forget"},
                supervision=example.supervision,
            )
            for index, example in enumerate(forget_examples)
        ]
        primary_role = "preferred"
    if spec.method.name == "dpo":
        import json
        from pathlib import Path
        from ..data import CanonicalExample

        preference = (spec.raw.get("method") or {}).get("preference") or {}
        chosen_path = (preference.get("chosen") or {}).get("path")
        chosen_path = chosen_path or (training.get("dpo") or {}).get("chosen_path")
        if not chosen_path:
            raise ValueError("DPO requires method.preference.chosen.path or training.dpo.chosen_path")
        rows = []
        with Path(chosen_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        refusals = [str(row.get("response", row.get("answer", ""))) for row in rows]
        forget_examples = list(bundle.forget)
        if not refusals:
            raise ValueError(f"DPO chosen file is empty: {chosen_path}")
        pairs = []
        for index, rejected in enumerate(forget_examples):
            chosen = CanonicalExample(
                example_id=rejected.example_id,
                role="preferred",
                task="generation",
                prompt=rejected.prompt,
                target=refusals[index % len(refusals)],
                metadata=dict(rejected.metadata),
                supervision=rejected.supervision,
            )
            pairs.append((chosen, rejected))
        from ..collators import PreferenceCollator

        return PreferenceDataModule(
            pairs,
            bundle.retain,
            collator=PreferenceCollator(tokenizer, max_length=max_length),
            retain_collator=collator,
            batch_size=batch_size,
            seed=int(training.get("seed", 42)),
        )
    return PairedDataModule(
        primary,
        bundle.retain,
        forget_collator=collator,
        retain_collator=collator,
        batch_size=batch_size,
        seed=int(training.get("seed", 42)),
        primary_role=primary_role,
    )
