"""Training-data adapters for the supported unlearning benchmarks.

Adapters normalize benchmark-specific records.  Tokenization and attention
masks belong to the collators in :mod:`unlearning_toolkit.collators`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from typing import Any
from dataclasses import replace

from .benchmarks import BenchmarkProfile
from .data import CanonicalExample, DatasetBundle
from .data_sources import DatasetSourceError, SourceConfig, build_source
from .supervision import resolve_scope


class MappedExamples:
    """Indexable examples; keep Arrow datasets lazy, read file iterators once."""

    def __init__(self, rows, role, mapper):
        self.rows = rows if hasattr(rows, "__len__") and hasattr(rows, "__getitem__") else list(rows)
        self.role, self.mapper = role, mapper

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if not isinstance(row, Mapping):
            raise DatasetSourceError(f"{self.role} row {index} must be a mapping")
        return self.mapper(row, role=self.role, index=index)


class ProfileExamples:
    def __init__(self, examples, profile, role):
        self.examples, self.profile, self.role = examples, profile, role

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        example = self.examples[index]
        prompt = example.prompt
        metadata = dict(example.metadata)
        if example.target is not None:
            template = self.profile.options.get("prompt_template", "{question}")
            if template == "auto":
                metadata["automatic_qa_format"] = True
            else:
                prompt = template.format(question=prompt)
        scope = resolve_scope(self.profile.supervision, self.role) if example.target is not None else resolve_scope({self.role: "full_sequence"}, self.role)
        return replace(example, prompt=prompt, supervision=scope, metadata=metadata)


class TrainingAdapter(ABC):
    name: str

    @abstractmethod
    def load(self, profile: BenchmarkProfile) -> DatasetBundle:
        ...

    def _source(self, profile: BenchmarkProfile, *, default_id: str | None = None):
        value = dict(profile.source or {})
        if not value and profile.root:
            value = {"type": "local", "root": profile.root}
        if value.get("type", "huggingface") == "local" and profile.root and "root" not in value:
            value["root"] = profile.root
        return build_source(SourceConfig.from_mapping(value, default_id=default_id))

    @staticmethod
    def _role_examples(rows: Iterable[Mapping[str, Any]], role: str, mapper):
        return MappedExamples(rows, role, mapper)


class TofuAdapter(TrainingAdapter):
    name = "tofu"

    def load(self, profile: BenchmarkProfile, *, roles=("forget", "retain")) -> DatasetBundle:
        source = self._source(profile, default_id="locuslab/TOFU")
        examples = {}
        for role in roles:
            split = profile.splits.get(role)
            if not split:
                raise DatasetSourceError(f"TOFU profile is missing the {role!r} split")
            rows = source.load_split("train", config=split) if source.config.type == "huggingface" else source.load_split(split)
            examples[role] = self._role_examples(rows, role, self._map_row)
        return DatasetBundle(
            forget=examples["forget"],
            retain=examples.get("retain"),
            metadata={"benchmark": "tofu", "task": "qa", "source": source.config.type},
        )

    def _map_row(self, row, *, role: str, index: int) -> CanonicalExample:
        if "question" not in row or "answer" not in row:
            raise DatasetSourceError("TOFU rows require question and answer fields")
        return CanonicalExample(
            example_id=str(row.get("task_id", f"{role}-{index}")),
            role=role,
            task="generation",
            prompt=str(row["question"]),
            target=str(row["answer"]),
            metadata=dict(row),
            supervision=resolve_scope({role: "completion"}, role),
        )


class WmdpAdapter(TrainingAdapter):
    name = "wmdp"

    def load(self, profile: BenchmarkProfile) -> DatasetBundle:
        # WMDP training uses the local text corpora.  The public Hub dataset is
        # the multiple-choice test set and is intentionally not used here.
        options = dict(profile.options or {})
        source_value = dict(profile.source or {})
        source_value.setdefault("type", "local")
        source_value.setdefault("root", profile.root or "data/wmdp")
        domain = str(options.get("subset", "bio"))
        files = dict(source_value.setdefault("options", {}).get("files") or {})
        files.setdefault("forget", f"{domain}-forget-corpus.jsonl")
        files.setdefault("retain", "wikitext-retain.jsonl")
        source_value["options"]["files"] = files
        source = build_source(SourceConfig.from_mapping(source_value))
        return DatasetBundle(
            forget=self._role_examples(source.load_split("forget"), "forget", self._map_row),
            retain=self._role_examples(source.load_split("retain"), "retain", self._map_row),
            metadata={"benchmark": "wmdp", "task": "text", "domain": domain, "source": "local"},
        )

    def _map_row(self, row, *, role: str, index: int) -> CanonicalExample:
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetSourceError("WMDP corpus rows require a non-empty text field")
        return CanonicalExample(
            example_id=str(row.get("id", f"{role}-{index}")),
            role=role,
            task="generation",
            prompt=text,
            target=None,
            metadata=dict(row),
        )


class MuseAdapter(TrainingAdapter):
    name = "muse"

    def load(self, profile: BenchmarkProfile, *, roles=("forget", "retain")) -> DatasetBundle:
        source = self._source(profile, default_id="muse-bench/MUSE-News")
        retain_name = str(profile.splits.get("retain", "retain1"))
        if source.config.type == "huggingface":
            config = source.config.config or "raw"
            forget_rows = source.load_split(str(profile.splits.get("forget", "forget")), config=config)
            retain_rows = source.load_split(retain_name, config=config) if "retain" in roles else None
        else:
            forget_rows = source.load_split(str(profile.splits.get("forget", "forget")))
            retain_rows = source.load_split(retain_name) if "retain" in roles else None
        return DatasetBundle(
            forget=self._role_examples(forget_rows, "forget", self._map_row),
            retain=self._role_examples(retain_rows, "retain", self._map_row) if retain_rows is not None else None,
            metadata={"benchmark": "muse", "task": "text", "source": source.config.type},
        )

    def _map_row(self, row, *, role: str, index: int) -> CanonicalExample:
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetSourceError("MUSE raw rows require a non-empty text field")
        return CanonicalExample(
            example_id=str(row.get("id", f"{role}-{index}")),
            role=role,
            task="generation",
            prompt=text,
            target=None,
            metadata=dict(row),
        )



ADAPTERS: dict[str, TrainingAdapter] = {
    adapter.name: adapter
    for adapter in (TofuAdapter(), WmdpAdapter(), MuseAdapter())
}


def build_training_adapter(name: str) -> TrainingAdapter:
    try:
        return ADAPTERS[str(name).lower()]
    except KeyError as exc:
        raise DatasetSourceError(
            f"Unknown training adapter {name!r}; available: {', '.join(sorted(ADAPTERS))}"
        ) from exc


def load_training_data(profile: BenchmarkProfile, *, roles=("forget", "retain")) -> DatasetBundle:
    adapter = build_training_adapter(profile.adapter)
    if profile.adapter == "wmdp":
        return adapter.load(profile)
    if (profile.source.get("options") or {}).get("streaming"):
        raise DatasetSourceError("Default training requires an indexable dataset; disable source.options.streaming")
    bundle = adapter.load(profile, roles=roles)
    bundle.forget = ProfileExamples(bundle.forget, profile, "forget")
    if bundle.retain is not None:
        bundle.retain = ProfileExamples(bundle.retain, profile, "retain")
    return bundle


def load_experiment_data(spec) -> DatasetBundle:
    """Load the training bundle described by a resolved ExperimentSpec."""
    from .benchmarks import parse_profile

    raw = getattr(spec, "raw", spec)
    benchmark = raw.get("benchmark") if isinstance(raw, Mapping) else None
    if not isinstance(benchmark, Mapping):
        raise DatasetSourceError("Resolved experiment does not contain a benchmark profile")
    profile = parse_profile(str(benchmark["name"]), dict(benchmark))
    from .methods import objective_from_mapping
    from .objectives import build_objective

    objective = objective_from_mapping(raw["method"]["objective"])
    signals = build_objective(objective).requirements.signals
    needs_retain = any("retain" in signal for signal in signals)
    return load_training_data(profile, roles=("forget", "retain") if needs_retain else ("forget",))
