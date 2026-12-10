"""Raw dataset sources used by benchmark training adapters."""

from __future__ import annotations

from .lang import terminal_tr as tr

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


class DatasetSourceError(ValueError):
    """Raised when a configured training data source cannot be read."""


@dataclass(frozen=True)
class SourceConfig:
    type: str = "huggingface"
    id: str | None = None
    root: str | None = None
    revision: str | None = None
    cache_dir: str | None = None
    config: str | None = None
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None, *, default_id: str | None = None):
        value = dict(value or {})
        return cls(
            type=str(value.get("type", "huggingface")).lower(),
            id=value.get("id", default_id),
            root=value.get("root"),
            revision=value.get("revision"),
            cache_dir=value.get("cache_dir"),
            config=value.get("config"),
            options=dict(value.get("options") or {}),
        )


class DatasetSource(ABC):
    """Read raw records without knowing a benchmark's field semantics."""

    def __init__(self, config: SourceConfig):
        self.config = config

    @abstractmethod
    def load_split(self, split: str, *, config: str | None = None) -> Iterable[Mapping[str, Any]]:
        ...


class HuggingFaceSource(DatasetSource):
    def load_split(self, split: str, *, config: str | None = None) -> Iterable[Mapping[str, Any]]:
        if not self.config.id:
            raise DatasetSourceError("Hugging Face source requires source.id")
        try:
            from datasets import load_dataset
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("Hugging Face sources require the datasets package") from exc

        kwargs: dict[str, Any] = {"split": split}
        if self.config.revision:
            kwargs["revision"] = self.config.revision
        if self.config.cache_dir:
            kwargs["cache_dir"] = self.config.cache_dir
        for key in ("streaming", "trust_remote_code"):
            if key in self.config.options:
                kwargs[key] = self.config.options[key]
        from .progress import phase
        import os
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
        # Log only the public endpoint host; never credentials or query strings.
        from urllib.parse import urlsplit
        detail = f"{self.config.id} / {config or self.config.config or 'default'} / {split} · {urlsplit(endpoint).hostname}"
        with phase("msg.loading.dataset", detail):
            loaded = load_dataset(self.config.id, config or self.config.config, **kwargs)
        if hasattr(loaded, "__len__"):
            print(tr("msg.data.records", p0=split, p1=len(loaded)), flush=True)
        if isinstance(loaded, Mapping) and "train" in loaded:
            loaded = loaded["train"]
        return loaded


class LocalFileSource(DatasetSource):
    _extensions = ("", ".jsonl", ".json", ".parquet", ".txt")

    def _path_for(self, split: str) -> Path:
        if not self.config.root:
            raise DatasetSourceError("Local source requires source.root")
        root = Path(self.config.root)
        explicit = self.config.options.get("files", {}).get(split)
        candidates = [root / explicit] if explicit else [root / split]
        candidates.extend(root / f"{split}{suffix}" for suffix in self._extensions[1:])
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"No local dataset file found for split {split!r} under {root}; "
            f"checked {[str(path) for path in candidates]}"
        )

    def load_split(self, split: str, *, config: str | None = None) -> Iterable[Mapping[str, Any]]:
        del config
        path = self._path_for(split)
        suffix = path.suffix.lower()
        if suffix == ".txt":
            return [{"text": path.read_text(encoding="utf-8")}]
        if suffix == ".parquet":
            try:
                from datasets import load_dataset
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("Parquet sources require the datasets package") from exc
            return load_dataset("parquet", data_files=str(path), split="train")
        if suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, list):
                return [{"text": row} if isinstance(row, str) else row for row in value]
            if isinstance(value, str):
                return [{"text": value}]
            if isinstance(value, Mapping):
                return [value]
            raise DatasetSourceError(f"JSON dataset {path} must contain an object or list")

        def rows():
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if isinstance(value, str):
                        yield {"text": value}
                        continue
                    if not isinstance(value, Mapping):
                        raise DatasetSourceError(f"{path}:{line_number} must contain a JSON object")
                    yield value

        return rows()


def build_source(config: SourceConfig) -> DatasetSource:
    if config.type == "huggingface":
        return HuggingFaceSource(config)
    if config.type == "local":
        return LocalFileSource(config)
    raise DatasetSourceError(f"Unknown dataset source type {config.type!r}")
