"""Cheap, offline completeness checks for standard Transformers checkpoints.

Mirrored in unlearnllm so each toolkit remains independently installable.
Checks required files and shard coverage, not tensor contents or remote freshness.
"""

import json
from pathlib import Path


def _present(directory, name):
    path = directory / name
    return path.is_file() and path.stat().st_size > 0


def _read_object(directory, name):
    value = json.loads((directory / name).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def is_complete_tokenizer(directory):
    """Check the tokenizer independently of the model config and weights."""
    directory = Path(directory)
    try:
        _read_object(directory, "tokenizer_config.json")
        if (directory / "tokenizer.json").exists():
            return bool(_read_object(directory, "tokenizer.json"))
        return (any(_present(directory, name) for name in ("tokenizer.model", "spiece.model", "vocab.txt"))
                or (_present(directory, "vocab.json") and _present(directory, "merges.txt")))
    except (OSError, ValueError):
        return False


def is_complete_model(directory, *, require_tokenizer=True):
    directory = Path(directory)
    try:
        if not _read_object(directory, "config.json"):
            return False
        if require_tokenizer and not is_complete_tokenizer(directory):
            return False

        # Follow Transformers' format preference; do not accept a bin fallback
        # when a safetensors index exists but refers to missing shards.
        for weights in ("model.safetensors", "pytorch_model.bin"):
            if (directory / weights).exists():
                return _present(directory, weights)
            index = weights + ".index.json"
            if (directory / index).exists():
                mapping = _read_object(directory, index).get("weight_map")
                if not isinstance(mapping, dict) or not mapping:
                    return False
                for shard in mapping.values():
                    if not isinstance(shard, str) or not shard:
                        return False
                    path = Path(shard)
                    if path.is_absolute() or ".." in path.parts or not _present(directory, shard):
                        return False
                return True
        return False
    except (OSError, ValueError, UnicodeError):
        return False


def snapshot_candidates(repo_id, directory, revision=None):
    """Prefer the requested destination, then a complete legacy main snapshot.

    A canonical ``<root>/<org>/<name>`` destination can reuse ``<root>/<name>``.
    Explicit custom destinations and non-main revisions do not search siblings.
    This only reads files; callers keep downloading to their original destination.
    """
    directory = Path(directory)
    yield directory
    parts = str(repo_id).split('/')
    if ((revision or 'main') != 'main' or len(parts) != 2
            or any(part in {'', '.', '..'} for part in parts)
            or directory.parts[-2:] != tuple(parts)):
        return None
    yield directory.parent.parent / parts[-1]


def find_local_snapshot(repo_id, directory, revision=None, *, require_tokenizer=True):
    return next((path for path in snapshot_candidates(repo_id, directory, revision)
                 if is_complete_model(path, require_tokenizer=require_tokenizer)), None)
