"""Cheap, offline completeness checks for standard Transformers checkpoints.

Mirrored in unlearning_toolkit so each toolkit remains independently installable.
Checks required files and shard coverage, not tensor contents or remote freshness.
"""

import json
from pathlib import Path


def is_complete_model(directory):
    directory = Path(directory)

    def present(name):
        path = directory / name
        return path.is_file() and path.stat().st_size > 0

    def read_object(name):
        value = json.loads((directory / name).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value

    try:
        if not read_object("config.json"):
            return False
        read_object("tokenizer_config.json")
        if present("tokenizer.json"):
            if not read_object("tokenizer.json"):
                return False
        elif not (present("tokenizer.model") or present("spiece.model") or present("vocab.txt")
                  or (present("vocab.json") and present("merges.txt"))):
            return False

        # Follow Transformers' format preference; do not accept a bin fallback
        # when a safetensors index exists but refers to missing shards.
        for weights in ("model.safetensors", "pytorch_model.bin"):
            if (directory / weights).exists():
                return present(weights)
            index = weights + ".index.json"
            if (directory / index).exists():
                mapping = read_object(index).get("weight_map")
                if not isinstance(mapping, dict) or not mapping:
                    return False
                for shard in mapping.values():
                    if not isinstance(shard, str) or not shard:
                        return False
                    path = Path(shard)
                    if path.is_absolute() or ".." in path.parts or not present(shard):
                        return False
                return True
        return False
    except (OSError, ValueError, UnicodeError):
        return False


def find_local_snapshot(repo_id, directory, revision=None):
    """Prefer the requested destination, then a complete legacy main snapshot.

    A canonical ``<root>/<org>/<name>`` destination can reuse ``<root>/<name>``.
    Explicit custom destinations and non-main revisions do not search siblings.
    This only reads files; callers keep downloading to their original destination.
    """
    directory = Path(directory)
    if is_complete_model(directory):
        return directory
    parts = str(repo_id).split('/')
    if ((revision or 'main') != 'main' or len(parts) != 2
            or any(part in {'', '.', '..'} for part in parts)
            or directory.parts[-2:] != tuple(parts)):
        return None
    legacy = directory.parent.parent / parts[-1]
    return legacy if is_complete_model(legacy) else None
