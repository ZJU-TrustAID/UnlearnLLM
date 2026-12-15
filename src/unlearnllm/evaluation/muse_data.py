"""Download/cache the official MUSE evaluation files on demand."""

from __future__ import annotations

import json
from pathlib import Path


MUSE_FILES = {
    "knowmem": {
        "forget_qa": "forget_qa",
        "forget_qa_icl": "forget_qa_icl",
        "retain_qa": "retain_qa",
        "retain_qa_icl": "retain_qa_icl",
    },
    "verbmem": {"forget": "forget"},
    "privleak": {"forget": "forget", "retain": "retain", "holdout": "holdout"},
}


def ensure_muse_data(root: str | Path, corpus: str, *, source_id: str | None = None, revision=None, required=None) -> Path:
    """Ensure MUSE metric files exist, downloading them from the Hub if needed."""
    root = Path(root)
    source_id = source_id or f"muse-bench/MUSE-{corpus.title()}"
    from .published_muse import PUBLISHED
    if source_id == f"muse-bench/MUSE-{corpus.title()}":
        revision = revision or PUBLISHED['corpora'][corpus]['data_revision']
    needed = [(config, filename, split) for config, splits in MUSE_FILES.items() for filename, split in splits.items()
              if (required is None or (config, filename) in required) and not (root/config/(filename+'.json')).exists()]
    if not needed:
        return root
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("MUSE evaluation data download requires the datasets package") from exc

    for config, splits in MUSE_FILES.items():
        target_dir = root / config
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename, split in splits.items():
            if required is not None and (config, filename) not in required:
                continue
            target = target_dir / f"{filename}.json"
            if target.exists():
                continue
            dataset = load_dataset(source_id, config, split=split, revision=revision)
            rows = [dict(row) for row in dataset]
            from .artifacts import write_json, digest
            write_json(target, rows)
            write_json(target.with_suffix('.source.json'), {'repository':source_id, 'revision':revision, 'data_digest':digest(rows)})
    return root
