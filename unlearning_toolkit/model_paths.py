"""Local HF snapshots shared by training, reference models, and evaluation.

Path calculation is side-effect free. Only resolve_model_path downloads files.
Keep the revision directory convention compatible with alignment_toolkit.
"""

import hashlib
import os
from pathlib import Path
import re
from .model_snapshot import find_local_snapshot


ROOT = Path(__file__).resolve().parent.parent


def default_models_root(root=None):
    override = os.environ.get("TRUSTLLM_MODELS_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    root = Path(root) if root is not None else ROOT
    return (root.parent if (root.parent / "hub").is_dir() else root) / "models"


def local_model_directory(repo_id, revision=None, *, models_root=None):
    parts = str(repo_id).split("/")
    if len(parts) not in {1, 2} or any(
        not re.fullmatch(r"[\w.-]+", part) or part in {".", ".."} for part in parts
    ):
        raise ValueError("Invalid Hugging Face model ID")
    directory = (Path(models_root) if models_root is not None else default_models_root()) / repo_id
    revision = revision or "main"
    if revision != "main":
        name = re.sub(r"[^a-zA-Z0-9_.-]", "-", revision)[:40].strip(".-") or "revision"
        directory /= "revision-" + name + "-" + hashlib.sha256(revision.encode()).hexdigest()[:8]
    return directory.resolve()


def resolve_model_path(name_or_path, revision=None, *, source=None, local_dir=None):
    """Materialize explicit destinations; otherwise retain HF's default cache."""
    name_or_path = str(name_or_path)
    if source == "local" or (source is None and (
        name_or_path.startswith(("/", "~", ".")) or Path(name_or_path).is_dir()
    )):
        directory = Path(name_or_path).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Local model directory does not exist: {directory}")
        return str(directory)
    if not local_dir:
        return name_or_path
    destination = Path(local_dir).expanduser().resolve()
    local_snapshot = find_local_snapshot(name_or_path, destination, revision)
    if local_snapshot is not None:
        print(f"Using local model {name_or_path} ({revision or 'main'}): {local_snapshot}", flush=True)
        return str(local_snapshot)
    from huggingface_hub import snapshot_download

    print(f"Downloading {name_or_path} ({revision or 'main'}) to {destination}", flush=True)
    return str(snapshot_download(repo_id=name_or_path, revision=revision or "main", local_dir=str(destination)))
