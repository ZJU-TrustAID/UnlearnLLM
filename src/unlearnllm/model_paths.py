"""Local HF snapshots shared by training, reference models, and evaluation.

Path calculation is side-effect free. Model and tokenizer downloads are explicit.
Keep the revision directory convention compatible with alignllm.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from .paths import PROJECT_ROOT as ROOT
from .model_snapshot import find_local_snapshot, is_complete_tokenizer, snapshot_candidates

MUSE_TARGETS = ("muse-bench/MUSE-News_target", "muse-bench/MUSE-Books_target")
MUSE_TOKENIZER = "meta-llama/Llama-2-7b-hf"
TOKENIZER_FILES = (
    "tokenizer_config.json", "tokenizer.json", "tokenizer.model", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "spiece.model", "chat_template.jinja",
)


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


def resolve_model_path(name_or_path, revision=None, *, source=None, local_dir=None, require_tokenizer=True):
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
    local_snapshot = find_local_snapshot(name_or_path, destination, revision, require_tokenizer=require_tokenizer)
    if local_snapshot is not None:
        print(f"Using local model {name_or_path} ({revision or 'main'}): {local_snapshot}", flush=True)
        return str(local_snapshot)
    from huggingface_hub import snapshot_download

    print(f"Downloading {name_or_path} ({revision or 'main'}) to {destination}", flush=True)
    return str(snapshot_download(repo_id=name_or_path, revision=revision or "main", local_dir=str(destination)))


_shared_tokenizers = ContextVar("shared_tokenizers", default=False)


@contextmanager
def shared_tokenizers():
    """Use the project model store only for the current Web or Hub job."""
    token = _shared_tokenizers.set(True)
    try:
        yield
    finally:
        _shared_tokenizers.reset(token)


def web_model_location(model):
    destination = Path(model["local_dir"]).resolve()
    separate = bool(model.get("tokenizer"))
    snapshot = find_local_snapshot(model["name_or_path"], destination, model.get("revision"),
                                   require_tokenizer=not separate)
    if snapshot is None:
        return destination, False
    return snapshot, not separate or is_complete_tokenizer(snapshot)


def _copy_tokenizer(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        for name in TOKENIZER_FILES:
            if (source / name).is_file():
                shutil.copyfile(source / name, Path(temporary) / name)
        for path in Path(temporary).iterdir():
            path.replace(destination / path.name)
    if not is_complete_tokenizer(destination):
        raise ValueError(f"Incomplete tokenizer files in {destination}")


def resolve_tokenizer(source, revision=None, *, model=None):
    source = str(source)
    if Path(source).is_dir() or source.startswith(("/", ".", "~")):
        directory = Path(source).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Local tokenizer directory does not exist: {directory}")
        return str(directory)
    options = {}
    if _shared_tokenizers.get():
        tokenizer_dir = local_model_directory(source, revision)
        destination = None
        if (model and model.get("source") == "huggingface" and model.get("local_dir")
                and model.get("name_or_path") in MUSE_TARGETS and source == MUSE_TOKENIZER):
            destination, _ = web_model_location(model)
            if is_complete_tokenizer(destination):
                return str(destination)
        for candidate in snapshot_candidates(source, tokenizer_dir, revision):
            if is_complete_tokenizer(candidate):
                print(f"Using local tokenizer {source}: {candidate}", flush=True)
                if destination is not None:
                    _copy_tokenizer(candidate, destination)
                    return str(destination)
                return str(candidate)
        destination = destination or tokenizer_dir
        print(f"Downloading tokenizer {source} to {destination}", flush=True)
        options["local_dir"] = str(destination)
        options["allow_patterns"] = list(TOKENIZER_FILES)
    else:
        # Preserve the existing Hugging Face cache behavior for CLI and Python callers.
        options["allow_patterns"] = ["tokenizer*", "special_tokens_map.json", "added_tokens.json",
                                     "vocab*", "merges.txt", "spiece.model", "config.json"]
    from huggingface_hub import snapshot_download
    try:
        directory = snapshot_download(source, revision=revision or "main", **options)
        if "local_dir" in options and not is_complete_tokenizer(directory):
            raise ValueError(f"Incomplete tokenizer files in {directory}")
        return str(directory)
    except Exception as exc:
        raise RuntimeError(f"Unable to obtain tokenizer {source}. If access is restricted, obtain repository authorization and log in, "
                           f"or set model.tokenizer (training) or --tokenizer (evaluation) to a matching local directory. Original error: {exc}") from exc
