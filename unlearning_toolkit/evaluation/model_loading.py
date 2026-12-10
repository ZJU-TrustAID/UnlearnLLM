"""Load either a full checkpoint or an adapter with its recorded base model."""

from pathlib import Path
import json

from ..runtime.devices import resolve_device
from ..model_paths import resolve_model_path, local_model_directory


def checkpoint_complete(directory):
    """Weight-only completeness for checkpoints with a separate tokenizer."""
    directory = Path(directory)
    try:
        config = json.loads((directory / "config.json").read_text())
        if not isinstance(config, dict) or not config:
            return False
        for name in ("model.safetensors", "pytorch_model.bin"):
            if (directory / name).exists():
                return (directory / name).is_file() and (directory / name).stat().st_size > 0
            index = directory / (name + ".index.json")
            if index.exists():
                mapping = json.loads(index.read_text()).get("weight_map")
                if not isinstance(mapping, dict) or not mapping:
                    return False
                return all(isinstance(shard, str) and shard and not Path(shard).is_absolute() and ".." not in Path(shard).parts
                           and (directory / shard).is_file() and (directory / shard).stat().st_size > 0 for shard in mapping.values())
    except (OSError, ValueError):
        return False
    return False


def resolve_tokenizer(source, revision=None):
    source = str(source)
    if Path(source).is_dir() or source.startswith(("/", ".", "~")):
        directory = Path(source).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Local tokenizer directory does not exist: {directory}")
        return str(directory)
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(source, revision=revision or "main",
            allow_patterns=["tokenizer*", "special_tokens_map.json", "added_tokens.json", "vocab*", "merges.txt", "spiece.model", "config.json"])
    except Exception as exc:
        raise RuntimeError(f"Unable to obtain tokenizer {source}. If access is restricted, obtain repository authorization and log in, "
                           f"or provide --tokenizer <matching-local-directory>. Original error: {exc}") from exc


def load_model(model_path, tokenizer=None, *, device=None, dtype="auto", revision=None, local_dir=None,
               tokenizer_source=None, tokenizer_revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("Invalid evaluation dtype")
    dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
    # Resolve a separately required tokenizer before downloading large weights.
    if tokenizer is None and tokenizer_source:
        tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer(tokenizer_source, tokenizer_revision))
    from ..paths import model_path as resolve_source
    model_path = resolve_source(model_path)
    if Path(model_path).is_absolute() and not Path(model_path).is_dir():
        raise FileNotFoundError(f"Local model directory does not exist: {model_path}")
    if local_dir is not None and not Path(model_path).is_dir() and not model_path.startswith(("/", ".", "~")):
        destination = Path(local_dir)
        candidates = [destination]
        if (revision or "main") == "main" and destination == local_model_directory(model_path) and len(model_path.split('/')) == 2:
            candidates.append(destination.parent.parent / model_path.split('/')[-1])
        found = next((candidate for candidate in candidates if tokenizer_source is not None and checkpoint_complete(candidate)), None)
        model_path = str(found) if found is not None else resolve_model_path(model_path, revision, local_dir=destination)
    path = Path(model_path)
    manifest_path = path / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_path, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if (path / "adapter_config.json").is_file():
        from peft import PeftConfig, PeftModel

        adapter = PeftConfig.from_pretrained(model_path)
        base_path = manifest.get("base_model") or adapter.base_model_name_or_path
        revision = manifest.get("revision") or adapter.revision
        from ..paths import local_path
        base_path = resolve_source(base_path, path)
        local_dir = manifest.get("base_model_local_dir")
        base_path = resolve_model_path(base_path, revision, local_dir=str(local_path(local_dir, path)) if local_dir else None)
        base = AutoModelForCausalLM.from_pretrained(base_path, revision=revision, torch_dtype=dtype)
        model = PeftModel.from_pretrained(base, model_path, is_trainable=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, revision=revision, torch_dtype=dtype)
    model.to(resolve_device(device))
    model.eval()
    return model, tokenizer
