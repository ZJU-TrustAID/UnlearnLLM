"""Load either a full checkpoint or an adapter with its recorded base model."""

from pathlib import Path
import json

from ..runtime.devices import resolve_device
from ..model_paths import resolve_model_path, resolve_tokenizer
from ..model_snapshot import is_complete_model


def checkpoint_complete(directory):
    """Weight-only completeness for checkpoints with a separate tokenizer."""
    return is_complete_model(directory, require_tokenizer=False)


def load_model(model_path, tokenizer=None, *, device=None, dtype="auto", revision=None, local_dir=None,
               tokenizer_source=None, tokenizer_revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in {"auto", "float16", "bfloat16", "float32"}:
        raise ValueError("Invalid evaluation dtype")
    device = resolve_device(device)
    dtype = getattr(torch, dtype) if dtype != "auto" else "auto"
    # Resolve a separately required tokenizer before downloading large weights.
    if tokenizer is None and tokenizer_source:
        tokenizer = AutoTokenizer.from_pretrained(resolve_tokenizer(tokenizer_source, tokenizer_revision))
    from ..paths import model_path as resolve_source
    model_path = resolve_source(model_path)
    if Path(model_path).is_absolute() and not Path(model_path).is_dir():
        raise FileNotFoundError(f"Local model directory does not exist: {model_path}")
    if local_dir is not None and not Path(model_path).is_dir() and not model_path.startswith(("/", ".", "~")):
        model_path = resolve_model_path(model_path, revision, local_dir=local_dir, require_tokenizer=tokenizer is None)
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
        base_path = resolve_model_path(base_path, revision, require_tokenizer=False,
                                       local_dir=str(local_path(local_dir, path)) if local_dir else None)
        base = AutoModelForCausalLM.from_pretrained(base_path, revision=revision, torch_dtype=dtype)
        model = PeftModel.from_pretrained(base, model_path, is_trainable=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, revision=revision, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer
