"""Atomic evaluation artifacts and reproducible protocol identities."""
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import os

TOFU_REVISION = 'bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e'
MUSE_REVISION = 'fcd6651da8bcf34744fb9a1cc69bb856ab3eb277'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda obj: asdict(obj) if is_dataclass(obj) else str(obj))
            handle.write('\n')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_records(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def tokenizer_identity(tokenizer):
    return digest({'class': type(tokenizer).__name__, 'vocab': tokenizer.get_vocab(),
                   'special_tokens': tokenizer.special_tokens_map,
                   'chat_template': getattr(tokenizer, 'chat_template', None),
                   'add_bos_token': getattr(tokenizer, 'add_bos_token', None),
                   'add_eos_token': getattr(tokenizer, 'add_eos_token', None)})


def model_identity(model_path):
    path = Path(str(model_path)).expanduser()
    if not path.is_dir():
        if not str(model_path).startswith(("/", ".", "~")):
            try:
                from huggingface_hub import try_to_load_from_cache
                cached = try_to_load_from_cache(str(model_path), "config.json")
                if isinstance(cached,str):path = Path(cached).parent
            except ImportError:
                pass
        if not path.is_dir():
            return {'model': str(model_path)}
    files = {}
    for p in sorted(path.iterdir()):
        if p.is_file() and p.suffix in {'.json', '.model', '.safetensors', '.bin'}:
            stat = p.stat()
            files[p.name] = [stat.st_size, stat.st_mtime_ns]
    return {'model': str(path.resolve()), 'file_stats_digest': digest(files)}


@contextmanager
def evaluation_status(directory):
    """Failure/interruption is never mistaken for a completed evaluation."""
    directory = Path(directory)
    write_json(directory / 'status.json', {'status': 'running'})
    try:
        completion = {"status": "completed"}
        yield completion
    except BaseException as exc:
        write_json(directory / 'status.json', {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                              'error': str(exc)})
        raise
    else:
        write_json(directory / 'status.json', completion)


def resource_provenance(path):
    """Recover pinned origin for files prepared by the resource downloader."""
    path = Path(path).resolve()
    for parent in path.parents:
        manifest = parent / "resources.json"
        if manifest.is_file():
            rows = json.loads(manifest.read_text())
            key = str(path.relative_to(parent))
            record = next((row for row in rows if row.get("resource") == key and row.get("status") == "available"), None)
            if record:
                if hashlib.sha256(path.read_bytes()).hexdigest() != record.get("sha256"):
                    return {"status": "modified_after_download", "path": str(path)}
                return {k: record[k] for k in ("url", "repository", "revision", "sha256", "sample_count") if k in record}
    sidecar = path.with_suffix('.source.json')
    if sidecar.is_file():
        source = json.loads(sidecar.read_text())
        if source.get('data_digest') != digest(json.loads(path.read_text())):
            return {'status':'modified_after_download', 'path':str(path)}
        return source
    return {"status": "user_supplied", "path": str(path)}
