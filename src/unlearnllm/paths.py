"""Resolve declared filesystem fields without rewriting Hub IDs or model outputs."""
from copy import deepcopy
import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_ROOT.parent
PROJECT_ROOT = SOURCE_ROOT.parent if SOURCE_ROOT.name == "src" else SOURCE_ROOT


def local_path(value, base=None):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base or Path.cwd()) / path).resolve()


def model_path(value, base=None, *, source=None):
    value = str(value)
    local = source == 'local' or source != 'huggingface' and (
        value.startswith(('/', '~', '.')) or local_path(value, base).exists())
    return str(local_path(value, base)) if local else value


def config_paths(config, base, *, portable=False):
    """Map schema-defined disk fields using the directory containing the config."""
    result = deepcopy(config)
    base = Path(base).resolve()

    def disk(mapping, key, *, model=False):
        if not isinstance(mapping, dict) or not mapping.get(key):
            return
        value = mapping[key]
        if model:
            value = model_path(value, base)
            if not Path(value).is_absolute():
                return
        path = local_path(value, base)
        relative = os.path.relpath(path, base)
        mapping[key] = (relative if relative.startswith('.') else './' + relative) if portable else str(path)

    def source(mapping):
        if isinstance(mapping, dict):
            for key in ('root', 'cache_dir'):
                disk(mapping, key)

    def evaluation(mapping):
        if not isinstance(mapping, dict):
            return
        for key in ('root', 'data_root', 'reference_records', 'runtime_dir', 'runtime_source'):
            disk(mapping, key)
        disk(mapping, 'tokenizer', model=True)
        source(mapping.get('source'))
        for key in ('options', 'forget', 'retain'):
            evaluation(mapping.get(key))
        reference = mapping.get('reference') or {}
        for key in ('models_root', 'records', 'cache_dir', 'local_dir'):
            disk(reference, key)
        for key in ('model', 'tokenizer'):
            disk(reference, key, model=True)

    model = result.get('model')
    if isinstance(model, dict):
        if model.get('source') == 'local':
            disk(model, 'name_or_path')
        elif model.get('source') is None:
            disk(model, 'name_or_path', model=True)
        disk(model, 'local_dir')
        disk(model, 'tokenizer', model=True)
        disk(model.get('reference'), 'path')
    benchmark = result.get('benchmark')
    if isinstance(benchmark, dict):
        for key in ('root', 'registry'):
            disk(benchmark, key)
        source(benchmark.get('source'))
        evaluation(benchmark.get('evaluation'))
    evaluation(result.get('evaluation'))
    method = result.get('method')
    if isinstance(method, dict):
        disk(method.get('refusal'), 'path')
        disk((method.get('preference') or {}).get('chosen'), 'path')
    training = result.get('training') or {}
    disk(training.get('idk'), 'refusal_path')
    disk(training.get('dpo'), 'chosen_path')
    output = result.get('output') or {}
    for key in ('root', 'directory', 'model_path'):
        disk(output, key)
    disk(result, 'output_dir')
    return result
