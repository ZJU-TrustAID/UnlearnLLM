"""Build a standalone evaluation configuration from a resolved training run."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def _tofu_family(raw):
    explicit = (raw.get('evaluation', {}).get('options') or {}).get('model_family')
    name = str(raw['model']['name_or_path']).lower()
    if explicit in {'llama2-7b', 'phi'}:
        return explicit
    if 'tofu_ft_llama2-7b' in name:
        return 'llama2-7b'
    if 'tofu_ft_phi-1.5' in name:
        return 'phi'
    return None


def build_evaluation_config(spec, model_path):
    raw = deepcopy(spec.raw)
    run_dir = Path(spec.output_dir).expanduser().resolve()
    profile = raw['benchmark']
    benchmark = profile['name']
    evaluation = raw.setdefault('evaluation', {})
    evaluation.update(enabled=True, after_training=False, reference_only=False)
    evaluation.setdefault('collision', 'error')
    evaluation['root'] = str(Path(evaluation.get('root') or run_dir/'evaluation').expanduser().resolve())
    evaluation.setdefault('roles', ['forget', 'retain'])
    options = evaluation.setdefault('options', {})
    reference = evaluation.setdefault('reference', {})
    # Reference discovery needs the original model lineage; the target artifact
    # is stored separately rather than overwriting model.name_or_path.
    raw['output'].update(root=str(run_dir.parent), directory=str(run_dir),
                         model_path=str(Path(model_path).expanduser().resolve()))
    if benchmark == 'tofu':
        source = profile.get('source') or {}
        official_data = source.get('type') == 'huggingface' and source.get('id') == 'locuslab/TOFU'
        if official_data:
            profile['source'] = {'type':'local', 'root':str(ROOT/'data/evaluation/tofu')}
            profile['root'] = profile['source']['root']
            options.setdefault('auto_download', True)
        evaluation.setdefault('protocol', 'tofu' if official_data else profile.get('evaluation', {}).get('protocol', 'basic'))
        family = _tofu_family(raw)
        options.setdefault('scoring_mode', 'official' if family and official_data else 'native')
        options.setdefault('model_family', family or 'custom')
        options.setdefault('batch_size', 1)
        options.setdefault('max_length', 200 if options['scoring_mode']=='official' else raw.get('training', {}).get('max_length', 512))
        options.setdefault('max_new_tokens', 200 if options['scoring_mode']=='official' else min(128, options['max_length']//2))
        if options['scoring_mode']=='official':options.setdefault('generation_max_length', 200)
        options.setdefault('allow_partial', False)
        options.setdefault('allow_legacy_reference', False)
        split = str(profile['splits']['forget']).removesuffix('_perturbed')
        if official_data:
            set_tofu_split(raw, split)
        else:
            # Local/custom data retain their actual split names and directories.
            evaluation.setdefault('forget', {}).setdefault('options', {}).setdefault('split', profile['splits']['forget'])
    elif benchmark == 'muse':
        source = profile.get('source') or {}
        source_id = source.get('id', '')
        corpus = profile.get('options', {}).get('corpus') or ('books' if source_id.lower().endswith('books') else 'news')
        profile.setdefault('options', {})['corpus'] = corpus
        official_data = source.get('type') == 'huggingface' and source_id == f'muse-bench/MUSE-{corpus.title()}'
        if official_data:
            options.setdefault('data_root', str(ROOT/f'data/evaluation/muse/{corpus}'))
            options.setdefault('auto_download', True)
        options.setdefault('protocol', 'official' if official_data else 'muse')
        options.setdefault('privacy_context_mode', 'official' if official_data else 'sliding')
        options.setdefault('max_length', 4096)
        options.setdefault('privacy_max_length', 4096)
        options.setdefault('max_new_tokens', 32)
        options.setdefault('verbmem_max_new_tokens', 128)
        options.setdefault('batch_size', 1)
        options.setdefault('allow_partial', False)
        official_model = str(raw['model']['name_or_path']) == f'muse-bench/MUSE-{corpus.title()}_target'
        if official_model and official_data:
            evaluation.setdefault('tokenizer', 'meta-llama/Llama-2-7b-hf')
            evaluation.setdefault('dtype', 'float32')
            reference.setdefault('published', 'auto')
    if benchmark in {'tofu','muse'}:
        from .catalog import metric_selection
        configured = evaluation.get('metrics')
        explicit_metrics = configured is not None
        if configured is None and benchmark == 'tofu' and evaluation.get('protocol') == 'basic':
            configured = ['probability','rouge_l']
        if isinstance(configured, list):
            aliases = ({'rouge':['rouge_l']} if benchmark=='tofu' else
                       {'knowmem':['knowmem_f','knowmem_r'], 'verbmem':['verbmem_f'], 'privacy':['privacy_auc','privleak']})
            configured = [name for item in configured for name in aliases.get(item,[item])]
        evaluation['metrics'] = metric_selection(benchmark, configured, forget_quality=None if explicit_metrics else evaluation.get('forget_quality'))
        evaluation.pop('forget_quality', None)
    return raw


def set_tofu_split(raw, split):
    canonical = split.removesuffix('_perturbed')
    retain = {'forget01':'retain99', 'forget05':'retain95', 'forget10':'retain90'}.get(canonical)
    if retain is None:
        raise ValueError('TOFU --split must be forget01, forget05 or forget10 (optionally suffixed _perturbed)')
    profile = raw['benchmark']
    profile.setdefault('splits', {}).update(forget=canonical, retain=retain)
    evaluation = raw.setdefault('evaluation', {})
    full = evaluation.get('protocol', profile.get('evaluation', {}).get('protocol')) == 'tofu'
    forget = evaluation.setdefault('forget', {}).setdefault('options', {})
    forget['split'] = canonical + '_perturbed' if full else canonical
    forget['perturbed_split'] = canonical + '_perturbed'
    if full:
        evaluation.setdefault('retain', {}).setdefault('options', {})['split'] = 'retain_perturbed'


def save_evaluation_config(spec, model_path, path=None):
    import yaml
    destination = Path(path or Path(spec.output_dir)/'evaluation_config.yaml')
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = build_evaluation_config(spec, model_path)
    from ..paths import config_paths
    text = yaml.safe_dump(config_paths(config, destination.parent, portable=True), sort_keys=False, allow_unicode=True)
    if config['benchmark']['name'] == 'tofu' and 'forget_quality' not in config['evaluation']['metrics']:
        lines = text.splitlines(keepends=True)
        start = lines.index('evaluation:\n')
        index = lines.index('  metrics:\n', start) + 1
        while index < len(lines) and lines[index].startswith('  - '):
            index += 1
        lines.insert(index, '  # - forget_quality  # Optional; requires a matching retain-only reference.\n')
        text = ''.join(lines)
    fd, temp = tempfile.mkstemp(prefix='.'+destination.name, dir=destination.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            handle.write(text)
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    return destination


def export_from_output(directory, path=None, *, overwrite=False):
    """Backfill an existing run without loading models or starting training."""
    import json
    from ..config import load_experiment
    selected = Path(directory).expanduser().resolve()
    run = selected if (selected/'training_config.yaml').is_file() else selected.parent
    config_path = run/'training_config.yaml'
    if not config_path.is_file():
        raise FileNotFoundError('No training_config.yaml found for ' + str(selected))
    result_path = run/'training_result.json'
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    checkpoint = lambda folder: (folder/'config.json').is_file() or (folder/'adapter_config.json').is_file()
    model_path = (selected if selected != run and checkpoint(selected)
                  else run/'final' if checkpoint(run/'final') else run if checkpoint(run)
                  else result.get('model_path'))
    if not model_path:
        raise ValueError('No saved model_path found; provide the final model directory')
    spec = load_experiment(config_path, collision='overwrite')
    destination = Path(path).expanduser().resolve() if path else run/'evaluation_config.yaml'
    if destination.exists() and not overwrite:
        raise FileExistsError('Evaluation config exists; choose another --out or use --overwrite: ' + str(destination))
    if destination in {config_path, result_path}:
        raise ValueError('Evaluation export must not overwrite training metadata')
    return save_evaluation_config(spec, model_path, destination)
