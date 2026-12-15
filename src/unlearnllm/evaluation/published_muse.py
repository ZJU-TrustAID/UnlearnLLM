"""Pinned official reference AUC; only selected for matching evaluation inputs."""
import json
from pathlib import Path
from .artifacts import digest

PUBLISHED = json.loads(Path(__file__).with_name('muse_published.json').read_text())


class PublishedReferenceMismatch(ValueError):
    pass


def model_lineage(model_path):
    """Use saved provenance, never directory-name heuristics."""
    value = str(model_path)
    path = Path(value).expanduser()
    if not path.is_dir():
        return value
    for parent in (path, path.parent):
        manifest = parent / 'model_manifest.json'
        if manifest.is_file():
            data = json.loads(manifest.read_text())
            if data.get('base_model'): return data['base_model']
        config = parent / 'training_config.yaml'
        if config.is_file():
            import yaml
            data = yaml.safe_load(config.read_text()) or {}
            return (data.get('model') or {}).get('name_or_path')
    return None


def prepare_published_reference(evaluator, model_path, evaluation):
    entry = PUBLISHED['corpora'][evaluator.corpus]
    lineage = model_lineage(model_path)
    if lineage != entry['target_model']:
        raise PublishedReferenceMismatch('Automatic MUSE reference AUC requires matching official target-model lineage. '
                         'Provide a matching reference_model/reference_records or reference_auc with its source.')
    if evaluator.protocol != 'official' or evaluator.privacy_context_mode != 'official' or evaluator.max_samples is not None:
        raise PublishedReferenceMismatch('Published MUSE AUC requires the full official privacy dataset and full-context protocol; provide a matched reference for other settings.')
    # A custom tokenizer may change the attack. Do not silently assume it matches.
    if evaluation.get('tokenizer') != 'meta-llama/Llama-2-7b-hf':
        raise PublishedReferenceMismatch('Automatic published MUSE AUC requires the official Llama2 tokenizer ID; '
                         'for a local/custom tokenizer provide a matched reference or explicit reference_auc and source.')
    if evaluation.get('dtype') != 'float32':
        raise PublishedReferenceMismatch('Published MUSE reference uses official float32 evaluation. Use --dtype float32 or supply a reference matched to your precision.')
    evaluator.validate_data()
    actual = digest({role:evaluator._read('privleak', role) for role in ('forget','retain','holdout')})
    if actual != entry['privacy_data_digest']:
        raise PublishedReferenceMismatch('MUSE privacy data differ from the pinned official reference. Provide a matched reference.')
    evaluator.reference_auc = entry['reference_auc']
    evaluator.reference_auc_provenance = {
        'kind':'published_official', 'source':PUBLISHED['source'], 'revision':PUBLISHED['revision'],
        'dtype':'float32', 'corpus':evaluator.corpus, 'data_revision':entry['data_revision'],
        'data_digest':actual, 'target_model':lineage, 'tokenizer':evaluation['tokenizer'],
        'validation':'model lineage, full data digest and protocol checked; published baseline not recomputed',
    }
