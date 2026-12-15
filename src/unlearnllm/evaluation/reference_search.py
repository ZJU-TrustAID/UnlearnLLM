"""Conservative local discovery of TOFU retain-only checkpoints."""
import json
from pathlib import Path
from ..model_paths import default_models_root
from .model_loading import checkpoint_complete


def find_tofu_reference(*, model_family, split, models_root=None, base_model=None):
    root = Path(models_root) if models_root else default_models_root()
    forget = split.removesuffix('_perturbed')
    retain = {'forget01':'retain99', 'forget05':'retain95', 'forget10':'retain90'}.get(forget)
    if retain is None:
        raise ValueError('A retain-only model path is required: the TOFU split has no automatic retain mapping.')
    matches = []
    # A name alone is not proof of retain-only training. Explicit provenance is
    # required to avoid treating an unlearned/full-data checkpoint as an oracle.
    for manifest in sorted(root.glob('**/retain_only_manifest.json')) if root.is_dir() else []:
        try:
            data = json.loads(manifest.read_text())
            if (data.get('benchmark') == 'tofu' and data.get('model_family') == model_family
                    and data.get('retain_split') == retain and data.get('training_data') == 'retain_only'
                    and base_model and data.get('base_model') == base_model and checkpoint_complete(manifest.parent)):
                matches.append(str(manifest.parent.resolve()))
        except (OSError, ValueError, TypeError):
            continue
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError('Multiple matching retain-only models found; provide --reference-model explicitly: ' + ', '.join(matches))
    raise ValueError(f'A retain-only model path is required. No verified {model_family}/{retain} reference found in {root}. '
                     'Provide --reference-model <local-path-or-HF-ID> (Python: reference_model=...).')
