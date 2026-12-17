"""YAML-backed, field-level overrides for the public unlearning API."""
from copy import deepcopy
from pathlib import Path

from .config import load_yaml, _merge
from .paths import config_paths, local_path
from .public_config import TRAINING_FIELDS, model_mapping


class Config:
    """Read YAML once and merge explicit overrides before loss defaults apply.

    Nested mappings merge by key. Lists, scalars and None replace the YAML
    value. Paths supplied in Python are relative to the caller's directory.
    """

    def __init__(self, yaml_path: str | Path, **overrides):
        self.yaml_path = Path(yaml_path).expanduser().resolve()
        base = load_yaml(self.yaml_path)
        cwd = Path.cwd()
        overrides = deepcopy(overrides)

        # A public top-level alias in YAML must not mask a nested override.
        training = overrides.get('training') or {}
        for key in TRAINING_FIELDS.intersection(training):
            if key not in overrides:
                base.pop(key, None)
        if 'model' in overrides:
            if isinstance(base.get('model'), str):
                base['model'] = model_mapping(base['model'], self.yaml_path.parent)
            model = model_mapping(overrides['model'], cwd)
            overrides['model'] = model
            if 'name_or_path' in model and isinstance(base.get('model'), dict):
                base['model'].pop('local_dir', None)
                if 'source' not in model and base['model'].get('source') == 'local':
                    model['source'] = 'local'
            for field, alias in [('visible_devices', 'gpus'), ('dtype', 'dtype')]:
                if field in model and alias not in overrides:
                    base.pop(alias, None)

        for key in ('forget_loss', 'retain_loss'):
            loss = overrides.get(key)
            if not isinstance(loss, dict):
                continue
            if isinstance(base.get(key), str):
                base[key] = {'name': base[key]}
            # A different objective has its own set of valid parameters.
            if 'name' in loss and loss['name'] != (base.get(key) or {}).get('name'):
                base.pop(key, None)
            for field in ('chosen_path', 'refusal_path'):
                if loss.get(field):
                    loss[field] = str(local_path(loss[field], cwd))
        self._values = _merge(base, config_paths(overrides, cwd))

    def to_dict(self) -> dict:
        """Return an independent copy before trainer normalization."""
        return deepcopy(self._values)
