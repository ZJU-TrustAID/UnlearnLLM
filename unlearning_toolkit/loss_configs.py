"""Public, model-free loss configuration objects."""
from dataclasses import dataclass
import math
from .updates import resolve_rmu_layers


def finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')


@dataclass(frozen=True)
class LossConfig:
    weight: float = 1.0
    name = ''
    scope = 'forget'
    def __post_init__(self):
        finite(self.weight, 'weight')
    def to_spec(self):
        return {'name': self.name, 'weight': self.weight, 'params': {}}


@dataclass(frozen=True)
class GALossConfig(LossConfig):
    name = 'ga'


@dataclass(frozen=True)
class NPOLossConfig(LossConfig):
    beta: float = .1
    name = 'npo'
    def __post_init__(self):
        super().__post_init__();finite(self.beta, 'beta', positive=True)
    def to_spec(self):
        return {**super().to_spec(), 'params': {'beta': self.beta}}


@dataclass(frozen=True)
class SimNPOLossConfig(NPOLossConfig):
    gamma: float = 0.0
    name = 'simnpo'
    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.gamma, bool) or not isinstance(self.gamma, (int, float)) or not math.isfinite(self.gamma):
            raise ValueError('gamma must be finite')
    def to_spec(self):
        return {**super().to_spec(), 'params': {'beta': self.beta, 'gamma': self.gamma}}


@dataclass(frozen=True)
class MELossConfig(LossConfig):
    name = 'me'


@dataclass(frozen=True)
class DPOLossConfig(NPOLossConfig):
    chosen_path: str | None = None
    name = 'dpo'


@dataclass(frozen=True)
class IDKLossConfig(LossConfig):
    refusal_path: str | None = None
    name = 'idk'


@dataclass(frozen=True)
class RMULossConfig(LossConfig):
    layers: tuple[int, ...] = (5, 6, 7)
    steering_coeff: float = 1.0
    retain_weight: float = 1.0
    name = 'rmu_steering'
    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, 'layers', tuple(resolve_rmu_layers(layers=self.layers)))
        finite(self.steering_coeff, 'steering_coeff');finite(self.retain_weight, 'retain_weight')


@dataclass(frozen=True)
class CELossConfig(LossConfig):
    name = 'ce'
    scope = 'retain'


@dataclass(frozen=True)
class KLLossConfig(LossConfig):
    temperature: float = 1.0
    name = 'kl'
    scope = 'retain'
    def __post_init__(self):
        super().__post_init__();finite(self.temperature, 'temperature', positive=True)
    def to_spec(self):
        return {**super().to_spec(), 'params': {'temperature': self.temperature}}


CONFIG_TYPES = {key: cls for key, cls in [('ga',GALossConfig),('npo',NPOLossConfig),('simnpo',SimNPOLossConfig),
    ('me',MELossConfig),('dpo',DPOLossConfig),('idk',IDKLossConfig),('rmu',RMULossConfig),
    ('ce',CELossConfig),('kl',KLLossConfig)]}


def loss_config(value, scope):
    if scope == 'retain' and (value is None or isinstance(value,str) and value.lower() == 'none'):
        return None
    if isinstance(value, LossConfig):
        result = value
    else:
        value = {'name':value} if isinstance(value,str) else dict(value) if isinstance(value,dict) else None
        if value is None or 'name' not in value:
            raise ValueError(f'{scope}_loss requires a loss config object or a name mapping')
        name = str(value.pop('name')).lower()
        if name not in CONFIG_TYPES:
            raise ValueError(f'Unsupported {scope} loss: {name}')
        result = CONFIG_TYPES[name](**value)
    if result.scope != scope:
        raise ValueError(f'{result.name} is not a {scope} loss')
    return result
