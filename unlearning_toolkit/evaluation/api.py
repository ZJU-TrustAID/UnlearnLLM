"""Independent benchmark evaluation, shared by CLI and Python callers."""
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path

from .artifacts import write_json
from .orchestrator import EvaluationOrchestrator


class EvaluationReport:
    def __init__(self, benchmark, model, results):
        self.benchmark, self.model, self.results = benchmark, str(model), results

    def to_dict(self):
        results = {role: asdict(result) if is_dataclass(result) else result for role, result in self.results.items()}
        return {'benchmark': self.benchmark, 'model': self.model, 'results': results}

    def save(self, path):
        write_json(path, self.to_dict())

    def __str__(self):
        lines = [f'{self.benchmark.upper()} evaluation', f'Model: {self.model}']
        for role, result in self.results.items():
            lines += ['', role]
            if hasattr(result, 'metrics'):
                lines += [f'{key}: {value:.6g}' if isinstance(value, (int, float)) else f'{key}: {value}' for key, value in result.metrics.items()]
                if result.metadata.get('missing_metrics'):
                    lines.append('Not run: ' + ', '.join(result.metadata['missing_metrics']))
                if result.metadata.get('reference_records') and not result.metadata.get('reference_verified'):
                    lines.append('Legacy reference lacks complete metadata; independently verify compatibility.')
                provenance = result.metadata.get('reference_auc_provenance')
                if isinstance(provenance, dict) and provenance.get('kind') == 'published_official':
                    lines.append('Reference AUC: published official baseline (' + provenance['source'] + ')')
                elif result.metadata.get('reference_auc') is not None and not result.metadata.get('reference_verified'):
                    lines.append('Reference AUC was supplied manually; independently verify compatibility.')
                if result.metadata.get('max_samples'):
                    lines.append('Subset check; this is not a full-dataset result.')
            else:
                lines.append(json.dumps(result, ensure_ascii=False))
        return '\n'.join(lines)


class BenchmarkEvaluator:
    benchmark = None

    def __init__(self, config, *, metrics=None, forget_quality=None):
        from ..config import load_experiment, resolve_experiment
        self.spec = (resolve_experiment(config, collision='overwrite') if isinstance(config, dict)
                     else load_experiment(config, collision='overwrite'))
        if metrics is not None or forget_quality is not None:
            from .catalog import metric_selection
            benchmark = self.spec.raw['benchmark']['name']
            self.spec.raw.setdefault('evaluation', {})['metrics'] = metric_selection(benchmark, metrics, forget_quality=forget_quality)
            if forget_quality is not None:self.spec.raw['evaluation']['forget_quality'] = forget_quality
        if self.benchmark and self.spec.raw['benchmark']['name'] != self.benchmark:
            raise ValueError(f'{type(self).__name__} requires benchmark: {self.benchmark}')

    @classmethod
    def from_output(cls, directory):
        directory = Path(directory).expanduser().resolve()
        path = next((p for folder in (directory, directory.parent)
                     for p in (folder/'evaluation_config.yaml', folder/'training_config.yaml') if p.is_file()), None)
        if path is None:raise FileNotFoundError("No saved training_config.yaml found for " + str(directory))
        instance=cls(path)
        instance._output_model=instance.spec.raw.get('output', {}).get('model_path') or str(directory)
        return instance

    def evaluate(self, model=None, *, reference_model=None, reference_records=None, metrics=None, forget_quality=None):
        from copy import deepcopy
        model=model or getattr(self,"_output_model",None) or self.spec.raw.get("output", {}).get("model_path")
        if model is None:raise ValueError("Provide a model path or construct with from_output")
        from ..paths import model_path, local_path
        model = model_path(model)
        spec = deepcopy(self.spec)
        if metrics is not None or forget_quality is not None:
            from .catalog import metric_selection
            evaluation = spec.raw.setdefault('evaluation', {})
            evaluation['metrics'] = metric_selection(spec.raw['benchmark']['name'], metrics if metrics is not None else evaluation.get('metrics'), forget_quality=forget_quality)
            if forget_quality is not None:evaluation['forget_quality'] = forget_quality
        if reference_model or reference_records:
            reference = spec.raw.setdefault('evaluation', {}).setdefault('reference', {})
            if reference_model:reference['model'] = model_path(reference_model)
            if reference_records:reference['records'] = str(local_path(reference_records))
        results = EvaluationOrchestrator().run(spec, {'model_path': str(model)})
        return EvaluationReport(spec.raw['benchmark']['name'], model, results)

    def prepare_reference(self, model=None):
        from copy import deepcopy
        spec = deepcopy(self.spec)
        evaluation = spec.raw.setdefault('evaluation', {})
        evaluation['reference_only'] = True
        evaluation['roles'] = ['forget']
        if model:
            from ..paths import model_path
            evaluation.setdefault('reference', {})['model'] = model_path(model)
        results = EvaluationOrchestrator().run(spec)
        return EvaluationReport(spec.raw['benchmark']['name'], model or 'reference', results)


class TofuEvaluator(BenchmarkEvaluator):
    benchmark = 'tofu'


class MuseEvaluator(BenchmarkEvaluator):
    benchmark = 'muse'
