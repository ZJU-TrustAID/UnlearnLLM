"""High-level training facade using the same YAML worker as the web console."""
from copy import deepcopy
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading

_PROCESS_TYPE = subprocess.Popen

from .paths import SOURCE_ROOT
from .yaml_config import Config
from .public_config import UNSET, PUBLIC_FIELDS, model_mapping, method_name
from .loss_configs import loss_config, RMULossConfig


class TrainingCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingResult:
    model_path: str
    config_path: str
    log_path: str
    status: str = 'succeeded'

    def __str__(self):
        return 'Training complete\nModel artifacts: ' + self.model_path

    @property
    def evaluation_config_path(self) -> str:
        return str(Path(self.config_path).with_name('evaluation_config.yaml'))


class Unlearner:
    """Explicit parameters override YAML, which overrides method defaults.

    All training runs in an owned subprocess. ``train(on_event=...)`` forwards
    live log events; ``cancel()`` may be called from another thread or callback.
    """
    def __init__(self, config=None, *, model=UNSET, benchmark=UNSET, learning_rate=UNSET,
                 forget_loss=UNSET, retain_loss=UNSET, gpus=UNSET, **parameters):
        from .config import load_yaml
        from .paths import config_paths, local_path
        caller = Path.cwd()
        if isinstance(config, Config):
            self.config_path = config.yaml_path
            raw = config.to_dict()
        elif isinstance(config,(str,Path)):
            self.config_path=Path(config).expanduser().resolve();raw=load_yaml(self.config_path)
        elif config is None or isinstance(config,dict):
            self.config_path=Path.cwd()/'<memory>';raw=deepcopy(config or {})
        else:raise TypeError('config must be a Config, YAML path or mapping')
        unknown=set(parameters)-PUBLIC_FIELDS-{'update','evaluation','reference_model'}
        if unknown:raise TypeError('Unknown Unlearner parameters: '+', '.join(sorted(unknown)))
        if model is not UNSET:
            override=config_paths({'model':model_mapping(model)}, caller)['model']
            # Preserve YAML precision/reference settings, replace model source/path.
            previous=model_mapping(raw['model']) if raw.get('model') else {}
            if 'local_dir' not in override:previous.pop('local_dir',None)
            raw['model']={**previous,**override}
        if benchmark is not UNSET:raw['benchmark']=config_paths({'benchmark':benchmark}, caller)['benchmark']
        if forget_loss is not UNSET:
            loss=loss_config(forget_loss,'forget')
            for field in ('chosen_path', 'refusal_path'):
                if getattr(loss, field, None):
                    loss=replace(loss, **{field:str(local_path(getattr(loss, field), caller))})
            previous=raw.get('method',{})
            if isinstance(previous,str):previous={'name':previous}
            raw['method']={**previous,'name':method_name(loss)}
            raw['forget_loss']=loss
            if isinstance(loss,RMULossConfig) and 'retain_weight' not in parameters:
                raw.pop('retain_weight',None)
        elif 'method' not in raw and 'forget_loss' not in raw:
            raw['method']={'name':'npo'}
        for key,value in [('learning_rate',learning_rate),('retain_loss',retain_loss),('gpus',gpus)]:
            if value is not UNSET:raw[key]=value
        if 'benchmark' not in raw:raw['benchmark']='tofu'
        for key,value in parameters.items():
            if key=='reference_model':
                if isinstance(raw.get('model'),str):raw['model']=model_mapping(raw['model'])
                raw.setdefault('model',{})['reference']={'mode':'path','path':str(Path(value).expanduser().resolve())}
            else:raw[key]=config_paths({key:value}, caller)[key]
        self._raw=raw
        self._lock=threading.Lock();self._running=False;self._process=None
        self._cancelled=threading.Event();self._closed=False
        # Fail invalid combinations immediately, without importing a model library.
        self._resolved=self.resolve()
        self._last_result=None

    def resolve(self):
        from .config import resolve_experiment
        return resolve_experiment(self._raw,config_path=self.config_path)

    @property
    def config(self):
        return deepcopy(self._resolved.raw)

    def validate(self, *, check_data=False):
        from .validation import validate_experiment
        return validate_experiment(self._resolved,check_data=check_data)

    def save_config(self,path):
        import yaml
        from .paths import config_paths
        path=Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config_paths(self.config,path.parent,portable=True),allow_unicode=True,sort_keys=False),encoding='utf-8')

    @staticmethod
    def _stop(process):
        if not isinstance(process,_PROCESS_TYPE):return
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait(timeout=5)
        # Clean descendants even when their leader already exited.
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass

    def cancel(self):
        with self._lock:
            if not self._running:return
            self._cancelled.set();process=self._process
        self._stop(process)

    def close(self):
        self.cancel()
        self._closed=True

    def __enter__(self):
        if self._closed:raise RuntimeError('Unlearner is closed')
        return self

    def __exit__(self,*exc):self.close()

    def train(self, *, on_event=None):
        import yaml
        with self._lock:
            if self._closed:raise RuntimeError('Unlearner is closed')
            if self._running:raise BlockingIOError('Training is already running')
            self._running=True;self._cancelled.clear()
        process=None
        try:
            spec=self.resolve()
            self._resolved=spec
            config=deepcopy(spec.raw)
            config['output'].update(root=str(Path(spec.output_dir).resolve()),layout='direct')
            config['output'].pop('directory',None)
            if config['output'].get('collision')!='overwrite':config['output']['collision']='error'
            directory=Path(tempfile.mkdtemp(prefix='unlearning-training-'))
            path=directory/'training.yaml';log_path=directory/'train.log'
            path.write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False),encoding='utf-8')
            env={**os.environ,'PYTHONUNBUFFERED':'1'}
            env['PYTHONPATH']=str(SOURCE_ROOT)+os.pathsep+env.get('PYTHONPATH','')
            ids=config['model'].get('visible_devices',[])
            if ids:env['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids))
            with self._lock:
                if self._cancelled.is_set():raise TrainingCancelled('Training cancelled')
                process=subprocess.Popen([sys.executable,'-u','-m','unlearnllm.cli','train','--config',str(path)],
                    cwd=str(Path.cwd()),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                    text=True,bufsize=1,start_new_session=True)
                self._process=process
            with log_path.open('w',encoding='utf-8') as handle:
                for line in process.stdout:
                    handle.write(line);handle.flush()
                    if on_event:on_event({'type':'log','line':line.rstrip('\r\n')})
            code=process.wait()
            if self._cancelled.is_set():raise TrainingCancelled('Training cancelled')
            if code:raise RuntimeError(f'Training failed (exit {code}); log: {log_path}')
            saved=json.loads((Path(spec.output_dir)/'training_result.json').read_text())
            result=TrainingResult(saved['model_path'],str(Path(spec.output_dir)/'training_config.yaml'),str(log_path))
            self._last_result=result
            return result
        except BaseException as error:
            self._stop(process)
            if 'spec' in locals():
                status_path=Path(spec.output_dir)/'status.json'
                if status_path.is_file():
                    state=json.loads(status_path.read_text())
                    if state.get('training')=='running':
                        from .evaluation.artifacts import write_json
                        write_json(status_path,{'training':'stopped' if self._cancelled.is_set() or isinstance(error,KeyboardInterrupt) else 'failed',
                                                'evaluation':'not_run','error':str(error)})
            raise
        finally:
            if process is not None:
                self._stop(process)
                if process.stdout:process.stdout.close()
            with self._lock:self._process=None;self._running=False

    def evaluate(self, model=None, **options):
        from .evaluation import BenchmarkEvaluator
        config=self.config
        selected=model or (self._last_result.model_path if self._last_result else config['model']['name_or_path'])
        return BenchmarkEvaluator(config).evaluate(selected,**options)
