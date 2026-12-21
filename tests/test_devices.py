"""Automatic device selection uses only the worker's visible CUDA devices."""
import sys
from types import SimpleNamespace

import pytest

from unlearnllm.runtime.devices import resolve_device


def cuda_stub(monkeypatch, free_memory):
    queries = []
    def mem_get_info(index):
        queries.append(index)
        return free_memory[index], 100
    cuda = SimpleNamespace(is_available=lambda: bool(free_memory), device_count=lambda: len(free_memory), mem_get_info=mem_get_info)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return queries


def test_mps_explicit_and_auto(monkeypatch):
    cuda_stub(monkeypatch, [])
    mps = SimpleNamespace(is_available=lambda: False)
    sys.modules['torch'].backends = SimpleNamespace(mps=mps)
    assert resolve_device('auto') == 'cpu'
    with pytest.raises(ValueError, match='MPS'):
        resolve_device('mps')
    mps.is_available = lambda: True
    assert resolve_device('mps') == resolve_device('auto') == 'mps'
    assert resolve_device('cpu') == 'cpu'


@pytest.mark.parametrize('benchmark', ['tofu', 'muse'])
def test_web_and_hub_mps_configs(tmp_path, benchmark):
    from unlearnllm import training_config, hub_adapter

    params = {'benchmark': benchmark, 'device_map': 'auto', 'mixed_precision': 'bf16'}
    payload = {**params, 'device': 'mps', 'model_source': 'huggingface', 'model': 'org/model'}
    web = training_config.build_training_config(payload, 'preview')
    hub = hub_adapter.build_experiment_config({
        'chapter': '5-1', 'toolkit': 'unlearning', 'common': {'device': 'mps'},
        'chapter_params': params, 'models': {'default': {'source': 'hf', 'repo': 'org/model'}},
    }, tmp_path)
    for config in (web, hub):
        assert config['model']['device'] == 'mps' and config['model']['device_map'] is None
        assert config['model']['dtype'] == 'float32'
        assert config['training']['mixed_precision'] == 'no'
    with pytest.raises(ValueError):
        training_config.build_training_config({**payload, 'gpus': [0]}, 'preview')


def test_auto_uses_freest_visible_device(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,3")
    queries = cuda_stub(monkeypatch, [10, 80])
    assert resolve_device() == "cuda:1"  # logical 1, never host index 3 or 7
    assert queries == [0, 1]


def test_cpu_fallback(monkeypatch):
    cuda_stub(monkeypatch, [])
    assert resolve_device() == "cpu"


def test_tie_is_stable_and_explicit_choice_is_preserved(monkeypatch):
    queries = cuda_stub(monkeypatch, [50, 50])
    assert resolve_device() == "cuda:0"
    queries.clear()
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device("cpu") == "cpu"
    assert queries == []
    with pytest.raises(ValueError):
        resolve_device("cuda:bad")


def test_visible_device_selection_is_applied_before_cuda(monkeypatch):
    from unlearnllm.runtime.devices import apply_visible_devices, normalize_gpus
    import os
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','7,3')
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:False)))
    apply_visible_devices([])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='7,3'
    apply_visible_devices([1,3])
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1,3'
    assert normalize_gpus('1, 3')==[1,3]
    for invalid in [[1,1],[-1],[True],[1.2],'1,,3']:
        with pytest.raises(ValueError):normalize_gpus(invalid)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda:True)))
    with pytest.raises(RuntimeError):apply_visible_devices([0])
