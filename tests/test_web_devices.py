import subprocess
from unittest.mock import patch

import pytest

from unlearnllm import device_inventory as devices


CARDS = '02:00.0, GPU-bbbb, L40, 0, 46080, 5\n01:00.0, GPU-aaaa, RTX, 5000, 16000, N/A\n'


@pytest.mark.parametrize('mask, indexes', [(None, [0, 1]), ('1,0', [1, 0]), ('GPU-bb', [1]), ('0,-1,1', [0])])
def test_gpu_visibility_and_order(monkeypatch, mask, indexes):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    if mask is not None:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with patch('subprocess.run') as probe:
        probe.return_value.stdout = CARDS
        cards = devices.inventory()['gpus']
        assert [card['index'] for card in cards] == indexes
        assert all(card['memory_free_mb'] == (0 if card['index'] else 5000) for card in cards)
        devices.check_selection(indexes)
        with pytest.raises(ValueError):
            devices.check_selection([2])


@pytest.mark.parametrize('mask', ['', '-1'])
def test_disabled_gpu_cannot_be_reenabled_by_form(monkeypatch, mask):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', mask)
    with patch('subprocess.run') as probe:
        assert devices.inventory()['cuda_disabled']
        with pytest.raises(ValueError):
            devices.check_selection([0])
        devices.check_selection([])
        probe.assert_not_called()


def test_apple_silicon_is_only_a_hardware_hint(monkeypatch):
    monkeypatch.setattr(devices.sys, 'platform', 'darwin')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    devices.apple_silicon.cache_clear()
    with patch('platform.machine', return_value='arm64'), patch('subprocess.run') as probe:
        assert devices.inventory() == {'gpus': [], 'mps': True}
        probe.assert_not_called()
    devices.apple_silicon.cache_clear()


def test_no_driver_and_failed_probe_are_distinct(monkeypatch):
    monkeypatch.setattr(devices.sys, 'platform', 'linux')
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with patch('subprocess.run', side_effect=FileNotFoundError):
        assert devices.inventory() == {'gpus': [], 'mps': False}
    with patch('subprocess.run', side_effect=subprocess.TimeoutExpired('nvidia-smi', 5)):
        assert devices.inventory()['warning'] == 'probe_failed'
