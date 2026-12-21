"""Offline device inventory for the training workbench. GPU IDs use PCI order."""
import csv
from functools import lru_cache
import os
import platform
import subprocess
import sys

from .lang import tr


@lru_cache(maxsize=1)
def apple_silicon():
    if platform.machine().lower() == 'arm64':
        return True
    try:
        result = subprocess.run(['/usr/sbin/sysctl', '-in', 'sysctl.proc_translated'],
                                capture_output=True, text=True, timeout=1, check=True)
        return result.stdout.strip() == '1'
    except (OSError, subprocess.SubprocessError):
        return False


def _visible(cards, mask):
    if mask is None:
        return cards
    selected = []
    for item in mask.split(','):
        token = item.strip()
        if token.isdecimal() and int(token) < len(cards):
            card = cards[int(token)]
        elif token.startswith('GPU-'):
            matches = [card for card in cards if card['uuid'].startswith(token)]
            if len(matches) != 1:
                raise ValueError('Unknown or ambiguous GPU UUID')
            card = matches[0]
        else:
            break
        if card in selected:
            raise ValueError('Duplicate GPU')
        selected.append(card)
    return selected


def inventory():
    if sys.platform == 'darwin':
        return {'gpus': [], 'mps': apple_silicon()}
    mask = os.getenv('CUDA_VISIBLE_DEVICES')
    if mask is not None and mask.strip() in ('', '-1'):
        return {'gpus': [], 'mps': False, 'cuda_disabled': True}
    try:
        result = subprocess.run([
            'nvidia-smi', '--query-gpu=pci.bus_id,uuid,name,memory.free,memory.total,utilization.gpu',
            '--format=csv,noheader,nounits',
        ], capture_output=True, text=True, timeout=5, check=True)
        rows = csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        cards = []
        for index, row in enumerate(sorted(rows)):
            _, uuid, name, free, total, utilization = (value.strip() for value in row)
            free = int(free) if free.isdecimal() else None
            total = int(total) if total.isdecimal() else None
            cards.append(dict(index=index, uuid=uuid, name=name, memory_free_mb=free, memory_total_mb=total,
                              memory_used_mb=total - free if None not in (total, free) else None,
                              utilization_gpu=int(utilization) if utilization.isdecimal() else None))
        return {'gpus': _visible(cards, mask), 'mps': False}
    except FileNotFoundError:
        return {'gpus': [], 'mps': False}
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return {'gpus': [], 'mps': False, 'warning': 'probe_failed'}


def check_selection(indexes):
    if not indexes:
        return
    devices = inventory()
    if devices.get('warning'):
        raise ValueError(tr('devices.probe_failed'))
    visible = {gpu['index'] for gpu in devices['gpus']}
    if not visible.issuperset(indexes):
        raise ValueError(tr('devices.unavailable'))
