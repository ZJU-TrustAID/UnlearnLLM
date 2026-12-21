"""Resolve automatic placement inside the worker, respecting CUDA visibility."""

import re


def resolve_device(device="auto"):
    device = device or "auto"
    if device == "cpu" or re.fullmatch(r"cuda:\d+", device):
        return device
    if device not in ('auto', 'mps'):
        raise ValueError("device must be auto, cpu, mps, or cuda:N")
    import torch

    if device == 'mps' or not torch.cuda.is_available():
        mps = getattr(getattr(torch, 'backends', None), 'mps', None)
        if mps and mps.is_available():
            return 'mps'
        if device == 'mps':
            from ..lang import tr
            raise ValueError(tr('devices.mps_unavailable'))
        return "cpu"
    # Torch indexes the worker's visible devices, including CUDA_VISIBLE_DEVICES
    # reordering and UUID masks. Never use host nvidia-smi indexes for placement.
    memory = [(torch.cuda.mem_get_info(index)[0], -index, index)
              for index in range(torch.cuda.device_count())]
    return f"cuda:{max(memory)[2]}"


def normalize_gpus(value):
    if isinstance(value, str):
        value = [] if not value.strip() else value.split(',')
    if not isinstance(value, (list, tuple)):
        raise ValueError('gpus must be a list or comma-separated GPU indexes')
    result = []
    for item in value:
        if isinstance(item, bool) or not re.fullmatch(r'\d+', str(item).strip()):
            raise ValueError('gpus must contain nonnegative integer indexes')
        index = int(item)
        if index in result:
            raise ValueError('gpus must not contain duplicate indexes')
        result.append(index)
    return result


def apply_visible_devices(indexes):
    """Apply selection inside the worker before initializing CUDA; [] inherits."""
    import os
    import sys
    indexes = normalize_gpus(indexes)
    if not indexes:
        return
    mask = ','.join(map(str, indexes))
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES') != mask:
        raise RuntimeError('GPU selection must be applied before CUDA initialization')
    os.environ['CUDA_VISIBLE_DEVICES'] = mask


def model_input_device(model):
    """Inputs belong on the embedding device, not the first trainable layer."""
    embeddings = model.get_input_embeddings() if hasattr(model, 'get_input_embeddings') else None
    if embeddings is not None:
        hook = getattr(embeddings, '_hf_hook', None)
        execution = getattr(hook, 'execution_device', None)
        if execution is not None:
            import torch
            return torch.device(execution)
        return embeddings.weight.device
    return next(model.parameters()).device
