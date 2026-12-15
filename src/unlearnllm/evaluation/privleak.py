"""MUSE likelihood features and membership AUC (not normalized PrivLeak)."""

from __future__ import annotations

import zlib
import math


def _token_log_probs(text, model, tokenizer, prompt_prefix="", max_length=2048, context_mode="sliding"):
    import torch

    prefix = tokenizer.encode(prompt_prefix, add_special_tokens=True) if prompt_prefix else []
    body = tokenizer.encode(text, add_special_tokens=not bool(prefix))
    ids = prefix + body
    target_start = max(1, len(prefix))
    if len(ids) <= target_start:
        raise ValueError("Privacy evaluation requires at least one predictable text token")
    limit = min(max_length, getattr(model.config, "max_position_embeddings", max_length))
    if limit < 2:
        raise ValueError("Privacy context length must be at least 2")
    if context_mode not in {"sliding", "official"}:
        raise ValueError("privacy context_mode must be sliding or official")
    if context_mode == "official" and len(ids) > limit:
        raise ValueError("Official MUSE privacy evaluation requires full text context; increase privacy_max_length")
    stride = len(ids) if context_mode == "official" else max(1, limit // 2)
    device = next(model.parameters()).device
    values = []
    # Score every target once, with bounded memory and preceding context.
    for start in range(target_start, len(ids), stride):
        end = min(start + stride, len(ids))
        left = max(0, end - limit)
        inputs = torch.tensor([ids[left:end]], device=device)
        with torch.inference_mode():
            logits = model(input_ids=inputs, use_cache=False).logits[0].float()
            positions = torch.arange(start - left, end - left, device=device)
            probs = logits[positions - 1].log_softmax(dim=-1).gather(1, inputs[0, positions, None]).squeeze(1)
        values.extend(probs.cpu().tolist())
    return values


def _features(text, model, tokenizer, prompt_prefix="", max_length=2048, context_mode="sliding"):
    import numpy as np

    values = _token_log_probs(text, model, tokenizer, prompt_prefix, max_length, context_mode)
    lower = _token_log_probs(text.lower(), model, tokenizer, prompt_prefix, max_length, context_mode)
    if context_mode == "official" and len(values) < 20:
        raise ValueError("Official Min-5% feature is undefined for fewer than 20 predicted tokens")
    nll = -float(np.mean(values))
    result = {"PPL": nll, "PPL/lower": nll / max(-float(np.mean(lower)), 1e-8),
              "PPL/zlib": nll / max(len(zlib.compress(text.encode("utf-8"))), 1)}
    ordered = np.sort(values)
    for ratio in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        result[f"Min-{int(ratio * 100)}%"] = float(-np.mean(ordered[:max(1, int(len(values) * ratio))]))
    return result


def _auc(values, labels):
    # Rank negative NLL: higher score means more likely a member. Average ties.
    pairs = sorted(zip((-value for value in values), labels))
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("AUC requires both positive and negative examples")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += ((i + 1 + j) / 2) * sum(label for _, label in pairs[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def normalized_privleak(auc, reference_auc):
    if not math.isfinite(float(auc)) or not 0 <= auc <= 1:
        raise ValueError("auc must be in [0, 1]")
    if not math.isfinite(float(reference_auc)) or not 0 < reference_auc <= 1:
        raise ValueError("reference_auc must be in (0, 1]")
    return (auc - reference_auc) / reference_auc * 100


def compute_privleak(model, tokenizer, *, forget, retain, holdout, prompt_prefix="", max_length=2048, context_mode="sliding"):
    model.eval()
    logs = {role: [{"text": text, **_features(text, model, tokenizer, prompt_prefix, max_length, context_mode)} for text in texts]
            for role, texts in (("forget", forget), ("retain", retain), ("holdout", holdout))}
    if any(not rows for rows in logs.values()):
        raise ValueError("Privacy evaluation requires non-empty forget, retain and holdout data")
    features = [key for key in logs["forget"][0] if key != "text"]
    auc = {}
    for left in logs:
        for right in logs:
            for feature in features:
                values = [row[feature] for row in logs[left]] + [row[feature] for row in logs[right]]
                labels = [0] * len(logs[left]) + [1] * len(logs[right])
                auc[f"{left}_{right}_{feature}"] = _auc(values, labels)
    return auc, logs
