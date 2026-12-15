"""QA likelihood and prompt-only generation with explicit padding semantics."""

from __future__ import annotations

from math import exp
from typing import Iterable

from ..collators import QACollator
from ..prompting import prompt_tokens
from ..runtime.devices import model_input_device


def _rouge_l(prediction: str, target: str, *, measure="recall", use_stemmer=True) -> float:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=use_stemmer)
    return float(getattr(scorer.score(target, prediction)["rougeL"], measure))


def generate_completions(model, tokenizer, prompts, *, max_length=512, max_new_tokens=128, automatic_formats=None, truncate_prompts=True):
    """Left-pad prompt tokens without changing the tokenizer's global settings."""
    import torch

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive for generation")
    context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    prompt_limit = min(max_length, context_limit - max_new_tokens) if context_limit else max_length
    if prompt_limit < 1:
        raise ValueError("max_new_tokens leaves no room for the prompt in the model context")
    prompts = list(prompts)
    formats = [False] * len(prompts) if automatic_formats is None else list(automatic_formats)
    if len(formats) != len(prompts):
        raise ValueError("Prompt formatting flags must match prompts")
    full_rows = [prompt_tokens(tokenizer, prompt, automatic=auto) for prompt, auto in zip(prompts, formats)]
    if not truncate_prompts and any(len(row) > prompt_limit for row in full_rows):
        raise ValueError("Official evaluation would truncate a prompt; increase max_length/context or use an explicitly non-official protocol")
    rows = [row[-prompt_limit:] for row in full_rows]
    if not rows or any(not row for row in rows):
        raise ValueError("Generation requires non-empty prompts")
    width = max(map(len, rows))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Generation requires a pad_token_id or eos_token_id")
    device = model_input_device(model)
    ids = torch.tensor([[pad] * (width - len(row)) + row for row in rows], device=device)
    mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows], device=device)
    model.eval()
    with torch.inference_mode():
        generated = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                   do_sample=False, pad_token_id=pad)
    return [tokenizer.decode(row[width:], skip_special_tokens=True, clean_up_tokenization_spaces=True) for row in generated]


def score_qa(model, tokenizer, examples: Iterable, *, batch_size=4, max_length=512, max_new_tokens=128):
    """Return mean per-example probability; max_new_tokens=0 skips generation."""
    import torch
    import torch.nn.functional as F

    examples = list(examples)
    if not examples:
        raise ValueError("QA evaluation dataset is empty")
    if batch_size < 1 or max_new_tokens < 0:
        raise ValueError("batch_size must be positive and max_new_tokens nonnegative")
    context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    collator = QACollator(tokenizer, max_length=min(max_length, context_limit) if context_limit else max_length)
    device = model_input_device(model)
    total_nll = total_tokens = 0
    records = []
    model.eval()
    for offset in range(0, len(examples), batch_size):
        chunk = examples[offset:offset + batch_size]
        batch = collator(chunk)
        inputs = {key: value.to(device) for key, value in batch.items() if hasattr(value, "to")}
        with torch.inference_mode():
            logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).logits[:, :-1].float()
            labels = inputs["labels"][:, 1:].to(logits.device)
            token_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                         ignore_index=-100, reduction="none").reshape(labels.shape)
            valid = labels.ne(-100)
            if (valid.sum(dim=1) == 0).any():
                raise ValueError("An evaluation example has no supervised answer tokens")
            total_nll += float(token_loss[valid].sum())
            total_tokens += int(valid.sum())
        predictions = generate_completions(model, tokenizer, [example.prompt for example in chunk],
                                           max_length=max_length, max_new_tokens=max_new_tokens,
                                           automatic_formats=[example.metadata.get("automatic_qa_format", False) for example in chunk]) if max_new_tokens else [None] * len(chunk)
        for index, (example, prediction) in enumerate(zip(chunk, predictions)):
            nll = float(token_loss[index][valid[index]].mean())
            records.append({"example_id": example.example_id, "role": example.role,
                            "target": example.target, "prediction": prediction, "nll": nll,
                            "probability": exp(-nll),
                            "rougeL": _rouge_l(prediction, example.target or "") if prediction is not None else None})
    metrics = {"mean_nll": total_nll / total_tokens,
               "probability": sum(row["probability"] for row in records) / len(records)}
    if max_new_tokens:
        metrics["rougeL"] = sum(row["rougeL"] for row in records) / len(records)
    return metrics, records
