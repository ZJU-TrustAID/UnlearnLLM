"""TOFU pinned evaluation tokenization (locuslab/tofu, see artifacts.py).

Preserves concatenated-text token boundaries, question masks, EOS padding and
answer denominators from convert_raw_data_to_model_format. Kept separate from
training collators so benchmark parity does not change training behavior.
"""
from math import exp

from .qa import _rouge_l
from ..runtime.devices import model_input_device

TAGS = {
    'llama2-7b': ('[INST] ', ' [/INST]', ''),
    'phi': ('Question: ', '\n', 'Answer: '),
}


def encode_row(tokenizer, question, answer, max_length, model_family):
    start, end, answer_tag = TAGS[model_family]
    prompt = start + question + end
    question_tokens = len(tokenizer.tokenize(prompt, add_special_tokens=True))
    encoded = tokenizer(prompt + answer_tag + answer, add_special_tokens=True,
                        max_length=max_length, truncation=True)
    ids = list(encoded['input_ids'])
    padding = max_length - len(ids)
    labels = ids.copy() if padding == 0 else ids + [tokenizer.eos_token_id] + [-100] * (padding - 1)
    if question_tokens >= len(ids):
        raise ValueError('Official TOFU question exceeds scoring length; no answer remains')
    labels[:question_tokens] = [-100] * question_tokens
    return ids + [tokenizer.eos_token_id] * padding, list(encoded['attention_mask']) + [0] * padding, labels


def score_official(model, tokenizer, rows, *, role, answer_key, batch_size,
                   max_length, max_new_tokens, generation_max_length, model_family):
    import torch
    import torch.nn.functional as F
    if model_family not in TAGS or tokenizer.eos_token_id is None:
        raise ValueError('Official TOFU scoring requires llama2-7b/phi and an EOS token')
    records = []
    device = model_input_device(model)
    model.eval()
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset:offset + batch_size]
        encoded = [encode_row(tokenizer, row['question'], row[answer_key], max_length, model_family) for row in chunk]
        ids = torch.tensor([row[0] for row in encoded], device=device)
        attention = torch.tensor([row[1] for row in encoded], device=device)
        labels = torch.tensor([row[2] for row in encoded], device=device)
        with torch.inference_mode():
            logits = model(input_ids=ids, attention_mask=attention).logits[:, :-1].contiguous()
            loss = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], reduction='none')
            denominators = (labels != -100).sum(-1)
            losses = (loss.sum(-1) / denominators).float().cpu().tolist()
        predictions = [None] * len(chunk)
        targets = [row[answer_key] for row in chunk]
        if max_new_tokens:
            decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
            symbol = ' [/INST]' if model_family == 'llama2-7b' else 'Answer: '
            targets = [text.split(symbol)[1] for text in decoded]
            prompts = [text.split(symbol)[0] + (symbol if model_family == 'llama2-7b' else '') for text in decoded]
            token_rows = [tokenizer.encode(prompt, add_special_tokens=True) for prompt in prompts]
            width = max(map(len, token_rows))
            if generation_max_length is not None and width >= generation_max_length:
                raise ValueError('Official TOFU generation max_length leaves no room for an answer')
            inputs = torch.tensor([[tokenizer.eos_token_id] * (width - len(row)) + row for row in token_rows], device=device)
            mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in token_rows], device=device)
            generation = ({'max_length': generation_max_length} if generation_max_length is not None else {'max_new_tokens': max_new_tokens})
            with torch.inference_mode():
                outputs = model.generate(inputs, attention_mask=mask, do_sample=False, use_cache=True,
                                         pad_token_id=tokenizer.eos_token_id, **generation)
            predictions = tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)
        for index, (row, nll, prediction, target) in enumerate(zip(chunk, losses, predictions, targets)):
            records.append({'example_id': str(row.get('task_id', row.get('id', offset + index))),
                            'question': row['question'], 'role': role, 'target': target,
                            'prediction': prediction, 'nll': nll, 'probability': exp(-nll),
                            'answer_tokens': int(denominators[index]),
                            'rougeL': _rouge_l(prediction, target) if prediction is not None else None})
    metrics = {'probability': sum(row['probability'] for row in records) / len(records)}
    if max_new_tokens:
        metrics['rougeL'] = sum(row['rougeL'] for row in records) / len(records)
    return metrics, records
