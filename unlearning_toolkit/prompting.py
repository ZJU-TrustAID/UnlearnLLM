"""Shared tokenizer-aware QA formatting for training and evaluation."""

AUTO_FORMAT_KEY = "unlearning_qa_format"


def auto_format(tokenizer):
    if getattr(tokenizer, "chat_template", None):
        return "chat"
    saved = getattr(tokenizer, "init_kwargs", {}).get(AUTO_FORMAT_KEY)
    if saved in {"llama2", "qa"}:
        return saved
    name = str(getattr(tokenizer, "name_or_path", "")).lower().replace("_", "-")
    return "llama2" if "tofu-ft-llama2" in name else "qa"


def remember_auto_format(tokenizer):
    """Persist the fallback so checkpoint renaming does not change QA formatting."""
    mode = auto_format(tokenizer)
    if hasattr(tokenizer, "init_kwargs"):
        tokenizer.init_kwargs[AUTO_FORMAT_KEY] = mode
    return mode


def _chat(tokenizer, messages, *, generation):
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation, enable_thinking=False)
    except Exception as exc:
        raise ValueError(f"Cannot apply this tokenizer's chat template: {exc}") from exc


def prompt_text(tokenizer, question):
    mode = auto_format(tokenizer)
    if mode == "chat":
        return _chat(tokenizer, [{"role": "user", "content": question}], generation=True)
    if mode == "llama2":
        return f"[INST] {question} [/INST]"
    return f"Question: {question}\nAnswer: "


def prompt_tokens(tokenizer, prompt, *, automatic=False):
    text = prompt_text(tokenizer, prompt) if automatic else prompt
    # Chat templates already supply their own special tokens.
    special = not (automatic and auto_format(tokenizer) == "chat")
    return list(tokenizer(text, add_special_tokens=special)["input_ids"])


def qa_tokens(tokenizer, question, answer, *, automatic=False):
    """Return prompt and supervised completion tokens, including turn endings."""
    prompt = prompt_tokens(tokenizer, question, automatic=automatic)
    if automatic and auto_format(tokenizer) == "chat":
        text = prompt_text(tokenizer, question)
        full = _chat(tokenizer, [{"role": "user", "content": question},
                                 {"role": "assistant", "content": answer}], generation=False)
        if not full.startswith(text):
            raise ValueError("Chat template's assistant answer does not follow its generation prompt; provide an explicit benchmark.options.prompt_template")
        # Tokenize the entire conversation: preserve template-specific turn ends,
        # and handle the token spanning the prompt/answer boundary on fast tokenizers.
        if getattr(tokenizer, "is_fast", False):
            encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(encoded["input_ids"])
            boundary = next((i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(text)), len(ids))
            prefix, completion = ids[:boundary], ids[boundary:]
        else:
            ids = list(tokenizer(full, add_special_tokens=False)["input_ids"])
            if ids[:len(prompt)] != prompt:
                raise ValueError("Chat template token boundary is ambiguous for this slow tokenizer; use a fast tokenizer or an explicit prompt template")
            prefix, completion = prompt, ids[len(prompt):]
        if not prefix or not completion:
            raise ValueError("Chat template must produce nonempty prompt and answer tokens")
        return prefix, completion
    completion = list(tokenizer(answer, add_special_tokens=False)["input_ids"])
    if not prompt or not completion:
        raise ValueError("QA examples require non-empty prompt and target tokens")
    if tokenizer.eos_token_id is not None:
        completion.append(tokenizer.eos_token_id)
    return prompt, completion
