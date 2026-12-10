"""Request-scoped language and packaged messages; see ENGLISH_VERSION.md §3.

Parsing stays at the HTTP boundary. Training subprocesses and standalone
adapters use TRUSTLLM_LANG; no model dependencies are imported here.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

LANGUAGES = ("zh", "en")
HEADER = "X-TrustLLM-Lang"
ENV_VAR = "TRUSTLLM_LANG"
_CURRENT: ContextVar[str | None] = ContextVar("unlearning_request_lang", default=None)


def normalize(value: Any) -> str:
    return value if isinstance(value, str) and value in LANGUAGES else "zh"


def env_lang() -> str:
    return normalize(os.environ.get(ENV_VAR))


def request_lang(query: str = "", headers: Any = None, payload: Any = None) -> str:
    """Query > header > JSON body > environment; invalid explicit values mean zh."""
    values = parse_qs(query, keep_blank_values=True)
    if "lang" in values:
        return normalize(values["lang"][0])
    if headers is not None and headers.get(HEADER) is not None:
        return normalize(headers.get(HEADER))
    if isinstance(payload, dict) and "lang" in payload:
        return normalize(payload["lang"])
    return env_lang()


@contextmanager
def request_context(language: str):
    token = _CURRENT.set(normalize(language))
    try:
        yield
    finally:
        _CURRENT.reset(token)


def current_lang() -> str:
    return _CURRENT.get() or env_lang()


def lang_env() -> dict[str, str]:
    return {ENV_VAR: current_lang()}


@lru_cache(maxsize=2)
def _messages(language: str) -> dict[str, str]:
    return json.loads((Path(__file__).parent / "messages" / f"{language}.json").read_text(encoding="utf-8"))


def tr(key: str, **params: Any) -> str:
    text = _messages(current_lang()).get(key, _messages("zh").get(key, key))
    return text.format(**params) if params else text


def terminal_tr(key: str, **params: Any) -> str:
    """English console text, independent of the browser/request language."""
    text = _messages("en").get(key, key)
    return text.format(**params) if params else text


def english_terminal(function):
    from functools import wraps
    @wraps(function)
    def wrapped(*args, **kwargs):
        with request_context("en"):
            return function(*args, **kwargs)
    return wrapped
