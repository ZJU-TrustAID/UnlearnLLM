"""Small registries used by built-ins and external plugins."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar


T = TypeVar("T")


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str, item: T | None = None):
        key = str(name).strip().lower()
        if not key:
            raise ValueError(f"{self.kind} registry names cannot be empty")

        def decorator(value: T) -> T:
            if key in self._items:
                raise ValueError(f"{self.kind} {key!r} is already registered")
            self._items[key] = value
            return value

        return decorator(item) if item is not None else decorator

    def get(self, name: str) -> Any:
        key = str(name).strip().lower()
        try:
            return self._items[key]
        except KeyError as exc:
            available = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(f"Unknown {self.kind} {name!r}; available: {available}") from exc

    def contains(self, name: str) -> bool:
        return str(name).strip().lower() in self._items

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


METHODS = Registry("method")
BENCHMARKS = Registry("benchmark")
LOSSES = Registry("loss")


def register_method(name: str, definition=None):
    return METHODS.register(name, definition)


def register_benchmark(name: str, adapter=None):
    return BENCHMARKS.register(name, adapter)


def register_loss(name: str, loss=None):
    return LOSSES.register(name, loss)
