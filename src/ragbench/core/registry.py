"""Small typed registry for named RAG strategies and metrics."""

from __future__ import annotations

from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str, item: T) -> T:
        normalized = key.strip().lower()
        if not normalized:
            raise ValueError(f"{self.name} registry keys cannot be empty.")
        if normalized in self._items:
            raise ValueError(f"{self.name} strategy {normalized!r} is already registered.")
        self._items[normalized] = item
        return item

    def get(self, key: str) -> T:
        normalized = key.strip().lower()
        try:
            return self._items[normalized]
        except KeyError as exc:
            available = ", ".join(sorted(self._items))
            raise KeyError(
                f"Unknown {self.name} strategy {normalized!r}; available: {available}"
            ) from exc

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))
