"""Shared retriever protocol."""

from collections.abc import Sequence
from typing import Any, Protocol


class Retriever(Protocol):
    def retrieve(self, query: Any) -> Sequence[Any]: ...
