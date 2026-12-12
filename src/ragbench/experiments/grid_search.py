"""Deterministic grid expansion utilities."""

from collections.abc import Mapping, Sequence
from typing import Any

from .factorial import full_factorial


def grid_search(parameters: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    return list(full_factorial(parameters))


__all__ = ["grid_search"]
