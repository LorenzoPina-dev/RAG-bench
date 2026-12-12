"""Chunk-size and target-budget metrics."""

from collections.abc import Mapping
from typing import Any


def size_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    return dict(result.get("dimensional") or {})
