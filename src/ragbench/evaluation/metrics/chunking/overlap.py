"""Exact source-overlap and duplicate-token metrics."""

from collections.abc import Mapping
from typing import Any


def overlap_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    return dict(result.get("overlap_redundancy") or {})
