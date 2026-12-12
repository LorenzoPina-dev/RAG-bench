"""Gold sentence fragmentation and boundary-cut metrics."""

from collections.abc import Mapping
from typing import Any

_METRICS = (
    "gold_sentence_fragmentation_rate",
    "gold_fragmentation_rate",
    "gold_fragmentation_mean_intersecting_chunks",
    "gold_boundary_break_rate",
    "gold_boundary_break_rate_single_chunk",
    "gold_boundary_cut_count",
    "gold_sentence_fragmentation_count",
    "gold_sentence_fragmentation_mean_chunks",
)


def fragmentation_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    gold = result.get("gold") or {}
    return {name: gold.get(name) for name in _METRICS}
