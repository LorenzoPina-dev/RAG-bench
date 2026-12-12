"""Boundary-preservation metrics for sentences and paragraphs."""

from collections.abc import Mapping
from typing import Any

_METRICS = (
    "sentence_boundary_preservation_rate",
    "sentence_split_rate",
    "sentence_boundary_evaluable_sentences",
    "paragraph_boundary_preservation_rate",
    "paragraph_boundary_evaluable_paragraphs",
)


def coherence_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    integrity = result.get("integrity") or {}
    return {name: integrity.get(name) for name in _METRICS}
