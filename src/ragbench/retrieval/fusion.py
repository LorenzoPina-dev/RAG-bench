"""Score and rank fusion helpers for dense/sparse retrieval."""

from __future__ import annotations

import math
from typing import Any


def normalized_scores(items: list[Any]) -> list[float]:
    raw_scores = [getattr(item, "score", None) for item in items]
    if not items:
        return []
    if any(
        not isinstance(score, (int, float)) or not math.isfinite(float(score))
        for score in raw_scores
    ):
        scores = [1.0 / rank for rank in range(1, len(items) + 1)]
    else:
        scores = [float(score) for score in raw_scores]
    low, high = min(scores), max(scores)
    if high == low:
        return [1.0] * len(scores)
    return [(score - low) / (high - low) for score in scores]


def reciprocal_rank_scores(items: list[Any], constant: int = 60) -> list[float]:
    if constant < 0:
        raise ValueError("constant cannot be negative.")
    return [1.0 / (constant + rank) for rank in range(1, len(items) + 1)]
