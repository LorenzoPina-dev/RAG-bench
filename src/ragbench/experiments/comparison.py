"""Cohort-safe paired comparisons for experiment result records."""

from collections.abc import Mapping, Sequence
from typing import Any


def paired_differences(
    baseline: Sequence[Mapping[str, Any]],
    candidate: Sequence[Mapping[str, Any]],
    *,
    id_field: str,
    metric_field: str,
) -> list[dict[str, Any]]:
    def index(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        result = {}
        for row in rows:
            key = str(row.get(id_field, ""))
            if not key:
                raise ValueError(f"{label} result is missing {id_field!r}.")
            if key in result:
                raise ValueError(f"{label} results contain duplicate ID {key!r}.")
            result[key] = row.get(metric_field)
        return result

    left = index(baseline, "baseline")
    right = index(candidate, "candidate")
    if left.keys() != right.keys():
        raise ValueError("Paired comparisons require identical sample cohorts.")
    pairs = []
    for key in left:
        a, b = left[key], right[key]
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        pairs.append(
            {
                id_field: key,
                "baseline": float(a),
                "candidate": float(b),
                "difference": float(b) - float(a),
            }
        )
    return pairs


__all__ = ["paired_differences"]
