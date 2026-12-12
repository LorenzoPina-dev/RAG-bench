"""Source and gold-evidence coverage metrics."""

from collections.abc import Mapping
from typing import Any


def coverage_metrics(result: Mapping[str, Any]) -> dict[str, Any]:
    integrity = dict(result.get("integrity") or {})
    gold = dict(result.get("gold") or {})
    return {
        key: value
        for key, value in {
            **integrity,
            **gold,
        }.items()
        if "coverage" in key or "recovered" in key or "unmapped" in key
    }
