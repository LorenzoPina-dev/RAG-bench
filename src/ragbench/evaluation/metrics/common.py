"""Shared helpers used by the metric levels."""
from __future__ import annotations

import math
import re
from statistics import mean, stdev
from typing import Any, Iterable, Mapping, Optional

_WORD = re.compile(r"\w+", re.UNICODE)
_EPS = 1e-12


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def percentile(values: Iterable[Optional[float]], p: float) -> Optional[float]:
    """Linear percentile over finite numeric values, with p in [0, 100]."""
    if not 0 <= p <= 100:
        raise ValueError("p deve essere compreso tra 0 e 100")
    clean = sorted(float(value) for value in values if _finite(value))
    if not clean:
        return None
    position = (len(clean) - 1) * p / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return clean[lower]
    return clean[lower] + (clean[upper] - clean[lower]) * (position - lower)


def descriptive_stats(values: Iterable[Any]) -> dict[str, Any]:
    """Statistics for finite numeric values; missing values are excluded."""
    clean = sorted(float(value) for value in values if _finite(value))
    if not clean:
        return {key: None for key in ("mean", "median", "std", "min", "max", "p25", "p50", "p75", "p90", "p95")} | {"n": 0}
    return {
        "n": len(clean), "mean": mean(clean), "median": percentile(clean, 50),
        "std": stdev(clean) if len(clean) > 1 else 0.0,
        "min": clean[0], "max": clean[-1],
        "p25": percentile(clean, 25), "p50": percentile(clean, 50),
        "p75": percentile(clean, 75), "p90": percentile(clean, 90),
        "p95": percentile(clean, 95),
    }


def _words(text: Any) -> list[str]:
    return _WORD.findall(str(text or "").casefold())


def _text(node: Any) -> str:
    if isinstance(node, Mapping):
        return str(node.get("text") or node.get("content") or "")
    if hasattr(node, "get_content"):
        return str(node.get_content() or "")
    return str(getattr(node, "text", "") or getattr(node, "content", "") or "")


def _metadata(node: Any) -> dict[str, Any]:
    if isinstance(node, Mapping):
        return dict(node.get("metadata") or {})
    return dict(getattr(node, "metadata", {}) or {})
