"""Deterministic selection of upstream phase configurations.

Ranking follows the primary metric declared in reporting.phase_report.PHASE_SPEC.
Only completed configurations with at least one finite primary-metric value are
eligible; ties are resolved by configuration_id for reproducibility.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class SelectionPolicy:
    mode: str = "top"
    k: int = 3

    def __post_init__(self) -> None:
        if self.mode not in {"top", "best_k", "all"}:
            raise ValueError("Selection mode must be 'top', 'best_k' or 'all'.")
        if self.k < 1:
            raise ValueError("Selection k must be >= 1.")


def _primary_metric_path(phase: str) -> tuple[str, ...]:
    from ragbench.reporting.phase_report import CATALOG, PHASE_SPEC

    if phase not in PHASE_SPEC:
        raise ValueError(f"No report/ranking specification is defined for phase {phase!r}.")
    key = str(PHASE_SPEC[phase]["primary"])
    columns = CATALOG[key]["cols"]
    if not columns:
        raise ValueError(f"Primary metric {key!r} has no source column.")
    path = str(columns[0]).split(".")
    # Staged ExperimentStore records use shorter canonical section names.
    aliases = {
        "chunking_metrics": "chunking",
        "generation_metrics": "generation",
        "embedding_metrics": "embedding",
        "query_processing_metrics": "query_processing",
        "reranking_metrics": "reranking",
        "evidence_diagnostics": "evidence",
    }
    path[0] = aliases.get(path[0], path[0])
    return tuple(path)


def _nested_value(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for part in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def rank_upstream_configurations(
    records: Sequence[Mapping[str, Any]], phase: str
) -> list[dict[str, Any]]:
    """Aggregate the phase's declared primary metric by configuration."""
    from ragbench.reporting.phase_report import CATALOG, PHASE_SPEC

    path = _primary_metric_path(phase)
    metric_key = str(PHASE_SPEC[phase]["primary"])
    direction = str(CATALOG[metric_key]["dir"] or "max")
    values: dict[str, list[float]] = defaultdict(list)
    for record in records:
        if record.get("status", "completed") != "completed":
            continue
        config_id = str(record.get("configuration_id") or "")
        if not config_id:
            continue
        raw = _nested_value(record.get("metrics") or {}, path)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        number = float(raw)
        if math.isfinite(number):
            values[config_id].append(number)

    ranked = [
        {
            "configuration_id": config_id,
            "primary_metric": metric_key,
            "metric_path": ".".join(path),
            "direction": direction,
            "mean": sum(scores) / len(scores),
            "n": len(scores),
        }
        for config_id, scores in values.items()
        if scores
    ]
    ranked.sort(
        key=lambda row: (
            -row["mean"] if direction == "max" else row["mean"],
            row["configuration_id"],
        )
    )
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


def select_upstream_configurations(
    records: Sequence[Mapping[str, Any]],
    phase: str,
    policy: SelectionPolicy | Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return top, best K, or all eligible upstream configurations."""
    if policy is None:
        resolved = SelectionPolicy()
    elif isinstance(policy, SelectionPolicy):
        resolved = policy
    else:
        resolved = SelectionPolicy(
            mode=str(policy.get("mode", "top")),
            k=int(policy.get("k", 3)),
        )
    ranked = rank_upstream_configurations(records, phase)
    if not ranked:
        raise ValueError(
            f"No eligible {phase} configuration has a finite primary metric."
        )
    if resolved.mode == "top":
        return ranked[:1]
    if resolved.mode == "best_k":
        return ranked[: resolved.k]
    return ranked
