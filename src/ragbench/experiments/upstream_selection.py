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
    """Rank configurations on the same evaluable task cohort.

    A per-configuration mean over different task sets is not a fair comparison.
    The ranking therefore uses the intersection of task IDs with a finite
    primary metric for every eligible configuration.
    """
    from ragbench.reporting.phase_report import CATALOG, PHASE_SPEC

    path = _primary_metric_path(phase)
    metric_key = str(PHASE_SPEC[phase]["primary"])
    direction = str(CATALOG[metric_key]["dir"] or "max")
    values: dict[str, dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("status", "completed") != "completed":
            continue
        config_id = str(record.get("configuration_id") or "")
        task_id = str(record.get("example_id") or record.get("task_id") or "")
        if not config_id or not task_id:
            continue
        raw = _nested_value(record.get("metrics") or {}, path)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            continue
        number = float(raw)
        if not math.isfinite(number):
            continue
        if task_id in values[config_id]:
            raise ValueError(
                f"Duplicate primary-metric record for {phase}/{config_id}/{task_id}."
            )
        values[config_id][task_id] = number

    if not values:
        return []
    common_tasks = set.intersection(*(set(task_values) for task_values in values.values()))
    if not common_tasks:
        raise ValueError(
            f"No common evaluable task cohort is shared by the {phase} configurations."
        )
    ranked = [
        {
            "configuration_id": config_id,
            "primary_metric": metric_key,
            "metric_path": ".".join(path),
            "direction": direction,
            "mean": sum(task_values[task_id] for task_id in common_tasks) / len(common_tasks),
            "n": len(common_tasks),
            "common_task_ids": sorted(common_tasks),
        }
        for config_id, task_values in values.items()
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
