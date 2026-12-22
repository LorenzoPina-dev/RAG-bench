"""Persisted per-technique statistics for breadth-first phase execution.

A technique summary is computed from its per-task metric records. Gold variants
remain separated by the metric contract when their references are distinct.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import isfinite
from statistics import mean, pstdev
from typing import Any

from ragbench.utils.hashing import stable_hash


def _finite_numbers(values: Sequence[Any]) -> list[float]:
    result: list[float] = []
    for value in values:
        if isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if isfinite(number):
            result.append(number)
    return result


def build_technique_summary(
    phase: str,
    row: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    execution_order: str = "question_then_technique_within_prerequisite_branch",
) -> dict[str, Any]:
    """Build the same distribution contract consumed by the phase charts."""
    # Import lazily to keep the runtime/analytics dependency one-way at import
    # time. This is the canonical metric-path registry used by the UI.
    from ragbench.experiments.live_analytics import (
        _phase_metric_summary,
        _phase_primary,
    )

    configuration_id = str(row.get("configuration_id") or "")
    strategy = str(row.get("strategy") or "")
    metric_summary = _phase_metric_summary(phase, records)

    primary_key = {
        "chunking": "gold_span_integrity_single_chunk",
        "embedding": "invalid_vector_rate",
        "query_processing": "transform_success",
        "retrieval": "sentence_ndcg",
        "reranking": "sentence_ndcg",
        "prompting": "token_f1",
    }.get(phase)
    primary_summary = metric_summary.get(primary_key or "", {})
    primary_values = _finite_numbers([
        _phase_primary(phase, record.get("metrics") or {})[2]
        for record in records
    ])
    if not primary_values:
        # Chunking's native primary metric is exposed by the gold-aware metric
        # registry rather than _phase_primary; use its full per-task samples,
        # not a single dataset mean, so min/max/std/count remain meaningful.
        primary_values = _finite_numbers(primary_summary.get("values") or [])
    if not primary_values and primary_summary.get("mean") is not None:
        primary_values = [float(primary_summary["mean"])]
    primary_by_annotator = {
        str(value.get("annotator_label") or value.get("annotator") or key.removeprefix(f"{primary_key}__annotator__")): {
            "value": value.get("mean"),
            "count": value.get("count", 0),
            "total": value.get("total", 0),
        }
        for key, value in metric_summary.items()
        if primary_key and key.startswith(f"{primary_key}__annotator__")
    }
    durations = _finite_numbers([record.get("execution_time") for record in records])
    metric_observations = {
        key: int(value.get("count") or 0)
        for key, value in metric_summary.items()
    }
    return {
        "schema_version": 1,
        "phase": phase,
        "configuration_id": configuration_id,
        "strategy": strategy,
        "configuration": dict(row.get("configuration") or {}),
        "execution_order": execution_order,
        "prerequisite_order": "branch_major_orchestrator",
        "execution_scope": "question_major_within_one_prerequisite_branch",
        "aggregation_scope": "per_task; independent gold variants are not pooled",
        "task_count": len(records),
        "completed_task_count": sum(
            str(record.get("status") or "completed") == "completed"
            for record in records
        ),
        "execution_time_total_s": sum(durations) if durations else None,
        "execution_time_mean_s": mean(durations) if durations else None,
        "primary_metric_label": (
            next(
                (
                    _phase_primary(phase, record.get("metrics") or {})[0]
                    for record in records
                    if _phase_primary(phase, record.get("metrics") or {})[2] is not None
                ),
                primary_summary.get("label") or "Metrica primaria",
            )
        ),
        "primary_metric_direction": (
            next(
                (
                    _phase_primary(phase, record.get("metrics") or {})[1]
                    for record in records
                    if _phase_primary(phase, record.get("metrics") or {})[2] is not None
                ),
                primary_summary.get("direction") or "max",
            )
        ),
        "primary_metric": (
            mean(primary_values) if primary_values
            else primary_summary.get("mean")
        ),
        "primary_metric_by_annotator": primary_by_annotator,
        "primary_metric_std": (
            pstdev(primary_values) if len(primary_values) > 1
            else (0.0 if primary_values else None)
        ),
        "primary_metric_min": min(primary_values) if primary_values else None,
        "primary_metric_max": max(primary_values) if primary_values else None,
        "primary_metric_count": len(primary_values),
        "metric_observation_counts": metric_observations,
        "metrics_summary": metric_summary,
    }


def persist_technique_summary(
    store: Any,
    phase: str,
    row: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    input_artifact_ids: Sequence[str] = (),
    execution_order: str = "question_then_technique_within_prerequisite_branch",
) -> tuple[dict[str, Any], str]:
    """Persist one method's dataset-wide statistics as an immutable artifact."""
    summary = build_technique_summary(
        phase, row, records, execution_order=execution_order
    )
    configuration_id = str(row.get("configuration_id") or "")
    if not configuration_id:
        raise ValueError(f"{phase} technique summary requires configuration_id.")
    artifact_id = store.write_parquet(
        phase,
        f"technique_summary_{configuration_id}",
        [summary],
        configuration_id=configuration_id,
        input_artifact_ids=input_artifact_ids,
    )
    return summary, artifact_id


def persist_technique_summary_index(
    store: Any,
    phase: str,
    rows: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
    *,
    input_artifact_ids: Sequence[str] = (),
    execution_order: str = "question_then_technique_within_prerequisite_branch",
) -> tuple[list[dict[str, Any]], str | None]:
    """Persist one compact index with one dataset-wide row per technique."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        configuration_id = str(record.get("configuration_id") or "")
        if configuration_id:
            grouped[configuration_id].append(record)

    summaries = [
        build_technique_summary(
            phase,
            row,
            grouped.get(str(row.get("configuration_id") or ""), []),
            execution_order=execution_order,
        )
        for row in rows
    ]
    if not summaries:
        return [], None

    artifact_id = store.write_parquet(
        phase,
        "technique_summaries",
        summaries,
        configuration_id=stable_hash(
            [summary["configuration_id"] for summary in summaries], 64
        ),
        input_artifact_ids=input_artifact_ids,
    )
    return summaries, artifact_id


__all__ = [
    "build_technique_summary",
    "persist_technique_summary",
    "persist_technique_summary_index",
]
