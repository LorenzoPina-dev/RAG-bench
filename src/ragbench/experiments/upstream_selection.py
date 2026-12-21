"""Deterministic, metric-aware upstream configuration selection.

Chunking candidates are compared on a common task cohort using independent
quality dimensions. Gold annotators remain separate observations and are
macro-averaged per task; their spans are never unioned. Query processing is
never selected on transform success: every transform configuration must be
evaluated by downstream retrieval.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ragbench.evaluation.metric_contract import extract_metric, primary_metric_key, primary_metric_path


DEFAULT_CHUNKING_WEIGHTS: dict[str, float] = {
    "gold_single_chunk_integrity": 0.30,
    "gold_span_coverage": 0.20,
    "sentence_boundary_preservation": 0.15,
    "gold_fragmentation": 0.15,
    "word_redundancy": 0.10,
    "source_word_coverage": 0.10,
}
_CHUNKING_PATHS: dict[str, tuple[str, ...]] = {
    "gold_single_chunk_integrity": ("gold", "gold_span_integrity_single_chunk"),
    "gold_span_coverage": ("gold", "gold_span_coverage"),
    "sentence_boundary_preservation": ("integrity", "sentence_boundary_preservation_rate"),
    "gold_fragmentation": ("gold", "gold_sentence_fragmentation_rate"),
    "word_redundancy": ("overlap_redundancy", "word_duplication_rate"),
    "source_word_coverage": ("overlap_redundancy", "unique_source_word_coverage"),
}
_MINIMIZE_CHUNKING_METRICS = {"gold_fragmentation", "word_redundancy"}


@dataclass(frozen=True)
class SelectionPolicy:
    mode: str = "top"
    k: int = 3
    metric_weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_CHUNKING_WEIGHTS))
    pareto: bool = True
    include_ineligible: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"top", "best_k", "per_strategy", "all"}:
            raise ValueError(
                "Selection mode must be 'top', 'best_k', 'per_strategy' or 'all'."
            )
        if self.k < 1:
            raise ValueError("Selection k must be >= 1.")
        weights = dict(self.metric_weights)
        if any(
            key not in _CHUNKING_PATHS
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
            for key, value in weights.items()
        ):
            raise ValueError("Chunking metric weights must be positive finite values with known keys.")
        if not weights:
            raise ValueError("At least one chunking metric weight is required.")


def _primary_metric_path(phase: str) -> tuple[str, ...]:
    return primary_metric_path(phase)


def _nested_value(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for part in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _record_strategies(records: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    strategies: dict[str, str] = {}
    for record in records:
        config_id = str(record.get("configuration_id") or "")
        strategy = record.get("strategy")
        if config_id and strategy and config_id not in strategies:
            strategies[config_id] = str(strategy)
    return strategies


def _chunking_metric_value(record: Mapping[str, Any], metric: str) -> float | None:
    metrics = record.get("metrics") or {}
    chunking = metrics.get("chunking") or metrics.get("chunking_metrics") or {}
    path = _CHUNKING_PATHS[metric]
    # Gold variants are independently measured; only their scalar scores are
    # macro-averaged, never their spans or source offsets.
    if path[0] == "gold":
        annotators = metrics.get("by_annotator") or {}
        values = [
            _finite(_nested_value(value.get("gold") or {}, path[1:]))
            for value in annotators.values()
            if isinstance(value, Mapping)
        ]
        values = [value for value in values if value is not None]
        if values:
            return sum(values) / len(values)
    value = _finite(_nested_value(chunking, path))
    if metric == "source_word_coverage" and value is None:
        value = _finite((chunking.get("overlap_redundancy") or {}).get("source_word_coverage_lower_bound"))
    return value


def _rank_chunking(
    records: Sequence[Mapping[str, Any]],
    *,
    metric_weights: Mapping[str, float] | None = None,
    pareto: bool = True,
    strategies: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    weights = dict(metric_weights or DEFAULT_CHUNKING_WEIGHTS)
    strategies = dict(strategies or _record_strategies(records))
    values: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for record in records:
        if record.get("status", "completed") != "completed":
            continue
        config_id = str(record.get("configuration_id") or "")
        task_id = str(record.get("example_id") or record.get("task_id") or "")
        if not config_id or not task_id:
            continue
        for metric in weights:
            score = _chunking_metric_value(record, metric)
            if score is not None:
                if task_id in values[config_id][metric]:
                    raise ValueError(f"Duplicate chunking metric for {config_id}/{task_id}/{metric}.")
                values[config_id][metric][task_id] = score
    if not values:
        return []

    common_by_metric: dict[str, set[str]] = {}
    metric_means: dict[str, dict[str, float]] = defaultdict(dict)
    metric_counts: dict[str, int] = {}
    for metric in weights:
        config_sets = [
            set(by_task[metric]) for by_task in values.values()
            if metric in by_task and by_task[metric]
        ]
        if len(config_sets) != len(values):
            continue
        common = set.intersection(*config_sets) if config_sets else set()
        if common:
            common_by_metric[metric] = common

    # Composite scores must use exactly the same task cohort for every
    # dimension. Do not mix metric means computed on different populations.
    available = list(common_by_metric)
    common_tasks = (
        set.intersection(*common_by_metric.values()) if common_by_metric else set()
    )
    if not available or not common_tasks:
        return []
    for metric in available:
        metric_counts[metric] = len(common_tasks)
        for config_id, by_metric in values.items():
            task_values = by_metric[metric]
            metric_means[config_id][metric] = (
                sum(task_values[task_id] for task_id in common_tasks)
                / len(common_tasks)
            )
    total_weight = sum(float(weights[metric]) for metric in available)
    oriented: dict[str, dict[str, float]] = defaultdict(dict)
    for config_id in values:
        for metric in available:
            raw = metric_means[config_id][metric]
            oriented[config_id][metric] = 1.0 - raw if metric in _MINIMIZE_CHUNKING_METRICS else raw
    composite = {
        config_id: sum(oriented[config_id][metric] * float(weights[metric]) for metric in available) / total_weight
        for config_id in values
    }

    fronts = {config_id: 0 for config_id in values}
    remaining = set(values)
    if pareto:
        front = 1
        while remaining:
            current = [
                candidate for candidate in remaining
                if not any(
                    other != candidate
                    and all(oriented[other][metric] >= oriented[candidate][metric] for metric in available)
                    and any(oriented[other][metric] > oriented[candidate][metric] for metric in available)
                    for other in remaining
                )
            ]
            if not current:
                break
            for config_id in current:
                fronts[config_id] = front
            remaining.difference_update(current)
            front += 1

    common_tasks = sorted(common_tasks)
    ranked = []
    for config_id in values:
        ranked.append({
            "configuration_id": config_id,
            "strategy": strategies.get(config_id),
            "primary_metric": "chunking.multi_metric_composite",
            "metric_path": "metrics.chunking",
            "direction": "max",
            "mean": composite[config_id],
            "composite_score": composite[config_id],
            "metric_scores": {
                metric: {
                    "raw_mean": metric_means[config_id][metric],
                    "oriented_score": oriented[config_id][metric],
                    "weight": float(weights[metric]),
                    "n": metric_counts[metric],
                }
                for metric in available
            },
            "pareto_front": fronts[config_id] if pareto else None,
            "n": len(common_tasks),
            "common_task_ids": common_tasks,
        })
    ranked.sort(key=lambda row: (
        row["pareto_front"] if pareto else 1,
        -row["composite_score"],
        row["configuration_id"],
    ))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


def _rank_by_primary_metric(
    records: Sequence[Mapping[str, Any]],
    metric_phase: str,
    *,
    strategies: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    strategies = dict(strategies or _record_strategies(records))
    from ragbench.reporting.phase_report import CATALOG

    path = _primary_metric_path(metric_phase)
    metric_key = primary_metric_key(metric_phase)
    direction = str((CATALOG.get(metric_key) or {}).get("dir") or "max")
    values: dict[str, dict[str, float]] = defaultdict(dict)
    for record in records:
        if record.get("status", "completed") != "completed":
            continue
        config_id = str(record.get("configuration_id") or "")
        task_id = str(record.get("example_id") or record.get("task_id") or "")
        if not config_id or not task_id:
            continue
        raw = extract_metric(record, metric_phase)
        if raw is None:
            raw = _nested_value(record.get("metrics") or {}, path)
        number = _finite(raw)
        if number is None:
            continue
        if task_id in values[config_id]:
            raise ValueError(
                f"Duplicate primary-metric record for {metric_phase}/{config_id}/{task_id}."
            )
        values[config_id][task_id] = number
    if not values:
        return []
    common_tasks = set.intersection(*(set(task_values) for task_values in values.values()))
    if not common_tasks:
        raise ValueError(
            f"No common evaluable task cohort is shared by the {metric_phase} configurations."
        )
    ranked = [
        {
            "configuration_id": config_id,
            "strategy": strategies.get(config_id),
            "primary_metric": metric_key,
            "metric_path": ".".join(path),
            "direction": direction,
            "mean": sum(task_values[task_id] for task_id in common_tasks) / len(common_tasks),
            "n": len(common_tasks),
            "common_task_ids": sorted(common_tasks),
        }
        for config_id, task_values in values.items()
    ]
    ranked.sort(key=lambda row: (
        -row["mean"] if direction == "max" else row["mean"],
        row["configuration_id"],
    ))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked


def rank_upstream_configurations(
    records: Sequence[Mapping[str, Any]],
    phase: str,
    *,
    metric_weights: Mapping[str, float] | None = None,
    pareto: bool = True,
) -> list[dict[str, Any]]:
    """Rank eligible configurations on identical task populations."""
    strategies = _record_strategies(records)
    if phase == "query_processing":
        # A query-processing configuration is an upstream dependency. If even
        # one task used the original-query fallback, exclude the whole config:
        # otherwise downstream quality would mix transformed and untransformed
        # questions while appearing to evaluate one fixed strategy.
        failed_configuration_ids: set[str] = set()
        for record in records:
            config_id = str(record.get("configuration_id") or "")
            if not config_id:
                continue
            metric_blocks = record.get("metrics") or {}
            query_metrics = (
                metric_blocks.get("query_processing")
                or metric_blocks.get("query_processing_metrics")
                or {}
            )
            raw_attempted = query_metrics.get("transform_attempted")
            strategy = str(
                record.get("strategy") or query_metrics.get("strategy") or ""
            ).lower()
            success_value = query_metrics.get("transform_success")
            try:
                succeeded = float(success_value) == 1.0
                failed_legacy_transform = float(success_value) == 0.0
            except (TypeError, ValueError):
                succeeded = False
                failed_legacy_transform = False
            attempted = (
                bool(raw_attempted)
                if raw_attempted is not None
                else (
                    strategy not in {"none", "baseline", ""}
                    and (
                        failed_legacy_transform
                        or bool(query_metrics.get("transform_error"))
                    )
                )
            )
            if (
                record.get("status") == "failed"
                or query_metrics.get("transform_status") == "failed"
                or (attempted and not succeeded)
            ):
                failed_configuration_ids.add(config_id)

        downstream_records = [
            record
            for record in records
            if record.get("configuration_id")
            and str(record.get("configuration_id")) not in failed_configuration_ids
            and record.get("status", "completed") == "completed"
            and _finite(extract_metric(record, "retrieval")) is not None
        ]
        if downstream_records:
            return _rank_by_primary_metric(
                downstream_records, "retrieval", strategies=strategies
            )
        config_ids = sorted({
            str(record.get("configuration_id") or "")
            for record in records
            if record.get("configuration_id")
            and str(record.get("configuration_id")) not in failed_configuration_ids
            and record.get("status", "completed") == "completed"
        })
        return [
            {
                "configuration_id": config_id,
                "strategy": strategies.get(config_id),
                "primary_metric": None,
                "metric_path": None,
                "direction": "none",
                "mean": None,
                "selection_reason": "all_configurations_required_for_downstream_evaluation",
                "rank": index,
                "n": None,
                "common_task_ids": [],
            }
            for index, config_id in enumerate(config_ids, start=1)
        ]
    if phase == "chunking":
        return _rank_chunking(
            records,
            metric_weights=metric_weights,
            pareto=pareto,
            strategies=strategies,
        )
    return _rank_by_primary_metric(records, phase, strategies=strategies)


def _all_completed_configurations(
    records: Sequence[Mapping[str, Any]],
    phase: str,
) -> list[dict[str, Any]]:
    """Return every fully completed configuration without requiring rankable metrics.

    Grid search is an execution policy, not a ranking policy. A completed
    configuration must be propagated even when diagnostic metrics are
    unavailable; otherwise all-mode silently degenerates into a partial grid.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    strategies = _record_strategies(records)
    for record in records:
        configuration_id = str(record.get("configuration_id") or "")
        if configuration_id:
            grouped[configuration_id].append(record)

    selected = []
    for configuration_id, configuration_records in grouped.items():
        if any(
            str(record.get("status", "completed")).lower() != "completed"
            for record in configuration_records
        ):
            continue

        # A failed query transformation must not be presented as a completed
        # downstream candidate, even though its task-level metric row exists.
        if phase == "query_processing":
            failed_transform = False
            for record in configuration_records:
                metrics = record.get("metrics") or {}
                query_metrics = (
                    metrics.get("query_processing")
                    or metrics.get("query_processing_metrics")
                    or {}
                )
                strategy = str(
                    record.get("strategy") or query_metrics.get("strategy") or ""
                ).lower()
                raw_attempted = query_metrics.get("transform_attempted")
                success_value = query_metrics.get("transform_success")
                try:
                    succeeded = float(success_value) == 1.0
                    failed_legacy_transform = float(success_value) == 0.0
                except (TypeError, ValueError):
                    succeeded = False
                    failed_legacy_transform = False
                attempted = (
                    bool(raw_attempted)
                    if raw_attempted is not None
                    else (
                        strategy not in {"none", "baseline", ""}
                        and (
                            failed_legacy_transform
                            or bool(query_metrics.get("transform_error"))
                        )
                    )
                )
                if (
                    query_metrics.get("transform_status") == "failed"
                    or (attempted and not succeeded)
                ):
                    failed_transform = True
                    break
            if failed_transform:
                continue

        task_ids = sorted({
            str(
                record.get("example_id")
                or record.get("task_id")
                or record.get("sample_id")
                or ""
            )
            for record in configuration_records
            if (
                record.get("example_id")
                or record.get("task_id")
                or record.get("sample_id")
            )
        })
        selected.append({
            "configuration_id": configuration_id,
            "strategy": strategies.get(configuration_id),
            "primary_metric": None,
            "metric_path": None,
            "direction": "none",
            "mean": None,
            "selection_reason": "all_completed_configurations_without_metric_ranking",
            "rank": 0,
            "n": len(task_ids),
            "common_task_ids": task_ids,
        })

    selected.sort(key=lambda row: (
        str(row.get("strategy") or ""),
        str(row["configuration_id"]),
    ))
    for rank, row in enumerate(selected, start=1):
        row["rank"] = rank
    return selected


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
            metric_weights=dict(policy.get("metric_weights") or DEFAULT_CHUNKING_WEIGHTS),
            pareto=bool(policy.get("pareto", True)),
            include_ineligible=bool(policy.get("include_ineligible", False)),
        )
    ranking_records = records
    if phase == "chunking" and not resolved.include_ineligible:
        # Grid runs can explicitly retain chunkers below the recommended
        # minimum pool size. Ordinary selection/validation must still exclude
        # them even though their per-task chunking diagnostics were completed.
        ineligible_ids = {
            str(record.get("configuration_id") or "")
            for record in records
            if (
                (record.get("metrics") or {})
                .get("chunking_eligibility", {})
                .get("eligible") is False
            )
        }
        if ineligible_ids:
            ranking_records = [
                record for record in records
                if str(record.get("configuration_id") or "") not in ineligible_ids
            ]
    if resolved.mode == "all":
        # Metric availability must never prune an exhaustive grid.
        # Chunking eligibility above remains enforced for non-grid callers.
        selected = _all_completed_configurations(ranking_records, phase)
        if not selected:
            raise ValueError(
                f"No completed {phase} configuration is available for all-mode selection."
            )
        return selected

    ranked = rank_upstream_configurations(
        ranking_records,
        phase,
        metric_weights=resolved.metric_weights,
        pareto=resolved.pareto,
    )
    if not ranked and phase == "prompting":
        # Datasets without verified reference answers cannot produce token_f1;
        # keep every completed prompting family available instead of dropping
        # the phase or inventing a ranking from generated response text.
        strategies = _record_strategies(records)
        config_ids = sorted({
            str(record.get("configuration_id") or "")
            for record in records
            if record.get("configuration_id")
            and record.get("status", "completed") == "completed"
        })
        ranked = [
            {
                "configuration_id": config_id,
                "strategy": strategies.get(config_id),
                "primary_metric": None,
                "metric_path": None,
                "direction": "none",
                "mean": None,
                "selection_reason": "all_configurations_when_primary_metric_unavailable",
                "rank": index,
                "n": None,
                "common_task_ids": [],
            }
            for index, config_id in enumerate(config_ids, start=1)
        ]
    if not ranked:
        raise ValueError(f"No eligible {phase} configuration has sufficient finite evaluation metrics.")
    if phase == "query_processing" and all(
        row.get("selection_reason") == "all_configurations_required_for_downstream_evaluation"
        for row in ranked
    ):
        return ranked
    if phase == "prompting" and all(
        row.get("selection_reason") == "all_configurations_when_primary_metric_unavailable"
        for row in ranked
    ):
        return ranked
    if resolved.mode == "all":
        return ranked
    if resolved.mode == "per_strategy":
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in ranked:
            key = str(row.get("strategy") or row["configuration_id"])
            if key in seen:
                continue
            seen.add(key)
            selected.append(row)
        return selected
    if resolved.mode == "top":
        return ranked[:1]
    return ranked[: resolved.k]
