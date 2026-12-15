"""Canonical metric contract shared by execution summaries, selection, and reporting.

This module is the single seam for metric identity: primary metric per phase,
path aliases between staged result records and legacy detail records, and value
extraction.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

# Canonical section names used in staged ExperimentStore result records.
# Legacy detail records use the *_metrics / evidence_diagnostics / performance names.
LEGACY_TO_STAGED_SECTION = {
    "chunking_metrics": "chunking",
    "generation_metrics": "generation",
    "embedding_metrics": "embedding",
    "query_processing_metrics": "query_processing",
    "reranking_metrics": "reranking",
    "evidence_diagnostics": "evidence",
    "performance": "timings",
}
STAGED_TO_LEGACY_SECTION = {v: k for k, v in LEGACY_TO_STAGED_SECTION.items()}
# reporting/experiment_report historically mapped timings -> performance
STAGED_TO_LEGACY_SECTION["timings"] = "performance"

# Primary metric per phase (must match reporting.phase_report.PHASE_SPEC).
PHASE_PRIMARY_METRIC = {
    "chunking": "g_single_integrity",
    "embedding": "e_invalid",
    "query_processing": "q_success",
    "retrieval": "s_ndcg",
    "reranking": "s_ndcg",
    "prompting": "gen_f1",
}

# Canonical staged-record paths for primary metrics.
PRIMARY_METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "g_single_integrity": ("chunking", "gold", "gold_span_integrity_single_chunk"),
    "e_invalid": ("embedding", "invalid_vector_rate"),
    "q_success": ("query_processing", "transform_success"),
    "s_ndcg": ("retrieval", "sentence_strict", "metrics", "ndcg"),
    "gen_f1": ("generation", "token_f1"),
}

# Fallback paths used in some legacy aggregates.
PRIMARY_METRIC_FALLBACKS: dict[str, tuple[tuple[str, ...], ...]] = {
    "g_single_integrity": (
        ("chunking_metrics", "gold", "gold_span_integrity_single_chunk"),
    ),
    "e_invalid": (("embedding_metrics", "invalid_vector_rate"),),
    "q_success": (("query_processing_metrics", "transform_success"),),
    "s_ndcg": (
        ("retrieval", "sentence", "metrics", "ndcg"),
        ("retrieval", "sentence_strict", "metriche", "ndcg", "mean"),
    ),
    "gen_f1": (("generation", "token_f1", "mean"),),
}


def primary_metric_key(phase: str) -> str:
    try:
        return PHASE_PRIMARY_METRIC[phase]
    except KeyError as exc:
        raise ValueError(f"No primary metric contract is defined for phase {phase!r}.") from exc


def primary_metric_path(phase: str) -> tuple[str, ...]:
    key = primary_metric_key(phase)
    return PRIMARY_METRIC_PATHS[key]


def nested_value(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for part in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def extract_metric(record: Mapping[str, Any], phase: str) -> Any:
    """Extract the configured primary metric from a staged result record."""
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    key = primary_metric_key(phase)
    for path in (PRIMARY_METRIC_PATHS[key], *PRIMARY_METRIC_FALLBACKS.get(key, ())):
        value = nested_value(metrics, path)
        if value is not None:
            return value
    return None


def extract_nested(record: Mapping[str, Any], *path: str) -> Any:
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    return nested_value(metrics, path)


def is_evaluable_retrieval_record(record: Mapping[str, Any]) -> bool:
    value = extract_nested(record, "retrieval", "sentence", "evaluable")
    return bool(value)
