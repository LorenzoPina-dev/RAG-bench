"""Report dello studio di chunking: tabelle, grafici e relazione in italiano.

Il modulo legge le righe per task prodotte da :mod:`chunking_study` e genera
dentro ``<study_dir>/report``:

- ``rankings.csv`` / ``rankings.md``: ranking primario e composito;
- ``tables/*.csv`` e ``tables/*.md``: aggregati per configurazione, per
  dimensione, gap copertura/integrità, sensibilità TechQA, coorte;
- ``fig_*.png``: grafici con didascalia (dataset, split, N, aggregazione);
- ``relazione.md``: relazione narrativa generata dai dati.

Nessun numero è scritto a mano: ogni affermazione è condizionata ai risultati
osservati. Un errore in un singolo grafico o tabella non interrompe il report:
viene registrato in ``warnings``.
"""

from __future__ import annotations

import math
import random
from itertools import combinations
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from ragbench.evaluation.metrics import descriptive_stats

GOLD_METRICS = (
    "gold_span_coverage",
    "gold_span_integrity",
    "gold_span_integrity_single_chunk",
    "gold_single_chunk_integrity",
    "complete_gold_sentence_preservation",
    "gold_sentence_recovery_rate",
    "gold_partial_or_full_preservation_rate",
    "gold_sentence_fragmentation_rate",
    "gold_fragmentation_rate",
    "gold_fragmentation_mean_intersecting_chunks",
    "gold_mean_chunks_intersecting_per_sentence",
    "gold_boundary_break_rate",
    "gold_boundary_break_rate_single_chunk",
    "gold_duplicate_rate",
    "gold_evidence_preservation_rate",
    "gold_alignment_success_rate",
    "gold_sentence_average_coverage",
)

# Metriche chiave con direzione e peso per il ranking composito descrittivo.
COMPOSITE_WEIGHTS: Tuple[Tuple[str, float, str], ...] = (
    ("gold_span_integrity_single_chunk", 0.30, "higher"),
    ("gold_span_coverage", 0.15, "higher"),
    ("sentence_boundary_preservation_rate", 0.15, "higher"),
    ("paragraph_integrity_rate", 0.10, "higher"),
    ("size_compliance_rate", 0.10, "higher"),
    ("unique_source_word_coverage", 0.10, "higher"),
    ("word_duplication_rate", 0.10, "lower"),
)

PRIMARY_METRIC = "gold_span_integrity_single_chunk"
SECONDARY_METRICS = (
    "gold_span_coverage",
    "sentence_boundary_preservation_rate",
    "paragraph_integrity_rate",
    "size_compliance_rate",
    "unique_source_word_coverage",
)
LOWER_IS_BETTER_SECONDARY_METRICS = (
    "sentence_split_rate",
    "paragraph_split_rate",
    "word_duplication_rate",
)
CI_METRICS = (
    "gold_span_integrity_single_chunk",
    "gold_span_coverage",
    "sentence_boundary_preservation_rate",
    "sentence_split_rate",
    "paragraph_integrity_rate",
    "paragraph_split_rate",
    "gold_boundary_break_rate",
    "size_compliance_rate",
    "word_duplication_rate",
    "unique_source_word_coverage",
    "duplicate_content_rate",
    "chunking_uncached_estimated_s",
)
_SIZE_SEMANTICS = {
    "fixed": "target",
    "recursive": "target",
    "semantic": "max_cap",
    "hierarchical": "leaf_target",
}


def _size_semantics(method: Any) -> str:
    return _SIZE_SEMANTICS.get(str(method or ""), "none")

METRIC_LABELS = {
    "gold_span_coverage": "Gold Span Coverage (unione chunk)",
    "gold_span_integrity": "Gold Span Integrity (unione, alias storico)",
    "gold_span_integrity_single_chunk": "Gold Span Integrity (singolo chunk)",
    "complete_gold_sentence_preservation": "Complete Gold Sentence Preservation",
    "gold_sentence_recovery_rate": "Gold Sentence Recovery Rate",
    "gold_partial_or_full_preservation_rate": "Gold Evidence Preservation (partial/full)",
    "gold_sentence_fragmentation_rate": "Gold Fragmentation Rate",
    "gold_fragmentation_mean_intersecting_chunks": "Gold chunks intersecanti per frase (legacy)",
    "gold_mean_chunks_intersecting_per_sentence": "Gold chunks intersecanti per frase",
    "gold_boundary_break_rate": "Gold Boundary Break Rate (offset esatti)",
    "gold_boundary_break_rate_single_chunk": "Gold single-chunk failure (legacy 1-GSI; not a boundary cut)",
    "gold_single_chunk_failure_rate": "Gold single-chunk failure (1-GSI)",
    "word_duplication_rate": "Source-word duplication rate",
    "unique_source_word_coverage": "Unique source-word coverage",
    "gold_duplicate_rate": "Gold source-word duplication (legacy alias)",
    "gold_word_duplication_rate": "Gold source-word duplication rate",
    "gold_alignment_success_rate": "Gold Alignment Success Rate",
    "gold_sentence_average_coverage": "Average Gold Sentence Coverage",
    "sentence_boundary_preservation_rate": "Sentence Boundary Preservation",
    "sentence_split_rate": "Sentence Split Rate",
    "paragraph_boundary_preservation_rate": "Paragraph integrity (legacy alias)",
    "paragraph_integrity_rate": "Paragraph integrity (not split)",
    "paragraph_split_rate": "Paragraph fragmentation rate",
    "source_coverage": "Source Coverage",
    "unique_token_coverage": "Unique source-word coverage (legacy alias)",
    "token_duplication_rate": "Source-word duplication rate (legacy alias)",
    "average_overlap": "Average overlap (source words; legacy alias)",
    "overlap_ratio": "Overlap Ratio",
    "size_compliance_rate": "Size Compliance",
    "n_chunks": "Chunk Count",
    "average_chunk_length": "Average Chunk Length",
    "median_chunk_length": "Median Chunk Length",
    "chunking_latency_s": "Incremental chunking latency (cache miss; s)",
    "chunking_throughput_tokens_per_s": "Chunking Throughput (token/s)",
    "peak_ram_mb": "Peak RAM (MB)",
}


# ---------------------------------------------------------------------------
# Utili
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _fmt(value: Any, *, pct: bool = False, digits: int = 3) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "n.d."
    if pct:
        return f"{numeric * 100:.1f}%"
    return f"{numeric:.{digits}f}"


def _fmt_int(value: Any) -> str:
    numeric = _safe_float(value)
    return "n.d." if numeric is None else f"{int(round(numeric))}"


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "_Nessun dato disponibile._\n"
    lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines) + "\n"


def _is_gold_metric(metric: str) -> bool:
    return metric in GOLD_METRICS or metric.startswith("gold_")


def _metric_subset(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric in GOLD_METRICS and (
        "gold_task_evaluable" in frame.columns or "gold_evaluable" in frame.columns
    ):
        column = (
            "gold_task_evaluable"
            if "gold_task_evaluable" in frame.columns
            else "gold_evaluable"
        )
        evaluable = frame[_bool_series(frame[column])]
        if not evaluable.empty:
            return evaluable
    return frame


def _metric_mean(frame: pd.DataFrame, metric: str) -> Optional[float]:
    if metric not in frame.columns:
        return None
    subset = _metric_subset(frame, metric)
    values = pd.to_numeric(subset[metric], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def _metric_median(frame: pd.DataFrame, metric: str) -> Optional[float]:
    if metric not in frame.columns:
        return None
    subset = _metric_subset(frame, metric)
    values = pd.to_numeric(subset[metric], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.median())


def _bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = 1000,
    level: float = 0.95,
    seed: int = 12345,
) -> Tuple[Optional[float], Optional[float]]:
    """Percentile bootstrap confidence interval for the mean."""

    numeric = [float(value) for value in values if math.isfinite(float(value))]
    if len(numeric) < 3:
        return None, None
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        sample = [numeric[rng.randrange(len(numeric))] for _ in numeric]
        means.append(mean(sample))
    means.sort()
    tail = (1.0 - level) / 2.0
    low_index = max(0, int(round(tail * (len(means) - 1))))
    high_index = min(len(means) - 1, int(round((1.0 - tail) * (len(means) - 1))))
    return means[low_index], means[high_index]


def _bool_series(values: pd.Series) -> pd.Series:
    """Parse bools without treating the non-empty string 'False' as True."""
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y"})



def _bootstrap_ci_for_subset(
    subset: pd.DataFrame,
    metric: str,
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """Cluster-aware confidence interval for a task-level metric mean."""
    from ragbench.analysis.statistical_tests import (
        paired_cluster_bootstrap,
        paired_crossed_cluster_bootstrap,
    )

    if "task_id" not in subset:
        return _bootstrap_ci(
            pd.to_numeric(subset[metric], errors="coerce").dropna().tolist(),
            resamples=resamples,
            seed=seed,
        )

    clean = subset.copy()
    clean[metric] = pd.to_numeric(clean[metric], errors="coerce")
    clean = clean[clean[metric].notna()].drop_duplicates("task_id")
    if len(clean) < 3:
        return None, None
    ids = clean["task_id"].astype(str).tolist()
    values = {task: float(value) for task, value in zip(ids, clean[metric])}
    zeros = {task: 0.0 for task in ids}

    if (
        "contract_id" in clean.columns
        and "question_template_id" in clean.columns
        and clean["contract_id"].notna().all()
        and clean["question_template_id"].notna().all()
        and clean["contract_id"].nunique() > 1
        and clean["question_template_id"].nunique() > 1
    ):
        contracts = {
            str(task): str(value)
            for task, value in zip(ids, clean["contract_id"])
        }
        templates = {
            str(task): str(value)
            for task, value in zip(ids, clean["question_template_id"])
        }
        try:
            result = paired_crossed_cluster_bootstrap(
                zeros, values, contracts, templates,
                n_boot=resamples, alpha=0.05, seed=seed,
            )
            return result["ci_low"], result["ci_high"]
        except ValueError:
            return None, None

    if "document_cluster_id" in clean.columns:
        cluster = {
            str(task): (
                str(value)
                if pd.notna(value) and str(value).strip()
                else str(task)
            )
            for task, value in zip(ids, clean["document_cluster_id"])
        }
        n_clusters = len(set(cluster.values()))
        if 1 < n_clusters < len(ids):
            try:
                result = paired_cluster_bootstrap(
                    zeros, values, cluster,
                    n_boot=resamples, alpha=0.05, seed=seed,
                )
                return result["ci_low"], result["ci_high"]
            except ValueError:
                return None, None
        if n_clusters == 1:
            return None, None

    return _bootstrap_ci(
        list(values.values()), resamples=resamples, seed=seed
    )

def _comparability_group(method: Any) -> str:
    """Methods that share size and segmentation semantics belong to one rank group."""
    groups = {
        "fixed": "token_target_fixed_recursive",
        "recursive": "token_target_fixed_recursive",
        "semantic": "semantic_max_cap",
        "sentence": "natural_sentence",
        "sentence_window": "natural_sentence_window",
        "sentence_oracle": "oracle_sentence",
        "sentence_window_oracle": "oracle_sentence_window",
        "hierarchical": "hierarchical_leaf_only",
    }
    return groups.get(str(method or ""), "other")


def _config_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Una riga per configurazione con media/mediana e conteggi di task."""
    records: List[Dict[str, Any]] = []
    metrics = [
        column
        for column in frame.columns
        if column not in {
            "dataset", "split", "config", "method", "chunk_size", "chunk_overlap",
            "task_id", "sample_id", "primary_sample_id", "contract_id",
            "question_template_id", "gold_variants",
            "gold_evaluable_variant_ids", "gold_non_evaluable_variant_ids",
            "gold_evaluable_variants", "gold_non_evaluable_variants",
            "gold_evaluable", "gold_task_evaluable", "gold_consensus_evaluable",
            "gold_conflict", "gold_strict_evaluable",
            "gold_source_sentence_conflict", "gold_annotation_agreement",
            "gold_source_sentence_agreement", "document_cluster_id",
            "annotation_jaccard",
            "common_cohort_eligible", "cohort_exclusion_reasons",
            "config_hash", "offset_measurement_scope", "offset_measurement_complete",
            "offset_measurement_complete",
        }
    ]
    for config, group in frame.groupby("config", sort=False):
        evaluable_column = (
            "gold_task_evaluable"
            if "gold_task_evaluable" in group
            else "gold_evaluable"
        )
        evaluable = (
            group[_bool_series(group[evaluable_column])]
            if evaluable_column in group
            else group
        )
        record: Dict[str, Any] = {
            "config": config,
            "method": group["method"].iloc[0] if "method" in group else None,
            "comparability_group": _comparability_group(
                group["method"].iloc[0] if "method" in group else None
            ),
            "chunk_size": group["chunk_size"].iloc[0] if "chunk_size" in group else None,
            "chunk_overlap": group["chunk_overlap"].iloc[0] if "chunk_overlap" in group else None,
            "size_semantics": (
                str(group["size_semantics"].iloc[0])
                if "size_semantics" in group and pd.notna(group["size_semantics"].iloc[0])
                else _size_semantics(group["method"].iloc[0] if "method" in group else None)
            ),
            "segmentation_source": (
                "mixed"
                if "segmentation_source" in group
                and group["segmentation_source"].dropna().astype(str).nunique() > 1
                else (
                    str(group["segmentation_source"].dropna().iloc[0])
                    if "segmentation_source" in group
                    and not group["segmentation_source"].dropna().empty
                    else "n/a"
                )
            ),
            "n_tasks": int(len(group)),
            "n_gold_evaluable_tasks": int(len(evaluable)),
            "n_gold_consensus_evaluable_tasks": int(
                _bool_series(
                    group.get(
                        "gold_consensus_evaluable",
                        pd.Series(False, index=group.index),
                    )
                ).sum()
            ),
            "n_non_evaluable_tasks": int(len(group) - len(evaluable)),
            "n_gold_evaluable_variants": int(
                pd.to_numeric(
                    group.get("gold_evaluable_variants", pd.Series(dtype=float)),
                    errors="coerce",
                ).fillna(0).sum()
            ),
            "n_gold_non_evaluable_variants": int(
                pd.to_numeric(
                    group.get("gold_non_evaluable_variants", pd.Series(dtype=float)),
                    errors="coerce",
                ).fillna(0).sum()
            ),
        }
        for metric in metrics:
            if not pd.api.types.is_numeric_dtype(group[metric]):
                continue
            subset = evaluable if _is_gold_metric(metric) else group
            offset_metrics = {
                "word_duplication_rate", "unique_source_word_coverage",
                "average_overlap_words", "token_duplication_rate",
                "unique_token_coverage", "average_overlap", "overlap_ratio",
                "source_coverage", "sentence_boundary_preservation_rate",
                "sentence_split_rate", "paragraph_integrity_rate",
                "paragraph_boundary_preservation_rate", "paragraph_split_rate",
                "gold_boundary_break_rate",
            }
            if metric in offset_metrics:
                if "offset_measurement_complete" in subset:
                    subset = subset[_bool_series(subset["offset_measurement_complete"])]
                else:
                    subset = subset.iloc[0:0]
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            record[f"{metric}__mean"] = float(values.mean()) if not values.empty else None
            record[f"{metric}__median"] = float(values.median()) if not values.empty else None
            record[f"{metric}__n"] = int(values.count())
            if metric in CI_METRICS:
                low, high = _bootstrap_ci_for_subset(subset, metric)
                record[f"{metric}__ci_low"] = low
                record[f"{metric}__ci_high"] = high
        if "offset_measurement_complete" in group:
            complete_mask = _bool_series(group["offset_measurement_complete"])
            record["offset_measurement_complete__mean"] = float(complete_mask.mean())
            record["n_offset_complete_tasks"] = int(complete_mask.sum())
            record["offset_measurement_task_coverage"] = float(complete_mask.mean())
        else:
            record["offset_measurement_complete__mean"] = None
            record["n_offset_complete_tasks"] = 0
            record["offset_measurement_task_coverage"] = None
        records.append(record)
    return pd.DataFrame(records)


def _minmax(series: pd.Series, direction: str) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series([float("nan")] * len(series), index=series.index)
    low, high = float(valid.min()), float(valid.max())
    if high - low <= 1e-12:
        normalized = pd.Series([0.5] * len(series), index=series.index)
        normalized[numeric.isna()] = float("nan")
        return normalized
    normalized = (numeric - low) / (high - low)
    if direction == "lower":
        normalized = 1.0 - normalized
    normalized[numeric.isna()] = float("nan")
    return normalized.clip(0.0, 1.0)


def _normalize_fixed_range(
    series: pd.Series,
    direction: str,
    *,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
) -> pd.Series:
    """Normalize a bounded rate on a predeclared range, independent of candidates."""
    numeric = pd.to_numeric(series, errors="coerce")
    width = upper_bound - lower_bound
    if width <= 0:
        raise ValueError("upper_bound must be greater than lower_bound")
    normalized = (numeric - lower_bound) / width
    if direction == "lower":
        normalized = 1.0 - normalized
    return normalized.clip(0.0, 1.0)


def _composite_parts(
    table: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series]:
    """Compute an optional score using predeclared [0, 1] rate bounds.

    The normalization is independent of which configurations happen to be in
    the current run. A missing or inapplicable metric is not a zero-performance
    observation: incomplete configurations receive no composite score.
    """
    score = pd.Series([0.0] * len(table), index=table.index)
    available_weight = pd.Series([0.0] * len(table), index=table.index)
    total_weight = sum(weight for _, weight, _ in COMPOSITE_WEIGHTS)

    for metric, weight, direction in COMPOSITE_WEIGHTS:
        column = f"{metric}__mean"
        if column not in table.columns:
            continue
        # All declared components are rate metrics with a fixed theoretical
        # range [0, 1]; do not use candidate-dependent min-max scaling.
        normalized = _normalize_fixed_range(table[column], direction)
        if metric in {"word_duplication_rate", "unique_source_word_coverage"}:
            if "offset_measurement_complete__mean" not in table.columns:
                normalized[:] = float("nan")
            else:
                completeness = pd.to_numeric(
                    table["offset_measurement_complete__mean"],
                    errors="coerce",
                )
                normalized[completeness.isna() | (completeness < (1.0 - 1e-12))] = float("nan")
        available = normalized.notna()
        score[available] += normalized[available] * weight
        available_weight[available] += weight

    coverage = available_weight / total_weight if total_weight else available_weight
    composite = score / total_weight if total_weight else score
    # A score is comparable only with full coverage of the predefined weights.
    composite[coverage < (1.0 - 1e-12)] = float("nan")
    return composite, coverage


def _composite_score(table: pd.DataFrame) -> pd.Series:
    return _composite_parts(table)[0]


def _primary_sort_key(table: pd.DataFrame) -> List[int]:
    def value(row, metric):
        return _safe_float(row.get(f"{metric}__mean"))

    indexed = list(table.index)
    def sort_key(index: int):
        row = table.loc[index]
        primary = value(row, PRIMARY_METRIC)
        secondary_higher = [value(row, metric) for metric in SECONDARY_METRICS]
        secondary_lower = [
            value(row, metric) for metric in LOWER_IS_BETTER_SECONDARY_METRICS
        ]
        return (
            primary is None,
            -(primary if primary is not None else 0.0),
            *[
                (item is None, -(item if item is not None else 0.0))
                for item in secondary_higher
            ],
            *[
                (item is None, item if item is not None else 0.0)
                for item in secondary_lower
            ],
        )
    return sorted(indexed, key=sort_key)


def _rankings(table: pd.DataFrame, *, composite_weight: str = "composite_score") -> pd.DataFrame:
    """Rank only within groups that share chunk-size/segmentation semantics."""
    ranked = table.copy()
    if "comparability_group" not in ranked.columns:
        ranked["comparability_group"] = ranked.get(
            "method", pd.Series("other", index=ranked.index)
        ).map(_comparability_group)
    ranked[composite_weight], ranked["composite_weight_coverage"] = _composite_parts(ranked)
    ranked["rank_scope"] = "within_comparability_group"
    ranked["primary_rank"] = float("nan")
    ranked["composite_rank"] = float("nan")

    for _group, indices in ranked.groupby("comparability_group", sort=True).groups.items():
        group_indices = list(indices)
        group = ranked.loc[group_indices]
        primary_order = _primary_sort_key(group)
        primary_column = f"{PRIMARY_METRIC}__mean"
        primary_rank = 0
        for index in primary_order:
            if _safe_float(ranked.loc[index].get(primary_column)) is None:
                continue
            primary_rank += 1
            ranked.loc[index, "primary_rank"] = primary_rank

        complete = group[group[composite_weight].notna()]
        composite_order = list(
            complete.sort_values(composite_weight, ascending=False).index
        )
        for rank, index in enumerate(composite_order, start=1):
            ranked.loc[index, "composite_rank"] = rank
    group_order = {
        "token_target_fixed_recursive": 0,
        "semantic_max_cap": 1,
        "hierarchical_leaf_only": 2,
        "natural_sentence": 3,
        "natural_sentence_window": 4,
        "oracle_sentence": 5,
        "oracle_sentence_window": 6,
    }
    ranked["_group_order"] = ranked["comparability_group"].map(group_order).fillna(99)
    # Nullable integer ranks serialize as "1", not "1.0", while preserving
    # unavailable ranks as null rather than a synthetic zero.
    ranked["primary_rank"] = pd.array(ranked["primary_rank"], dtype="Int64")
    ranked["composite_rank"] = pd.array(ranked["composite_rank"], dtype="Int64")
    return (
        ranked.sort_values(["_group_order", "primary_rank"])
        .drop(columns=["_group_order"])
    )


# ---------------------------------------------------------------------------
# Comparisons paired by task and multi-objective analysis
# ---------------------------------------------------------------------------

_PAIR_METRICS = (
    ("gold_span_integrity_single_chunk", "higher"),
    ("gold_span_coverage", "higher"),
    ("sentence_boundary_preservation_rate", "higher"),
    ("sentence_split_rate", "lower"),
    ("paragraph_split_rate", "lower"),
    ("unique_source_word_coverage", "higher"),
    ("word_duplication_rate", "lower"),
    ("chunking_uncached_estimated_s", "lower"),
)


def _paired_sign_flip_pvalue(deltas: Sequence[float], *, seed: int = 42, draws: int = 9999) -> Optional[float]:
    """Two-sided paired sign-flip randomization test on independent units."""
    values = [float(value) for value in deltas if math.isfinite(float(value))]
    if len(values) < 3:
        return None
    observed = abs(mean(values))
    rng = random.Random(seed)
    extreme = 0
    for _ in range(draws):
        statistic = abs(mean(
            value if rng.getrandbits(1) else -value
            for value in values
        ))
        if statistic >= observed - 1e-15:
            extreme += 1
    return (extreme + 1) / (draws + 1)


def _holm_adjust(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm step-down family-wise error correction, preserving input order."""
    valid = [(index, float(value)) for index, value in enumerate(p_values) if value is not None]
    valid.sort(key=lambda item: item[1])
    adjusted: List[Optional[float]] = [None] * len(p_values)
    running = 0.0
    total = len(valid)
    for rank, (index, value) in enumerate(valid):
        corrected = min(1.0, (total - rank) * value)
        running = max(running, corrected)
        adjusted[index] = running
    return adjusted


def _paired_comparison_table(frame: pd.DataFrame, *, n_boot: int = 2000) -> pd.DataFrame:
    """Pair configurations on identical task IDs and keep repeated-document clusters."""
    from ragbench.analysis.statistical_tests import (
        paired_bootstrap,
        paired_cluster_bootstrap,
        paired_crossed_cluster_bootstrap,
    )

    if frame.empty or "task_id" not in frame or "config" not in frame:
        return pd.DataFrame()
    configs = sorted(str(value) for value in frame["config"].dropna().unique())
    output: List[Dict[str, Any]] = []

    for metric, direction in _PAIR_METRICS:
        if metric not in frame.columns:
            continue
        is_gold = metric.startswith("gold_")
        for config_a, config_b in combinations(configs, 2):
            left = frame[frame["config"].astype(str) == config_a].copy()
            right = frame[frame["config"].astype(str) == config_b].copy()
            if is_gold:
                for subset in (left, right):
                    if "gold_task_evaluable" in subset:
                        mask = _bool_series(subset["gold_task_evaluable"])
                        subset.drop(subset.index[~mask], inplace=True)
            offset_metrics = {
                "word_duplication_rate", "unique_source_word_coverage",
                "average_overlap_words", "token_duplication_rate",
                "unique_token_coverage", "average_overlap", "overlap_ratio",
                "source_coverage", "sentence_boundary_preservation_rate",
                "sentence_split_rate", "paragraph_integrity_rate",
                "paragraph_boundary_preservation_rate", "paragraph_split_rate",
                "gold_boundary_break_rate",
            }
            if metric in offset_metrics:
                for subset in (left, right):
                    if "offset_measurement_complete" in subset:
                        mask = _bool_series(subset["offset_measurement_complete"])
                        subset.drop(subset.index[~mask], inplace=True)
                    else:
                        subset.drop(subset.index, inplace=True)

            left_values = pd.to_numeric(left.set_index("task_id")[metric], errors="coerce")
            right_values = pd.to_numeric(right.set_index("task_id")[metric], errors="coerce")
            common_ids = sorted(
                set(left_values.dropna().index.astype(str))
                & set(right_values.dropna().index.astype(str))
            )
            if len(common_ids) < 3:
                output.append({
                    "metric": metric,
                    "direction": direction,
                    "config_a": config_a,
                    "config_b": config_b,
                    "n_paired_tasks": len(common_ids),
                    "status": "insufficient_paired_tasks",
                    "delta_mean_b_minus_a": None,
                    "ci_low": None,
                    "ci_high": None,
                    "p_value": None,
                    "p_value_holm": None,
                })
                continue

            values_a = {task: float(left_values.loc[task]) for task in common_ids}
            values_b = {task: float(right_values.loc[task]) for task in common_ids}
            cluster_by_task: Dict[str, str] = {}
            if "document_cluster_id" in left.columns:
                left_cluster = left.drop_duplicates("task_id").set_index("task_id")["document_cluster_id"]
                cluster_by_task = {
                    task: (
                        str(left_cluster.get(task))
                        if pd.notna(left_cluster.get(task))
                        and str(left_cluster.get(task)).strip()
                        else task
                    )
                    for task in common_ids
                }
            else:
                cluster_by_task = {task: task for task in common_ids}

            independent_clusters = len(set(cluster_by_task.values()))
            left_meta_for_crossed = left.drop_duplicates("task_id").set_index("task_id")
            crossed_meta = (
                left_meta_for_crossed.loc[common_ids]
                if "contract_id" in left_meta_for_crossed.columns
                and "question_template_id" in left_meta_for_crossed.columns
                else pd.DataFrame()
            )
            crossed_available = (
                not crossed_meta.empty
                and crossed_meta["contract_id"].notna().all()
                and crossed_meta["question_template_id"].notna().all()
                and crossed_meta["contract_id"].nunique() > 1
                and crossed_meta["question_template_id"].nunique() > 1
            )
            if independent_clusters < 2 and not crossed_available:
                output.append({
                    "metric": metric,
                    "direction": direction,
                    "config_a": config_a,
                    "config_b": config_b,
                    "n_paired_tasks": len(common_ids),
                    "n_independent_clusters": independent_clusters,
                    "bootstrap_unit": "document_cluster",
                    "status": "insufficient_independent_clusters",
                    "delta_mean_b_minus_a": None,
                    "ci_low": None,
                    "ci_high": None,
                    "p_value": None,
                    "p_value_holm": None,
                })
                continue
            cluster_mode = independent_clusters < len(common_ids)
            try:
                if crossed_available:
                    left_meta = left_meta_for_crossed
                    contract_by_task = {
                        task: str(left_meta.loc[task, "contract_id"])
                        for task in common_ids
                    }
                    template_by_task = {
                        task: str(left_meta.loc[task, "question_template_id"])
                        for task in common_ids
                    }
                    result = paired_crossed_cluster_bootstrap(
                        values_a, values_b, contract_by_task, template_by_task,
                        n_boot=n_boot, alpha=0.05, seed=42,
                    )
                    output.append({
                        "metric": metric,
                        "direction": direction,
                        "config_a": config_a,
                        "config_b": config_b,
                        "n_paired_tasks": len(common_ids),
                        "n_contracts": result.get("n_contracts"),
                        "n_templates": result.get("n_templates"),
                        "bootstrap_unit": "crossed_contract_template",
                        "delta_mean_b_minus_a": result.get("delta_mean"),
                        "ci_low": result.get("ci_low"),
                        "ci_high": result.get("ci_high"),
                        "effect_size_dz": result.get("task_weighted_cohens_dz"),
                        "p_value": None,
                        "p_value_holm": None,
                        "status": "ci_only_crossed_cluster_bootstrap",
                    })
                    continue
                if cluster_mode:
                    result = paired_cluster_bootstrap(
                        values_a, values_b, cluster_by_task,
                        n_boot=n_boot, alpha=0.05, seed=42,
                    )
                    delta_for_test = []
                    grouped: Dict[str, List[float]] = {}
                    for task in common_ids:
                        grouped.setdefault(cluster_by_task[task], []).append(
                            values_b[task] - values_a[task]
                        )
                    delta_for_test = [mean(values) for values in grouped.values()]
                    effect = result.get("cluster_macro_cohens_dz")
                    ci_low, ci_high = result.get("ci_low"), result.get("ci_high")
                    delta_mean = result.get("delta_mean")
                    bootstrap_unit = "document_cluster"
                else:
                    result = paired_bootstrap(
                        values_a, values_b, n_boot=n_boot, alpha=0.05, seed=42
                    )
                    delta_for_test = [
                        values_b[task] - values_a[task] for task in common_ids
                    ]
                    effect = result.get("cohens_dz")
                    ci_low, ci_high = result.get("ci_low"), result.get("ci_high")
                    delta_mean = result.get("delta_mean")
                    bootstrap_unit = "task"
                p_value = _paired_sign_flip_pvalue(delta_for_test, seed=42)
                output.append({
                    "metric": metric,
                    "direction": direction,
                    "config_a": config_a,
                    "config_b": config_b,
                    "n_paired_tasks": len(common_ids),
                    "n_independent_clusters": independent_clusters,
                    "bootstrap_unit": bootstrap_unit,
                    "delta_mean_b_minus_a": delta_mean,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "effect_size_dz": effect,
                    "p_value": p_value,
                    "p_value_holm": None,
                    "status": "ok",
                })
            except (ValueError, KeyError) as exc:
                output.append({
                    "metric": metric,
                    "direction": direction,
                    "config_a": config_a,
                    "config_b": config_b,
                    "n_paired_tasks": len(common_ids),
                    "status": f"not_computed: {exc}",
                    "delta_mean_b_minus_a": None,
                    "ci_low": None,
                    "ci_high": None,
                    "p_value": None,
                    "p_value_holm": None,
                })

    result_frame = pd.DataFrame(output)
    if not result_frame.empty:
        config_meta = frame.drop_duplicates("config").set_index("config")
        if "comparability_group" in config_meta.columns:
            group_by_config = config_meta["comparability_group"].to_dict()
        else:
            group_by_config = {
                config: _comparability_group(
                    config_meta.loc[config, "method"]
                    if "method" in config_meta.columns else None
                )
                for config in configs
            }
        result_frame["comparability_group_a"] = result_frame["config_a"].map(group_by_config)
        result_frame["comparability_group_b"] = result_frame["config_b"].map(group_by_config)
        result_frame["comparison_scope"] = result_frame.apply(
            lambda row: (
                "within_group"
                if row["comparability_group_a"] == row["comparability_group_b"]
                else "cross_group_diagnostic"
            ),
            axis=1,
        )
    if not result_frame.empty and "p_value" in result_frame:
        # Cross-family comparisons are retained as diagnostics, not used for
        # inferential claims because their protocol semantics differ.
        if "comparison_scope" in result_frame.columns:
            cross_group = result_frame["comparison_scope"] != "within_group"
            result_frame.loc[cross_group, "p_value"] = None
            if "status" in result_frame.columns:
                result_frame.loc[cross_group, "status"] = "cross_group_diagnostic_only"
        result_frame["p_value_holm"] = None
        for metric, indices in result_frame.groupby("metric").groups.items():
            idxs = list(indices)
            adjusted = _holm_adjust([
                result_frame.loc[index, "p_value"]
                if pd.notna(result_frame.loc[index, "p_value"])
                else None
                for index in idxs
            ])
            for index, value in zip(idxs, adjusted):
                result_frame.loc[index, "p_value_holm"] = value
    return result_frame


_PARETO_METRICS = (
    ("gold_span_integrity_single_chunk__mean", "max"),
    ("gold_span_coverage__mean", "max"),
    ("word_duplication_rate__mean", "min"),
    ("chunking_uncached_estimated_s__mean", "min"),
)


def _pareto_frontier_table(ranked: pd.DataFrame) -> pd.DataFrame:
    """Compute Pareto dominance only within method comparability groups."""
    if ranked.empty:
        return pd.DataFrame()
    frame = ranked.copy()
    if "comparability_group" not in frame.columns:
        frame["comparability_group"] = frame.get(
            "method", pd.Series("other", index=frame.index)
        ).map(_comparability_group)

    rows: List[Dict[str, Any]] = []
    for group_name, group in frame.groupby("comparability_group", sort=True):
        records = group.to_dict("records")
        complete = []
        for record in records:
            values = {
                metric: _safe_float(record.get(metric))
                for metric, _direction in _PARETO_METRICS
            }
            offset_coverage = _safe_float(
                record.get("offset_measurement_complete__mean")
            )
            if (
                all(value is not None for value in values.values())
                and offset_coverage is not None
                and offset_coverage >= 1.0 - 1e-12
            ):
                complete.append((record, values))

        included: set[str] = set()
        for record, values in complete:
            dominated_by = []
            for other, other_values in complete:
                if other["config"] == record["config"]:
                    continue
                at_least_as_good = True
                strictly_better = False
                for metric, direction in _PARETO_METRICS:
                    left, right = other_values[metric], values[metric]
                    if direction == "max":
                        at_least_as_good &= left >= right - 1e-12
                        strictly_better |= left > right + 1e-12
                    else:
                        at_least_as_good &= left <= right + 1e-12
                        strictly_better |= left < right - 1e-12
                if at_least_as_good and strictly_better:
                    dominated_by.append(str(other["config"]))
            included.add(str(record["config"]))
            row = {
                "config": record.get("config"),
                "method": record.get("method"),
                "comparability_group": group_name,
                "size_semantics": record.get("size_semantics"),
                "pareto_optimal": not dominated_by,
                "pareto_eligible": True,
                "eligibility_reason": None,
                "dominated_by": ";".join(dominated_by),
                "complete_objectives": len(_PARETO_METRICS),
            }
            row.update(values)
            rows.append(row)

        for record in records:
            if str(record.get("config")) in included:
                continue
            offsets = _safe_float(record.get("offset_measurement_complete__mean"))
            complete_objectives = sum(
                _safe_float(record.get(metric)) is not None
                for metric, _direction in _PARETO_METRICS
            )
            if (
                (offsets is None or offsets < 1.0 - 1e-12)
                and _safe_float(record.get("word_duplication_rate__mean")) is not None
            ):
                complete_objectives = max(0, complete_objectives - 1)
            rows.append({
                "config": record.get("config"),
                "method": record.get("method"),
                "comparability_group": group_name,
                "size_semantics": record.get("size_semantics"),
                "pareto_optimal": None,
                "pareto_eligible": False,
                "eligibility_reason": (
                    "incomplete_or_missing_source_offsets"
                    if offsets is None or offsets < 1.0 - 1e-12
                    else "missing_objective"
                ),
                "dominated_by": "",
                "complete_objectives": complete_objectives,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Grafici
# ---------------------------------------------------------------------------


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _palette(methods: Sequence[str]) -> Dict[str, str]:
    colors = [
        "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
        "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
    ]
    return {method: colors[i % len(colors)] for i, method in enumerate(methods)}


def _caption(dataset: str, split: str, n_tasks: int, note: str) -> str:
    return (
        f"Dataset: {dataset} — split: {split} — task: {n_tasks}. "
        f"Aggregazione: media per task (metriche gold sui soli task valutabili). {note}"
    )


def _save_figure(fig, path: Path, caption: str) -> None:
    fig.text(0.5, 0.005, caption, ha="center", va="bottom", fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=140)
    import matplotlib.pyplot as plt

    plt.close(fig)


def _plot_metric_by_size(
    frame: pd.DataFrame,
    metric: str,
    path: Path,
    *,
    ylabel: str,
    title: str,
    caption: str,
) -> None:
    plt = _setup_matplotlib()
    methods = list(dict.fromkeys(frame["method"].dropna().tolist()))
    colors = _palette(methods)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method in methods:
        subset = frame[frame["method"] == method].sort_values("chunk_size")
        xs = pd.to_numeric(subset["chunk_size"], errors="coerce")
        ys = pd.to_numeric(subset[f"{metric}__mean"], errors="coerce")
        mask = xs.notna() & ys.notna()
        if not mask.any():
            continue
        ax.plot(
            xs[mask], ys[mask], marker="o", label=method, color=colors.get(method)
        )
    ax.set_xlabel("chunk size dichiarata (token; semantica per metodo)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(title="metodo")
    _save_figure(fig, path, caption)


def _plot_gap_scatter(frame: pd.DataFrame, path: Path, caption: str) -> None:
    plt = _setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    methods = list(dict.fromkeys(frame["method"].dropna().tolist()))
    colors = _palette(methods)
    for method in methods:
        subset = frame[frame["method"] == method]
        xs = pd.to_numeric(subset["gold_span_coverage__mean"], errors="coerce")
        ys = pd.to_numeric(
            subset["gold_span_integrity_single_chunk__mean"], errors="coerce"
        )
        mask = xs.notna() & ys.notna()
        if not mask.any():
            continue
        sizes = pd.to_numeric(subset["chunk_size"], errors="coerce")
        ax.scatter(
            xs[mask],
            ys[mask],
            label=method,
            color=colors.get(method),
            s=60,
            alpha=0.85,
        )
        for x, y, size in zip(xs[mask], ys[mask], sizes[mask]):
            ax.annotate(
                f"{int(size)}" if pd.notna(size) else "",
                (x, y),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Gold Span Coverage (unione dei chunk)")
    ax.set_ylabel("Gold Span Integrity (singolo chunk)")
    ax.set_title("Copertura vs integrità: la differenza conta")
    ax.grid(alpha=0.25)
    ax.legend(title="metodo")
    _save_figure(fig, path, caption)


def _plot_heatmap(
    frame: pd.DataFrame,
    metric: str,
    path: Path,
    *,
    title: str,
    caption: str,
) -> None:
    plt = _setup_matplotlib()
    methods = [
        method
        for method in dict.fromkeys(frame["method"].dropna().tolist())
        if not frame[(frame["method"] == method)]["chunk_size"].isna().all()
    ]
    sizes = sorted(
        {
            int(size)
            for size in pd.to_numeric(frame["chunk_size"], errors="coerce").dropna()
        }
    )
    if not methods or not sizes:
        return
    matrix = []
    for method in methods:
        row = []
        for size in sizes:
            subset = frame[(frame["method"] == method) & (frame["chunk_size"] == size)]
            value = None
            if not subset.empty and f"{metric}__mean" in subset:
                value = _safe_float(subset[f"{metric}__mean"].iloc[0])
            row.append(float("nan") if value is None else value)
        matrix.append(row)
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(methods) + 2.2))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(sizes)), [str(size) for size in sizes])
    ax.set_yticks(range(len(methods)), methods)
    ax.set_xlabel("chunk size dichiarata (token; semantica per metodo)")
    ax.set_title(title)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if math.isnan(value):
                ax.text(j, i, "n.d.", ha="center", va="center", color="white", fontsize=8)
            else:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save_figure(fig, path, caption)


def _plot_box_chunk_length(frame: pd.DataFrame, path: Path, caption: str) -> None:
    plt = _setup_matplotlib()
    configs = list(dict.fromkeys(frame["config"].tolist()))
    data = [
        pd.to_numeric(
            frame[frame["config"] == config]["average_chunk_length"], errors="coerce"
        ).dropna()
        for config in configs
    ]
    fig, ax = plt.subplots(figsize=(max(8, len(configs) * 0.9), 4.8))
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(configs) + 1), configs, rotation=35, ha="right")
    ax.set_ylabel("tokenizer token per chunk (media per task)")
    ax.set_title("Distribuzione della lunghezza media dei chunk per configurazione")
    ax.grid(alpha=0.25, axis="y")
    _save_figure(fig, path, caption)


def _plot_latency(frame: pd.DataFrame, path: Path, caption: str) -> None:
    plt = _setup_matplotlib()
    methods = list(dict.fromkeys(frame["method"].dropna().tolist()))
    colors = _palette(methods)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method in methods:
        if method in {"sentence", "sentence_window"}:
            continue
        subset = frame[frame["method"] == method].sort_values("chunk_size")
        xs = pd.to_numeric(subset["chunk_size"], errors="coerce")
        ys = pd.to_numeric(subset["chunking_uncached_estimated_s__mean"], errors="coerce")
        mask = xs.notna() & ys.notna()
        if mask.any():
            ax.plot(
                xs[mask], ys[mask], marker="o", label=method,
                color=colors.get(method),
            )
    ax.set_xlabel("chunk size dichiarata (token; semantica per metodo)")
    ax.set_ylabel("tempo stimato senza cache per task (s)")
    ax.set_title("Costo di chunking senza riuso cache per dimensione")
    ax.grid(alpha=0.25)
    ax.legend(title="metodo")
    _save_figure(fig, path, caption)


def _plot_rankings(ranked: pd.DataFrame, path: Path, caption: str) -> None:
    plt = _setup_matplotlib()
    ordered = ranked.dropna(subset=["composite_score"]).sort_values(
        "composite_score", ascending=True
    )
    if ordered.empty:
        return
    fig, ax = plt.subplots(figsize=(8, max(3.2, len(ordered) * 0.42)))
    values = pd.to_numeric(ordered["composite_score"], errors="coerce")
    ax.barh(ordered["config"].tolist(), values, color="#2c7fb8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("punteggio composito descrittivo (0-1)")
    ax.set_title("Composito nel gruppo di comparabilità")
    for i, (config, value) in enumerate(zip(ordered["config"], values)):
        ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8)
    ax.grid(alpha=0.25, axis="x")
    _save_figure(fig, path, caption)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def genera_report_chunking(
    study_dir: str | Path,
    *,
    rows: Optional[Sequence[Mapping[str, Any]]] = None,
    manifest: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Genera il report completo dentro ``<study_dir>/report``."""
    study_path = Path(study_dir)
    report_dir = study_path / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = report_dir / "tables"
    figures_dir = report_dir / "figures"
    tables_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)
    # Remove stale figures from a previous report run so the manifest only
    # advertises plots produced from the current input rows.
    for stale_figure in figures_dir.glob("*.png"):
        stale_figure.unlink()

    warnings: List[str] = []
    figures: List[str] = []
    tables: List[str] = []

    if rows is None:
        rows_path = study_path / "task_metrics.csv"
        if not rows_path.exists():
            raise ValueError(f"task_metrics.csv non trovato in {study_path}")
        frame = pd.read_csv(rows_path)
    else:
        frame = pd.DataFrame(list(rows))
    if frame.empty:
        raise ValueError("Nessuna riga per generare il report.")

    if manifest is None:
        import json

        manifest_path = study_path / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else {}
        )

    dataset = str(manifest.get("dataset") or frame.get("dataset", pd.Series(["n.d."])).iloc[0])
    split = str(manifest.get("split") or frame.get("split", pd.Series(["n.d."])).iloc[0])
    n_selected_tasks = int(
        manifest.get("n_tasks_selected") or frame["task_id"].nunique()
    )
    # Use the full chunking-study population, not the retrieval common cohort.
    n_tasks = n_selected_tasks
    min_chunks = int(manifest.get("min_chunks_for_benchmark_eligibility") or 20)

    config_table = _config_table(frame)
    ranked = _rankings(config_table)
    paired_comparisons = _paired_comparison_table(frame)
    pareto_frontier = _pareto_frontier_table(ranked)

    comparability_notes: List[str] = []
    present_methods = set(ranked.get("method", pd.Series(dtype=str)).dropna())
    size_semantics = set(
        ranked.get("size_semantics", pd.Series(dtype=str)).dropna().astype(str)
    )
    if "semantic" in present_methods or "max_cap" in size_semantics:
        comparability_notes.append(
            "Per `semantic` la dimensione è un tetto massimo, non un target, e "
            "non esiste overlap: le sue righe non sono direttamente confrontabili "
            "con `fixed`/`recursive` a parità di numero."
        )
    if "hierarchical" in present_methods or "leaf_target" in size_semantics:
        comparability_notes.append(
            "`hierarchical` produce solo nodi foglia: i livelli superiori non "
            "sono valutati, quindi la dimensione si riferisce alla foglia."
        )
    if ranked.get("comparability_group", pd.Series(dtype=str)).nunique() > 1:
        comparability_notes.append(
            "I rank primario e composito sono calcolati solo all'interno del "
            "gruppo di comparabilità indicato: non esiste una classifica globale "
            "tra target token, cap semantic, sentence, window, oracle e gerarchico."
        )
    if present_methods & {"sentence_oracle", "sentence_window_oracle"}:
        comparability_notes.append(
            "Le configurazioni oracle sono upper bound basati sulla segmentazione "
            "della variante annotativa primaria; sono tenute in un gruppo separato "
            "e non entrano nella classifica operativa fixed/recursive."
        )
    if present_methods & {"sentence", "sentence_window"}:
        comparability_notes.append(
            "`sentence` e `sentence_window` non hanno un target di dimensione; "
            "`sentence_window_N` copre fino a N frasi totali (meno ai bordi del "
            "documento)."
        )
    segmentation_sources = (
        set(
            ranked.get("segmentation_source", pd.Series(dtype=str))
            .dropna()
            .astype(str)
        )
        if "segmentation_source" in ranked.columns
        else set()
    )
    if "dataset_sentences_oracle" in segmentation_sources:
        warnings.append(
            "Le configurazioni *_oracle usano le frasi annotate del dataset; "
            "sono upper-bound diagnostici e non vanno confrontate come metodi "
            "di segmentazione autonoma."
        )
    if (
        "mixed" in segmentation_sources
        and present_methods & {"sentence_oracle", "sentence_window_oracle"}
    ):
        warnings.append(
            "Alcune configurazioni oracle hanno fallback regex nei documenti "
            "senza frasi annotate; controllare segmentation_source per distinguere "
            "oracle puro da task con segmentazione mista."
        )
    if present_methods & {"sentence", "sentence_window"}:
        warnings.append(
            "Sentence e sentence_window usano il segmentatore regex autonomo; "
            "le varianti *_oracle sono riportate separatamente."
        )
    # --- Tabelle ---------------------------------------------------------
    ranking_columns = [
        "primary_rank", "composite_rank", "rank_scope", "comparability_group",
        "config", "config_hash", "method", "chunk_size",
        "chunk_overlap", "size_semantics", "segmentation_source",
        "n_tasks", "n_gold_evaluable_tasks", "n_gold_consensus_evaluable_tasks",
        "n_non_evaluable_tasks", "n_gold_evaluable_variants",
        "n_gold_non_evaluable_variants",
        "gold_span_integrity_single_chunk__mean",
        "gold_span_integrity_single_chunk__ci_low",
        "gold_span_integrity_single_chunk__ci_high",
        "gold_span_coverage__mean",
        "gold_span_coverage__ci_low", "gold_span_coverage__ci_high",
        "gold_fragmentation_mean_intersecting_chunks__mean",
        "sentence_boundary_preservation_rate__mean",
        "sentence_boundary_preservation_rate__ci_low", "sentence_boundary_preservation_rate__ci_high",
        "sentence_split_rate__mean", "sentence_split_rate__ci_low", "sentence_split_rate__ci_high",
        "paragraph_integrity_rate__mean", "paragraph_integrity_rate__ci_low", "paragraph_integrity_rate__ci_high",
        "paragraph_boundary_preservation_rate__mean",
        "paragraph_split_rate__mean", "paragraph_split_rate__ci_low", "paragraph_split_rate__ci_high",
        "gold_single_chunk_failure_rate__mean",
        "gold_boundary_break_rate__mean",
        "gold_boundary_break_rate_single_chunk__mean",
        "gold_duplicate_rate__mean", "gold_word_duplication_rate__mean",
        "size_compliance_rate__mean",
        "unique_source_word_coverage__mean",
        "unique_source_word_coverage__ci_low", "unique_source_word_coverage__ci_high",
        "word_duplication_rate__mean",
        "word_duplication_rate__ci_low", "word_duplication_rate__ci_high",
        "offset_measurement_complete__mean",
        "unique_token_coverage__mean", "token_duplication_rate__mean",
        "token_duplication_rate__ci_low", "token_duplication_rate__ci_high",
        "duplicate_content_rate__mean",
        "average_chunk_length__mean", "n_chunks__mean",
        "chunking_latency_s__mean",
        "chunking_uncached_estimated_s__mean",
        "chunking_uncached_estimated_s__ci_low", "chunking_uncached_estimated_s__ci_high",
        "chunking_uncached_estimated_throughput_tokens_per_s__mean",
        "chunking_throughput_tokens_per_s__mean",
        "composite_score", "composite_weight_coverage",
    ]
    existing = [column for column in ranking_columns if column in ranked.columns]
    rankings_out = ranked[existing].copy()
    ranking_csv = tables_dir / "rankings.csv"
    rankings_out.to_csv(ranking_csv, index=False)
    tables.append(str(ranking_csv))

    flat_columns = {
        "primary_rank": "Rank primario (gruppo)",
        "composite_rank": "Rank composito (gruppo)",
        "rank_scope": "Ambito ranking",
        "comparability_group": "Gruppo comparabile",
        "config": "Configurazione",
        "method": "Metodo",
        "chunk_size": "Size",
        "chunk_overlap": "Overlap",
        "size_semantics": "Semantica size",
        "segmentation_source": "Segmentazione frasi",
        "n_tasks": "Task",
        "n_gold_evaluable_tasks": "Task gold",
        "n_non_evaluable_tasks": "Task non valutabili",
        "n_gold_evaluable_variants": "Varianti gold valutabili",
        "n_gold_non_evaluable_variants": "Varianti gold non valutabili",
        "gold_span_integrity_single_chunk__mean": "GSI singolo chunk",
        "gold_span_integrity_single_chunk__ci_low": "GSI CI basso (95%)",
        "gold_span_integrity_single_chunk__ci_high": "GSI CI alto (95%)",
        "gold_span_coverage__mean": "GSC unione",
        "gold_span_coverage__ci_low": "GSC CI basso (95%)",
        "gold_span_coverage__ci_high": "GSC CI alto (95%)",
        "gold_fragmentation_mean_intersecting_chunks__mean": "Frammentazione (chunk/frase)",
        "gold_boundary_break_rate_single_chunk__mean": "Gold single-chunk failure legacy (1-GSI)",
        "gold_single_chunk_failure_rate__mean": "Gold single-chunk failure (1-GSI)",
        "gold_boundary_break_rate__mean": "Gold geometric boundary break rate",
        "gold_duplicate_rate__mean": "Gold source-word duplication (legacy alias)",
        "gold_word_duplication_rate__mean": "Gold source-word duplication",
        "sentence_boundary_preservation_rate__mean": "Frasi non interrotte",
        "sentence_boundary_preservation_rate__ci_low": "Frasi non interrotte CI basso (95%)",
        "sentence_boundary_preservation_rate__ci_high": "Frasi non interrotte CI alto (95%)",
        "sentence_split_rate__mean": "Sentence fragmentation rate",
        "sentence_split_rate__ci_low": "Sentence fragmentation CI basso (95%)",
        "sentence_split_rate__ci_high": "Sentence fragmentation CI alto (95%)",
        "paragraph_integrity_rate__mean": "Paragrafi interamente conservati",
        "paragraph_integrity_rate__ci_low": "Integrità paragrafi CI basso (95%)",
        "paragraph_integrity_rate__ci_high": "Integrità paragrafi CI alto (95%)",
        "paragraph_boundary_preservation_rate__mean": "Integrità paragrafi (legacy alias)",
        "paragraph_split_rate__mean": "Paragraph fragmentation rate",
        "paragraph_split_rate__ci_low": "Paragraph fragmentation CI basso (95%)",
        "paragraph_split_rate__ci_high": "Paragraph fragmentation CI alto (95%)",
        "size_compliance_rate__mean": "Size compliance",
        "unique_source_word_coverage__mean": "Unique source-word coverage",
        "unique_source_word_coverage__ci_low": "Unique source-word coverage CI basso (95%)",
        "unique_source_word_coverage__ci_high": "Unique source-word coverage CI alto (95%)",
        "word_duplication_rate__mean": "Source-word duplication",
        "word_duplication_rate__ci_low": "Source-word duplication CI basso (95%)",
        "word_duplication_rate__ci_high": "Source-word duplication CI alto (95%)",
        "offset_measurement_complete__mean": "Task con offset completi",
        "unique_token_coverage__mean": "Unique source-word coverage (legacy alias)",
        "token_duplication_rate__mean": "Source-word duplication (legacy alias)",
        "chunking_uncached_estimated_s__mean": "Tempo stimato senza cache (s)",
        "chunking_uncached_estimated_s__ci_low": "Tempo stimato CI basso (95%)",
        "chunking_uncached_estimated_s__ci_high": "Tempo stimato CI alto (95%)",
        "chunking_uncached_estimated_throughput_tokens_per_s__mean": "Throughput stimato senza cache (token/s)",
        "token_duplication_rate__ci_low": "Source-word duplication CI basso (95%; legacy alias)",
        "token_duplication_rate__ci_high": "Source-word duplication CI alto (95%; legacy alias)",
        "duplicate_content_rate__mean": "Chunk duplicati esatti",
        "average_chunk_length__mean": "Lunghezza media",
        "n_chunks__mean": "Chunk medi",
        "chunking_latency_s__mean": "Latenza media (s)",
        "chunking_throughput_tokens_per_s__mean": "Throughput (tok/s)",
        "composite_score": "Composito",
        "composite_weight_coverage": "Copertura pesi composito",
    }
    ranking_rows = []
    for _, row in rankings_out.iterrows():
        rendered = []
        for column in existing:
            value = row.get(column)
            label = flat_columns.get(column, column)
            if column in {
                "gold_span_integrity_single_chunk__mean",
                "gold_span_integrity_single_chunk__ci_low",
                "gold_span_integrity_single_chunk__ci_high",
                "gold_span_coverage__mean",
                "gold_span_coverage__ci_low",
                "gold_span_coverage__ci_high",
                "gold_boundary_break_rate_single_chunk__mean",
                "gold_single_chunk_failure_rate__mean",
                "gold_boundary_break_rate__mean",
                "gold_duplicate_rate__mean",
                "sentence_boundary_preservation_rate__mean",
                "sentence_boundary_preservation_rate__mean",
                "sentence_boundary_preservation_rate__ci_low",
                "sentence_boundary_preservation_rate__ci_high",
                "sentence_split_rate__mean",
                "sentence_split_rate__ci_low",
                "sentence_split_rate__ci_high",
                "paragraph_integrity_rate__mean",
                "paragraph_integrity_rate__ci_low",
                "paragraph_integrity_rate__ci_high",
                "paragraph_boundary_preservation_rate__mean",
                "paragraph_split_rate__mean",
                "paragraph_split_rate__ci_low",
                "paragraph_split_rate__ci_high",
                "size_compliance_rate__mean",
                "unique_source_word_coverage__mean",
                "unique_source_word_coverage__ci_low",
                "unique_source_word_coverage__ci_high",
                "word_duplication_rate__mean",
                "word_duplication_rate__ci_low",
                "word_duplication_rate__ci_high",
                "offset_measurement_complete__mean",
                "unique_token_coverage__mean",
                "token_duplication_rate__mean",
                "token_duplication_rate__ci_low",
                "token_duplication_rate__ci_high",
                "duplicate_content_rate__mean",
                "composite_score",
                "composite_weight_coverage",
            }:
                rendered.append((label, _fmt(value, pct=True)))
            elif column in {
                "chunking_latency_s__mean", "chunking_uncached_estimated_s__mean",
                "chunking_uncached_estimated_s__ci_low", "chunking_uncached_estimated_s__ci_high",
                "chunking_uncached_estimated_throughput_tokens_per_s__mean",
                "chunking_throughput_tokens_per_s__mean",
                "average_chunk_length__mean", "n_chunks__mean",
                "gold_fragmentation_mean_intersecting_chunks__mean",
            }:
                rendered.append((label, _fmt(value, digits=2)))
            else:
                rendered.append((label, value))
        ranking_rows.append(rendered)
    ranking_md = tables_dir / "rankings.md"
    ranking_md.write_text(
        _md_table(
            [label for label, _ in ranking_rows[0]] if ranking_rows else [],
            [[value for _, value in row] for row in ranking_rows],
        ),
        encoding="utf-8",
    )
    tables.append(str(ranking_md))

    # Aggregati per configurazione (wide).
    config_csv = tables_dir / "config_aggregates.csv"
    config_table.to_csv(config_csv, index=False)
    tables.append(str(config_csv))

    paired_csv = tables_dir / "paired_comparisons.csv"
    paired_comparisons.to_csv(paired_csv, index=False)
    tables.append(str(paired_csv))

    pareto_csv = tables_dir / "pareto_frontier.csv"
    pareto_frontier.to_csv(pareto_csv, index=False)
    tables.append(str(pareto_csv))

    # Gap copertura/integrità.
    gap_rows = []
    for _, row in ranked.iterrows():
        gap_rows.append(
            {
                "config": row["config"],
                "method": row.get("method"),
                "chunk_size": row.get("chunk_size"),
                "gold_span_coverage": row.get("gold_span_coverage__mean"),
                "gold_span_integrity_single_chunk": row.get(
                    "gold_span_integrity_single_chunk__mean"
                ),
                "coverage_minus_integrity": (
                    (row.get("gold_span_coverage__mean") or 0.0)
                    - (row.get("gold_span_integrity_single_chunk__mean") or 0.0)
                    if _safe_float(row.get("gold_span_coverage__mean")) is not None
                    and _safe_float(
                        row.get("gold_span_integrity_single_chunk__mean")
                    ) is not None
                    else None
                ),
            }
        )
    gap_frame = pd.DataFrame(gap_rows)
    gap_csv = tables_dir / "coverage_integrity_gap.csv"
    gap_frame.to_csv(gap_csv, index=False)
    tables.append(str(gap_csv))

    # Tabella per dimensione (media tra metodi).
    size_rows = []
    if "chunk_size" in ranked and "method" in ranked:
        semantics_column = (
            ranked["size_semantics"]
            if "size_semantics" in ranked.columns
            else ranked["method"].map(_size_semantics)
        )
        sized = ranked.dropna(subset=["chunk_size"]).copy()
        sized["size_semantics"] = semantics_column.loc[sized.index]
        # ``chunk_size`` non significa la stessa cosa per tutti i metodi: il
        # target di un fixed e il tetto massimo di un semantic non vanno fusi
        # nella stessa media.
        for (semantics, size), group in sized.groupby(["size_semantics", "chunk_size"]):
            size_rows.append(
                {
                    "size_semantics": semantics,
                    "chunk_size": int(size),
                    "n_configs": int(len(group)),
                    "gold_span_integrity_single_chunk": _safe_float(
                        group["gold_span_integrity_single_chunk__mean"].mean()
                        if "gold_span_integrity_single_chunk__mean" in group
                        else None
                    ),
                    "gold_span_coverage": _safe_float(
                        group["gold_span_coverage__mean"].mean()
                        if "gold_span_coverage__mean" in group
                        else None
                    ),
                    "word_duplication_rate": _safe_float(
                        group["word_duplication_rate__mean"].mean()
                        if "word_duplication_rate__mean" in group
                        else None
                    ),
                    # Backwards-compatible alias; this field is also word-based.
                    "token_duplication_rate": _safe_float(
                        group["word_duplication_rate__mean"].mean()
                        if "word_duplication_rate__mean" in group
                        else None
                    ),
                    "size_compliance_rate": _safe_float(
                        group["size_compliance_rate__mean"].mean()
                        if "size_compliance_rate__mean" in group
                        else None
                    ),
                    "chunking_latency_s": _safe_float(
                        group["chunking_latency_s__mean"].mean()
                        if "chunking_latency_s__mean" in group
                        else None
                    ),
                }
            )
    size_frame = pd.DataFrame(size_rows)
    size_csv = tables_dir / "by_size.csv"
    size_frame.to_csv(size_csv, index=False)
    tables.append(str(size_csv))

    # Sensibilità TechQA tra varianti.
    sensitivity_rows: List[Dict[str, Any]] = []
    for _, row in ranked.iterrows():
        for metric in GOLD_METRICS:
            base = _safe_float(row.get(f"{metric}__mean"))
            max_value = _safe_float(row.get(f"{metric}_max__mean"))
            min_value = _safe_float(row.get(f"{metric}_min__mean"))
            if base is None or max_value is None or min_value is None:
                continue
            sensitivity_rows.append(
                {
                    "config": row["config"],
                    "metric": metric,
                    "mean": base,
                    "variant_min_mean": min_value,
                    "variant_max_mean": max_value,
                    "mean_sensitivity_range": max_value - min_value,
                }
            )
    sensitivity_frame = pd.DataFrame(sensitivity_rows)
    sensitivity_csv = tables_dir / "techqa_variant_sensitivity.csv"
    sensitivity_frame.to_csv(sensitivity_csv, index=False)
    tables.append(str(sensitivity_csv))

    # Coorte.
    import json

    cohort_path = study_path / "cohort.json"
    cohort = (
        json.loads(cohort_path.read_text(encoding="utf-8"))
        if cohort_path.exists()
        else {}
    )
    cohort_rows = []
    for config, data in (cohort.get("above_threshold_by_config") or {}).items():
        cohort_rows.append(
            {
                "config": config,
                "n_tasks_total": data.get("n_tasks_total"),
                "n_tasks_at_or_above_min_chunks": data.get(
                    "n_tasks_at_or_above_min_chunks"
                ),
                "n_tasks_below_min_chunks": data.get("n_tasks_below_min_chunks"),
            }
        )
    cohort_frame = pd.DataFrame(cohort_rows)
    cohort_csv = tables_dir / "cohort_threshold.csv"
    cohort_frame.to_csv(cohort_csv, index=False)
    tables.append(str(cohort_csv))

    # CuAD per contratto/template.
    per_contract_path = study_path / "per_contract.csv"
    per_template_path = study_path / "per_template.csv"
    annotation_quality_path = study_path / "annotation_quality.csv"
    annotation_variants_path = study_path / "annotation_variants.csv"
    if per_contract_path.exists():
        tables.append(str(per_contract_path))
    if per_template_path.exists():
        tables.append(str(per_template_path))
    if annotation_quality_path.exists():
        tables.append(str(annotation_quality_path))
    if annotation_variants_path.exists():
        tables.append(str(annotation_variants_path))

    # --- Grafici ---------------------------------------------------------
    caption_note = (
        "Le metriche gold usano solo task valutabili; "
        "TechQA è riportato come media tra varianti di annotazione."
    )
    figure_specs = [
        (
            "gold_integrity",
            "gold_span_integrity_single_chunk",
            "GSI (singolo chunk)",
            "Gold Span Integrity per dimensione",
        ),
        (
            "gold_coverage",
            "gold_span_coverage",
            "GSC (unione chunk)",
            "Gold Span Coverage per dimensione",
        ),
        (
            "sentence_boundary",
            "sentence_boundary_preservation_rate",
            "frasi non interrotte",
            "Conservazione integrale delle frasi",
        ),
        (
            "paragraph_integrity",
            "paragraph_integrity_rate",
            "paragrafi non spezzati",
            "Integrità dei paragrafi",
        ),
        (
            "size_compliance",
            "size_compliance_rate",
            "frazione chunk entro il limite",
            "Size compliance per dimensione",
        ),
        (
            "word_duplication",
            "word_duplication_rate",
            "parole duplicate / occorrenze",
            "Ridondanza da overlap",
        ),
    ]
    size_groups = (
        ranked[ranked["chunk_size"].notna()]
        .groupby("comparability_group", sort=True)
        if "comparability_group" in ranked.columns
        else []
    )
    for group_name, group_frame in size_groups:
        group_slug = str(group_name)
        for metric_slug, metric, ylabel, title in figure_specs:
            filename = f"fig_{metric_slug}_{group_slug}.png"
            path = figures_dir / filename
            try:
                _plot_metric_by_size(
                    group_frame,
                    metric,
                    path,
                    ylabel=ylabel,
                    title=f"{title} — {group_name}",
                    caption=_caption(dataset, split, n_tasks, caption_note),
                )
                if path.exists():
                    figures.append(str(path))
            except Exception as exc:
                warnings.append(f"{filename}: {exc}")

    heatmap_specs = [
        (
            "heatmap_gsi",
            "gold_span_integrity_single_chunk",
            "GSI (singolo chunk): metodo × dimensione",
        ),
        (
            "heatmap_compliance",
            "size_compliance_rate",
            "Size compliance: metodo × dimensione",
        ),
    ]
    for group_name, group_frame in size_groups:
        group_slug = str(group_name)
        for metric_slug, metric, title in heatmap_specs:
            filename = f"fig_{metric_slug}_{group_slug}.png"
            path = figures_dir / filename
            try:
                _plot_heatmap(
                    group_frame,
                    metric,
                    path,
                    title=f"{title} — {group_name}",
                    caption=_caption(dataset, split, n_tasks, caption_note),
                )
                if path.exists():
                    figures.append(str(path))
            except Exception as exc:
                warnings.append(f"{filename}: {exc}")

    operational_ranked = ranked[
        ranked.get(
            "comparability_group",
            pd.Series("other", index=ranked.index),
        ) == "token_target_fixed_recursive"
    ]
    for filename, plotter in [
        ("fig_coverage_integrity_gap.png", _plot_gap_scatter),
        ("fig_latency.png", _plot_latency),
        ("fig_ranking_operational.png", _plot_rankings),
    ]:
        path = figures_dir / filename
        try:
            if not operational_ranked.empty:
                plotter(
                    operational_ranked,
                    path,
                    _caption(dataset, split, n_tasks, caption_note),
                )
                if path.exists():
                    figures.append(str(path))
        except Exception as exc:
            warnings.append(f"{filename}: {exc}")

    # Chunk-length distributions stay separated by comparability group too.
    if "comparability_group" in ranked.columns:
        for group_name, group_frame in ranked.groupby("comparability_group", sort=True):
            group_ids = set(group_frame["config"].astype(str))
            group_raw = frame[frame["config"].astype(str).isin(group_ids)]
            filename = f"fig_chunk_length_box_{group_name}.png"
            path = figures_dir / filename
            try:
                _plot_box_chunk_length(
                    group_raw,
                    path,
                    _caption(dataset, split, n_tasks, caption_note),
                )
                if path.exists():
                    figures.append(str(path))
            except Exception as exc:
                warnings.append(f"{filename}: {exc}")

    # --- Relazione -------------------------------------------------------
    relazione = _build_relazione(
        dataset=dataset,
        split=split,
        n_tasks=n_tasks,
        min_chunks=min_chunks,
        manifest=manifest,
        ranked=ranked,
        size_frame=size_frame,
        gap_frame=gap_frame,
        sensitivity_frame=sensitivity_frame,
        cohort=cohort,
        comparability_notes=comparability_notes,
        warnings=warnings,
    )
    relazione_path = report_dir / "relazione.md"
    relazione_path.write_text(relazione, encoding="utf-8")
    tables.append(str(relazione_path))

    operational_ranked = ranked[
        ranked["comparability_group"] == "token_target_fixed_recursive"
    ] if "comparability_group" in ranked.columns else ranked.iloc[0:0]
    best_by_group: Dict[str, Any] = {}
    for group_name, group in ranked.groupby("comparability_group", sort=True):
        best_by_group[str(group_name)] = {
            "best_primary_config": (
                str(group.dropna(subset=["primary_rank"]).sort_values("primary_rank").iloc[0]["config"])
                if group["primary_rank"].notna().any() else None
            ),
            "best_composite_config": (
                str(group.dropna(subset=["composite_score"]).sort_values(
                    "composite_score", ascending=False
                ).iloc[0]["config"])
                if group["composite_score"].notna().any() else None
            ),
        }
    summary = {
        "dataset": dataset,
        "split": split,
        "n_tasks": n_tasks,
        "n_configs": int(ranked["config"].nunique()),
        "ranking_scope": "within_comparability_group",
        "best_primary_config": (
            str(operational_ranked.dropna(subset=["primary_rank"]).sort_values("primary_rank").iloc[0]["config"])
            if not operational_ranked.empty and operational_ranked["primary_rank"].notna().any()
            else None
        ),
        "best_composite_config": (
            str(operational_ranked.dropna(subset=["composite_score"]).sort_values(
                "composite_score", ascending=False
            ).iloc[0]["config"])
            if not operational_ranked.empty and operational_ranked["composite_score"].notna().any()
            else None
        ),
        "best_by_comparability_group": best_by_group,
        "report_dir": str(report_dir),
        "relazione": str(relazione_path),
        "figures": figures,
        "tables": tables,
        "comparability_notes": comparability_notes,
        "warnings": warnings,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return summary


# ---------------------------------------------------------------------------
# Narrativa
# ---------------------------------------------------------------------------


def _best(
    ranked: pd.DataFrame, column: str, *, higher_is_better: bool = True
) -> Optional[Dict[str, Any]]:
    if column not in ranked.columns:
        return None
    subset = ranked.dropna(subset=[column])
    if subset.empty:
        return None
    return subset.sort_values(
        column, ascending=not higher_is_better
    ).iloc[0].to_dict()


def _worst(ranked: pd.DataFrame, column: str) -> Optional[Dict[str, Any]]:
    if column not in ranked.columns:
        return None
    subset = ranked.dropna(subset=[column])
    if subset.empty:
        return None
    return subset.sort_values(column, ascending=True).iloc[0].to_dict()


def _build_relazione(
    *,
    dataset: str,
    split: str,
    n_tasks: int,
    min_chunks: int,
    manifest: Mapping[str, Any],
    ranked: pd.DataFrame,
    size_frame: pd.DataFrame,
    gap_frame: pd.DataFrame,
    sensitivity_frame: pd.DataFrame,
    cohort: Mapping[str, Any],
    comparability_notes: Sequence[str],
    warnings: Sequence[str],
) -> str:
    operational = ranked[
        ranked.get(
            "comparability_group",
            pd.Series("other", index=ranked.index),
        ) == "token_target_fixed_recursive"
    ]
    best_primary = _best(operational, f"{PRIMARY_METRIC}__mean")
    best_composite = _best(operational, "composite_score")
    best_coverage = _best(operational, "gold_span_coverage__mean")
    least_duplication = _best(operational, "word_duplication_rate__mean", higher_is_better=False)
    fastest = None
    if "chunking_uncached_estimated_s__mean" in operational.columns:
        subset = operational.dropna(subset=["chunking_uncached_estimated_s__mean"])
        if not subset.empty:
            fastest = subset.sort_values(
                "chunking_uncached_estimated_s__mean"
            ).iloc[0].to_dict()

    n_gold = int(manifest.get("n_gold_evaluable_tasks") or 0)
    n_strict = int(manifest.get("n_strict_single_variant_evaluable_tasks") or 0)
    n_selected_tasks = int(manifest.get("n_tasks_selected") or n_tasks)
    n_variants = manifest.get("n_variants")
    source_gold = manifest.get("source_gold_evaluability") or {}
    dataset_note = (
        "TechQA contiene due varianti di annotazione per la stessa domanda: le "
        "metriche gold sono calcolate separatamente su ciascuna variante, senza "
        "unione né voto di maggioranza. Il valore di primo livello è la media "
        "delle varianti valutabili; i campi `_min`, `_max` e `_range` ne "
        "quantificano la sensibilità."
        if dataset == "techqa"
        else "CuAD collega ogni task a un contratto e a un template di domanda; "
        "il report include anche gli aggregati per contratto e per template."
    )

    lines: List[str] = []
    lines.append(f"# Studio della qualità del chunking — {dataset.upper()}\n")
    lines.append(
        f"*Split:* `{split}` · *task selezionati:* {n_selected_tasks} · "
        f"*task nel report chunking:* {n_tasks} · "
        f"*configurazioni:* {int(ranked['config'].nunique())} · "
        f"*soglia benchmark:* {min_chunks} chunk (ammissibilità, non qualità)  \n"
        f"*Generato:* {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
    )
    if source_gold:
        lines.append(
            f"*Gold annotato a livello sorgente:* "
            f"{source_gold.get('evaluable_rows', 0)}/{source_gold.get('n_rows', 0)} "
            f"record/varianti e "
            f"{source_gold.get('evaluable_tasks', 0)}/{source_gold.get('n_tasks', 0)} "
            "task canonici; "
            f"{source_gold.get('source_aligned_rows', 0)} righe hanno riferimenti "
            "allineati in modo univoco. I conteggi per configurazione nella tabella "
            "si riferiscono alla coorte comune.\n"
        )

    lines.append("## 1. Sintesi esecutiva\n")
    operational_order = operational.sort_values("primary_rank") if not operational.empty else operational
    second_operational = (
        operational_order.iloc[1].to_dict() if len(operational_order) > 1 else None
    )
    if best_primary is not None:
        lines.append(
            f"La migliore configurazione **nel gruppo fixed/recursive a target token** "
            f"è `{best_primary['config']}` "
            f"({_fmt(best_primary.get(f'{PRIMARY_METRIC}__mean'), pct=True)}). "
            f"La seconda del medesimo gruppo è "
            f"`{second_operational['config'] if second_operational else 'n.d.'}`. "
            f"La copertura gold dell'unione è "
            f"{_fmt(best_primary.get('gold_span_coverage__mean'), pct=True)}: "
            "la differenza distingue il contenuto presente nell'insieme dei chunk "
            "dal contenuto recuperabile integralmente in un singolo chunk.\n"
        )
    else:
        lines.append(
            "Non sono presenti configurazioni fixed/recursive a target token; "
            "i risultati sono quindi riportati solo nei rispettivi gruppi "
            "di comparabilità e non viene dichiarato un vincitore operativo globale.\n"
        )
    if best_composite is not None:
        lines.append(
            f"Nel gruppo fixed/recursive, il composito descrittivo completo più alto "
            f"è `{best_composite['config']}` con "
            f"{_fmt(best_composite.get('composite_score'), pct=True)}.\n"
        )
    if best_coverage is not None:
        lines.append(
            f"La copertura gold più alta nel gruppo operativo è "
            f"{_fmt(best_coverage.get('gold_span_coverage__mean'), pct=True)} "
            f"(`{best_coverage['config']}`). La minima duplicazione di parole "
            f"sorgente da overlap è "
            f"{_fmt((least_duplication or {}).get('word_duplication_rate__mean'), pct=True)} "
            f"(`{(least_duplication or {}).get('config', 'n.d.')}`). Questa misura "
            "è distinta dai chunk identici e dalla duplicazione delle evidenze gold.\n"
        )
    if fastest is not None:
        lines.append(
            f"La configurazione con il tempo stimato senza cache più basso nel gruppo "
            f"fixed/recursive è `{fastest['config']}` con "
            f"{_fmt(fastest.get('chunking_uncached_estimated_s__mean'), digits=3)} s/task.\n"
        )

    lines.append("## 2. Metodo e protocollo\n")
    lines.append(
        "Lo studio è **solo chunking**: nessun indice vettoriale, retriever o LLM. "
        "Ogni task selezionato viene segmentato secondo ciascuna configurazione; "
        "le metriche gold sono calcolate contro le annotazioni sorgente, non contro "
        "i chunk recuperati. Il report distingue coorte strutturale, varianti gold "
        "valutabili e coorte comune destinata ai successivi esperimenti di retrieval.\n\n"
        f"{dataset_note}\n\n"
        "I chunk non attraversano i confini tra documenti. Gli offset forniti "
        "direttamente dai chunker sono preferiti quando verificabili; negli altri "
        "casi la mappatura è cercata sul testo sorgente e verificata richiedendo "
        "uguaglianza a meno di whitespace. Il testo del chunk non viene riscritto "
        "con la slice sorgente. Gli span non verificabili restano nulli e sono "
        "esclusi dalle misure geometriche che richiedono offset completi.\n\n"
        "La semantica della dimensione è esplicita: `target` per fixed/recursive, "
        "`max_cap` per semantic, `leaf_target` per le foglie hierarchical e "
        "`none` per i metodi basati su frasi. `sentence` e `sentence_window` "
        "usano il segmentatore regex autonomo. `sentence_oracle` e "
        "`sentence_window_oracle` usano invece i confini di frase annotati nel "
        "dataset, ricavati dalla variante primaria ordinata per modello annotatore "
        "e sample ID: sono upper bound diagnostici, non strategie operative "
        "direttamente confrontabili. I gruppi di ranking mantengono separate "
        "queste semantiche.\n"
    )
    lines.append(
        "**Definizioni chiave.** Gold Span Coverage è la quota di parole gold "
        "uniche coperte dall'unione dei chunk; le unità gold sono parole individuate "
        "con regex Unicode, non subword del tokenizer del modello. Gold Span "
        "Integrity (singolo chunk) è la quota di frasi gold contenute integralmente "
        "in almeno un chunk. `gold_single_chunk_failure_rate = 1 - GSI` è il "
        "fallimento di preservazione nel singolo chunk. `gold_boundary_break_rate` "
        "è invece una misura geometrica distinta: quota di span gold attraversati "
        "da un confine di chunk verificato. Gold Fragmentation misura le frasi "
        "complete ricostruibili solo unendo più chunk. La soglia dei "
        f"{min_chunks} chunk è un criterio di ammissibilità della coorte retrieval, "
        "non una metrica di qualità del chunking.\n"
    )

    lines.append("## 3. Conservazione del corpus e integrità dei confini\n")
    integrity_metrics = [
        ("source_coverage", "Source Coverage", True, True),
        ("unique_source_word_coverage", "Copertura di parole sorgente uniche", True, True),
        ("sentence_boundary_preservation_rate", "Sentence Boundary Preservation", True, True),
        ("sentence_split_rate", "Sentence Split Rate", True, False),
        ("paragraph_integrity_rate", "Paragrafi interamente conservati", True, True),
        ("paragraph_split_rate", "Paragraph fragmentation", True, False),
    ]
    rows = []
    for metric, label, pct, higher in integrity_metrics:
        best = _best(operational, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct),
                _fmt(operational[f"{metric}__mean"].mean(), pct=pct),
            )
        )
    lines.append(
        _md_table(
            ["Metrica", "Configurazione migliore", "Valore", "Media configurazioni"],
            rows,
        )
    )
    invalid = _best(operational, "invalid_offset_rate__mean", higher_is_better=False)
    if invalid is not None:
        lines.append(
            f"Il tasso di offset non validi della configurazione migliore è "
            f"{_fmt(invalid.get('invalid_offset_rate__mean'), pct=True)}. "
            "Un valore non nullo segnala chunk non mappabili con certezza al "
            "testo originale: vanno letti come limite diagnostico, non come "
            "perdita di contenuto.\n"
        )

    lines.append("## 4. Qualità delle evidenze gold\n")
    gold_table_metrics = [
        ("gold_span_coverage", "GSC (unione)", True, True),
        ("gold_span_integrity_single_chunk", "GSI (singolo chunk)", True, True),
        ("gold_mean_chunks_intersecting_per_sentence", "Chunk gold intersecanti per frase", False, False),
        ("gold_boundary_break_rate", "Gold geometric boundary cuts", True, False),
        ("gold_single_chunk_failure_rate", "Gold single-chunk failure (1 − GSI)", True, False),
        ("gold_duplicate_rate", "Gold duplication", True, False),
        ("gold_alignment_success_rate", "Alignment success", True, True),
    ]
    gold_rows = []
    for metric, label, pct, higher in gold_table_metrics:
        best = _best(operational, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        gold_rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct, digits=2),
                _fmt(operational[f"{metric}__mean"].mean(), pct=pct, digits=2),
            )
        )
    lines.append(
        _md_table(
            ["Metrica gold", "Configurazione migliore", "Valore", "Media configurazioni"],
            gold_rows,
        )
    )
    lines.append(
        "Per GSI, GSC, size compliance e duplicazione il file `rankings.csv` "
        "riporta anche l'intervallo di confidenza bootstrap al 95% della media "
        "per configurazione: con pochi task la differenza tra configurazioni "
        "va letta dentro quell'incertezza, non come una graduatoria certa.\n"
    )
    if not gap_frame.empty:
        gap_frame = gap_frame.copy()
        if "method" in gap_frame.columns:
            gap_frame = gap_frame[gap_frame["method"].isin({"fixed", "recursive"})]
        gap_frame["gap"] = pd.to_numeric(
            gap_frame["coverage_minus_integrity"], errors="coerce"
        )
        top_gap = gap_frame.sort_values("gap", ascending=False).head(3)
        gap_text = "; ".join(
            f"`{row.config}` {_fmt(row.gap, pct=True)}"
            for row in top_gap.itertuples()
            if pd.notna(row.gap)
        )
        if gap_text:
            lines.append(
                "Il divario copertura−integrità è massimo per: "
                f"{gap_text}. In questi casi quasi tutto il testo gold è "
                "presente nell'unione dei chunk, ma una parte richiede più "
                "chunk per essere ricostruita: è il costo nascosto di un "
                "chunking troppo fine o troppo sovrapposto.\n"
            )

    if dataset == "techqa" and not sensitivity_frame.empty:
        top = sensitivity_frame.sort_values("mean_sensitivity_range", ascending=False).head(5)
        sens_rows = [
            (
                f"`{row.config}`",
                METRIC_LABELS.get(row.metric, row.metric),
                _fmt(row.mean_sensitivity_range, pct=True),
            )
            for row in top.itertuples()
        ]
        lines.append(
            "### Sensibilità alle varianti di annotazione (TechQA)\n\n"
            + _md_table(
                ["Configurazione", "Metrica", "Range medio tra varianti"],
                sens_rows,
            )
        )
        lines.append(
            f"Task con almeno una variante valutabile: {n_gold}. Task valutabili "
            f"nel protocollo a variante singola: {n_strict}."
            + (
                " La differenza è attesa: il protocollo stretto scarta i task "
                "con annotazioni conflittuali, mentre lo studio per variante li "
                "mantiene e ne misura la sensibilità."
                if n_strict != n_gold
                else ""
            )
            + "\n"
        )

    lines.append("## 5. Overlap, ridondanza e dimensione\n")
    overlap_metrics = [
        ("word_duplication_rate", "Source-word Duplication Rate", True, False),
        ("average_overlap_words", "Average Overlap (source words)", False, False),
        ("overlap_ratio", "Overlap Ratio", True, False),
        ("size_compliance_rate", "Size Compliance", True, True),
    ]
    overlap_rows = []
    for metric, label, pct, higher in overlap_metrics:
        best = _best(operational, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        overlap_rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct, digits=2),
                _fmt(operational[f"{metric}__mean"].mean(), pct=pct, digits=2),
            )
        )
    lines.append(
        _md_table(
            ["Metrica", "Configurazione migliore", "Valore", "Media configurazioni"],
            overlap_rows,
        )
    )
    lines.append(
        "`chunk_overlap` è un obiettivo nominale per fixed/recursive: l'overlap "
        "effettivo misurato (`overlap_ratio`) può essere inferiore, perché uno "
        "splitter che rispetta i confini di frase o paragrafo non ripete "
        "esattamente il numero di token richiesto.\n"
    )
    lines.append(
        "**Tre misure di duplicazione, da non confondere.** "
        "`word_duplication_rate` misura le parole sorgente ripetute dall'overlap tra chunk "
        "adiacenti; `duplicate_content_rate` misura chunk identici; "
        "`gold_duplicate_rate` misura frasi gold coperte da più chunk. Una "
        "duplicazione da overlap bassa non implica che le evidenze gold non siano "
        "ripetute.\n"
    )
    if not size_frame.empty:
        size_rows = [
            (
                getattr(row, "size_semantics", "n.d."),
                _fmt_int(row.chunk_size),
                _fmt(row.gold_span_integrity_single_chunk, pct=True),
                _fmt(row.gold_span_coverage, pct=True),
                _fmt(row.word_duplication_rate, pct=True),
                _fmt(row.size_compliance_rate, pct=True),
            )
            for row in size_frame.itertuples()
        ]
        lines.append(
            "### Effetto della dimensione (per semantica, media tra metodi)\n\n"
            + _md_table(
                [
                    "Semantica size",
                    "Size",
                    "GSI singolo chunk",
                    "GSC unione",
                    "Source-word duplication",
                    "Compliance",
                ],
                size_rows,
            )
        )

    lines.append("## 6. Prestazioni\n")
    perf_metrics = [
        ("chunking_uncached_estimated_s", "Tempo stimato senza cache (s/task)", False, False),
        ("chunking_uncached_estimated_throughput_tokens_per_s", "Throughput stimato senza cache (token/s)", False, True),
        ("chunking_uncached_estimated_chunks_per_s", "Chunk/s stimati senza cache", False, True),
        ("peak_ram_mb", "Picco RAM (MB)", False, False),
    ]
    perf_rows = []
    for metric, label, pct, higher in perf_metrics:
        best = _best(operational, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        perf_rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct, digits=2),
            )
        )
    if perf_rows:
        lines.append(_md_table(["Metrica", "Configurazione migliore", "Valore"], perf_rows))
    runtime = manifest.get("config_runtime") or {}
    peaks = [
        value.get("peak_ram_mb")
        for value in runtime.values()
        if isinstance(value, Mapping) and _safe_float(value.get("peak_ram_mb")) is not None
    ]
    if peaks:
        lines.append(
            f"Il picco di RAM osservato durante lo studio è "
            f"{_fmt(max(peaks), digits=1)} MB (campionamento periodico del "
            "processo). La latenza include, per il chunking semantico, il costo "
            "degli embedding necessari a trovare i confini.\n"
        )

    lines.append("## 7. Ranking\n")
    lines.append(
        "I rank primario e composito sono calcolati **all'interno del gruppo di comparabilità**. "
        "Il ranking primario ordina per GSI (singolo chunk) e usa, in caso di "
        "parità, copertura, integrità dei confini e duplicazione. Il ranking "
        "composito è una sintesi descrittiva con pesi espliciti: "
        + ", ".join(
            f"{METRIC_LABELS.get(metric, metric)} {weight:.0%}"
            for metric, weight, _ in COMPOSITE_WEIGHTS
        )
        + ". Il composito usa pesi prefissati e `composite_weight_coverage` "
        "dichiara quanta parte del peso è realmente disponibile. Le percentuali "
        "sono normalizzate su limiti teorici fissi [0,1], indipendenti dai "
        "metodi presenti nella run. Il composito è disponibile solo quando "
        "tutti i componenti sono calcolabili: le metriche mancanti non vengono "
        "trasformate in zero o compensate con pesi rinormalizzati. Non è un "
        "test di significatività: serve a ordinare, non a certificare differenze.\n"
    )
    rank_rows = []
    for _, row in ranked.iterrows():
        semantics = row.get("size_semantics")
        if semantics is None or pd.isna(semantics):
            semantics = _size_semantics(row.get("method"))
        primary_rank = (
            _fmt_int(row.get("primary_rank"))
            if _safe_float(row.get("primary_rank")) is not None
            else "n.d."
        )
        composite_rank = (
            _fmt_int(row.get("composite_rank"))
            if _safe_float(row.get("composite_rank")) is not None
            else "n.d."
        )
        rank_rows.append(
            (
                primary_rank,
                composite_rank,
                str(row.get("comparability_group") or "other"),
                f"`{row['config']}`",
                str(semantics),
                _fmt(row.get(f"{PRIMARY_METRIC}__mean"), pct=True),
                _fmt(row.get("gold_span_coverage__mean"), pct=True),
                _fmt(row.get("composite_score"), pct=True),
                _fmt(row.get("composite_weight_coverage"), pct=True),
                _fmt_int(row.get("n_gold_evaluable_tasks")),
            )
        )
    lines.append(
        _md_table(
            [
                "Rank primario (gruppo)",
                "Rank composito (gruppo)",
                "Gruppo comparabile",
                "Configurazione",
                "Semantica size",
                "GSI singolo",
                "GSC unione",
                "Composito",
                "Copertura pesi",
                "Task gold",
            ],
            rank_rows,
        )
    )
    if comparability_notes:
        lines.append("### Confrontabilità tra metodi\n")
        lines.append(
            "\n".join(f"- {note}" for note in comparability_notes) + "\n"
        )

    lines.append(f"## 8. Coorte e soglia dei {min_chunks} chunk\n")
    above = cohort.get("above_threshold_by_config") or {}
    if above:
        cohort_rows = [
            (
                f"`{config}`",
                _fmt_int(data.get("n_tasks_total")),
                _fmt_int(data.get("n_tasks_at_or_above_min_chunks")),
                _fmt_int(data.get("n_tasks_below_min_chunks")),
            )
            for config, data in above.items()
        ]
        lines.append(
            _md_table(
                ["Configurazione", "Task totali", f"≥ {min_chunks} chunk", f"< {min_chunks} chunk"],
                cohort_rows,
            )
        )
    common = cohort.get("common_cohort") or {}
    lines.append(
        f"Coorte comune (intersezione dei task valutabili che superano la soglia "
        f"in tutte le configurazioni): **{_fmt_int(common.get('common_cohort_size'))} task**. "
        "Questa soglia è un criterio di ammissibilità del benchmark: **non** "
        "misura la qualità del chunking e non deve essere usata per scegliere il "
        "chunker. Serve a garantire che il confronto di retrieval avvenga su task "
        "con abbastanza chunk da rendere significativo il ranking.\n"
    )

    if dataset == "cuad":
        lines.append("## 9. CuAD: contratti e template\n")
        lines.append(
            "Oltre alle osservazioni per task, il report salva gli aggregati per "
            "`contract_id` e `question_template_id` (`per_contract.csv`, "
            "`per_template.csv`). Ogni task CuAD appartiene a un contratto e a un "
            "template; l'aggregazione per gruppo evita che i contratti con più "
            "domande dominino il ranking. Il contratto non viene mai spezzato in "
            "un chunk che attraversa il confine documentale.\n"
        )

    limits_section = 10 if dataset == "cuad" else 9
    conclusion_section = limits_section + 1
    lines.append(f"## {limits_section}. Limiti e avvertenze\n")
    lines.append(
        "- Le metriche gold dipendono dalla qualità e dalla copertura delle "
        "annotazioni originali; i task non valutabili sono esclusi dai "
        "denominatori gold, non trattati come zero.\n"
        "- Il chunking semantico usa un modello di embedding per trovare i "
        "confini: il suo costo è incluso nella latenza e non è confrontabile "
        "alla pari con i metodi puramente lessicali sul piano computazionale.\n"
        "- I punteggi compositi sono descrittivi e dipendono dai pesi scelti; "
        "il ranking primario e le tabelle per metrica restano la lettura "
        "principale.\n"
        "- Gli offset sono verificati confrontando la slice del sorgente con il "
        "testo del chunk a meno di whitespace; quando un chunker perde uno spazio "
        "alla giunzione dell'overlap lo span viene ricostruito con ancoraggio "
        "testa/coda e marcato `anchored`, altrimenti resta nullo ed escluso. La "
        "verifica non riscrive il testo del chunk.\n"
        "- Le metriche semantiche basate su embedding (coerenza interna e gap "
        "positivo/non-gold) sono **opzionali** e non vengono calcolate in questa "
        "esecuzione: richiederebbero un passaggio di embedding per ogni chunk di "
        "ogni configurazione, con un costo non comparabile a quello dei metodi "
        "lessicali. La latenza del chunking semantico include comunque il costo "
        "degli embedding usati per trovare i confini.\n"
    )
    if warnings:
        lines.append(
            "**Avvertenze di generazione:** " + "; ".join(warnings) + "\n"
        )

    lines.append(f"## {conclusion_section}. Conclusione\n")
    if best_primary is not None:
        lines.append(
            f"Se la priorità è rendere le evidenze gold disponibili **in un solo "
            f"chunk**, la scelta è `{best_primary['config']}` "
            f"(GSI {_fmt(best_primary.get(f'{PRIMARY_METRIC}__mean'), pct=True)}). "
            f"Se la priorità è non perdere nulla nell'unione dei chunk, "
            f"`{best_coverage['config'] if best_coverage else best_primary['config']}` "
            f"raggiunge GSC "
            f"{_fmt((best_coverage or best_primary).get('gold_span_coverage__mean'), pct=True)}. "
            "Le due risposte possono coincidere solo quando il chunking è abbastanza "
            "grosso da contenere le frasi gold senza spezzarle, ma abbastanza fine "
            "da non gonfiare la ridondanza: è il compromesso che questo studio "
            "misura, configurazione per configurazione.\n"
        )
    else:
        lines.append(
            "Con le metriche disponibili, la scelta va fatta guardando insieme "
            "conservazione del testo, confini di frase e ridondanza; il ranking "
            "composito fornisce solo un ordinamento descrittivo.\n"
        )
    lines.append(
        "\n> **Nota metodologica.** Gold Span Coverage e Gold Span Integrity non "
        "misurano la stessa cosa. La prima verifica se il contenuto è presente "
        "nell'unione dei chunk; la seconda se è presente integralmente in almeno "
        "un singolo chunk. Un chunker che conserva tutto il testo può avere GSC "
        "prossima al 100% e GSI bassa: per questo il report riporta sempre entrambe.\n"
    )

    # Il punto che distingue una lettura superficiale da una lettura corretta.
    insight = None
    if not gap_frame.empty:
        if "method" in gap_frame.columns:
            gap_frame = gap_frame[gap_frame["method"].isin({"fixed", "recursive"})]
        gap_sorted = gap_frame.dropna(subset=["coverage_minus_integrity"]).sort_values(
            "coverage_minus_integrity", ascending=False
        )
        if not gap_sorted.empty:
            insight = gap_sorted.iloc[0].to_dict()
    if insight is not None:
        lines.append(
            "> **Il punto da 30 e lode.** La configurazione "
            f"`{insight['config']}` ha GSC "
            f"{_fmt(insight.get('gold_span_coverage'), pct=True)} ma GSI "
            f"{_fmt(insight.get('gold_span_integrity_single_chunk'), pct=True)}: "
            f"un divario di {_fmt(insight.get('coverage_minus_integrity'), pct=True)}. "
            "Detto altrimenti, quasi tutto il testo gold è presente da qualche "
            "parte nell'unione dei chunk, ma una parte richiede più chunk per "
            "essere ricostruita. Un report che mostrasse solo la copertura "
            "concluderebbe «nessuna perdita»; il dato di integrità smentisce "
            "quella conclusione e obbliga a scegliere il chunking in funzione di "
            "ciò che il retriever può effettivamente restituire in un solo "
            "passaggio.\n"
        )
    return "\n".join(lines)
