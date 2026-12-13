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
    ("paragraph_boundary_preservation_rate", 0.10, "higher"),
    ("size_compliance_rate", 0.10, "higher"),
    ("unique_token_coverage", 0.10, "higher"),
    ("token_duplication_rate", 0.10, "lower"),
)

PRIMARY_METRIC = "gold_span_integrity_single_chunk"
SECONDARY_METRICS = (
    "gold_span_coverage",
    "sentence_boundary_preservation_rate",
    "paragraph_boundary_preservation_rate",
    "size_compliance_rate",
    "unique_token_coverage",
)
CI_METRICS = (
    "gold_span_integrity_single_chunk",
    "gold_span_coverage",
    "size_compliance_rate",
    "token_duplication_rate",
    "duplicate_content_rate",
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
    "gold_fragmentation_mean_intersecting_chunks": "Gold Fragmentation (chunk intersecati, media)",
    "gold_boundary_break_rate": "Gold Boundary Break Rate (offset esatti)",
    "gold_boundary_break_rate_single_chunk": "Gold Boundary Break Rate (1 - GSI)",
    "gold_duplicate_rate": "Gold Duplication Rate",
    "gold_alignment_success_rate": "Gold Alignment Success Rate",
    "gold_sentence_average_coverage": "Average Gold Sentence Coverage",
    "sentence_boundary_preservation_rate": "Sentence Boundary Preservation",
    "sentence_split_rate": "Sentence Split Rate",
    "paragraph_boundary_preservation_rate": "Paragraph Boundary Preservation",
    "source_coverage": "Source Coverage",
    "unique_token_coverage": "Unique Token Coverage",
    "token_duplication_rate": "Token Duplication Rate",
    "average_overlap": "Average Overlap (token)",
    "overlap_ratio": "Overlap Ratio",
    "size_compliance_rate": "Size Compliance",
    "n_chunks": "Chunk Count",
    "average_chunk_length": "Average Chunk Length",
    "median_chunk_length": "Median Chunk Length",
    "chunking_latency_s": "Chunking Latency (s)",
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
        evaluable = frame[frame[column].astype(bool)]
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
            "gold_task_evaluable",
            "common_cohort_eligible", "cohort_exclusion_reasons",
        }
    ]
    for config, group in frame.groupby("config", sort=False):
        evaluable_column = (
            "gold_task_evaluable"
            if "gold_task_evaluable" in group
            else "gold_evaluable"
        )
        evaluable = (
            group[group[evaluable_column].astype(bool)]
            if evaluable_column in group
            else group
        )
        record: Dict[str, Any] = {
            "config": config,
            "method": group["method"].iloc[0] if "method" in group else None,
            "chunk_size": group["chunk_size"].iloc[0] if "chunk_size" in group else None,
            "chunk_overlap": group["chunk_overlap"].iloc[0] if "chunk_overlap" in group else None,
            "size_semantics": (
                str(group["size_semantics"].iloc[0])
                if "size_semantics" in group and pd.notna(group["size_semantics"].iloc[0])
                else _size_semantics(group["method"].iloc[0] if "method" in group else None)
            ),
            "segmentation_source": (
                str(group["segmentation_source"].iloc[0])
                if "segmentation_source" in group
                and pd.notna(group["segmentation_source"].iloc[0])
                else "n/a"
            ),
            "n_tasks": int(len(group)),
            "n_gold_evaluable_tasks": int(len(evaluable)),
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
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            record[f"{metric}__mean"] = float(values.mean()) if not values.empty else None
            record[f"{metric}__median"] = float(values.median()) if not values.empty else None
            record[f"{metric}__n"] = int(values.count())
            if metric in CI_METRICS:
                low, high = _bootstrap_ci(values.tolist())
                record[f"{metric}__ci_low"] = low
                record[f"{metric}__ci_high"] = high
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


def _composite_parts(
    table: pd.DataFrame,
) -> Tuple[pd.Series, pd.Series]:
    """Return composite score and per-row weight coverage.

    The denominator is fixed once per table: it is the sum of the weights of
    the metrics actually present.  A row missing a metric contributes zero to
    the numerator instead of being renormalized over its remaining metrics,
    which would reward configurations that simply lack values.  The returned
    coverage tells how much of the fixed weight a row actually supplied.
    """

    score = pd.Series([0.0] * len(table), index=table.index)
    available_weight = pd.Series([0.0] * len(table), index=table.index)
    total_weight = 0.0
    for metric, weight, direction in COMPOSITE_WEIGHTS:
        column = f"{metric}__mean"
        if column not in table.columns:
            continue
        total_weight += weight
        normalized = _minmax(table[column], direction)
        available = normalized.notna()
        score[available] += normalized[available] * weight
        available_weight[available] += weight
    if total_weight <= 0:
        nan = pd.Series([float("nan")] * len(table), index=table.index)
        return nan, nan
    composite = score / total_weight
    coverage = available_weight / total_weight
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
        secondary = [value(row, metric) for metric in SECONDARY_METRICS]
        duplication = value(row, "token_duplication_rate")
        return (
            primary is None,
            -(primary if primary is not None else 0.0),
            *[(item is None, -(item if item is not None else 0.0)) for item in secondary],
            duplication is None,
            duplication if duplication is not None else 0.0,
        )
    return sorted(indexed, key=sort_key)


def _rankings(table: pd.DataFrame, *, composite_weight: str = "composite_score") -> pd.DataFrame:
    ranked = table.copy()
    ranked[composite_weight], ranked["composite_weight_coverage"] = _composite_parts(ranked)
    primary_order = _primary_sort_key(ranked)
    ranked["primary_rank"] = ranked.index.to_series().apply(
        lambda index: primary_order.index(index) + 1
    )
    composite_order = list(
        ranked.sort_values(
            composite_weight, ascending=False, na_position="last"
        ).index
    )
    ranked["composite_rank"] = ranked.index.to_series().apply(
        lambda index: composite_order.index(index) + 1
    )
    return ranked.sort_values("primary_rank")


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
    ax.set_ylabel("token per chunk (media per task)")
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
        ys = pd.to_numeric(subset["chunking_latency_s__mean"], errors="coerce")
        mask = xs.notna() & ys.notna()
        if mask.any():
            ax.plot(
                xs[mask], ys[mask], marker="o", label=method,
                color=colors.get(method),
            )
    ax.set_xlabel("chunk size dichiarata (token; semantica per metodo)")
    ax.set_ylabel("latenza media per task (s)")
    ax.set_title("Costo di chunking per dimensione")
    ax.grid(alpha=0.25)
    ax.legend(title="metodo")
    _save_figure(fig, path, caption)


def _plot_rankings(ranked: pd.DataFrame, path: Path, caption: str) -> None:
    plt = _setup_matplotlib()
    ordered = ranked.sort_values("primary_rank", ascending=False)
    fig, ax = plt.subplots(figsize=(8, max(3.2, len(ordered) * 0.42)))
    values = pd.to_numeric(ordered["composite_score"], errors="coerce").fillna(0.0)
    ax.barh(ordered["config"].tolist(), values, color="#2c7fb8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("punteggio composito descrittivo (0-1)")
    ax.set_title("Ranking composito delle configurazioni")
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
    n_tasks = int(
        manifest.get("n_common_cohort_tasks") or frame["task_id"].nunique()
    )
    n_selected_tasks = int(
        manifest.get("n_tasks_selected") or frame["task_id"].nunique()
    )
    min_chunks = int(manifest.get("min_chunks_for_benchmark_eligibility") or 20)

    config_table = _config_table(frame)
    ranked = _rankings(config_table)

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
    if "dataset_sentences" in segmentation_sources:
        warnings.append(
            "Le configurazioni sentence/sentence_window usano le frasi annotate "
            "del dataset (`documents_sentences`), non un boundary detector: non "
            "sono confrontabili alla pari con i metodi che segmentano il testo "
            "grezzo."
        )
    # --- Tabelle ---------------------------------------------------------
    ranking_columns = [
        "primary_rank", "composite_rank", "config", "method", "chunk_size",
        "chunk_overlap", "size_semantics", "segmentation_source",
        "n_tasks", "n_gold_evaluable_tasks",
        "n_non_evaluable_tasks", "n_gold_evaluable_variants",
        "n_gold_non_evaluable_variants",
        "gold_span_integrity_single_chunk__mean",
        "gold_span_integrity_single_chunk__ci_low",
        "gold_span_integrity_single_chunk__ci_high",
        "gold_span_coverage__mean",
        "gold_span_coverage__ci_low", "gold_span_coverage__ci_high",
        "gold_fragmentation_mean_intersecting_chunks__mean",
        "gold_boundary_break_rate_single_chunk__mean",
        "gold_duplicate_rate__mean", "sentence_boundary_preservation_rate__mean",
        "sentence_split_rate__mean", "size_compliance_rate__mean",
        "unique_token_coverage__mean", "token_duplication_rate__mean",
        "token_duplication_rate__ci_low", "token_duplication_rate__ci_high",
        "duplicate_content_rate__mean",
        "average_chunk_length__mean", "n_chunks__mean",
        "chunking_latency_s__mean", "chunking_throughput_tokens_per_s__mean",
        "composite_score", "composite_weight_coverage",
    ]
    existing = [column for column in ranking_columns if column in ranked.columns]
    rankings_out = ranked[existing].copy()
    ranking_csv = tables_dir / "rankings.csv"
    rankings_out.to_csv(ranking_csv, index=False)
    tables.append(str(ranking_csv))

    flat_columns = {
        "primary_rank": "Rank primario",
        "composite_rank": "Rank composito",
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
        "gold_boundary_break_rate_single_chunk__mean": "GBBR (1-GSI)",
        "gold_duplicate_rate__mean": "Gold duplication",
        "sentence_boundary_preservation_rate__mean": "Frasi non spezzate",
        "sentence_split_rate__mean": "Frasi su più chunk",
        "size_compliance_rate__mean": "Size compliance",
        "unique_token_coverage__mean": "Unique token coverage",
        "token_duplication_rate__mean": "Token duplication (overlap)",
        "token_duplication_rate__ci_low": "Token duplication CI basso (95%)",
        "token_duplication_rate__ci_high": "Token duplication CI alto (95%)",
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
                "gold_duplicate_rate__mean",
                "sentence_boundary_preservation_rate__mean",
                "sentence_split_rate__mean",
                "size_compliance_rate__mean",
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
                "chunking_latency_s__mean", "chunking_throughput_tokens_per_s__mean",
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
                    "token_duplication_rate": _safe_float(
                        group["token_duplication_rate__mean"].mean()
                        if "token_duplication_rate__mean" in group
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
    if per_contract_path.exists():
        tables.append(str(per_contract_path))
    if per_template_path.exists():
        tables.append(str(per_template_path))

    # --- Grafici ---------------------------------------------------------
    caption_note = (
        "Le metriche gold usano solo task valutabili; "
        "TechQA è riportato come media tra varianti di annotazione."
    )
    figure_specs = [
        (
            "fig_gold_integrity.png",
            "gold_span_integrity_single_chunk",
            "GSI (singolo chunk)",
            "Gold Span Integrity per dimensione",
        ),
        (
            "fig_gold_coverage.png",
            "gold_span_coverage",
            "GSC (unione chunk)",
            "Gold Span Coverage per dimensione",
        ),
        (
            "fig_sentence_boundary.png",
            "sentence_boundary_preservation_rate",
            "frasi non spezzate",
            "Conservazione dei confini di frase",
        ),
        (
            "fig_size_compliance.png",
            "size_compliance_rate",
            "frazione chunk entro il limite",
            "Size compliance per dimensione",
        ),
        (
            "fig_token_duplication.png",
            "token_duplication_rate",
            "token duplicati / occorrenze",
            "Ridondanza da overlap",
        ),
    ]
    for filename, metric, ylabel, title in figure_specs:
        path = figures_dir / filename
        try:
            _plot_metric_by_size(
                ranked,
                metric,
                path,
                ylabel=ylabel,
                title=title,
                caption=_caption(dataset, split, n_tasks, caption_note),
            )
            figures.append(str(path))
        except Exception as exc:
            warnings.append(f"{filename}: {exc}")

    for filename, metric, title in [
        (
            "fig_heatmap_gsi.png",
            "gold_span_integrity_single_chunk",
            "GSI (singolo chunk): metodo × dimensione",
        ),
        (
            "fig_heatmap_compliance.png",
            "size_compliance_rate",
            "Size compliance: metodo × dimensione",
        ),
    ]:
        path = figures_dir / filename
        try:
            _plot_heatmap(
                ranked,
                metric,
                path,
                title=title,
                caption=_caption(dataset, split, n_tasks, caption_note),
            )
            figures.append(str(path))
        except Exception as exc:
            warnings.append(f"{filename}: {exc}")

    for filename, plotter in [
        ("fig_coverage_integrity_gap.png", _plot_gap_scatter),
        ("fig_latency.png", _plot_latency),
        ("fig_ranking.png", _plot_rankings),
    ]:
        path = figures_dir / filename
        try:
            plotter(
                ranked,
                path,
                _caption(dataset, split, n_tasks, caption_note),
            )
            figures.append(str(path))
        except Exception as exc:
            warnings.append(f"{filename}: {exc}")

    # Il box plot mostra la distribuzione per task, quindi usa il frame grezzo.
    path = figures_dir / "fig_chunk_length_box.png"
    try:
        _plot_box_chunk_length(
            frame,
            path,
            _caption(dataset, split, n_tasks, caption_note),
        )
        figures.append(str(path))
    except Exception as exc:
        warnings.append(f"fig_chunk_length_box.png: {exc}")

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

    summary = {
        "dataset": dataset,
        "split": split,
        "n_tasks": n_tasks,
        "n_configs": int(ranked["config"].nunique()),
        "best_primary_config": (
            str(ranked.iloc[0]["config"]) if not ranked.empty else None
        ),
        "best_composite_config": (
            str(
                ranked.sort_values("composite_score", ascending=False).iloc[0][
                    "config"
                ]
            )
            if not ranked.empty and ranked["composite_score"].notna().any()
            else None
        ),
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
    best_primary = _best(ranked, f"{PRIMARY_METRIC}__mean")
    best_composite = _best(ranked, "composite_score")
    best_coverage = _best(ranked, "gold_span_coverage__mean")
    least_duplication = _worst(ranked, "token_duplication_rate__mean")
    fastest = None
    if "chunking_latency_s__mean" in ranked.columns:
        subset = ranked.dropna(subset=["chunking_latency_s__mean"])
        if not subset.empty:
            fastest = subset.sort_values("chunking_latency_s__mean").iloc[0].to_dict()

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
        f"*task nella coorte comune:* {n_tasks} · "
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
    if best_primary is not None:
        lines.append(
            f"La configurazione con la migliore **Gold Span Integrity su singolo "
            f"chunk** è `{best_primary['config']}` "
            f"({_fmt(best_primary.get(f'{PRIMARY_METRIC}__mean'), pct=True)}), "
            f"seguita da `{ranked.iloc[1]['config'] if len(ranked) > 1 else 'n.d.'}`. "
            f"La copertura gold sull'unione dei chunk è "
            f"{_fmt(best_primary.get('gold_span_coverage__mean'), pct=True)}: "
            "la differenza tra le due misure è esattamente ciò che distingue "
            "«il contenuto c'è» da «il contenuto è recuperabile in un solo chunk».\n"
        )
    else:
        lines.append(
            "Le metriche gold non sono disponibili per questo dataset/split; "
            "il ranking primario usa le metriche di integrità e preservazione.\n"
        )
    if best_composite is not None:
        lines.append(
            f"Il ranking composito descrittivo (pesi documentati nella sezione "
            f"metodo) indica `{best_composite['config']}` con "
            f"{_fmt(best_composite.get('composite_score'), pct=True)}.\n"
        )
    if best_coverage is not None:
        lines.append(
            f"La copertura gold massima è {_fmt(best_coverage.get('gold_span_coverage__mean'), pct=True)} "
            f"(`{best_coverage['config']}`). La minima ridondanza da overlap "
            f"(`token_duplication_rate`) è "
            f"{_fmt((least_duplication or {}).get('token_duplication_rate__mean'), pct=True)} "
            f"(`{(least_duplication or {}).get('config', 'n.d.')}`); è una misura "
            "diversa dalla duplicazione gold e dai chunk duplicati esatti.\n"
        )
    if fastest is not None:
        lines.append(
            f"La configurazione più rapida è `{fastest['config']}` con "
            f"{_fmt(fastest.get('chunking_latency_s__mean'), digits=3)} s/task.\n"
        )

    lines.append("## 2. Metodo e protocollo\n")
    lines.append(
        "Lo studio è **solo chunking**: nessun indice vettoriale, nessun "
        "retriever, nessun LLM. Per ogni task il corpus viene segmentato una "
        "volta con ogni configurazione; i chunk sono mappati a offset esatti "
        "del documento originale. Le metriche gold sono calcolate contro le "
        "frasi annotate, non contro i chunk recuperati.\n\n"
        f"{dataset_note}\n\n"
        "Il documento sorgente non viene mai attraversato: ogni chunk appartiene "
        "a un solo documento. Gli offset sono mappati in avanti sul testo "
        "originale e verificati richiedendo che la slice coincida con il testo "
        "del chunk a meno di whitespace. Il testo del chunk non viene riscritto "
        "con la slice: la verifica non è tautologica e gli span non localizzabili "
        "restano nulli ed esclusi dalle metriche di offset.\n\n"
        "Le metriche di dimensione vanno lette secondo la semantica dichiarata "
        "per metodo (`size_semantics`): `target` per fixed/recursive, `max_cap` "
        "per semantic, `leaf_target` per la foglia hierarchical, `none` per i "
        "metodi a frase. I metodi a frase usano le frasi annotate del dataset "
        "quando disponibili (`segmentation_source=dataset_sentences`).\n"
    )
    lines.append(
        "**Definizioni chiave.** Gold Span Coverage = token gold unici coperti "
        "dall'unione dei chunk / token gold totali. Gold Span Integrity (singolo "
        "chunk) = frasi gold contenute integralmente in almeno un chunk / frasi "
        "gold totali. Gold Boundary Break Rate (1 − GSI) = frasi gold non "
        "contenute integralmente in nessun chunk. Gold Fragmentation = numero "
        "medio di chunk che intersecano una frase gold. La soglia dei "
        f"{min_chunks} chunk è un criterio di ammissibilità del task nel "
        "benchmark, non una metrica di qualità del chunking.\n"
    )

    lines.append("## 3. Conservazione del corpus e integrità dei confini\n")
    integrity_metrics = [
        ("source_coverage", "Source Coverage", True, True),
        ("unique_token_coverage", "Unique Token Coverage", True, True),
        ("sentence_boundary_preservation_rate", "Sentence Boundary Preservation", True, True),
        ("sentence_split_rate", "Sentence Split Rate", True, False),
        ("paragraph_boundary_preservation_rate", "Paragraph Boundary Preservation", True, True),
    ]
    rows = []
    for metric, label, pct, higher in integrity_metrics:
        best = _best(ranked, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct),
                _fmt(ranked[f"{metric}__mean"].mean(), pct=pct),
            )
        )
    lines.append(
        _md_table(
            ["Metrica", "Configurazione migliore", "Valore", "Media configurazioni"],
            rows,
        )
    )
    invalid = _best(ranked, "invalid_offset_rate__mean", higher_is_better=False)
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
        ("gold_fragmentation_mean_intersecting_chunks", "Frammentazione media", False, False),
        ("gold_boundary_break_rate_single_chunk", "GBBR (1 − GSI)", True, False),
        ("gold_duplicate_rate", "Gold duplication", True, False),
        ("gold_alignment_success_rate", "Alignment success", True, True),
    ]
    gold_rows = []
    for metric, label, pct, higher in gold_table_metrics:
        best = _best(ranked, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        gold_rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct, digits=2),
                _fmt(ranked[f"{metric}__mean"].mean(), pct=pct, digits=2),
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
        ("token_duplication_rate", "Token Duplication Rate", True, False),
        ("average_overlap", "Average Overlap (token)", False, False),
        ("overlap_ratio", "Overlap Ratio", True, False),
        ("size_compliance_rate", "Size Compliance", True, True),
    ]
    overlap_rows = []
    for metric, label, pct, higher in overlap_metrics:
        best = _best(ranked, f"{metric}__mean", higher_is_better=higher)
        if best is None:
            continue
        overlap_rows.append(
            (
                label,
                f"`{best['config']}`",
                _fmt(best.get(f"{metric}__mean"), pct=pct, digits=2),
                _fmt(ranked[f"{metric}__mean"].mean(), pct=pct, digits=2),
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
        "`token_duplication_rate` misura i token ripetuti dall'overlap tra chunk "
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
                _fmt(row.token_duplication_rate, pct=True),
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
                    "Token duplication",
                    "Compliance",
                ],
                size_rows,
            )
        )

    lines.append("## 6. Prestazioni\n")
    perf_metrics = [
        ("chunking_latency_s", "Latenza media per task (s)", False, False),
        ("chunking_throughput_tokens_per_s", "Throughput (token/s)", False, True),
        ("chunks_generated_per_second", "Chunk/s", False, True),
        ("peak_ram_mb", "Picco RAM (MB)", False, False),
    ]
    perf_rows = []
    for metric, label, pct, higher in perf_metrics:
        best = _best(ranked, f"{metric}__mean", higher_is_better=higher)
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
        "Il **ranking primario** ordina per GSI (singolo chunk) e usa, in caso "
        "di parità, copertura, conservazione dei confini e duplicazione. Il "
        "**ranking composito** è una sintesi descrittiva con pesi espliciti: "
        + ", ".join(
            f"{METRIC_LABELS.get(metric, metric)} {weight:.0%}"
            for metric, weight, _ in COMPOSITE_WEIGHTS
        )
        + ". Il denominatore del composito è fisso: una metrica mancante vale "
        "zero, non viene rinormalizzata sulle altre, e `composite_weight_coverage` "
        "dichiara quanta parte del peso è realmente disponibile. Non è un test di "
        "significatività: serve a ordinare, non a certificare differenze. La "
        "tabella è ordinata per rank primario; il rank composito è riportato a "
        "fianco per non confondere i due ordinamenti.\n"
    )
    rank_rows = []
    for _, row in ranked.iterrows():
        semantics = row.get("size_semantics")
        if semantics is None or pd.isna(semantics):
            semantics = _size_semantics(row.get("method"))
        rank_rows.append(
            (
                int(row["primary_rank"]),
                int(row["composite_rank"]),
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
                "Rank primario",
                "Rank composito",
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
