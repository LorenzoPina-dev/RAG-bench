"""Test del report di chunking su dati sintetici."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ragbench.experiments.chunking_report import (
    _best,
    _normalize_fixed_range,
    _primary_sort_key,
    _rankings,
    _holm_adjust,
    _paired_comparison_table,
    _pareto_frontier_table,
    genera_report_chunking,
)


def _row(
    config: str,
    method: str,
    size: int,
    overlap: int,
    task_id: str,
    *,
    gsi: float,
    gsc: float,
    duplication: float,
    compliance: float,
    latency: float,
    evaluable: bool = True,
):
    return {
        "dataset": "techqa",
        "split": "validation",
        "config": config,
        "method": method,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "task_id": task_id,
        "config_hash": f"hash-{config}",
        "gold_evaluable": evaluable,
        "gold_task_evaluable": evaluable,
        "gold_consensus_evaluable": False,
        "n_documents": 2,
        "n_variants": 2,
        "gold_conflict": True,
        "contract_id": None,
        "question_template_id": None,
        "n_chunks": max(1, int(1000 / size)),
        "average_chunk_length": float(size) * 0.8,
        "median_chunk_length": float(size) * 0.75,
        "size_compliance_rate": compliance,
        "token_duplication_rate": duplication,
        "word_duplication_rate": duplication,
        "unique_token_coverage": 1.0,
        "unique_source_word_coverage": 1.0,
        "offset_measurement_complete": True,
        "offset_measurement_scope": "all_chunks",
        "source_coverage": 1.0,
        "average_overlap": duplication * size,
        "overlap_ratio": duplication,
        "sentence_boundary_preservation_rate": 0.7,
        "sentence_split_rate": 0.3,
        "paragraph_boundary_preservation_rate": 0.6,
        "paragraph_integrity_rate": 0.6,
        "paragraph_split_rate": 0.4,
        "invalid_offset_rate": 0.0,
        "offset_aligned_chunk_fraction": 1.0,
        "gold_span_coverage": gsc,
        "gold_span_integrity": gsc,
        "gold_span_integrity_single_chunk": gsi,
        "gold_duplicate_rate": duplication / 2,
        "gold_fragmentation_mean_intersecting_chunks": 1.0 + duplication,
        "gold_boundary_break_rate_single_chunk": 1.0 - gsi,
        "gold_alignment_success_rate": 1.0,
        "gold_span_coverage_min": gsc - 0.1,
        "gold_span_coverage_max": gsc + 0.1,
        "chunking_latency_s": latency,
        "chunking_uncached_estimated_s": latency,
        "chunking_throughput_tokens_per_s": 1000.0 / latency,
        "chunks_generated_per_second": 10.0 / latency,
    }


CONFIGS = [
    # config, method, size, overlap, gsi, gsc, duplication, compliance, latency
    ("fixed_64_o13", "fixed", 64, 13, 0.50, 0.90, 0.30, 0.90, 0.02),
    ("fixed_256_o51", "fixed", 256, 51, 0.90, 0.98, 0.10, 1.00, 0.03),
    ("recursive_128_o26", "recursive", 128, 26, 0.70, 0.95, 0.05, 1.00, 0.01),
]


def _make_rows():
    rows = []
    for config, method, size, overlap, gsi, gsc, dup, compliance, latency in CONFIGS:
        for task_index in range(3):
            rows.append(
                _row(
                    config,
                    method,
                    size,
                    overlap,
                    f"task-{task_index}",
                    gsi=gsi,
                    gsc=gsc,
                    duplication=dup,
                    compliance=compliance,
                    latency=latency,
                    evaluable=not (task_index == 2 and config == "fixed_64_o13"),
                )
            )
    return rows


def _prepare_study(tmp_path: Path) -> Path:
    study = tmp_path / "study"
    study.mkdir()
    rows = _make_rows()
    with (study / "task_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset": "techqa",
        "split": "validation",
        "n_tasks_selected": 3,
        "min_chunks_for_benchmark_eligibility": 20,
        "n_gold_evaluable_tasks": 3,
        "n_strict_single_variant_evaluable_tasks": 0,
        "config_runtime": {
            config: {"peak_ram_mb": 100.0 + index}
            for index, (config, *_rest) in enumerate(CONFIGS)
        },
    }
    (study / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    cohort = {
        "min_chunks_per_task": 20,
        "is_quality_metric": False,
        "above_threshold_by_config": {
            config: {
                "n_tasks_total": 3,
                "n_tasks_at_or_above_min_chunks": 2,
                "n_tasks_below_min_chunks": 1,
            }
            for config, *_rest in CONFIGS
        },
        "common_cohort": {"common_cohort_size": 2},
    }
    (study / "cohort.json").write_text(
        json.dumps(cohort, ensure_ascii=False), encoding="utf-8"
    )
    return study


def test_report_generates_files_and_ranking(tmp_path):
    study = _prepare_study(tmp_path)
    summary = genera_report_chunking(study)
    report = study / "report"

    assert (report / "relazione.md").exists()
    assert (report / "summary.json").exists()
    assert (report / "tables" / "rankings.csv").exists()
    assert (report / "tables" / "coverage_integrity_gap.csv").exists()
    assert summary["best_primary_config"] == "fixed_256_o51"
    assert summary["best_composite_config"] is not None
    assert summary["warnings"] == []
    assert len(summary["figures"]) >= 8

    text = (report / "relazione.md").read_text(encoding="utf-8")
    assert "Gold Span Coverage" in text
    assert "Gold Span Integrity" in text
    assert "test di significatività" in text
    # La duplicazione minima è recursive_128, non fixed_64.
    assert "`recursive_128_o26`" in text
    assert "5.0%" in text
    # La soglia è dichiarata come ammissibilità, non qualità.
    assert "criterio di ammissibilità" in text
    # Il box "30 e lode" spiega il divario copertura/integrità.
    assert "Il punto da 30 e lode" in text

    with (report / "tables" / "rankings.csv").open(encoding="utf-8") as handle:
        ranking = list(csv.DictReader(handle))
    assert ranking[0]["config"] == "fixed_256_o51"
    assert ranking[0]["primary_rank"] == "1"


def test_composite_uses_fixed_denominator_and_reports_coverage():
    import pandas as pd

    from ragbench.experiments.chunking_report import _composite_parts

    table = pd.DataFrame(
        {
            "gold_span_integrity_single_chunk__mean": [0.8, 0.8],
            "gold_span_coverage__mean": [0.9, None],
            "sentence_boundary_preservation_rate__mean": [0.8, 0.8],
            "paragraph_boundary_preservation_rate__mean": [0.8, 0.8],
            "paragraph_integrity_rate__mean": [0.8, 0.8],
            "size_compliance_rate__mean": [0.9, 0.9],
            "unique_source_word_coverage__mean": [1.0, 1.0],
            "word_duplication_rate__mean": [0.1, 0.1],
            "offset_measurement_complete__mean": [1.0, 1.0],
        }
    )
    composite, coverage = _composite_parts(table)
    assert coverage.iloc[0] == pytest.approx(1.0)
    # Missing metrics are not silently converted to zero or renormalized.
    assert coverage.iloc[1] == pytest.approx(0.85)
    assert pd.notna(composite.iloc[0])
    assert pd.isna(composite.iloc[1])


def test_fixed_rate_normalization_does_not_depend_on_candidate_set():
    import pandas as pd

    original = _normalize_fixed_range(pd.Series([0.25, 0.75]), "higher")
    expanded = _normalize_fixed_range(pd.Series([0.25, 0.75, 0.0, 1.0]), "higher")
    assert original.tolist() == pytest.approx(expanded.iloc[:2].tolist())

    lower = _normalize_fixed_range(pd.Series([0.25, 0.75]), "lower")
    assert lower.tolist() == pytest.approx([0.75, 0.25])


def test_config_aggregates_do_not_turn_annotation_flags_into_metrics():
    import pandas as pd

    from ragbench.experiments.chunking_report import _config_table

    frame = pd.DataFrame(
        [
            {
                "config": "fixed_128",
                "method": "fixed",
                "task_id": "t1",
                "gold_task_evaluable": True,
                "gold_evaluable": True,
                "gold_conflict": True,
                "gold_strict_evaluable": False,
                "gold_consensus_evaluable": False,
                "gold_span_coverage": 0.8,
                "n_chunks": 10,
            },
            {
                "config": "fixed_128",
                "method": "fixed",
                "task_id": "t2",
                "gold_task_evaluable": True,
                "gold_evaluable": True,
                "gold_conflict": False,
                "gold_strict_evaluable": False,
                "gold_consensus_evaluable": True,
                "gold_span_coverage": 0.6,
                "n_chunks": 12,
            },
        ]
    )
    result = _config_table(frame).iloc[0]
    assert result["gold_span_coverage__mean"] == pytest.approx(0.7)
    assert "gold_conflict__mean" not in result.index
    assert "gold_strict_evaluable__mean" not in result.index


def test_composite_is_not_comparable_when_offsets_are_incomplete():
    import pandas as pd

    from ragbench.experiments.chunking_report import _composite_parts

    table = pd.DataFrame(
        {
            "gold_span_integrity_single_chunk__mean": [0.8],
            "gold_span_coverage__mean": [0.9],
            "sentence_boundary_preservation_rate__mean": [0.8],
            "paragraph_boundary_preservation_rate__mean": [0.8],
            "paragraph_integrity_rate__mean": [0.8],
            "size_compliance_rate__mean": [0.9],
            "unique_source_word_coverage__mean": [1.0],
            "word_duplication_rate__mean": [0.1],
            "offset_measurement_complete__mean": [0.95],
        }
    )
    composite, coverage = _composite_parts(table)
    assert pd.isna(composite.iloc[0])
    assert coverage.iloc[0] < 1.0


def test_report_warns_about_non_comparable_methods(tmp_path):
    study = _prepare_study(tmp_path)
    rows = _make_rows()
    semantic = _row(
        "semantic_128",
        "semantic",
        128,
        0,
        "task-0",
        gsi=0.6,
        gsc=0.9,
        duplication=0.0,
        compliance=1.0,
        latency=0.5,
    )
    rows.append(semantic)
    with (study / "task_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = genera_report_chunking(study)
    joined = " ".join(summary["comparability_notes"])
    assert "tetto massimo" in joined
    assert "non sono direttamente confrontabili" in joined


def test_primary_rank_is_missing_when_primary_metric_is_unavailable():
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "config": "fixed_64",
                "method": "fixed",
                "gold_span_integrity_single_chunk__mean": None,
                "gold_span_coverage__mean": None,
            },
            {
                "config": "recursive_64",
                "method": "recursive",
                "gold_span_integrity_single_chunk__mean": None,
                "gold_span_coverage__mean": None,
            },
        ]
    )
    ranked = _rankings(frame)
    assert ranked["primary_rank"].isna().all()
    assert ranked["composite_rank"].isna().all()


def test_primary_tie_break_minimizes_sentence_and_paragraph_fragmentation():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "gold_span_integrity_single_chunk__mean": [0.8, 0.8],
            "gold_span_coverage__mean": [0.9, 0.9],
            "sentence_boundary_preservation_rate__mean": [0.9, 0.9],
            "paragraph_integrity_rate__mean": [0.8, 0.8],
            "size_compliance_rate__mean": [1.0, 1.0],
            "unique_source_word_coverage__mean": [1.0, 1.0],
            "sentence_split_rate__mean": [0.1, 0.1],
            "paragraph_split_rate__mean": [0.1, 0.3],
            "word_duplication_rate__mean": [0.1, 0.1],
        },
        index=[0, 1],
    )
    assert _primary_sort_key(frame) == [0, 1]


def test_rankings_are_local_to_comparability_group_and_operational_group_first():
    import pandas as pd

    frame = pd.DataFrame(
        [
            {
                "config": "fixed_128",
                "method": "fixed",
                "gold_span_integrity_single_chunk__mean": 0.80,
            },
            {
                "config": "semantic_128",
                "method": "semantic",
                "gold_span_integrity_single_chunk__mean": 0.95,
            },
        ]
    )
    ranked = _rankings(frame)
    assert ranked.iloc[0]["config"] == "fixed_128"
    assert ranked.iloc[0]["primary_rank"] == 1
    assert ranked.iloc[1]["primary_rank"] == 1
    assert set(ranked["rank_scope"]) == {"within_comparability_group"}


def test_best_respects_direction():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "config": ["a", "b"],
            "x__mean": [0.2, 0.8],
        }
    )
    # x è "più alto è meglio": vince b.
    assert _best(frame, "x__mean")["config"] == "b"
    # Se x è un costo, vince a.
    assert (
        _best(frame, "x__mean", higher_is_better=False)["config"] == "a"
    )


def test_report_includes_cuad_aggregates(tmp_path):
    study = _prepare_study(tmp_path)
    (study / "per_contract.csv").write_text("config,contract_id\n", encoding="utf-8")
    (study / "per_template.csv").write_text("config,template\n", encoding="utf-8")
    summary = genera_report_chunking(study)
    assert str(study / "per_contract.csv") in summary["tables"]
    assert str(study / "per_template.csv") in summary["tables"]


def test_report_rejects_empty_study(tmp_path):
    study = tmp_path / "empty"
    study.mkdir()
    with pytest.raises(ValueError):
        genera_report_chunking(study)



def test_holm_adjustment_is_monotonic_and_keeps_original_order():
    adjusted = _holm_adjust([0.04, 0.01, 0.03, None])
    assert adjusted[:3] == pytest.approx([0.06, 0.03, 0.06])
    assert adjusted[3] is None


def test_paired_comparisons_resample_shared_document_clusters():
    import pandas as pd

    rows = []
    for task, cluster, a, b in [
        ("t1", "doc-a", 0.50, 0.60),
        ("t2", "doc-a", 0.55, 0.65),
        ("t3", "doc-b", 0.60, 0.70),
        ("t4", "doc-b", 0.65, 0.75),
    ]:
        for config, value in [("A", a), ("B", b)]:
            rows.append(
                {
                    "config": config,
                    "task_id": task,
                    "document_cluster_id": cluster,
                    "comparability_group": "token_target_fixed_recursive",
                    "gold_task_evaluable": True,
                    "gold_span_integrity_single_chunk": value,
                }
            )
    result = _paired_comparison_table(pd.DataFrame(rows), n_boot=100)
    row = result.iloc[0]
    assert row["n_paired_tasks"] == 4
    assert row["n_independent_clusters"] == 2
    assert row["bootstrap_unit"] == "document_cluster"
    assert row["delta_mean_b_minus_a"] == pytest.approx(0.10)
    assert row["status"] == "ok"
    assert row["comparison_scope"] == "within_group"


def test_paired_comparison_refuses_single_independent_cluster():
    import pandas as pd

    rows = []
    for task, a, b in [("t1", 0.2, 0.3), ("t2", 0.3, 0.4), ("t3", 0.4, 0.5)]:
        for config, value in [("A", a), ("B", b)]:
            rows.append(
                {
                    "config": config,
                    "task_id": task,
                    "document_cluster_id": "same-document",
                    "gold_task_evaluable": True,
                    "gold_span_integrity_single_chunk": value,
                }
            )
    result = _paired_comparison_table(pd.DataFrame(rows), n_boot=100)
    assert result.iloc[0]["status"] == "insufficient_independent_clusters"
    assert pd.isna(result.iloc[0]["p_value"])


def test_paired_comparisons_label_cross_group_tests_as_diagnostic():
    import pandas as pd

    rows = []
    for task, cluster, a, b in [
        ("t1", "doc-a", 0.50, 0.60),
        ("t2", "doc-b", 0.55, 0.65),
        ("t3", "doc-c", 0.60, 0.70),
    ]:
        rows.extend(
            [
                {
                    "config": "fixed_128",
                    "task_id": task,
                    "document_cluster_id": cluster,
                    "comparability_group": "token_target_fixed_recursive",
                    "gold_task_evaluable": True,
                    "gold_span_integrity_single_chunk": a,
                },
                {
                    "config": "semantic_128",
                    "task_id": task,
                    "document_cluster_id": cluster,
                    "comparability_group": "semantic_max_cap",
                    "gold_task_evaluable": True,
                    "gold_span_integrity_single_chunk": b,
                },
            ]
        )
    result = _paired_comparison_table(pd.DataFrame(rows), n_boot=100)
    assert result.iloc[0]["comparison_scope"] == "cross_group_diagnostic"
    assert result.iloc[0]["status"] == "cross_group_diagnostic_only"
    assert pd.isna(result.iloc[0]["p_value"])
    assert pd.isna(result.iloc[0]["p_value_holm"])
    assert result.iloc[0]["comparability_group_a"] != result.iloc[0]["comparability_group_b"]


def test_pareto_frontier_excludes_incomplete_offset_objectives():
    import pandas as pd

    ranked = pd.DataFrame(
        [
            {
                "config": "A",
                "method": "fixed",
                "size_semantics": "target",
                "gold_span_integrity_single_chunk__mean": 0.8,
                "gold_span_coverage__mean": 0.9,
                "word_duplication_rate__mean": 0.2,
                "chunking_uncached_estimated_s__mean": 0.20,
                "offset_measurement_complete__mean": 1.0,
            },
            {
                "config": "B",
                "method": "recursive",
                "size_semantics": "target",
                "gold_span_integrity_single_chunk__mean": 0.9,
                "gold_span_coverage__mean": 0.95,
                "word_duplication_rate__mean": 0.1,
                "chunking_uncached_estimated_s__mean": 0.10,
                "offset_measurement_complete__mean": 1.0,
            },
            {
                "config": "C",
                "method": "semantic",
                "size_semantics": "max_cap",
                "gold_span_integrity_single_chunk__mean": 0.95,
                "gold_span_coverage__mean": 0.98,
                "word_duplication_rate__mean": 0.05,
                "chunking_uncached_estimated_s__mean": 0.08,
                "offset_measurement_complete__mean": 0.95,
            },
            {
                "config": "D",
                "method": "semantic",
                "size_semantics": "max_cap",
                "gold_span_integrity_single_chunk__mean": 0.99,
                "gold_span_coverage__mean": 0.99,
                "word_duplication_rate__mean": 0.01,
                "chunking_uncached_estimated_s__mean": 0.01,
                "offset_measurement_complete__mean": 1.0,
            },
        ]
    )
    result = _pareto_frontier_table(ranked).set_index("config")
    assert not bool(result.loc["A", "pareto_optimal"])
    assert bool(result.loc["B", "pareto_optimal"])
    assert pd.isna(result.loc["C", "pareto_optimal"])
    # A stronger semantic method cannot dominate target-size strategies.
    assert bool(result.loc["D", "pareto_optimal"])
