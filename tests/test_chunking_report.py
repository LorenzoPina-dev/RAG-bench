"""Test del report di chunking su dati sintetici."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from ragbench.experiments.chunking_report import _best, genera_report_chunking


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
        "gold_evaluable": evaluable,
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
        "unique_token_coverage": 1.0,
        "source_coverage": 1.0,
        "average_overlap": duplication * size,
        "overlap_ratio": duplication,
        "sentence_boundary_preservation_rate": 0.7,
        "sentence_split_rate": 0.3,
        "paragraph_boundary_preservation_rate": 0.6,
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
        }
    )
    composite, coverage = _composite_parts(table)
    # La riga completa usa tutti i pesi disponibili.
    assert coverage.iloc[0] == pytest.approx(1.0)
    # La riga incompleta non viene rinormalizzata: la metrica mancante vale 0.
    assert coverage.iloc[1] == pytest.approx(0.30 / 0.45)
    assert composite.iloc[1] < composite.iloc[0]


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
