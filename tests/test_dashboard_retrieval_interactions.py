from __future__ import annotations

import pytest

from ragbench.experiments.dashboard_studio import (
    chunking_panel_family_winners,
    chunking_panel_pairwise_comparisons,
    chunking_panel_scores,
    validate_chunking_panel_coverage,
    retrieval_interaction_rows,
    retrieval_matrix_figure,
    validation_confirmation_comparison_rows,
    _bootstrap_mean_ci,
    _bootstrap_independent_delta_ci,
)
from ragbench.experiments.protocol import (
    freeze_experiment_selection,
    load_validation_selection,
)
from ragbench.storage.manager import ExperimentStore


def _metric_record(config_id: str, strategy: str, recall: float, ndcg: float, latency: float, example_id: str = "query-1"):
    return {
        "experiment_id": "unused-by-fixture",
        "example_id": example_id,
        "phase": "retrieval",
        "strategy": strategy,
        "configuration_id": config_id,
        "configuration": {},
        "input_artifact_id": "input",
        "output_artifact_id": f"output-{config_id}",
        "metrics": {
            "retrieval": {
                "sentence_strict": {
                    "metrics": {"recall": recall, "ndcg": ndcg},
                    "evaluable": True,
                }
            },
            "timings": {"retrieval_s": latency},
        },
        "execution_time": latency,
        "status": "completed",
    }


def _write_retrieval_store(
    output_root,
    experiment_id: str,
    *,
    split_role: str,
    chunker_id: str,
    recall: float,
    ndcg: float,
    example_ids: tuple[str, ...] = ("query-1",),
) -> ExperimentStore:
    store = ExperimentStore(
        output_root,
        experiment_id,
        metadata={
            "split_role": split_role,
            "split": "validation" if split_role == "comparison" else "test",
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "revision-1",
            "subset": "techqa",
            "seed": 42,
            "upstream_configuration_ids": {"chunking": chunker_id},
        },
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": chunker_id, "strategy": "fixed", "status": "completed"}],
        configuration_id="chunking-batch",
    )
    store.write_parquet(
        "retrieval",
        "metrics",
        [
            _metric_record("retrieval-dense", "dense", recall, ndcg, 0.12, example_id)
            for example_id in example_ids
        ] + [
            _metric_record("retrieval-sparse", "sparse", recall - 0.05, ndcg - 0.04, 0.04, example_id)
            for example_id in example_ids
        ],
        configuration_id="retrieval-batch",
    )
    store.finish()
    return store


def test_retrieval_interactions_aggregate_real_per_query_metrics(tmp_path):
    _write_retrieval_store(
        tmp_path,
        "validation-exp",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
    )

    rows = retrieval_interaction_rows(tmp_path, "validation-exp")

    assert {(row["chunker"], row["retriever"]) for row in rows} == {
        ("fixed", "Dense"),
        ("fixed", "BM25"),
    }
    dense = next(row for row in rows if row["retriever"] == "Dense")
    assert dense["recall"] == 0.82
    assert dense["ndcg"] == 0.73
    assert dense["query_count"] == 1
    assert dense["latency_s"] == 0.12


def test_retrieval_matrix_leaves_unavailable_cells_empty(tmp_path):
    _write_retrieval_store(
        tmp_path,
        "validation-exp",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
    )
    rows = retrieval_interaction_rows(tmp_path, "validation-exp")

    figure = retrieval_matrix_figure(rows, "recall")

    assert list(figure.data[0].x) == ["Dense", "BM25", "Hybrid"]
    assert figure.data[0].z[0][0] == 0.82
    assert figure.data[0].z[0][1] == pytest.approx(0.77)
    assert figure.data[0].z[0][2] is None


def test_validation_test_comparison_joins_same_frozen_configuration_ids(tmp_path):
    validation = _write_retrieval_store(
        tmp_path,
        "validation-exp",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
        example_ids=("validation-1", "validation-2", "validation-3"),
    )
    snapshot = freeze_experiment_selection(
        tmp_path,
        "validation-exp",
        selected_configurations={
            "chunking": "chunk-fixed",
            "retrieval": ["retrieval-dense", "retrieval-sparse"],
        },
        primary_metric="retrieval.sentence_strict.metrics.recall",
    )

    _write_retrieval_store(
        tmp_path,
        "confirmation-exp",
        split_role="confirmation",
        chunker_id="chunk-fixed",
        recall=0.75,
        ndcg=0.68,
        example_ids=("test-1", "test-2", "test-3", "test-4"),
    )
    # The runner writes these two references after validating the frozen
    # selection. The fixture mimics that persisted manifest contract.
    confirmation = ExperimentStore(tmp_path, "confirmation-exp", resume=True)
    confirmation.metadata["validation_experiment_id"] = validation.experiment_id
    confirmation.metadata["validation_selection_id"] = (
        load_validation_selection(tmp_path, "validation-exp")["selection_id"]
    )
    confirmation._save_metadata()

    rows = validation_confirmation_comparison_rows(tmp_path)

    dense = next(row for row in rows if row["retriever"] == "Dense")
    assert dense["validation_recall"] == 0.82
    assert dense["test_recall"] == 0.75
    assert dense["delta_recall"] == pytest.approx(-0.07)
    assert dense["validation_ndcg"] == 0.73
    assert dense["test_ndcg"] == 0.68
    assert dense["recall_cohort_overlap_count"] == 0
    assert dense["validation_recall_n"] == 3
    assert dense["test_recall_n"] == 4
    assert dense["validation_recall_ci_low"] is not None
    assert dense["test_recall_ci_high"] is not None
    assert dense["delta_recall_ci_low"] is not None
    assert dense["delta_recall_ci_high"] is not None
    assert "Independent split bootstrap" in dense["comparison_note"]



def _panel_row(
    chunker: str,
    chunking_id: str,
    retriever: str,
    retrieval_id: str,
    query_values: dict[str, float],
) -> dict:
    return {
        "dataset": "techqa",
        "chunker": chunker,
        "chunking_configuration_id": chunking_id,
        "retriever": retriever,
        "retrieval_configuration_id": retrieval_id,
        "query_metrics": [
            {"query_id": query_id, "recall": value}
            for query_id, value in query_values.items()
        ],
    }


def test_chunking_panel_uses_identical_baselines_and_common_query_cohort():
    rows = []
    panels = {
        ("fixed", "fixed-1"): {
            "Dense": {"q1": 0.8, "q2": 0.7},
            "BM25": {"q1": 0.6},
            "Hybrid": {"q1": 0.7, "q2": 0.5},
        },
        ("fixed", "fixed-2"): {
            "Dense": {"q1": 0.9},
            "BM25": {"q1": 0.7, "q2": 0.4},
            "Hybrid": {"q1": 0.8},
        },
        ("recursive", "recursive-1"): {
            "Dense": {"q1": 0.5, "q2": 0.4},
            "BM25": {"q1": 0.4, "q2": 0.3},
            "Hybrid": {"q1": 0.6, "q2": 0.4},
        },
        ("sentence", "sentence-1"): {
            "Dense": {"q1": 0.7, "q2": 0.6},
            "BM25": {"q1": 0.6, "q2": 0.5},
            "Hybrid": {"q1": 0.8, "q2": 0.7},
        },
        ("semantic", "semantic-1"): {
            "Dense": {"q1": 0.6, "q2": 0.5},
            "BM25": {"q1": 0.7, "q2": 0.6},
            "Hybrid": {"q1": 0.5, "q2": 0.4},
        },
    }
    retrieval_ids = {"Dense": "dense-baseline", "BM25": "bm25-baseline", "Hybrid": "hybrid-baseline"}
    for (chunker, chunking_id), methods in panels.items():
        for retriever, query_values in methods.items():
            rows.append(
                _panel_row(
                    chunker,
                    chunking_id,
                    retriever,
                    retrieval_ids[retriever],
                    query_values,
                )
            )

    scores = chunking_panel_scores(rows, "recall")
    fixed_one = next(row for row in scores if row["chunking_configuration_id"] == "fixed-1")
    fixed_two = next(row for row in scores if row["chunking_configuration_id"] == "fixed-2")

    # The common cohort across every candidate/retriever is q1 only.
    assert fixed_one["common_query_count"] == 1
    assert fixed_one["dense_score"] == 0.8
    assert fixed_one["bm25_score"] == 0.6
    assert fixed_one["hybrid_score"] == 0.7
    assert fixed_one["macro_score"] == pytest.approx((0.8 + 0.6 + 0.7) / 3)
    assert fixed_two["macro_score"] == pytest.approx((0.9 + 0.7 + 0.8) / 3)

    winners = chunking_panel_family_winners(rows, "recall")
    assert set(winners) == {"fixed", "recursive", "sentence", "semantic"}
    assert winners["fixed"]["chunking_configuration_id"] == "fixed-2"


def test_chunking_panel_refuses_changed_retriever_baselines():
    rows = [
        _panel_row("fixed", "fixed-1", "Dense", "dense-a", {"q1": 0.8}),
        _panel_row("fixed", "fixed-1", "BM25", "bm25-a", {"q1": 0.6}),
        _panel_row("fixed", "fixed-1", "Hybrid", "hybrid-a", {"q1": 0.7}),
        _panel_row("recursive", "recursive-1", "Dense", "dense-b", {"q1": 0.9}),
        _panel_row("recursive", "recursive-1", "BM25", "bm25-a", {"q1": 0.6}),
        _panel_row("recursive", "recursive-1", "Hybrid", "hybrid-a", {"q1": 0.7}),
    ]

    scores = chunking_panel_scores(rows, "recall")

    assert scores
    assert all(not row["complete_panel"] for row in scores)
    assert all(row["macro_score"] is None for row in scores)
    assert chunking_panel_family_winners(rows, "recall") == {}



def test_bootstrap_intervals_are_deterministic_and_require_multiple_queries():
    interval_a = _bootstrap_mean_ci(
        [0.1, 0.2, 0.3, 0.4],
        seed_parts=("dataset", "config", "recall"),
    )
    interval_b = _bootstrap_mean_ci(
        [0.1, 0.2, 0.3, 0.4],
        seed_parts=("dataset", "config", "recall"),
    )
    assert interval_a == interval_b
    assert interval_a[0] is not None and interval_a[1] is not None
    assert interval_a[0] <= 0.25 <= interval_a[1]
    assert _bootstrap_mean_ci([0.5], seed_parts=("one", "query")) == (None, None)


def test_independent_validation_test_delta_bootstrap_is_reproducible():
    validation = [0.6, 0.7, 0.8, 0.9]
    test = [0.7, 0.8, 0.9, 1.0]
    ci_a = _bootstrap_independent_delta_ci(
        validation, test, seed_parts=("validation-1", "test-1", "recall")
    )
    ci_b = _bootstrap_independent_delta_ci(
        validation, test, seed_parts=("validation-1", "test-1", "recall")
    )
    assert ci_a == ci_b
    assert ci_a[0] is not None and ci_a[1] is not None
    assert ci_a[0] <= 0.1 <= ci_a[1]


def test_validation_test_overlap_suppresses_independent_delta_interval(tmp_path):
    validation = _write_retrieval_store(
        tmp_path,
        "validation-overlap",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
        example_ids=("validation-a", "shared-query", "validation-b"),
    )
    snapshot = freeze_experiment_selection(
        tmp_path,
        "validation-overlap",
        selected_configurations={
            "chunking": "chunk-fixed",
            "retrieval": ["retrieval-dense", "retrieval-sparse"],
        },
        primary_metric="retrieval.sentence_strict.metrics.recall",
    )
    _write_retrieval_store(
        tmp_path,
        "confirmation-overlap",
        split_role="confirmation",
        chunker_id="chunk-fixed",
        recall=0.75,
        ndcg=0.68,
        example_ids=("test-a", "shared-query", "test-b"),
    )
    confirmation = ExperimentStore(tmp_path, "confirmation-overlap", resume=True)
    confirmation.metadata["validation_experiment_id"] = validation.experiment_id
    confirmation.metadata["validation_selection_id"] = snapshot["selection_id"]
    confirmation._save_metadata()

    rows = validation_confirmation_comparison_rows(tmp_path)
    dense = next(row for row in rows if row["retriever"] == "Dense")
    assert dense["recall_cohort_overlap_count"] == 1
    assert dense["delta_recall"] is None
    assert dense["delta_recall_ci_low"] is None
    assert dense["delta_recall_ci_high"] is None
    assert "overlap" in dense["comparison_note"]



def test_chunking_panel_bootstrap_ci_uses_shared_query_cohort():
    rows = []
    for retriever, retrieval_id, values in (
        ("Dense", "dense-fixed", {"q1": 0.8, "q2": 0.7, "q3": 0.9, "q4": 0.85}),
        ("BM25", "bm25-fixed", {"q1": 0.6, "q2": 0.7, "q3": 0.65, "q4": 0.75}),
        ("Hybrid", "hybrid-fixed", {"q1": 0.75, "q2": 0.8, "q3": 0.7, "q4": 0.9}),
    ):
        rows.append(_panel_row("fixed", "fixed-one", retriever, retrieval_id, values))

    result = chunking_panel_scores(rows, "recall")[0]

    assert result["complete_panel"] is True
    assert result["common_query_count"] == 4
    assert result["macro_ci_low"] is not None
    assert result["macro_ci_high"] is not None
    assert result["macro_ci_low"] <= result["macro_score"] <= result["macro_ci_high"]
    assert result["dense_ci_low"] is not None
    assert result["bm25_ci_low"] is not None
    assert result["hybrid_ci_low"] is not None
    winners = chunking_panel_family_winners(rows, "recall")
    assert winners["fixed"]["macro_ci_low"] is not None
    assert winners["fixed"]["macro_ci_high"] is not None



def test_chunking_panel_candidate_comparisons_use_paired_equal_dataset_bootstrap():
    rows = []
    datasets = {
        "dataset-a": {
            "candidate": {
                "Dense": {"q1": 0.8, "q2": 0.7},
                "BM25": {"q1": 0.6, "q2": 0.7},
                "Hybrid": {"q1": 0.7, "q2": 0.5},
            },
            "reference": {
                "Dense": {"q1": 0.7, "q2": 0.6},
                "BM25": {"q1": 0.5, "q2": 0.6},
                "Hybrid": {"q1": 0.6, "q2": 0.4},
            },
        },
        "dataset-b": {
            "candidate": {
                "Dense": {"q1": 0.8, "q2": 0.7, "q3": 0.6, "q4": 0.5},
                "BM25": {"q1": 0.6, "q2": 0.7, "q3": 0.5, "q4": 0.4},
                "Hybrid": {"q1": 0.7, "q2": 0.5, "q3": 0.6, "q4": 0.4},
            },
            "reference": {
                "Dense": {"q1": 0.8, "q2": 0.7, "q3": 0.6, "q4": 0.5},
                "BM25": {"q1": 0.6, "q2": 0.7, "q3": 0.5, "q4": 0.4},
                "Hybrid": {"q1": 0.7, "q2": 0.5, "q3": 0.6, "q4": 0.4},
            },
        },
    }
    retrieval_ids = {"Dense": "dense-fixed", "BM25": "bm25-fixed", "Hybrid": "hybrid-fixed"}
    for dataset, candidates in datasets.items():
        for candidate_name, chunking_id in (("candidate", "fixed-a"), ("reference", "fixed-b")):
            for retriever, retrieval_id in retrieval_ids.items():
                row = _panel_row(
                    "fixed",
                    chunking_id,
                    retriever,
                    retrieval_id,
                    candidates[candidate_name][retriever],
                )
                row["dataset"] = dataset
                rows.append(row)

    comparisons = chunking_panel_pairwise_comparisons(rows, "recall")
    assert len(comparisons) == 1
    comparison = comparisons[0]
    assert comparison["comparison_valid"] is True
    assert comparison["candidate_configuration_id"] == "fixed-a"
    assert comparison["reference_configuration_id"] == "fixed-b"
    # Dataset A contributes +0.1 and dataset B contributes 0.0, regardless
    # of their different query counts: datasets receive equal weight.
    assert comparison["delta_macro_score"] == pytest.approx(0.05)
    assert comparison["paired_query_count_by_dataset"] == {
        "dataset-a": 2,
        "dataset-b": 4,
    }
    assert comparison["multiple_comparison_adjustment"] == "none"
    assert chunking_panel_pairwise_comparisons(rows, "recall") == comparisons


def test_chunking_panel_pairwise_comparison_requires_two_global_common_queries():
    rows = []
    retrieval_ids = {"Dense": "dense-fixed", "BM25": "bm25-fixed", "Hybrid": "hybrid-fixed"}
    candidate_queries = {
        "Dense": {"q1": 0.8, "q2": 0.7},
        "BM25": {"q1": 0.6, "q2": 0.7},
        "Hybrid": {"q1": 0.7, "q2": 0.5},
    }
    reference_queries = {
        "Dense": {"q1": 0.7, "q3": 0.6},
        "BM25": {"q1": 0.5, "q3": 0.6},
        "Hybrid": {"q1": 0.6, "q3": 0.4},
    }
    for chunking_id, metrics in (
        ("fixed-a", candidate_queries),
        ("fixed-b", reference_queries),
    ):
        for retriever, retrieval_id in retrieval_ids.items():
            rows.append(
                _panel_row("fixed", chunking_id, retriever, retrieval_id, metrics[retriever])
            )

    comparison = chunking_panel_pairwise_comparisons(rows, "recall")[0]
    assert comparison["comparison_valid"] is False
    assert comparison["delta_macro_score"] is None
    assert comparison["delta_ci_low"] is None
    assert comparison["delta_ci_high"] is None
    assert "Fewer than two paired queries" in comparison["comparison_note"]


def test_validation_test_duplicate_query_ids_suppress_bootstrap_intervals(tmp_path):
    validation = _write_retrieval_store(
        tmp_path,
        "validation-duplicates",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
        example_ids=("validation-1", "validation-1", "validation-2"),
    )
    snapshot = freeze_experiment_selection(
        tmp_path,
        "validation-duplicates",
        selected_configurations={
            "chunking": "chunk-fixed",
            "retrieval": ["retrieval-dense", "retrieval-sparse"],
        },
        primary_metric="retrieval.sentence_strict.metrics.recall",
    )
    _write_retrieval_store(
        tmp_path,
        "confirmation-duplicates",
        split_role="confirmation",
        chunker_id="chunk-fixed",
        recall=0.75,
        ndcg=0.68,
        example_ids=("test-1", "test-2", "test-3"),
    )
    confirmation = ExperimentStore(tmp_path, "confirmation-duplicates", resume=True)
    confirmation.metadata["validation_experiment_id"] = validation.experiment_id
    confirmation.metadata["validation_selection_id"] = snapshot["selection_id"]
    confirmation._save_metadata()

    rows = validation_confirmation_comparison_rows(tmp_path)
    dense = next(row for row in rows if row["retriever"] == "Dense")

    assert dense["recall_duplicate_query_count"] == 1
    assert dense["validation_recall"] is None
    assert dense["validation_recall_ci_low"] is None
    assert dense["validation_recall_ci_high"] is None
    assert dense["delta_recall"] is None
    assert dense["delta_recall_ci_low"] is None
    assert dense["delta_recall_ci_high"] is None
    assert "Duplicate query IDs" in dense["comparison_note"]



def test_fixed_panel_coverage_requires_every_planned_chunker_config_and_baseline():
    plan = {
        "chunking": ["chunk-fixed-1", "chunk-recursive-1"],
        "retrieval": ["dense-fixed", "bm25-fixed", "hybrid-fixed"],
        "embedding": ["embed-fixed"],
    }
    baselines = {
        "dense": "dense-fixed",
        "sparse": "bm25-fixed",
        "hybrid": "hybrid-fixed",
    }
    rows = []
    for chunk_id in plan["chunking"]:
        for retriever, retrieval_id in (
            ("Dense", "dense-fixed"),
            ("BM25", "bm25-fixed"),
            ("Hybrid", "hybrid-fixed"),
        ):
            rows.append({
                "chunking_configuration_id": chunk_id,
                "retriever": retriever,
                "retrieval_configuration_id": retrieval_id,
                "embedding_configuration_id": "embed-fixed",
            })

    coverage = validate_chunking_panel_coverage(
        plan,
        rows,
        panel_chunking_ids=plan["chunking"],
        panel_baseline_ids=baselines,
    )
    assert coverage["chunking"] == set(plan["chunking"])
    assert coverage["retrieval"] == set(plan["retrieval"])
    assert coverage["embedding"] == {"embed-fixed"}

    with pytest.raises(ValueError, match="risultati retrieval mancanti"):
        validate_chunking_panel_coverage(
            plan,
            rows[:-1],
            panel_chunking_ids=plan["chunking"],
            panel_baseline_ids=baselines,
        )

    with pytest.raises(ValueError, match="manifest non contiene"):
        validate_chunking_panel_coverage(
            {**plan, "chunking": ["chunk-fixed-1"]},
            rows,
            panel_chunking_ids=plan["chunking"],
            panel_baseline_ids=baselines,
        )
