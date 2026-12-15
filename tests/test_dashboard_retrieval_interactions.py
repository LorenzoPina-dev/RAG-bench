from __future__ import annotations

from ragbench.experiments.dashboard_studio import (
    retrieval_interaction_rows,
    retrieval_matrix_figure,
    test_validation_comparison_rows,
)
from ragbench.experiments.protocol import freeze_experiment_selection
from ragbench.storage.manager import ExperimentStore


def _metric_record(config_id: str, strategy: str, recall: float, ndcg: float, latency: float):
    return {
        "experiment_id": "unused-by-fixture",
        "example_id": "query-1",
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
            _metric_record("retrieval-dense", "dense", recall, ndcg, 0.12),
            _metric_record("retrieval-sparse", "sparse", recall - 0.05, ndcg - 0.04, 0.04),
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
    assert figure.data[0].z[0][1] == 0.77
    assert figure.data[0].z[0][2] is None


def test_validation_test_comparison_joins_same_frozen_configuration_ids(tmp_path):
    validation = _write_retrieval_store(
        tmp_path,
        "validation-exp",
        split_role="comparison",
        chunker_id="chunk-fixed",
        recall=0.82,
        ndcg=0.73,
    )
    freeze_experiment_selection(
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
    )
    # The runner writes these two references after validating the frozen
    # selection. The fixture mimics that persisted manifest contract.
    confirmation = ExperimentStore(tmp_path, "confirmation-exp", resume=True)
    confirmation.metadata["validation_experiment_id"] = validation.experiment_id
    confirmation.metadata["validation_selection_id"] = (
        validation.metadata["validation_selection"]["selection_id"]
    )
    confirmation._save_metadata()

    rows = test_validation_comparison_rows(tmp_path)

    dense = next(row for row in rows if row["retriever"] == "Dense")
    assert dense["validation_recall"] == 0.82
    assert dense["test_recall"] == 0.75
    assert dense["delta_recall"] == -0.07
    assert dense["validation_ndcg"] == 0.73
    assert dense["test_ndcg"] == 0.68
