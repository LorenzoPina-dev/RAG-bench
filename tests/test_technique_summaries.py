import pytest

from ragbench.experiments.technique_summary import (
    build_technique_summary,
    persist_technique_summary,
    persist_technique_summary_index,
)
from ragbench.storage import ExperimentStore


def _query_record(task_id, success, expansion, latency):
    return {
        "phase": "query_processing",
        "configuration_id": "qp-rewriting",
        "strategy": "rewriting",
        "example_id": task_id,
        "execution_time": latency,
        "status": "completed",
        "metrics": {
            "query_processing_metrics": {
                "transform_success": success,
                "query_expansion_ratio": expansion,
                "transform_latency_s": latency,
            }
        },
    }


def test_technique_summary_exposes_dataset_distribution_and_coverage():
    row = {
        "configuration_id": "qp-rewriting",
        "strategy": "rewriting",
        "configuration": {"num_rewrites": 2},
    }
    records = [
        _query_record("question-1", 1.0, 2.0, 0.1),
        _query_record("question-2", 0.0, 1.0, 0.3),
        _query_record("question-3", 1.0, 3.0, 0.2),
    ]

    summary = build_technique_summary("query_processing", row, records)

    success = summary["metrics_summary"]["transform_success"]
    assert summary["execution_order"] == "question_then_prerequisite_then_technique"
    assert summary["task_count"] == 3
    assert summary["primary_metric"] == pytest.approx(2 / 3)
    assert success["mean"] == pytest.approx(2 / 3)
    assert success["median"] == pytest.approx(1.0)
    assert success["std"] == pytest.approx((2 / 9) ** 0.5)
    assert success["min"] == 0.0
    assert success["max"] == 1.0
    assert success["count"] == 3
    assert success["total"] == 3
    assert success["values"] == [1.0, 0.0, 1.0]
    assert success["task_ids"] == ["question-1", "question-2", "question-3"]


def test_technique_summaries_are_persisted_per_method_and_per_level(tmp_path):
    store = ExperimentStore(tmp_path, "technique-summary-test")
    row = {
        "configuration_id": "qp-rewriting",
        "strategy": "rewriting",
        "configuration": {"num_rewrites": 2},
    }
    records = [
        _query_record("question-1", 1.0, 2.0, 0.1),
        _query_record("question-2", 0.0, 1.0, 0.3),
    ]

    summary, summary_id = persist_technique_summary(
        store,
        "query_processing",
        row,
        records,
        input_artifact_ids=["dataset:validation"],
    )
    summaries, index_id = persist_technique_summary_index(
        store,
        "query_processing",
        [row],
        records,
        input_artifact_ids=["dataset:validation"],
    )

    assert summary_id.startswith("sha256:")
    assert index_id and index_id.startswith("sha256:")
    assert store.read_parquet(
        "query_processing", "technique_summary_qp-rewriting"
    )[0]["metrics_summary"]["transform_success"]["mean"] == pytest.approx(0.5)
    index = store.read_parquet("query_processing", "technique_summaries")
    assert len(index) == 1
    assert index[0]["configuration_id"] == "qp-rewriting"
    assert index[0]["task_count"] == 2
    assert summaries[0]["primary_metric"] == summary["primary_metric"]
    stage = store.metadata["stages"]["query_processing/technique_summary_qp-rewriting"]
    assert stage["input_artifact_ids"] == ["dataset:validation"]



def test_live_analytics_prefers_persisted_technique_summary(tmp_path):
    from ragbench.experiments.lineage import record_phase_configuration_nodes
    from ragbench.experiments.live_analytics import build_live_analytics

    store = ExperimentStore(tmp_path, "live-technique-summary-test")
    row = {
        "configuration_id": "qp-rewriting",
        "strategy": "rewriting",
        "configuration": {"num_rewrites": 2},
    }
    records = [
        _query_record("question-1", 1.0, 2.0, 0.1),
        _query_record("question-2", 0.0, 1.0, 0.3),
        _query_record("question-3", 1.0, 3.0, 0.2),
    ]
    transformed_queries = [
        {
            "configuration_id": "qp-rewriting",
            "example_id": record["example_id"],
            "transformed_query": f"transformed {record['example_id']}",
        }
        for record in records
    ]
    record_phase_configuration_nodes(
        store,
        phase="query_processing",
        rows=[row],
        input_artifact_ids=["dataset:validation"],
        artifact_records={"transformed_queries": transformed_queries},
        metrics_records=records,
    )

    analytics = build_live_analytics(
        tmp_path, store.experiment_id, [(store.root, store.metadata)]
    )
    phase_row = next(
        item for item in analytics["phases"]
        if item["configuration_id"] == "qp-rewriting"
    )

    assert phase_row["execution_order"] == "question_then_prerequisite_then_technique"
    assert phase_row["prerequisite_order"] == "interleaved_per_question"
    assert phase_row["execution_scope"] == "question_major_across_all_selected_prerequisite_branches"
    summary_row = store.read_parquet("query_processing", "technique_summary_qp-rewriting")[0]
    assert summary_row["prerequisite_order"] == "interleaved_per_question"
    assert summary_row["execution_scope"] == "question_major_across_all_selected_prerequisite_branches"
    assert phase_row["technique_summary_artifact"] == (
        "query_processing/technique_summary_qp-rewriting"
    )
    assert phase_row["metrics_summary"]["transform_success"]["mean"] == pytest.approx(2 / 3)
    assert phase_row["metrics_summary"]["transform_success"]["values"] == [1.0, 0.0, 1.0]
    assert phase_row["question_trace_artifact"] == "query_processing/question_trace"
    trace = store.read_parquet("query_processing", "question_trace")
    assert [row["task_id"] for row in trace] == [
        "question-1", "question-2", "question-3"
    ]
    assert all(row["configuration_id"] == "qp-rewriting" for row in trace)
    assert all(row["metrics"]["query_processing_metrics"] for row in trace)
    assert all(row["metrics_artifact_id"] for row in trace)
    node = next(iter(store.metadata["lineage_nodes"].values()))
    assert store.metadata["stages"]["query_processing/question_trace"]["artifact_id"] in (
        node["output_artifact_ids"]
    )
