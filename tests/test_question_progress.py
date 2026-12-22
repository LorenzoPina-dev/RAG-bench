from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from ragbench.experiments.multiphase import (
    _initialize_question_progress,
    _stop_question_progress,
    _update_question_progress,
)
from ragbench.experiments.runtime import progress_snapshot
from ragbench.storage.manager import ExperimentStore


def _samples():
    return [
        SimpleNamespace(task_id="question-1"),
        SimpleNamespace(task_id="question-2"),
        SimpleNamespace(task_id="question-3"),
    ]


def test_question_progress_has_fixed_denominator_and_reports_speed_eta(tmp_path):
    now = datetime.now(timezone.utc)
    store = ExperimentStore(tmp_path, "question-progress")

    _initialize_question_progress(
        store,
        "retrieval",
        _samples(),
        now=now - timedelta(seconds=60),
    )
    assert store.metadata["task_shard_status"]["retrieval"] == {
        "question-1": "pending",
        "question-2": "pending",
        "question-3": "pending",
    }

    _update_question_progress(
        store, "retrieval", "question-1", "running",
        now=now - timedelta(seconds=45),
    )
    _update_question_progress(
        store, "retrieval", "question-1", "completed",
        now=now - timedelta(seconds=25),
    )
    _update_question_progress(
        store, "retrieval", "question-2", "running",
        now=now - timedelta(seconds=5),
    )
    store._save_metadata()

    snapshot = progress_snapshot(tmp_path, "question-progress")
    progress = next(row for row in snapshot["question_progress"] if row["phase"] == "retrieval")

    assert progress["total"] == 3
    assert progress["completed"] == 1
    assert progress["running"] == 1
    assert progress["pending"] == 1
    assert progress["current_task_id"] == "question-2"
    assert progress["current_question_number"] == 2
    assert progress["avg_seconds_per_question"] == 20.0
    assert progress["questions_per_minute"] == 1.0
    assert progress["eta_seconds"] == 40.0


def test_failed_branch_marks_unvisited_questions_skipped_and_stops(tmp_path):
    now = datetime.now(timezone.utc)
    store = ExperimentStore(tmp_path, "question-progress-failed")
    _initialize_question_progress(
        store, "retrieval", _samples(), now=now - timedelta(seconds=15)
    )
    _update_question_progress(
        store, "retrieval", "question-1", "running",
        now=now - timedelta(seconds=10),
    )
    _update_question_progress(
        store, "retrieval", "question-1", "failed",
        now=now - timedelta(seconds=5),
    )
    _stop_question_progress(store, "retrieval", now=now)

    snapshot = progress_snapshot(tmp_path, "question-progress-failed")
    progress = next(row for row in snapshot["question_progress"] if row["phase"] == "retrieval")
    shard = next(row for row in snapshot["task_shards"] if row["phase"] == "retrieval")

    assert progress["status"] == "failed"
    assert progress["failed"] == 1
    assert progress["skipped"] == 2
    assert progress["pending"] == 0
    assert shard["status"] == "failed"
    assert shard["skipped"] == 2
    assert shard["pending"] == 0


def test_preloaded_phase_context_is_sliced_to_one_question_without_crossing_ids():
    from ragbench.experiments.multiphase import _slice_question_phase_context

    sample = SimpleNamespace(task_id="question-2")
    context = {
        "chunk_input": {
            "configuration_id": "chunk-config",
            "artifact_id": "chunk-artifact",
            "records": [
                {"task_id": "question-1", "chunk_id": "q1-c1", "text": "first"},
                {"task_id": "question-2", "chunk_id": "q2-c1", "text": "second"},
                {"task_id": "question-2", "chunk_id": "q2-c2", "text": "second part"},
            ],
        },
        "stage_input": {
            "configuration_id": "qp-none",
            "artifact_ids": ["query-artifact"],
            "records": {
                0: {"transformed_query": "query for question one"},
                1: {"transformed_query": "query for question two"},
            },
        },
        "embedding_input": {
            "configuration_id": "embedding-config",
            "artifact_id": "selected-vectors",
            "query_artifact_id": "selected-query-vectors",
            "records": [
                {"task_id": "question-1", "chunk_id": "q1-c1", "vector": [1.0, 0.0]},
                {"task_id": "question-2", "chunk_id": "q2-c1", "vector": [0.0, 1.0]},
                {"task_id": "question-2", "chunk_id": "q2-c2", "vector": [0.5, 0.5]},
            ],
            "query_records": [
                {"task_id": "question-1", "vector": [1.0, 0.0]},
                {"task_id": "question-2", "vector": [0.0, 1.0]},
            ],
        },
    }

    sliced = _slice_question_phase_context(context, sample, question_index=1)

    assert [row["chunk_id"] for row in sliced["chunk_input"]["records"]] == [
        "q2-c1", "q2-c2"
    ]
    assert sliced["chunk_input"]["artifact_id"] == "chunk-artifact"
    assert sliced["stage_input"]["records"] == {
        0: {"transformed_query": "query for question two"}
    }
    assert [row["chunk_id"] for row in sliced["embedding_input"]["records"]] == [
        "q2-c1", "q2-c2"
    ]
    assert sliced["embedding_input"]["artifact_id"] == "selected-vectors"
    assert sliced["embedding_input"]["query_records"] == [
        {"task_id": "question-2", "vector": [0.0, 1.0]}
    ]


def test_preloaded_phase_context_rejects_missing_question_embeddings():
    from ragbench.experiments.multiphase import _slice_question_phase_context

    sample = SimpleNamespace(task_id="question-2")
    context = {
        "chunk_input": {
            "configuration_id": "chunk-config",
            "artifact_id": "chunk-artifact",
            "records": [
                {"task_id": "question-2", "chunk_id": "q2-c1", "text": "second"},
            ],
        },
        "embedding_input": {
            "configuration_id": "embedding-config",
            "artifact_id": "selected-vectors",
            "query_artifact_id": None,
            "records": [],
            "query_records": [],
        },
    }

    import pytest
    with pytest.raises(ValueError, match="one-to-one match"):
        _slice_question_phase_context(context, sample, question_index=0)
