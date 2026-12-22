from types import SimpleNamespace

import pytest

from ragbench.pipeline.executor import PipelineRAG


def test_pipeline_rejects_candidate_from_another_task():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    foreign = SimpleNamespace(
        metadata={"question_id": 0, "task_id": "task-foreign"}
    )
    with pytest.raises(RuntimeError, match="task_id"):
        pipeline._verifica_isolamento_task([foreign], 0)


def test_pipeline_fails_closed_when_task_provenance_is_missing():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    missing = SimpleNamespace(metadata={"question_id": 0})
    with pytest.raises(RuntimeError, match="task_id"):
        pipeline._verifica_isolamento_task([missing], 0)


def test_pipeline_rejects_candidate_from_another_question():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    foreign = SimpleNamespace(
        metadata={"question_id": 1, "task_id": "task-expected"}
    )
    with pytest.raises(RuntimeError, match="question_id"):
        pipeline._verifica_isolamento_task([foreign], 0)



def test_per_question_mode_reuses_prebuilt_task_scoped_index(monkeypatch):
    from ragbench.pipeline.retrieval_runtime import RetrievalRuntime

    node = SimpleNamespace(
        metadata={"question_id": 0, "task_id": "task-1", "chunk_id": "chunk-1"}
    )
    index = SimpleNamespace(
        _question_scoped=True,
        index=object(),
        nodes=[node],
    )
    cfg = SimpleNamespace(
        retrieval="dense",
        retrieval_mode="per_question",
        pool_size=10,
        sparse_top_k=None,
        hybrid_fusion="RRF",
        dense_weight=0.5,
        weighted_fusion_method="normalized_scores",
        retrieval_similarity="cosine",
    )
    runtime = RetrievalRuntime(
        index,
        cfg,
        nodes_by_question={0: [node]},
        task_ids={0: "task-1"},
        alignments={},
    )
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        return "reused-question-index"

    monkeypatch.setattr(runtime, "_build", build)

    result = runtime.retriever_for_question_isolated(0)

    assert result == "reused-question-index"
    assert len(calls) == 1
    assert calls[0]["index"] is index
    assert calls[0]["filters"] is None
    assert calls[0]["nodes"] == [node]
    assert runtime._temp_indices == {}



def test_progress_snapshot_includes_task_shard_failure_lineage(tmp_path):
    import json

    from ragbench.experiments.runtime import progress_snapshot

    root = tmp_path / "experiments"
    experiment_id = "experiment-test"
    shard_id = f"{experiment_id}__task_chunking_abc123"
    root_store = root / experiment_id
    shard_store = root / shard_id
    root_store.mkdir(parents=True)
    shard_store.mkdir(parents=True)

    (root_store / "metadata.json").write_text(
        json.dumps({
            "experiment_id": experiment_id,
            "task_shard_experiments": {"chunking": {"task-1": shard_id}},
            "task_shard_status": {"chunking": {"task-1": "failed"}},
        }),
        encoding="utf-8",
    )
    failure = "ValueError: synthetic chunker failure"
    (shard_store / "metadata.json").write_text(
        json.dumps({
            "experiment_id": shard_id,
            "task_shard": True,
            "task_shard_phase": "chunking",
            "task_shard_task_id": "task-1",
            "lineage_nodes": {
                "chunking:recursive:node-1": {
                    "phase": "chunking",
                    "configuration_id": "recursive",
                    "status": "failed",
                    "failure_reason": failure,
                    "events": [{
                        "status": "failed",
                        "failure_reason": failure,
                        "timestamp": "2026-12-22T00:00:00+00:00",
                    }],
                },
            },
        }),
        encoding="utf-8",
    )

    snapshot = progress_snapshot(root, experiment_id)

    shard_nodes = [
        node for node in snapshot["nodes"]
        if node.get("experiment") == shard_id
    ]
    assert len(shard_nodes) == 1
    assert shard_nodes[0]["events"][-1]["failure_reason"] == failure



def test_progress_snapshot_exposes_task_shard_error_even_without_lineage_node(tmp_path):
    import json

    from ragbench.experiments.runtime import progress_snapshot

    root = tmp_path / "experiments"
    experiment_id = "experiment-early-failure"
    shard_id = f"{experiment_id}__task_chunking_early"
    root_store = root / experiment_id
    shard_store = root / shard_id
    root_store.mkdir(parents=True)
    shard_store.mkdir(parents=True)

    (root_store / "metadata.json").write_text(
        json.dumps({
            "experiment_id": experiment_id,
            "task_shard_experiments": {"chunking": {"task-1": shard_id}},
            "task_shard_status": {"chunking": {"task-1": "failed"}},
        }),
        encoding="utf-8",
    )
    (shard_store / "metadata.json").write_text(
        json.dumps({
            "experiment_id": shard_id,
            "task_shard": True,
            "task_shard_phase": "chunking",
            "task_shard_task_id": "task-1",
            "task_shard_error": {
                "phase": "chunking",
                "task_id": "task-1",
                "error_type": "ValueError",
                "error": "The selected cohort contains no source documents.",
                "timestamp": "2026-12-22T00:00:00+00:00",
            },
        }),
        encoding="utf-8",
    )

    snapshot = progress_snapshot(root, experiment_id)
    errors = [
        node for node in snapshot["nodes"]
        if str(node.get("node_id", "")).startswith("task-shard-error:")
    ]

    assert len(errors) == 1
    assert errors[0]["events"][0]["failure_reason"] == (
        "ValueError: The selected cohort contains no source documents."
    )
