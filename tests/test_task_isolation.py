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
