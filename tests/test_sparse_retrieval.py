from types import SimpleNamespace

import pytest

import ragbench.pipeline.retrieval_runtime as retrieval_runtime
from ragbench.pipeline.retrieval_runtime import RetrievalRuntime


def _node(question_id, task_id, chunk_id):
    return SimpleNamespace(
        metadata={
            "question_id": question_id,
            "task_id": task_id,
            "chunk_id": chunk_id,
        }
    )


def _sparse_config(mode="controlled"):
    return SimpleNamespace(
        retrieval="sparse",
        retrieval_mode=mode,
        pool_size=5,
        sparse_top_k=5,
        hybrid_fusion="RRF",
        dense_weight=0.5,
        weighted_fusion_method="normalized_scores",
        retrieval_similarity="cosine",
    )


@pytest.mark.parametrize("mode", ["controlled", "per_question"])
def test_sparse_retrieval_uses_question_scoped_bm25_without_vector_index(
    monkeypatch, mode
):
    question_a = _node(0, "task-a", "chunk-a")
    question_b = _node(1, "task-b", "chunk-b")
    shared_indice = SimpleNamespace(index=None, nodes=[question_a, question_b])
    calls = []

    def fake_bm25(nodes, top_k, *, persist_dir=None):
        calls.append((list(nodes), top_k, persist_dir))
        return {"scoped_chunk_ids": [node.metadata["chunk_id"] for node in nodes]}

    monkeypatch.setattr(retrieval_runtime, "build_bm25_retriever", fake_bm25)
    runtime = RetrievalRuntime(
        shared_indice,
        _sparse_config(mode),
        nodes_by_question={0: [question_a], 1: [question_b]},
        task_ids={0: "task-a", 1: "task-b"},
        alignments={},
    )

    retriever = (
        runtime.retriever_for_question_controlled(0)
        if mode == "controlled"
        else runtime.retriever_for_question_isolated(0)
    )

    assert retriever == {"scoped_chunk_ids": ["chunk-a"]}
    assert len(calls) == 1
    assert calls[0][1] == 5
    assert [node.metadata["task_id"] for node in calls[0][0]] == ["task-a"]
    assert calls[0][2] is not None
    assert calls[0][2].parts[-2] == ".bm25-cache"
    assert runtime._temp_indices == {}



def test_bm25_retriever_is_loaded_once_and_reused_across_task_techniques(monkeypatch):
    shared_cache = {}
    node = _node(0, "task-a", "chunk-a")
    indice = SimpleNamespace(index=None, nodes=[node])
    calls = []

    class FakeBM25:
        def __init__(self, top_k):
            self.similarity_top_k = top_k

    def fake_bm25(nodes, top_k, *, persist_dir=None):
        calls.append((list(nodes), top_k, persist_dir))
        return FakeBM25(top_k)

    monkeypatch.setattr(retrieval_runtime, "build_bm25_retriever", fake_bm25)

    first_runtime = RetrievalRuntime(
        indice,
        _sparse_config("per_question"),
        nodes_by_question={0: [node]},
        task_ids={0: "task-a"},
        alignments={},
        shared_retriever_cache=shared_cache,
    )
    second_runtime = RetrievalRuntime(
        indice,
        _sparse_config("per_question"),
        nodes_by_question={0: [node]},
        task_ids={0: "task-a"},
        alignments={},
        shared_retriever_cache=shared_cache,
    )

    first = first_runtime._shared_bm25_retriever([node], 5)
    second = second_runtime._shared_bm25_retriever([node], 12)

    assert first is second
    assert len(calls) == 1
    assert second.similarity_top_k == 12
