import pytest

from ragbench.experiments.upstream_selection import (
    SelectionPolicy,
    rank_upstream_configurations,
    select_upstream_configurations,
)


def _record(config_id, ndcg, *, task_id="task-1", status="completed"):
    return {
        "configuration_id": config_id,
        "example_id": task_id,
        "status": status,
        "metrics": {"retrieval": {"sentence_strict": {"metrics": {"ndcg": ndcg}}}},
    }


def test_upstream_ranking_uses_phase_primary_metric_and_stable_ties():
    records = [
        _record("cfg-b", 0.8),
        _record("cfg-a", 0.8),
        _record("cfg-c", 0.4),
        _record("cfg-failed", 1.0, status="failed"),
        _record("cfg-null", None),
    ]
    ranked = rank_upstream_configurations(records, "retrieval")
    assert [row["configuration_id"] for row in ranked] == ["cfg-a", "cfg-b", "cfg-c"]
    assert [row["rank"] for row in ranked] == [1, 2, 3]


def test_top_best_k_and_all_selection_modes():
    records = [_record("a", 0.9), _record("b", 0.8), _record("c", 0.7)]
    assert [x["configuration_id"] for x in select_upstream_configurations(records, "retrieval")] == ["a"]
    assert [x["configuration_id"] for x in select_upstream_configurations(
        records, "retrieval", SelectionPolicy("best_k", 2)
    )] == ["a", "b"]
    assert [x["configuration_id"] for x in select_upstream_configurations(
        records, "retrieval", {"mode": "all"}
    )] == ["a", "b", "c"]


def test_prompting_selection_uses_generation_f1():
    records = [
        {"configuration_id": "p1", "example_id": "task-1", "metrics": {"generation": {"token_f1": 0.4}}},
        {"configuration_id": "p2", "example_id": "task-1", "metrics": {"generation": {"token_f1": 0.9}}},
    ]
    assert select_upstream_configurations(records, "prompting")[0]["configuration_id"] == "p2"


@pytest.mark.parametrize("mode,k", [("unknown", 1), ("best_k", 0), ("top", 0)])
def test_invalid_selection_policy_is_rejected(mode, k):
    with pytest.raises(ValueError):
        SelectionPolicy(mode=mode, k=k)



def test_ranking_uses_a_shared_evaluable_task_cohort():
    records = [
        _record("a", 0.9, task_id="t1"),
        _record("a", 0.1, task_id="t2"),
        _record("b", 0.8, task_id="t1"),
        _record("b", None, task_id="t2"),
    ]
    ranked = rank_upstream_configurations(records, "retrieval")
    assert [row["configuration_id"] for row in ranked] == ["a", "b"]
    assert all(row["n"] == 1 for row in ranked)
    assert all(row["common_task_ids"] == ["t1"] for row in ranked)



def test_chunking_selection_uses_gold_single_chunk_integrity():
    records = [
        {
            "configuration_id": "fragmented",
            "example_id": "task-1",
            "metrics": {"chunking": {"gold": {"gold_span_integrity_single_chunk": 0.4}}},
        },
        {
            "configuration_id": "preserved",
            "example_id": "task-1",
            "metrics": {"chunking": {"gold": {"gold_span_integrity_single_chunk": 0.9}}},
        },
    ]
    ranked = rank_upstream_configurations(records, "chunking")
    assert [row["configuration_id"] for row in ranked] == ["preserved", "fragmented"]


def test_embedding_selection_minimizes_invalid_vector_rate():
    records = [
        {
            "configuration_id": "bad-vectors",
            "example_id": "task-1",
            "metrics": {"embedding": {"invalid_vector_rate": 0.2}},
        },
        {
            "configuration_id": "valid-vectors",
            "example_id": "task-1",
            "metrics": {"embedding": {"invalid_vector_rate": 0.0}},
        },
    ]
    ranked = rank_upstream_configurations(records, "embedding")
    assert [row["configuration_id"] for row in ranked] == ["valid-vectors", "bad-vectors"]


def test_query_processing_selection_uses_transform_success_rate():
    records = [
        {
            "configuration_id": "intermittent",
            "example_id": "task-1",
            "metrics": {"query_processing": {"transform_success": 0.5}},
        },
        {
            "configuration_id": "reliable",
            "example_id": "task-1",
            "metrics": {"query_processing": {"transform_success": 1.0}},
        },
    ]
    ranked = rank_upstream_configurations(records, "query_processing")
    assert [row["configuration_id"] for row in ranked] == ["reliable", "intermittent"]
