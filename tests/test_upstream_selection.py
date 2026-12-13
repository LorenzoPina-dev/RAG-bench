import pytest

from ragbench.experiments.upstream_selection import (
    SelectionPolicy,
    rank_upstream_configurations,
    select_upstream_configurations,
)


def _record(config_id, ndcg, *, status="completed"):
    return {
        "configuration_id": config_id,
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
        {"configuration_id": "p1", "metrics": {"generation": {"token_f1": 0.4}}},
        {"configuration_id": "p2", "metrics": {"generation": {"token_f1": 0.9}}},
    ]
    assert select_upstream_configurations(records, "prompting")[0]["configuration_id"] == "p2"


@pytest.mark.parametrize("mode,k", [("unknown", 1), ("best_k", 0), ("top", 0)])
def test_invalid_selection_policy_is_rejected(mode, k):
    with pytest.raises(ValueError):
        SelectionPolicy(mode=mode, k=k)
