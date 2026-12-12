import pytest

from ragbench.evaluation.metrics.retrieval import (
    f1_at_k,
    hit_rate_at_k,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_retrieval_metric_modules_share_consistent_at_k_semantics():
    retrieved = ["a", "b", "c"]
    relevant = ["a", "c"]

    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
    assert f1_at_k(retrieved, relevant, 3) == pytest.approx(0.8)
    assert hit_rate_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
    assert mrr_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
    assert map_at_k(retrieved, relevant, 3) == pytest.approx(5 / 6)
    assert 0 < ndcg_at_k(retrieved, relevant, 3) <= 1
