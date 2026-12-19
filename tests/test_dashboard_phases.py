import pandas as pd
import pytest

from ragbench.experiments.dashboard_phases import best_configuration_per_strategy


def test_best_configuration_per_strategy_picks_max_configuration_not_average():
    frame = pd.DataFrame([
        {"phase": "retrieval", "task_id": "t1", "strategy": "dense",
         "configuration": "phase-dense-low", "configuration_label": "dense · top_k=5",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 1.0},
        {"phase": "retrieval", "task_id": "t2", "strategy": "dense",
         "configuration": "phase-dense-low", "configuration_label": "dense · top_k=5",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 0.0},
        {"phase": "retrieval", "task_id": "t1", "strategy": "dense",
         "configuration": "phase-dense-high", "configuration_label": "dense · top_k=10",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 0.9},
        {"phase": "retrieval", "task_id": "t2", "strategy": "dense",
         "configuration": "phase-dense-high", "configuration_label": "dense · top_k=10",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 0.8},
        {"phase": "retrieval", "task_id": "t1", "strategy": "sparse",
         "configuration": "phase-sparse", "configuration_label": "sparse · top_k=10",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 0.7},
        {"phase": "retrieval", "task_id": "t2", "strategy": "sparse",
         "configuration": "phase-sparse", "configuration_label": "sparse · top_k=10",
         "metrics.retrieval.sentence_strict.metrics.ndcg": 0.7},
    ])
    metric = "metrics.retrieval.sentence_strict.metrics.ndcg"
    best = best_configuration_per_strategy(frame, "retrieval", metric).set_index("strategy")
    assert best.loc["dense", "configuration"] == "phase-dense-high"
    assert best.loc["dense", "configuration_label"] == "dense · top_k=10"
    assert best.loc["dense", "value"] == pytest.approx(0.85)
    assert best.loc["dense", "n_configurations"] == 2
    assert best.loc["dense", "n_tasks"] == 2
    assert best.loc["sparse", "configuration"] == "phase-sparse"
    assert best.loc["sparse", "value"] == pytest.approx(0.7)
