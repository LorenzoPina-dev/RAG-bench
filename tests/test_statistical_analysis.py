import pytest

from statistical_analysis import paired_bootstrap, paired_cluster_bootstrap, paired_crossed_cluster_bootstrap, summarize


def test_paired_bootstrap_requires_same_task_ids():
    with pytest.raises(ValueError, match="stessi task_id"):
        paired_bootstrap({"a": 1.0}, {"b": 2.0})


def test_paired_bootstrap_uses_paired_differences():
    result = paired_bootstrap({"a": 0.2, "b": 0.4}, {"a": 0.3, "b": 0.5}, n_boot=100, seed=1)
    assert result["delta_mean"] == pytest.approx(0.1)
    assert result["bootstrap_unit"] == "task_id"


def test_cluster_bootstrap_samples_clusters():
    a = {"t1": 0.0, "t2": 0.0, "t3": 0.0, "t4": 0.0}
    b = {"t1": 1.0, "t2": 1.0, "t3": 2.0, "t4": 2.0}
    clusters = {"t1": "c1", "t2": "c1", "t3": "c2", "t4": "c2"}
    result = paired_cluster_bootstrap(a, b, clusters, n_boot=100, seed=1)
    assert result["delta_mean"] == pytest.approx(1.5)
    assert result["n_clusters"] == 2 and result["bootstrap_unit"] == "cluster"


def test_crossed_cluster_bootstrap_reports_both_dimensions():
    a = {"t1": 0, "t2": 0, "t3": 0, "t4": 0}
    b = {"t1": 1, "t2": 1, "t3": 2, "t4": 2}
    contracts = {"t1": "c1", "t2": "c1", "t3": "c2", "t4": "c2"}
    templates = {"t1": "q1", "t2": "q2", "t3": "q1", "t4": "q2"}
    result = paired_crossed_cluster_bootstrap(a, b, contracts, templates, n_boot=100, seed=3)
    assert result["bootstrap_unit"] == "crossed_contract_template_pigeonhole"
    assert result["n_contracts"] == 2 and result["n_templates"] == 2


def test_summarize_percentiles_and_empty_values():
    result = summarize([1, 2, 3, 4])
    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)
    assert result["p25"] == pytest.approx(1.75)
    assert summarize([])["n"] == 0
