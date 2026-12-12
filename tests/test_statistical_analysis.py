import pytest

from ragbench.analysis.statistical_tests import paired_bootstrap, paired_cluster_bootstrap, paired_crossed_cluster_bootstrap, summarize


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



def test_cluster_bootstrap_equal_weights_contracts_not_task_counts():
    # Contract A has one question with delta 0; contract B has three questions
    # with delta 2. Task-weighted mean is 1.5, contract macro is 1.0.
    a = {"a1": 0.0, "b1": 0.0, "b2": 0.0, "b3": 0.0}
    b = {"a1": 0.0, "b1": 2.0, "b2": 2.0, "b3": 2.0}
    clusters = {"a1": "contract-a", "b1": "contract-b", "b2": "contract-b", "b3": "contract-b"}
    result = paired_cluster_bootstrap(a, b, clusters, n_boot=500, seed=7)
    assert result["delta_mean"] == pytest.approx(1.0)
    assert result["task_weighted_delta_mean"] == pytest.approx(1.5)
    assert result["bootstrap_estimand"] == "equal_weighted_mean_of_cluster_task_means"


def test_bootstrap_rejects_nonfinite_values_and_invalid_parameters():
    with pytest.raises(ValueError, match="non finiti"):
        paired_bootstrap({"a": 0.0}, {"a": float("nan")})
    with pytest.raises(ValueError, match="alpha"):
        paired_bootstrap({"a": 0.0}, {"a": 1.0}, alpha=1.0)
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap({"a": 0.0}, {"a": 1.0}, n_boot=0)



def test_paired_bootstrap_reports_cohen_dz_and_hedges_gz():
    result = paired_bootstrap(
        {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0},
        {"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0},
        n_boot=200,
        seed=3,
    )
    assert result["cohens_dz"] is not None
    assert result["hedges_gz"] is not None
    assert abs(result["hedges_gz"]) < abs(result["cohens_dz"])


def test_cluster_bootstrap_effect_size_uses_contract_macro_deltas():
    a = {"a1": 0.0, "b1": 0.0, "b2": 0.0, "b3": 0.0, "c1": 0.0}
    b = {"a1": 0.0, "b1": 1.0, "b2": 2.0, "b3": 3.0, "c1": 4.0}
    clusters = {"a1": "contract-a", "b1": "contract-b", "b2": "contract-b", "b3": "contract-b", "c1": "contract-c"}
    result = paired_cluster_bootstrap(a, b, clusters, n_boot=200, seed=3)
    assert result["cluster_macro_cohens_dz"] is not None
    assert result["cluster_macro_hedges_gz"] is not None
    assert result["task_weighted_cohens_dz"] is not None
