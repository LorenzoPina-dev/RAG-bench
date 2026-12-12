from ragbench.datasets.loadersets.splitting import select_common_cohort, select_individual_cohorts


def test_common_cohort_is_intersection_of_all_chunk_grids_and_gold():
    counts = {
        "64": {"a": 25, "b": 12, "c": 21},
        "128": {"a": 22, "b": 25, "c": 19},
        "256": {"a": 20, "b": 23, "c": 22},
    }
    result = select_common_cohort(counts, {"a", "c"}, min_chunks=20)
    assert result["common_cohort"] == ["a"]
    assert result["under_min_by_config"]["64"] == ["b"]
    assert "gold_not_evaluable_or_conflicted" in result["excluded"]["b"]


def test_individual_cohorts_are_reported_separately():
    counts = {"64": {"a": 20, "b": 10}, "128": {"a": 10, "b": 25}}
    result = select_individual_cohorts(counts, {"a", "b"}, min_chunks=20)
    assert result == {"64": ["a"], "128": ["b"]}


def test_missing_count_is_zero_and_rejected():
    result = select_common_cohort({"64": {"a": 30}, "128": {}}, {"a"}, min_chunks=20)
    assert result["common_cohort"] == []
    assert "below_min_chunks:128:0" in result["excluded"]["a"]
