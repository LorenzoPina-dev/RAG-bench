from ragbench.core.configuration import generate_phase_configs, load_benchmark_config


def test_default_screening_grids_are_bounded_and_cover_each_supported_strategy():
    config = load_benchmark_config()

    expected_counts = {
        "chunking": 7,
        "query_processing": 4,
        "retrieval": 8,
        "reranking": 3,
        "prompting": 4,
    }
    for phase, expected in expected_counts.items():
        rows = generate_phase_configs(config, phase)
        assert len(rows) == expected
        assert all(row["runnable"] for row in rows)

    assert {row["strategy"] for row in generate_phase_configs(config, "chunking")} == {
        "fixed", "recursive", "sentence", "semantic",
    }
    assert {row["strategy"] for row in generate_phase_configs(config, "retrieval")} == {
        "dense", "sparse", "hybrid",
    }
    assert {row["strategy"] for row in generate_phase_configs(config, "reranking")} == {
        "none", "cross_encoder", "llm",
    }


def test_explicit_cases_do_not_expand_as_cartesian_product():
    config = load_benchmark_config()
    rows = generate_phase_configs(config, "chunking")
    fixed = [row for row in rows if row["strategy"] == "fixed"]

    assert len(fixed) == 4
    assert {
        (row["configuration"]["chunk_size"], row["configuration"]["chunk_overlap"])
        for row in fixed
    } == {(64, 13), (128, 26), (256, 51), (128, 0)}
