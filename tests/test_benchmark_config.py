import shutil

import pytest

from ragbench.core.configuration import (
    generate_phase_configs,
    load_benchmark_config,
    preflight,
)


def test_default_grids_expand_with_stable_ids_and_invalid_configs_reported():
    config = load_benchmark_config()
    summary = preflight(config)

    assert summary["phases"] == {
        "chunking": {"total": 7, "runnable": 7, "invalid": 0},
        "embedding": {"total": 1, "runnable": 1, "invalid": 0},
        "query_processing": {"total": 4, "runnable": 4, "invalid": 0},
        "retrieval": {"total": 8, "runnable": 8, "invalid": 0},
        "reranking": {"total": 3, "runnable": 3, "invalid": 0},
        "prompting": {"total": 4, "runnable": 4, "invalid": 0},
    }

    first = generate_phase_configs(config, "chunking")
    second = generate_phase_configs(config, "chunking")
    assert [row["configuration_id"] for row in first] == [
        row["configuration_id"] for row in second
    ]
    assert all(row["runnable"] for row in first)


def test_embedding_phase_has_one_configured_model():
    config = load_benchmark_config()
    rows = generate_phase_configs(config, "embedding")
    assert len(rows) == 1
    assert rows[0]["runnable"] is True
    assert rows[0]["configuration"]["model"] == config.settings.embedding_model


def test_query_decomposition_is_in_prompting():
    config = load_benchmark_config()
    prompting_rows = generate_phase_configs(config, "prompting")
    assert any(row["strategy"] == "query_decomposition" for row in prompting_rows)


def test_query_expansion_normalizes_methods_key_to_method():
    config = load_benchmark_config()
    expansion_rows = [
        row for row in generate_phase_configs(config, "query_processing")
        if row["strategy"] == "expansion"
    ]
    assert len(expansion_rows) == 1
    assert {row["configuration"]["method"] for row in expansion_rows} == {
        "llm_expansion",
    }
    assert all("methods" not in row["configuration"] for row in expansion_rows)


def test_public_api_exposes_configuration_helpers():
    import ragbench.api as api

    config = api.load_benchmark_config()
    assert api.generate_phase_configs(config, "embedding")
    assert api.benchmark_preflight(config)["phases"]["embedding"]["total"] == 1


def test_retrieval_pool_size_and_reranker_candidate_k():
    config = load_benchmark_config()
    retrieval_rows = generate_phase_configs(config, "retrieval")
    reranking_rows = generate_phase_configs(config, "reranking")
    assert retrieval_rows
    assert {row["configuration"]["candidate_k"] for row in retrieval_rows} == {20}
    assert {row["strategy"] for row in reranking_rows} == {"none", "cross_encoder", "llm"}
    by_strategy = {row["strategy"]: row["configuration"] for row in reranking_rows}
    assert by_strategy["cross_encoder"]["candidate_k"] == 20
    assert by_strategy["llm"]["candidate_k"] == 10


def test_config_rejects_reused_split_roles(tmp_path):
    source = load_benchmark_config().config_dir
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    dataset_path = tmp_path / "datasets" / "ragbench.yaml"
    dataset = dataset_path.read_text(encoding="utf-8")
    dataset = dataset.replace("confirmation: test", "confirmation: validation")
    dataset_path.write_text(dataset, encoding="utf-8")

    with pytest.raises(ValueError, match="must differ"):
        load_benchmark_config(tmp_path)


def test_unknown_phase_is_rejected():
    with pytest.raises(ValueError, match="Unknown phase"):
        generate_phase_configs(load_benchmark_config(), "unknown")


def test_chunking_grid_matches_seven_isolated_configurations():
    rows = generate_phase_configs(load_benchmark_config(), "chunking")
    strategies = {row["strategy"] for row in rows}
    assert strategies == {"fixed", "recursive", "sentence", "semantic"}

    fixed = [row["configuration"] for row in rows if row["strategy"] == "fixed"]
    assert [(r["chunk_size"], r["chunk_overlap"]) for r in fixed] == [
        (64, 13),
        (128, 26),
        (256, 51),
        (128, 0),
    ]
    recursive = [row["configuration"] for row in rows if row["strategy"] == "recursive"]
    assert [(r["chunk_size"], r["chunk_overlap"]) for r in recursive] == [(128, 26)]
    sentence = [row["configuration"] for row in rows if row["strategy"] == "sentence"]
    assert sentence == [{"chunk_size": 128, "overlap_sentences": 1}]
    semantic = [row["configuration"] for row in rows if row["strategy"] == "semantic"]
    assert [r["max_chunk_size"] for r in semantic] == [128]


def test_filtered_phase_grids_have_one_configuration_per_strategy():
    config = load_benchmark_config()
    for phase in ("query_processing", "reranking", "prompting"):
        rows = generate_phase_configs(config, phase)
        strategies = [row["strategy"] for row in rows]
        assert len(strategies) == len(set(strategies))
