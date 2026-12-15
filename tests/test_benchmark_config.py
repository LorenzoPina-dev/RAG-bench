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
        "chunking": {"total": 44, "runnable": 43, "invalid": 1},
        "embedding": {"total": 1, "runnable": 1, "invalid": 0},
        "query_processing": {"total": 17, "runnable": 17, "invalid": 0},
        "retrieval": {"total": 35, "runnable": 35, "invalid": 0},
        "reranking": {"total": 9, "runnable": 9, "invalid": 0},
        "prompting": {"total": 10, "runnable": 10, "invalid": 0},
    }

    first = generate_phase_configs(config, "chunking")
    second = generate_phase_configs(config, "chunking")
    assert [row["configuration_id"] for row in first] == [
        row["configuration_id"] for row in second
    ]
    assert {
        row["reason"] for row in first if not row["runnable"]
    } == {
        "overlap_sentences_must_be_less_than_chunk_size",
    }


def test_embedding_phase_has_one_configured_model():
    config = load_benchmark_config()
    rows = generate_phase_configs(config, "embedding")
    assert len(rows) == 1
    assert rows[0]["runnable"] is True
    assert rows[0]["configuration"]["model"] == config.settings.embedding_model


def test_query_decomposition_is_owned_by_query_processing():
    config = load_benchmark_config()
    query_rows = generate_phase_configs(config, "query_processing")
    prompting_rows = generate_phase_configs(config, "prompting")
    assert any(row["strategy"] == "decomposition" for row in query_rows)
    assert all(row["strategy"] != "query_decomposition" for row in prompting_rows)


def test_retrieval_pool_size_is_fixed_and_reranker_cannot_change_it():
    config = load_benchmark_config()
    retrieval_rows = generate_phase_configs(config, "retrieval")
    reranking_rows = generate_phase_configs(config, "reranking")
    assert retrieval_rows
    assert {row["configuration"]["candidate_k"] for row in retrieval_rows} == {20}
    assert reranking_rows
    assert all("candidate_k" not in row["configuration"] for row in reranking_rows)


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


def test_chunking_grid_includes_hierarchical_and_sentence_window():
    rows = generate_phase_configs(load_benchmark_config(), "chunking")
    strategies = {row["strategy"] for row in rows}
    assert {"hierarchical", "sentence_window"}.issubset(strategies)
    hierarchical_sizes = {
        tuple(row["configuration"]["chunk_sizes"])
        for row in rows if row["strategy"] == "hierarchical"
    }
    assert hierarchical_sizes == {
        (2048, 512, 128),
        (1024, 256, 64),
    }
