import shutil

import pytest

from ragbench_rag.benchmark_config import (
    generate_phase_configs,
    load_benchmark_config,
    preflight,
)


def test_default_grids_expand_with_stable_ids_and_invalid_configs_reported():
    config = load_benchmark_config()
    summary = preflight(config)

    assert summary["phases"] == {
        "chunking": {"total": 39, "runnable": 38, "invalid": 1},
        "query_processing": {"total": 14, "runnable": 14, "invalid": 0},
        "retrieval": {"total": 35, "runnable": 35, "invalid": 0},
        "reranking": {"total": 27, "runnable": 27, "invalid": 0},
        "prompting": {"total": 19, "runnable": 19, "invalid": 0},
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
