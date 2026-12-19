from ragbench.core.configuration import generate_phase_configs, load_benchmark_config
from ragbench.experiments.runtime import chunking_panel_baselines


def test_chunking_panel_baselines_are_fixed_and_top_ten():
    config = load_benchmark_config()
    baseline_ids = chunking_panel_baselines(config)
    assert set(baseline_ids) == {"dense", "sparse", "hybrid"}

    rows = {
        row["configuration_id"]: row
        for row in generate_phase_configs(config, "retrieval")
    }
    selected = [rows[config_id]["configuration"] for config_id in baseline_ids.values()]
    assert all(int(row["top_k"]) == 10 for row in selected)
    assert all(int(row["candidate_k"]) == 20 for row in selected)
    assert rows[baseline_ids["dense"]]["configuration"]["similarity"] == "cosine"
    assert rows[baseline_ids["sparse"]]["configuration"]["algorithm"] == "BM25"
    assert rows[baseline_ids["hybrid"]]["configuration"]["fusion"].upper() == "RRF"
