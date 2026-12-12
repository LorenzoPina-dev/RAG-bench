from ragbench.experiments import configurazioni_esperimento


def test_context_budget_level_builds_fixed_k_configurations(monkeypatch):
    monkeypatch.setenv("CONTEXT_BUDGETS", "256,512")
    configs = configurazioni_esperimento("context_budget", dataset_config="techqa")
    assert [cfg.nome for cfg in configs] == [
        "hybrid_top10_budget256",
        "hybrid_top10_budget512",
    ]
    assert {cfg.top_k for cfg in configs} == {10}
    assert {cfg.retrieval for cfg in configs} == {"hybrid"}
    assert {cfg.context_budget_tokens for cfg in configs} == {256, 512}
    assert len({cfg.chunker_kwargs["chunk_size"] for cfg in configs}) == 1
