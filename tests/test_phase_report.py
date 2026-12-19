"""Test della relazione di fase su dati sintetici (nessun modello, nessun download)."""

from __future__ import annotations

import random

import pandas as pd
import pytest

from ragbench.reporting.phase_report import genera_relazione_fase


def _frames(configs, n_tasks=40, *, cuad=False, seed=0, extra=None):
    """configs: {nome: (qualita' media, dict colonne config-level)}."""
    rng = random.Random(seed)
    task_rows, comp_rows = [], []
    for name, (quality, cfg) in configs.items():
        comp = {"configuration": name, "run_id": f"run-{name}", **cfg}
        comp_rows.append(comp)
        for i in range(n_tasks):
            value = min(1.0, max(0.0, quality + rng.gauss(0, 0.08)))
            row = {
                "configuration": name,
                "task_id": f"t{i:03d}",
                "retrieval.sentence_strict.metrics.ndcg": value,
                "retrieval.sentence_strict.metrics.recall": min(1.0, value + 0.1),
                "chunking_metrics.gold.gold_span_integrity_single_chunk": value,
                "query_processing_metrics.transform_success": value,
                "embedding_metrics.invalid_vector_rate": 0.0,
                "query_processing_metrics.transform_latency_s": 0.01,
                "embedding_metrics.embedding_latency_s": 0.1,
                "embedding_metrics.embedding_throughput_unique_texts_s": 10.0,
                "evidence_diagnostics.evidence_coverage_at_k": min(1.0, value + 0.05),
                "evidence_diagnostics.requested_k": cfg.get("top_k", 1),
                "evidence_diagnostics.retrieved_chunk_count": min(
                    cfg.get("top_k", 1), 5
                ),
                "evidence_diagnostics.token_coverage_at_k": min(1.0, 0.2 + 0.05 * cfg.get("top_k", 1)),
                "total_latency_s": 0.1 * (cfg.get("top_k", 1) or 1),
                "latency_scope": "retrieval_only",
            }
            if cuad:
                row["contract_id"] = f"c{i % 8}"
                row["question_template_id"] = f"q{i % 5}"
            if extra:
                row.update(extra(name, value, rng))
            task_rows.append(row)
    return pd.DataFrame(comp_rows), pd.DataFrame(task_rows)


def _run(tmp_path, fase, configs, **kw):
    cuad = kw.pop("cuad", False)
    extra = kw.pop("extra", None)
    comparison, tasks = _frames(configs, cuad=cuad, extra=extra)
    results = [{"manifest": {"cohort_hash": "abc123def4567890", "dataset_revision": "rev1", "sampling_seed": 42}}]
    return genera_relazione_fase(
        fase=fase, dataset="cuad" if cuad else "techqa", split="validation",
        comparison=comparison, task_frame=tasks, results=results, report_dir=tmp_path,
        latency_column="latency.retrieval_only.mean", latency_label="Latenza retrieval-only (s)",
        n_boot=200, seed=1, **kw,
    )


def test_retrieval_phase_ranks_known_best_and_writes_report(tmp_path):
    configs = {}
    for strategy, base in (("dense", 0.50), ("sparse", 0.40), ("hybrid", 0.70)):
        for k in (1, 5, 10):
            configs[f"{strategy}_top{k}"] = (base + 0.01 * k, {
                "retrieval": strategy, "top_k": k, "latency.retrieval_only.mean": 0.1 * k})
    summary = _run(tmp_path, "retrieval", configs)
    assert summary["warnings"] == []
    assert summary["best_configuration"] == "hybrid_top10"
    assert summary["primary_metric"].startswith("Sentence nDCG")
    assert summary["primary_metric_declared_a_priori"] is True
    text = (tmp_path / "relazione.md").read_text(encoding="utf-8")
    for section in ("## 1. Obiettivo", "## 4. Metodo statistico", "## 6. Discussione", "## 7. Minacce", "## 8. Conclusioni"):
        assert section in text
    assert "hybrid_top10" in text
    for figure in ("fig_ranking_primary.png", "fig_k_curves.png", "fig_coverage_curves.png",
                   "fig_strategy_comparison.png", "fig_paired_deltas.png", "fig_per_question.png", "fig_latency.png"):
        assert (tmp_path / figure).exists(), figure
    for table in ("ranking_primary", "metrics_ci", "paired_vs_baseline", "evaluability", "per_question_primary"):
        assert (tmp_path / "tables" / f"{table}.csv").exists(), table
    metric_labels = set(pd.read_csv(tmp_path / "tables" / "metrics_ci.csv")["metrica"])
    assert {"Requested K", "Retrieved Chunks@K"} <= metric_labels
    for figure in summary["figures"]:
        assert "Dataset: techqa" in figure["caption"] and "Split: validation" in figure["caption"]
        if figure["file"] == "fig_latency.png":
            assert "N osservazioni: 360" in figure["caption"]  # 40 task x 9 config, una latenza per query
        elif figure["file"] not in ("fig_by_contract.png", "fig_by_template.png"):
            assert "N osservazioni: 40" in figure["caption"], figure["file"]


def test_readable_labels_and_best_per_strategy_use_max_instead_of_average(tmp_path):
    configs = {
        "phase-dense-5": (0.45, {"strategy": "dense", "top_k": 5, "configuration_label": "dense · top_k=5"}),
        "phase-dense-10": (0.70, {"strategy": "dense", "top_k": 10, "configuration_label": "dense · top_k=10"}),
        "phase-sparse-10": (0.60, {"strategy": "sparse", "top_k": 10, "configuration_label": "sparse · top_k=10"}),
    }
    comparison, tasks = _frames(configs, n_tasks=30)
    strategy = comparison.set_index("configuration")["strategy"]
    label = comparison.set_index("configuration")["configuration_label"]
    tasks["strategy"] = tasks["configuration"].map(strategy)
    tasks["configuration_label"] = tasks["configuration"].map(label)
    summary = genera_relazione_fase(
        fase="retrieval", dataset="techqa", split="validation",
        comparison=comparison, task_frame=tasks,
        results=[{"manifest": {"cohort_hash": "abc123def4567890"}}],
        report_dir=tmp_path, n_boot=100, seed=1,
    )
    assert summary["warnings"] == []
    assert summary["best_configuration"] == "phase-dense-10"
    assert summary["best_configuration_label"] == "dense · top_k=10"
    rank = pd.read_csv(tmp_path / "tables" / "ranking_primary.csv").set_index("configuration")
    assert rank.loc["phase-dense-10", "configuration_label"] == "dense · top_k=10"
    best = pd.read_csv(tmp_path / "tables" / "best_config_per_strategy.csv").set_index("strategia")
    assert best.loc["dense", "configuration"] == "phase-dense-10"
    assert best.loc["dense", "configuration_label"] == "dense · top_k=10"
    assert best.loc["dense", "stima"] == pytest.approx(rank.loc["phase-dense-10", "estimate"])
    assert best.loc["dense", "stima"] > rank.loc["phase-dense-5", "estimate"]
    assert best.loc["dense", "n_configurazioni"] == 2
    assert best.loc["sparse", "configuration"] == "phase-sparse-10"
    text = (tmp_path / "relazione.md").read_text(encoding="utf-8")
    assert "dense · top_k=10" in text
    assert "`phase-dense-10`" not in text


def test_clearly_separated_best_is_not_tied_and_close_configs_are_tied(tmp_path):
    configs = {
        "baseline": (0.50, {"top_k": 5}),
        "almost_same": (0.505, {"top_k": 5}),
        "winner": (0.80, {"top_k": 5}),
    }
    summary = _run(tmp_path, "reranking", configs)
    assert summary["best_configuration"] == "winner"
    assert summary["statistically_indistinguishable_from_best"] == ["winner"]
    rank = pd.read_csv(tmp_path / "tables" / "ranking_primary.csv")
    assert list(rank["configuration"])[0] == "winner"


def test_close_top_two_reported_as_tied(tmp_path):
    configs = {"baseline": (0.40, {}), "a": (0.700, {}), "b": (0.702, {})}
    summary = _run(tmp_path, "query_processing", configs)
    assert set(summary["statistically_indistinguishable_from_best"]) == {"a", "b"}
    assert "non e' statisticamente distinguibile" in (tmp_path / "relazione.md").read_text(encoding="utf-8")


def test_cuad_uses_contract_clusters_and_writes_contract_template_views(tmp_path):
    configs = {f"recursive_{s}_{round(s * .2)}": (q, {"chunk_size": s})
               for s, q in ((64, 0.40), (128, 0.55), (256, 0.60))}
    summary = _run(tmp_path, "chunking", configs, cuad=True)
    assert summary["warnings"] == []
    rank = pd.read_csv(tmp_path / "tables" / "ranking_primary.csv")
    assert set(rank["estimand"]) == {"macro per contratto"}
    agg = pd.read_csv(tmp_path / "tables" / "aggregation_views.csv")
    assert {"macro_task", "macro_contratto", "macro_template"} <= set(agg.columns)
    assert (tmp_path / "tables" / "per_contract_primary.csv").exists()
    assert (tmp_path / "tables" / "per_template_primary.csv").exists()
    assert (tmp_path / "fig_by_template.png").exists() and (tmp_path / "fig_by_contract.png").exists()
    paired = pd.read_csv(tmp_path / "tables" / "paired_vs_baseline.csv")
    assert set(paired["unita_bootstrap"].dropna()) == {"cluster"}


def test_techqa_uses_task_level_bootstrap(tmp_path):
    summary = _run(tmp_path, "retrieval", {"baseline": (0.4, {}), "x": (0.6, {})})
    paired = pd.read_csv(tmp_path / "tables" / "paired_vs_baseline.csv")
    assert set(paired["unita_bootstrap"].dropna()) == {"task_id"}
    assert summary["baseline"] == "baseline"


def test_non_evaluable_tasks_are_excluded_not_counted_as_zero(tmp_path):
    configs = {"baseline": (0.5, {}), "other": (0.5, {})}
    comparison, tasks = _frames(configs, n_tasks=20)
    col = "retrieval.sentence_strict.metrics.ndcg"
    tasks.loc[tasks["task_id"].isin([f"t{i:03d}" for i in range(5)]) & (tasks["configuration"] == "other"), col] = None
    summary = genera_relazione_fase(
        fase="retrieval", dataset="techqa", split="validation", comparison=comparison,
        task_frame=tasks, results=[{"manifest": {}}], report_dir=tmp_path, n_boot=100)
    excl = pd.read_csv(tmp_path / "tables" / "evaluability.csv").set_index("configuration")
    assert excl.loc["other", "task_non_valutabili"] == 5
    assert excl.loc["baseline", "task_non_valutabili"] == 0
    paired = pd.read_csv(tmp_path / "tables" / "paired_vs_baseline.csv")
    row = paired[paired["chiave"] == "s_ndcg"].iloc[0]
    assert row["n_paired"] == 15 and row["n_dropped_unpaired"] == 5
    rank = pd.read_csv(tmp_path / "tables" / "ranking_primary.csv").set_index("configuration")
    assert rank.loc["other", "n"] == 15
    assert summary["warnings"] == []


def test_reranking_before_after_figure_uses_same_tasks(tmp_path):
    def extra(name, value, rng):
        return {"retrieval_before_reranking.sentence_strict.metrics.ndcg": max(0.0, value - 0.1),
                "retrieval_before_reranking.sentence_strict.metrics.recall": max(0.0, value - 0.05)}
    summary = _run(tmp_path, "reranking", {"baseline": (0.5, {}), "cross_encoder": (0.7, {})}, extra=extra)
    assert (tmp_path / "fig_before_after.png").exists()
    assert "Prima e dopo il reranking" in [f["title"] for f in summary["figures"]]


def test_context_budget_fixed_k_vs_budget_figure(tmp_path):
    def extra(name, value, rng):
        return {"evidence_before_context_budget.evidence_coverage_at_k": min(1.0, value + 0.2),
                "evidence_diagnostics.retrieved_token_count": 300.0}
    configs = {f"hybrid_top10_budget{b}": (q, {"context_budget_tokens": b})
               for b, q in ((512, 0.3), (1024, 0.5), (2048, 0.7))}
    summary = _run(tmp_path, "context_budget", configs, extra=extra)
    assert summary["primary_metric"] == "Gold Evidence Coverage@K"
    assert summary["best_configuration"] == "hybrid_top10_budget2048"
    assert (tmp_path / "fig_before_after.png").exists()
    assert (tmp_path / "fig_k_curves.png").exists()


def test_report_never_raises_when_a_figure_fails(tmp_path, monkeypatch):
    import ragbench.reporting.phase_report as phase_report
    def boom(*a, **k):
        raise RuntimeError("plot failed")
    monkeypatch.setattr(phase_report, "_fig_boxplot", boom)
    summary = _run(tmp_path, "retrieval", {"baseline": (0.4, {}), "x": (0.6, {})})
    assert any("fig boxplot" in w for w in summary["warnings"])
    assert (tmp_path / "relazione.md").exists()


def test_missing_primary_metric_returns_warning_instead_of_crashing(tmp_path):
    comparison = pd.DataFrame([{"configuration": "a"}])
    tasks = pd.DataFrame([{"configuration": "a", "task_id": "t1", "other": 1.0}])
    summary = genera_relazione_fase(
        fase="retrieval", dataset="techqa", split="validation", comparison=comparison,
        task_frame=tasks, results=[{}], report_dir=tmp_path, n_boot=50)
    assert summary["primary_metric"] is None
    assert summary["warnings"]


def test_final_report_summarizes_latest_phase_reports_without_mixing_datasets(tmp_path):
    import json
    from ragbench.reporting import genera_report_finale

    def phase(name, stamp, best, ties):
        d = tmp_path / "techqa" / "phase_reports" / name / stamp
        d.mkdir(parents=True)
        (d / "relazione.md").write_text("x", encoding="utf-8")
        (d / "phase_report.json").write_text(json.dumps({
            "phase": name, "split": "validation", "n_configurations": 3,
            "relazione_summary": {"primary_metric": "m", "best_configuration": best, "best_estimate": 0.5,
                                  "best_ci": [0.4, 0.6], "statistically_indistinguishable_from_best": ties, "n_tasks": 10}}),
            encoding="utf-8")

    phase("chunking", "20260101T000000", "old_cfg", ["old_cfg"])   # run piu' vecchia: ignorata
    phase("chunking", "20260102T000000", "recursive_128_26", ["recursive_128_26"])
    phase("retrieval", "20260102T000000", "hybrid_top10", ["hybrid_top10", "dense_top10"])
    other = tmp_path / "cuad" / "phase_reports" / "chunking" / "20260102T000000"
    other.mkdir(parents=True)
    (other / "phase_report.json").write_text(json.dumps({"phase": "chunking", "split": "validation", "relazione_summary": {"best_configuration": "cuad_cfg"}}), encoding="utf-8")

    out = genera_report_finale(dataset="techqa", split="validation", output_root=tmp_path)
    text = open(out["report"], encoding="utf-8").read()
    assert out["phases"] == ["chunking", "retrieval"]
    assert "recursive_128_26" in text and "old_cfg" not in text and "cuad_cfg" not in text
    assert "pari merito con: dense_top10" in text
    assert "non e' un risultato misurato" in text
    assert genera_report_finale(dataset="cuad", split="test", output_root=tmp_path) is None
