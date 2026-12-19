"""Report e analisi statistica delle run RAG-bench."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
import uuid
import os
import random
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import ragbench.config as config
from ragbench.analysis.statistical_tests import (
    paired_bootstrap, paired_cluster_bootstrap, paired_crossed_cluster_bootstrap,
)
from ragbench.evaluation.metrics import percentile
from ragbench.storage.runs import RunStore


def carica_run(run_id: str, store: Optional[RunStore] = None) -> Dict[str, Any]:
    store = store or RunStore()
    manifest = store.carica_manifest(run_id)
    risultati = store.carica_risultati(run_id)
    if not manifest or not risultati:
        raise FileNotFoundError(f"Run non trovata o incompleta: {run_id}")
    dettagli = []
    path = os.path.join(store.percorso(run_id), "details.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            dettagli = [json.loads(riga) for riga in fh if riga.strip()]
    return {"manifest": manifest, "results": risultati, "details": dettagli}


def _stat_metriche(blocco: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "n_valutabili": blocco.get("n_valutabili"),
        "n_non_valutabili": blocco.get("n_non_valutabili"),
        "motivi_esclusione": blocco.get("motivi_esclusione"),
    }
    for nome, stat in (blocco.get("metriche") or {}).items():
        for statistic in (
            "mean", "median", "std", "min", "max",
            "p25", "p50", "p75", "p90", "p95",
        ):
            out[f"{nome}_{statistic}"] = stat.get(statistic)
    return out


def riepilogo_run(run_id: str, store: Optional[RunStore] = None) -> Dict[str, Any]:
    run = carica_run(run_id, store=store)
    risultati = run["results"]
    riga: Dict[str, Any] = {
        "run_id": run_id,
        "experiment": run["manifest"].get("experiment_name"),
        "dataset": run["manifest"].get("dataset"),
        "dataset_subset": run["manifest"].get("dataset_subset"),
        "split": run["manifest"].get("split"),
        "status": run["manifest"].get("status"),
        "config": json.dumps(risultati.get("config"), default=str),
        "retrieval_mode": risultati.get("retrieval_mode"),
        "k_effettivo": risultati.get("k_effettivo"),
        "candidate_pool": risultati.get("candidate_pool"),
        "num_campioni": risultati.get("num_campioni"),
    }
    for livello in (
        "chunk_strict",
        "chunk_inclusive",
        "sentence_strict",
        "sentence_inclusive",
    ):
        for chiave, valore in _stat_metriche(
            risultati.get("retrieval", {}).get(livello, {})
        ).items():

            riga[f"{livello}_{chiave}"] = valore
    for nome, stat in (risultati.get("retrieval", {}).get("evidence") or {}).items():
        for statistic in (
            "mean", "median", "std", "min", "max",
            "p25", "p50", "p75", "p90", "p95", "n",
        ):
            riga[f"{nome}_{statistic}"] = stat.get(statistic)
    for nome, valore in (risultati.get("ragas") or {}).items():
        riga[f"ragas_{nome}"] = valore
    riga["ragas_reason"] = risultati.get("ragas_reason")
    for nome, valore in (risultati.get("performance") or {}).items():
        riga[f"perf_{nome}"] = valore
    return riga


def _bootstrap_ci(
    valori: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Optional[Dict[str, float]]:
    if not valori:
        return None
    rng = random.Random(seed)
    medie = []
    n = len(valori)
    for _ in range(n_boot):
        campione = [valori[rng.randrange(n)] for _ in range(n)]
        medie.append(mean(campione))
    medie.sort()
    return {
        "mean": mean(valori),
        "ci_low": medie[int((alpha / 2) * n_boot)],
        "ci_high": medie[int((1 - alpha / 2) * n_boot) - 1],
        "n": n,
    }


def _valori_per_query(
    run: Dict[str, Any], livello: str, metrica: str
) -> Dict[str, float]:
    """Extract paired per-task metrics from IR or evidence diagnostics."""
    out: Dict[str, float] = {}
    for riga in run["details"]:
        if livello in ("evidence", "evidence_inclusive", "evidence_strict"):
            diagnostics = riga.get("evidence_diagnostics") or {}
            if livello == "evidence_strict":
                blocco = diagnostics.get("gold_evidence_strict") or {}
            elif livello == "evidence_inclusive":
                blocco = diagnostics.get("gold_evidence_inclusive") or {}
            else:
                blocco = diagnostics
            if blocco.get("evaluable") is False:
                continue
            valore = blocco.get(metrica)
        else:
            blocco = (riga.get("retrieval") or {}).get(livello) or {}
            if not blocco.get("evaluable"):
                continue
            valore = (blocco.get("metrics") or {}).get(metrica)
        if isinstance(valore, (int, float)):
            out[_id_query(riga)] = float(valore)
    return out


def _id_query(riga: Dict[str, Any]) -> str:
    """Use a per-question key; sample_id may identify a source document shared by queries."""
    query_id = riga.get("task_id")
    if query_id in (None, ""):
        query_id = riga.get("question_id")
    if query_id in (None, ""):
        query_id = riga.get("sample_id")
    if query_id is None:
        raise ValueError("Dettaglio senza question_id né sample_id")
    return str(query_id)


def verifica_stessa_coorte(run_a, run_b):
    ma = run_a["manifest"]
    mb = run_b["manifest"]
    campi = (
        "dataset",
        "dataset_subset",
        "split",
        "sampling_seed",
        "num_samples",
    )
    for campo in campi:
        if ma.get(campo) != mb.get(campo):
            raise ValueError(
                f"Run non confrontabili: {campo} differente: "
                f"{ma.get(campo)} vs {mb.get(campo)}"
            )
    config_a = ma.get("config") or {}
    config_b = mb.get("config") or {}

    for campo in ("dataset_revision", "sampling_strategy"):
        valore_a = ma.get(campo, config_a.get(campo))
        valore_b = mb.get(campo, config_b.get(campo))
        if valore_a != valore_b:
            raise ValueError(
                f"Run non confrontabili: {campo} differente: "
                f"{valore_a} vs {valore_b}"
            )
    for campo in ("cohort_hash", "contract_ids", "template_ids"):
        valore_a, valore_b = ma.get(campo), mb.get(campo)
        if valore_a and valore_b and valore_a != valore_b:
            raise ValueError(f"Run non confrontabili: {campo} differente.")
    if ma.get("source_fingerprint") != mb.get("source_fingerprint"):
        raise ValueError("Run non confrontabili: codice sorgente differente.")
    ids_a_list = [_id_query(row) for row in run_a["details"]]
    ids_b_list = [_id_query(row) for row in run_b["details"]]
    if len(ids_a_list) != len(set(ids_a_list)) or len(ids_b_list) != len(set(ids_b_list)):
        raise ValueError("task_id non univoco nelle run appaiate")
    manifest_ids_a = set(map(str, ma.get("task_ids") or []))
    manifest_ids_b = set(map(str, mb.get("task_ids") or []))
    if manifest_ids_a and manifest_ids_a != set(ids_a_list):
        raise ValueError("Run A: manifest.task_ids non coincide con details.")
    if manifest_ids_b and manifest_ids_b != set(ids_b_list):
        raise ValueError("Run B: manifest.task_ids non coincide con details.")
    ids_a, ids_b = set(ids_a_list), set(ids_b_list)
    if ids_a != ids_b:
        raise ValueError(
            "Le run non contengono esattamente "
            "gli stessi campioni."
        )


def _cluster_per_task(
    run: Dict[str, Any], field: str, included_task_ids: Optional[set[str]] = None
) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for row in run["details"]:
        task_id = _id_query(row)
        if included_task_ids is not None and task_id not in included_task_ids:
            continue
        value = row.get(field)
        if value in (None, ""):
            raise ValueError(f"Run CuAD: {field} mancante per task {task_id}")
        mapping[task_id] = str(value)
    return mapping


def confronto_paired(
    run_a: Dict[str, Any], run_b: Dict[str, Any], livello: str, metrica: str
) -> Optional[Dict[str, Any]]:
    """Appaiamento rigoroso: task-level TechQA, cluster CuAD per contratto.

    Per CuAD riporta anche analisi di sensibilità per template e bootstrap
    incrociato contract×template (pigeonhole). Delta sempre baseline - variante.
    """
    verifica_stessa_coorte(run_a, run_b)
    a = _valori_per_query(run_a, livello, metrica)
    b = _valori_per_query(run_b, livello, metrica)
    if set(a) != set(b):
        raise ValueError(
            "Run non confrontabili: insieme dei task valutabili differente "
            f"({len(a)} vs {len(b)}). Non viene usata l'intersezione."
        )
    if not a:
        return None

    dataset = str((run_a["manifest"].get("dataset_subset") or "")).lower()
    if dataset != "cuad":
        return paired_bootstrap(b, a)

    paired_task_ids = set(a)
    contracts_a = _cluster_per_task(run_a, "contract_id", paired_task_ids)
    contracts_b = _cluster_per_task(run_b, "contract_id", paired_task_ids)
    templates_a = _cluster_per_task(run_a, "question_template_id", paired_task_ids)
    templates_b = _cluster_per_task(run_b, "question_template_id", paired_task_ids)
    for label, left, right in (
        ("contract_id", contracts_a, contracts_b),
        ("question_template_id", templates_a, templates_b),
    ):
        if left != right:
            raise ValueError(f"Run non confrontabili: mapping {label} differente.")

    primary = paired_cluster_bootstrap(b, a, contracts_a)
    template_sensitivity = paired_cluster_bootstrap(b, a, templates_a)
    crossed = paired_crossed_cluster_bootstrap(b, a, contracts_a, templates_a)
    return {
        **primary,
        "primary": primary,
        "template_sensitivity": template_sensitivity,
        "crossed_cluster_sensitivity": crossed,
    }


def confronta_run(run_ids: Sequence[str]) -> List[Dict[str, Any]]:
    store = RunStore()
    righe = [riepilogo_run(run_id) for run_id in run_ids]
    df = pd.DataFrame(righe)
    colonne = [
        "run_id",
        "experiment",
        "dataset_subset",
        "split",
        "retrieval_mode",
        "k_effettivo",
        "chunk_strict_recall_mean",
        "chunk_inclusive_recall_mean",
        "sentence_strict_recall_mean",
        "sentence_strict_f1_mean",
        "sentence_inclusive_recall_mean",
        "sentence_strict_mrr_mean",
        "sentence_strict_ndcg_mean",
        "sentence_strict_map_mean",
        "evidence_coverage_at_k_mean",
        "evidence_complete_recall_at_k_mean",
        "evidence_mrr_mean",
        "evidence_chunk_coverage_at_k_mean",
        "evidence_token_coverage_at_k_mean",
        "retrieved_chunk_count_mean",
    ]
    colonne = [c for c in colonne if c in df.columns]
    print(df[colonne].to_string(index=False))

    if len(run_ids) >= 2:
        base = carica_run(run_ids[0])
        print(f"\nConfronti paired rispetto a {run_ids[0]}:")
        for run_id in run_ids[1:]:
            altro = carica_run(run_id)
            for livello in (
                "chunk_strict",
                "chunk_inclusive",
                "sentence_strict",
                "sentence_inclusive",
            ):
                for metrica in ("recall", "f1", "ndcg", "mrr", "map"):
                    ci = confronto_paired(base, altro, livello, metrica)
                    if ci:
                        print(
                            f"  {run_id} {livello}/{metrica}: "
                            f"delta={ci['mean']:+.4f} "
                            f"CI95=[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}] "
                            f"n={ci['n']}"
                        )
    return righe


def _grafico_latenze(run_id: str, details: List[Dict[str, Any]], outdir: str) -> None:
    """Write independent histograms per latency scope; never mix cached/full runs."""
    from collections import defaultdict

    by_scope: Dict[str, List[float]] = defaultdict(list)
    for row in details:
        value = row.get("total_latency_s")
        scope = row.get("latency_scope") or "legacy_unknown_scope"
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            by_scope[str(scope)].append(float(value))

    if not by_scope:
        return
    for scope, latencies in sorted(by_scope.items()):
        safe_scope = "".join(
            char if char.isalnum() or char in "._-" else "_"
            for char in scope
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(latencies, bins=min(30, max(5, len(latencies) // 2)))
        ax.set_title(f"Latenza per query — {run_id} — {scope}")
        ax.set_xlabel("secondi")
        ax.set_ylabel("query")
        p50 = percentile(latencies, 50)
        p90 = percentile(latencies, 90)
        p95 = percentile(latencies, 95)
        if p50 is not None:
            ax.axvline(p50, linestyle="--", label=f"p50={p50:.2f}s")
        if p90 is not None:
            ax.axvline(p90, linestyle=":", label=f"p90={p90:.2f}s")
        if p95 is not None:
            ax.axvline(p95, linestyle="-.", label=f"p95={p95:.2f}s")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"latency_{safe_scope}.png"), dpi=150)
        plt.close(fig)

def _grafico_metriche(riepilogo: Dict[str, Any], outdir: str) -> None:
    coppie = []
    for livello in (
        "chunk_strict",
        "chunk_inclusive",
        "sentence_strict",
        "sentence_inclusive",
    ):
        for metrica in ("recall", "precision", "f1", "mrr", "ndcg", "map", "hit_rate"):
            valore = riepilogo.get(f"{livello}_{metrica}_mean")
            if valore is not None:
                coppie.append((f"{livello}_{metrica}", valore))
    if not coppie:
        return
    nomi, valori = zip(*coppie)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(nomi)), valori)
    ax.set_xticks(range(len(nomi)), nomi, rotation=45, ha="right")
    ax.set_ylabel("score")
    ax.set_title("Metriche retrieval per livello")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "retrieval_metrics.png"), dpi=150)
    plt.close(fig)


def genera_report_run(run_id: str, outdir: Optional[str] = None) -> Dict[str, Any]:
    run = carica_run(run_id)
    outdir = outdir or os.path.join(config.RESULTS_DIR, "reports", run_id)
    os.makedirs(outdir, exist_ok=True)

    riepilogo = riepilogo_run(run_id)
    with open(os.path.join(outdir, "riepilogo.json"), "w", encoding="utf-8") as fh:
        json.dump(riepilogo, fh, ensure_ascii=False, indent=2, default=str)
    with open(os.path.join(outdir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(run["manifest"], fh, ensure_ascii=False, indent=2, default=str)

    _grafico_latenze(run_id, run["details"], outdir)
    _grafico_metriche(riepilogo, outdir)

    df = pd.DataFrame([riepilogo])
    df.to_csv(os.path.join(outdir, "riepilogo.csv"), index=False)
    print(f"Report salvato in {outdir}")
    return riepilogo




def _flatten_numeric(value: Any, prefix: str = "") -> Dict[str, float]:
    flattened: Dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten_numeric(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isfinite(numeric):
            flattened[prefix] = numeric
    return flattened


def _phase_config_row(result: Dict[str, Any]) -> Dict[str, Any]:
    config_data = result.get("config") or {}
    row: Dict[str, Any] = {
        "run_id": result.get("run_id"),
        "configuration": config_data.get("nome") or result.get("esperimento"),
        "dataset": (result.get("manifest") or {}).get("dataset_subset"),
        "split": (result.get("manifest") or {}).get("split"),
        "n_tasks": result.get("num_campioni"),
        "chunker": config_data.get("chunker"),
        "chunk_size": (
            (config_data.get("chunker_kwargs") or {}).get("chunk_size")
            or (config_data.get("chunker_kwargs") or {}).get("max_chunk_size")
        ),
        "retrieval": config_data.get("retrieval"),
        "top_k": config_data.get("top_k"),
        "reranker": config_data.get("reranker"),
        "query_transform": config_data.get("query_transform"),
        "prompting": config_data.get("prompting"),
        "context_budget_tokens": config_data.get("context_budget_tokens"),
    }
    for section in (
        "retrieval", "chunking", "embedding", "embedding_build_metrics",
        "query_processing", "reranking", "generation_metrics", "ragas", "performance",
    ):
        row.update({
            f"{section}.{key}": value
            for key, value in _flatten_numeric(result.get(section) or {}).items()
        })
    details = result.get("dettagli") or []
    all_latencies = [
        float(item["total_latency_s"])
        for item in details if isinstance(item.get("total_latency_s"), (int, float))
    ]
    full_latencies = [
        float(item["total_latency_s"])
        for item in details
        if isinstance(item.get("total_latency_s"), (int, float))
        and item.get("latency_scope") == "full_pipeline"
    ]
    cached_latencies = [
        float(item["total_latency_s"])
        for item in details
        if isinstance(item.get("total_latency_s"), (int, float))
        and item.get("latency_scope") == "cached_pipeline_output"
    ]
    partial_latencies = [
        float(item["total_latency_s"])
        for item in details
        if isinstance(item.get("total_latency_s"), (int, float))
        and item.get("latency_scope") == "partial_artifact_reuse"
    ]
    retrieval_only_latencies = [
        float(item["total_latency_s"])
        for item in details
        if isinstance(item.get("total_latency_s"), (int, float))
        and item.get("latency_scope") == "retrieval_only"
    ]
    retrieval_only_partial_latencies = [
        float(item["total_latency_s"])
        for item in details
        if isinstance(item.get("total_latency_s"), (int, float))
        and item.get("latency_scope") == "retrieval_only_partial_artifact_reuse"
    ]
    # The canonical total latency compares full end-to-end runs only.
    row.update({
        "latency.total.n": len(full_latencies),
        "latency.total.mean": mean(full_latencies) if full_latencies else None,
        "latency.total.median": percentile(full_latencies, 50),
        "latency.total.p90": percentile(full_latencies, 90),
        "latency.total.p95": percentile(full_latencies, 95),
        "latency.total_observed.n": len(all_latencies),
        "latency.total_observed.mean": mean(all_latencies) if all_latencies else None,
        "latency.full_pipeline.mean": mean(full_latencies) if full_latencies else None,
        "latency.cache_reuse.mean": mean(cached_latencies) if cached_latencies else None,
        "latency.partial_artifact_reuse.mean": mean(partial_latencies) if partial_latencies else None,
        "latency.retrieval_only.mean": mean(retrieval_only_latencies) if retrieval_only_latencies else None,
        "latency.retrieval_only_partial_reuse.mean": mean(retrieval_only_partial_latencies) if retrieval_only_partial_latencies else None,
    })
    return row


def _phase_task_rows(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    config_name = (
        (result.get("config") or {}).get("nome")
        or result.get("esperimento")
    )
    for detail in result.get("dettagli") or []:
        row = {
            "run_id": result.get("run_id"),
            "configuration": config_name,
            "task_id": detail.get("task_id"),
            "contract_id": detail.get("contract_id"),
            "question_template_id": detail.get("question_template_id"),
            "annotation_conflict": detail.get("annotation_conflict"),
            "total_latency_s": detail.get("total_latency_s"),
            "latency_scope": detail.get("latency_scope"),
            "artifact_cache_hit": detail.get("artifact_cache_hit"),
            "retrieval_cache_hit": detail.get("retrieval_cache_hit"),
            "reranking_cache_hit": detail.get("reranking_cache_hit"),
            "generation_cache_hit": detail.get("generation_cache_hit"),
            "context_budget_tokens": detail.get("context_budget_tokens"),
        }
        for section in (
            "retrieval", "candidate_pool_retrieval", "retrieval_before_reranking",
            "retrieval_before_context_budget", "retrieval_deltas",
            "evidence_diagnostics", "evidence_before_context_budget",
            "chunking_metrics", "embedding_metrics", "query_processing_metrics",
            "reranking_metrics", "generation_metrics", "ragas", "timings", "context_budget",
        ):
            row.update({
                f"{section}.{key}": value
                for key, value in _flatten_numeric(detail.get(section) or {}).items()
            })
        rows.append(row)
    return rows


def _phase_primary_metric_columns(phase: str) -> List[tuple[str, str]]:
    common = [
        ("retrieval.sentence_strict.metriche.ndcg.mean", "Sentence nDCG@K"),
        ("retrieval.sentence_strict.metriche.recall.mean", "Sentence Recall@K"),
        ("retrieval.sentence_strict.metriche.precision.mean", "Sentence Precision@K"),
        ("retrieval.sentence_strict.metriche.f1.mean", "Sentence F1@K"),
        ("retrieval.sentence_strict.metriche.mrr.mean", "Sentence MRR@K"),
        ("retrieval.sentence_strict.metriche.map.mean", "Sentence MAP@K"),
        ("retrieval.sentence_strict.metriche.hit_rate.mean", "Sentence Hit Rate@K"),
        ("retrieval.evidence.evidence_coverage_at_k.mean", "Gold Evidence Coverage"),
        ("retrieval.evidence.evidence_complete_recall_at_k.mean", "Gold Evidence Complete Recall"),
        ("retrieval.evidence.gold_token_precision_at_k.mean", "Gold Token Precision"),
        ("retrieval.evidence.gold_token_recall_at_k.mean", "Gold Token Recall"),
        ("retrieval.evidence.gold_token_gain_ndcg.mean", "Gold Token Gain nDCG"),
        ("retrieval.evidence.macro_strict.evidence_coverage_at_k.mean", "Strict Evidence Coverage"),
        ("retrieval.evidence.macro_strict.evidence_complete_recall_at_k.mean", "Strict Complete Evidence Recall"),
        ("retrieval.evidence.macro_inclusive.evidence_coverage_at_k.mean", "Inclusive Evidence Coverage"),
        ("retrieval.evidence.macro_inclusive.evidence_complete_recall_at_k.mean", "Inclusive Complete Evidence Recall"),
        ("performance.latenza_media_s", "Full Pipeline Mean Latency (s)"),
        ("performance.latenza_p90_s", "Full Pipeline P90 Latency (s)"),
        ("performance.latenza_p95_s", "Full Pipeline P95 Latency (s)"),
        ("performance.process_cpu_percent_mean", "Process CPU Mean (%)"),
        ("performance.process_cpu_percent_peak", "Process CPU Peak (%)"),
        ("performance.ram_max_sampled_mb", "Sampled RAM Peak (MB)"),
        ("performance.gpu_memoria_max_sampled_mb", "Sampled GPU Memory Peak (MB)"),
        ("performance.full_pipeline_queries_per_second", "Full Pipeline Queries/s"),
        ("performance.full_pipeline_retrieved_chunks_per_second", "Retrieved Chunks/s"),
        ("performance.estimated_generated_tokens_per_second", "Estimated Output Tokens/s"),
        ("performance.evaluation_judge_duration_s", "Evaluation Judge Duration (s)"),
    ]
    if phase == "chunking":
        return [
            ("chunking.gold.gold_alignment_success_rate.mean", "Gold Alignment Success"),
            ("chunking.gold.gold_span_coverage.mean", "Gold Span Coverage"),
            ("chunking.gold.gold_sentence_average_coverage.mean", "Average Gold Sentence Coverage"),
            ("chunking.gold.gold_span_integrity.mean", "Gold Span Integrity"),
            ("chunking.gold.complete_gold_sentence_preservation.mean", "Complete Gold Preservation"),
            ("chunking.gold.gold_sentence_fragmentation_rate.mean", "Gold Sentence Fragmentation Rate"),
            ("chunking.gold.gold_boundary_break_rate.mean", "Gold Boundary Break Rate"),
            ("chunking.gold.gold_duplicate_rate.mean", "Gold Token Duplication Rate"),
            ("chunking.overlap_redundancy.average_overlap_tokens.mean", "Average Overlap Tokens"),
            ("chunking.overlap_redundancy.overlap_ratio_of_chunk_tokens.mean", "Overlap Ratio"),
            ("chunking.overlap_redundancy.token_duplication_rate.mean", "Token Duplication Rate"),
            ("chunking.overlap_redundancy.source_token_coverage.mean", "Source Token Coverage"),
            ("chunking.overlap_redundancy.effective_corpus_size_tokens.mean", "Effective Corpus Tokens"),
            ("chunking.dimensional.duplicate_content_rate.mean", "Duplicate Chunk Content Rate"),
            ("chunking.dimensional.chunks_per_1000_source_tokens.mean", "Chunks / 1,000 Source Tokens"),
            ("chunking.dimensional.average_chunk_length.mean", "Average Chunk Length"),
            ("chunking.dimensional.median_chunk_length.mean", "Median Chunk Length"),
            ("chunking.dimensional.p90_chunk_length.mean", "P90 Chunk Length"),
            ("chunking.dimensional.p95_chunk_length.mean", "P95 Chunk Length"),
            ("chunking.dimensional.oversize_chunk_rate.mean", "Oversized Chunk Rate"),
            ("chunking.dimensional.empty_chunk_rate.mean", "Empty Chunk Rate"),
            ("embedding_build_metrics.chunking_elapsed_s", "Chunking Build Time (s)"),
            ("embedding_build_metrics.chunking_throughput_unique_chunks_s", "Unique Chunks/s"),
            ("embedding_build_metrics.index_construction_s", "Index Construction Time (s)"),
            ("embedding_build_metrics.per_question_index_construction_s_total", "Per-question Index Build Total (s)"),
        ] + common
    if phase == "embedding":
        return [
            ("embedding.embedding_dimension.mean", "Embedding Dimension"),
            ("embedding.vector_norm_distribution.mean.mean", "Mean Vector Norm"),
            ("embedding.invalid_vector_rate.mean", "Invalid Vector Rate"),
            ("embedding.embedding_vector_provision_rate.mean", "Embedding Vector Provision Rate"),
            ("embedding.valid_embedding_coverage_rate.mean", "Valid Embedding Coverage"),
            ("embedding.zero_vector_rate.mean", "Zero Vector Rate"),
            ("embedding.positive_non_gold_similarity_gap.mean", "Positive–Non-gold Similarity Gap (unlabeled proxy)"),
            ("embedding_build_metrics.embedding_compute_s", "Embedding Compute Time (s)"),
            ("embedding_build_metrics.average_embedding_latency_s", "Amortized Embedding Latency (s/vector)"),
            ("embedding_build_metrics.embedding_throughput_vectors_s", "Embedding Throughput (vectors/s)"),
            ("embedding_build_metrics.embedding_cache_hit_rate", "Embedding Cache Hit Rate"),
            ("embedding_build_metrics.index_construction_s", "Index Construction Time (s)"),
            ("embedding_build_metrics.index_build_throughput_vectors_s", "Index Write Throughput (vectors/s)"),
            ("embedding_build_metrics.estimated_minimum_index_payload_bytes", "Estimated Minimum Index Payload (bytes)"),
        ] + common
    if phase == "query_processing":
        return [
            ("query_processing.query_expansion_ratio.mean", "Query Expansion Ratio"),
            ("query_processing.number_generated_subqueries.mean", "Unique Generated Subqueries"),
            ("query_processing.duplicate_subquery_rate.mean", "Duplicate Subquery Rate"),
            ("query_processing.duplicate_results_across_subqueries.mean", "Duplicate Results Across Subqueries"),
            ("query_processing.pairwise_subquery_result_jaccard_mean.mean", "Pairwise Result Jaccard"),
            ("query_processing.pairwise_subquery_result_overlap_mean.mean", "Pairwise Result Overlap"),
        ] + common
    if phase == "reranking":
        return [
            ("reranking.kendall_tau_b_retained_candidates.mean", "Kendall Tau-b (Retained Candidates)"),
            ("reranking.spearman_rank_correlation_retained_candidates.mean", "Spearman (Retained Candidates)"),
            ("reranking.top_k_jaccard.mean", "Top-K Jaccard"),
            ("reranking.top_k_retention_precision.mean", "Top-K Retention Precision"),
            ("reranking.top_k_retention_recall.mean", "Top-K Retention Recall"),
            ("reranking.mean_absolute_rank_displacement_retained.mean", "Mean Rank Displacement"),
        ] + common
    if phase == "prompting":
        return [
            ("generation_metrics.token_f1.mean", "Answer Token F1"),
            ("generation_metrics.exact_match.mean", "Exact Match"),
            ("ragas.faithfulness", "Faithfulness"),
            ("ragas.answer_relevancy", "Answer Relevancy"),
            ("ragas.context_precision", "Context Precision"),
            ("ragas.context_recall", "Context Recall"),
        ] + common
    if phase == "context_budget":
        return [
            ("retrieval.evidence.evidence_coverage_at_k.mean", "Gold Evidence Coverage"),
            ("retrieval.evidence.evidence_complete_recall_at_k.mean", "Complete Evidence Recall"),
            ("retrieval.evidence.retrieved_token_count.mean", "Retrieved Tokens"),
        ]
    return common


def _plot_tradeoffs(
    comparison: pd.DataFrame,
    report_dir: Path,
    *,
    latency_column: Optional[str] = None,
    latency_label: Optional[str] = None,
) -> List[str]:
    """Generate only trade-off plots whose measured axes are available."""
    pairs = [
        (
            "retrieval.evidence.token_coverage_at_k.mean",
            "retrieval.sentence_strict.metriche.ndcg.mean",
            "ranking_quality_vs_corpus_coverage.png",
            "Corpus token coverage",
            "Sentence nDCG@K (strict)",
        ),
        (
            "retrieval.evidence.retrieved_token_count.mean",
            "retrieval.evidence.evidence_coverage_at_k.mean",
            "evidence_coverage_vs_retrieved_tokens.png",
            "Retrieved context tokens",
            "Gold evidence coverage@K",
        ),
        (
            "context_budget_tokens",
            "retrieval.evidence.evidence_coverage_at_k.mean",
            "evidence_coverage_vs_context_budget.png",
            "Context budget (tokens)",
            "Gold evidence coverage@K",
        ),
        (
            "retrieval.evidence.retrieved_token_count.mean",
            "retrieval.sentence_strict.metriche.precision.mean",
            "precision_vs_retrieved_context_size.png",
            "Retrieved context tokens",
            "Sentence Precision@K (strict)",
        ),
        (
            "top_k",
            "context_budget_tokens",
            "fixed_k_vs_fixed_context_budget.png",
            "Fixed K",
            "Fixed context budget (tokens)",
        ),
        (
            "chunk_size",
            "chunking.gold.gold_span_coverage.mean",
            "chunk_size_vs_evidence_preservation.png",
            "Chunk size",
            "Gold span token coverage",
        ),
        (
            "chunk_size",
            "retrieval.sentence_strict.metriche.ndcg.mean",
            "chunk_size_vs_retrieval_performance.png",
            "Chunk size",
            "Sentence nDCG@K (strict)",
        ),
        (
            "chunk_size",
            "embedding_build_metrics.index_construction_s",
            "chunk_size_vs_indexing_cost.png",
            "Chunk size",
            "Index construction time (s)",
        ),
    ]
    if latency_column and latency_label:
        pairs.extend([
            (
                latency_column,
                "retrieval.sentence_strict.metriche.recall.mean",
                "recall_vs_latency.png",
                latency_label,
                "Sentence Recall@K (strict)",
            ),
            (
                latency_column,
                "retrieval.sentence_strict.metriche.ndcg.mean",
                "ndcg_vs_latency.png",
                latency_label,
                "Sentence nDCG@K (strict)",
            ),
        ])

    outputs = []
    for x_key, y_key, filename, x_label, y_label in pairs:
        if x_key not in comparison.columns or y_key not in comparison.columns:
            continue
        x = pd.to_numeric(comparison[x_key], errors="coerce")
        y = pd.to_numeric(comparison[y_key], errors="coerce")
        valid = x.notna() & y.notna() & x.map(math.isfinite) & y.map(math.isfinite)
        if not valid.any():
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(x[valid], y[valid])
        for _, row in comparison.loc[valid].iterrows():
            ax.annotate(
                str(row.get("configuration", "")),
                (float(row[x_key]), float(row[y_key])),
                fontsize=7,
                alpha=0.8,
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(filename.removesuffix(".png").replace("_", " ").title())
        ax.grid(alpha=0.2)
        fig.tight_layout()
        output = report_dir / filename
        fig.savefig(output, dpi=160)
        plt.close(fig)
        outputs.append(str(output))
    return outputs


def genera_report_fase(
    risultati: Sequence[Dict[str, Any]],
    *,
    fase: str,
    dataset: str,
    split: str,
    output_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a no-overwrite per-phase comparison report with tables and plots."""
    results = [result for result in risultati if result]
    if not results:
        raise ValueError(f"Nessun risultato per generare il report della fase {fase}.")

    root = Path(output_root or config.RESULTS_DIR) / dataset / "phase_reports" / fase
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    report_dir = root / f"{stamp}_{uuid.uuid4().hex[:8]}"
    report_dir.mkdir(parents=False, exist_ok=False)

    config_rows = [_phase_config_row(result) for result in results]
    task_rows = [row for result in results for row in _phase_task_rows(result)]
    comparison = pd.DataFrame(config_rows)
    task_frame = pd.DataFrame(task_rows)

    primary_columns = _phase_primary_metric_columns(fase)
    metric_columns = [
        (column, label) for column, label in primary_columns
        if column in comparison.columns
        and pd.to_numeric(comparison[column], errors="coerce").notna().any()
    ]
    # Rank only metrics with a defensible monotonic objective. Descriptive
    # quantities and ranking-change diagnostics stay visible but have no
    # intrinsically "best" value.
    metric_directions = {
        "retrieval.sentence_strict.metriche.ndcg.mean": "maximize",
        "retrieval.sentence_strict.metriche.recall.mean": "maximize",
        "retrieval.sentence_strict.metriche.precision.mean": "maximize",
        "retrieval.sentence_strict.metriche.f1.mean": "maximize",
        "retrieval.sentence_strict.metriche.mrr.mean": "maximize",
        "retrieval.sentence_strict.metriche.map.mean": "maximize",
        "retrieval.sentence_strict.metriche.hit_rate.mean": "maximize",
        "retrieval.evidence.evidence_coverage_at_k.mean": "maximize",
        "retrieval.evidence.evidence_complete_recall_at_k.mean": "maximize",
        "retrieval.evidence.gold_token_precision_at_k.mean": "maximize",
        "retrieval.evidence.gold_token_recall_at_k.mean": "maximize",
        "retrieval.evidence.gold_token_gain_ndcg.mean": "maximize",
        "retrieval.evidence.macro_strict.evidence_coverage_at_k.mean": "maximize",
        "retrieval.evidence.macro_strict.evidence_complete_recall_at_k.mean": "maximize",
        "retrieval.evidence.macro_inclusive.evidence_coverage_at_k.mean": "maximize",
        "retrieval.evidence.macro_inclusive.evidence_complete_recall_at_k.mean": "maximize",
        "chunking.gold.gold_span_coverage.mean": "maximize",
        "chunking.overlap_redundancy.source_token_coverage.mean": "maximize",
        "chunking.dimensional.oversize_chunk_rate.mean": "minimize",
        "chunking.dimensional.empty_chunk_rate.mean": "minimize",
        "chunking.gold.gold_span_integrity.mean": "maximize",
        "chunking.gold.complete_gold_sentence_preservation.mean": "maximize",
        "chunking.gold.gold_alignment_success_rate.mean": "maximize",
        "chunking.gold.gold_sentence_fragmentation_rate.mean": "minimize",
        "chunking.gold.gold_boundary_break_rate.mean": "minimize",
        "chunking.dimensional.duplicate_content_rate.mean": "minimize",
        "embedding.invalid_vector_rate.mean": "minimize",
        "embedding.embedding_vector_provision_rate.mean": "maximize",
        "embedding.valid_embedding_coverage_rate.mean": "maximize",
        "embedding.zero_vector_rate.mean": "minimize",
        "generation_metrics.token_f1.mean": "maximize",
        "generation_metrics.exact_match.mean": "maximize",
        "ragas.faithfulness": "maximize",
        "ragas.answer_relevancy": "maximize",
        "ragas.context_precision": "maximize",
        "ragas.context_recall": "maximize",
    }
    rankings = {}
    for column, label in metric_columns:
        direction = metric_directions.get(column)
        if direction is None:
            continue
        values = pd.to_numeric(comparison[column], errors="coerce")
        valid = comparison.loc[values.notna(), ["configuration"]].copy()
        valid["value"] = values[values.notna()].values
        if len(valid):
            ranked = valid.sort_values("value", ascending=(direction == "minimize"))
            rankings[label] = {
                "direction": direction,
                "ranked_configurations": [
                    {"configuration": row["configuration"], "value": float(row["value"])}
                    for _, row in ranked.iterrows()
                ],
                "best_configuration": ranked.iloc[0]["configuration"],
                "best_value": float(ranked.iloc[0]["value"]),
            }

    paired_comparisons = []
    if len(results) > 1:
        baseline = results[0]
        if baseline.get("manifest") and baseline.get("dettagli") is not None:
            for candidate in results[1:]:
                if not candidate.get("manifest") or candidate.get("dettagli") is None:
                    continue
                run_a = {"manifest": baseline["manifest"], "details": baseline["dettagli"]}
                run_b = {"manifest": candidate["manifest"], "details": candidate["dettagli"]}
                for level, metric in (
                    ("sentence_strict", "ndcg"),
                    ("sentence_strict", "recall"),
                    ("evidence_inclusive", "evidence_coverage_at_k"),
                    ("evidence_strict", "evidence_complete_recall_at_k"),
                ):
                    try:
                        stats = confronto_paired(run_a, run_b, level, metric)
                    except (ValueError, KeyError) as exc:
                        stats = {"not_comparable_reason": str(exc)}
                    paired_comparisons.append({
                        "baseline_configuration": (baseline.get("config") or {}).get("nome"),
                        "candidate_configuration": (candidate.get("config") or {}).get("nome"),
                        "level": level,
                        "metric": metric,
                        "comparison": stats,
                    })

    csv_path = report_dir / "configuration_comparison.csv"
    task_csv_path = report_dir / "per_task_metrics.csv"
    comparison.to_csv(csv_path, index=False)
    task_frame.to_csv(task_csv_path, index=False)

    plot_paths = []
    if metric_columns and len(comparison) > 0:
        fig, ax = plt.subplots(figsize=(max(10, len(metric_columns) * 2.2), 5))
        x = range(len(comparison))
        width = 0.8 / len(metric_columns)
        for index, (column, label) in enumerate(metric_columns):
            values = pd.to_numeric(comparison[column], errors="coerce")
            offset = (index - (len(metric_columns) - 1) / 2) * width
            ax.bar([i + offset for i in x], values, width=width, label=label)
        ax.set_xticks(list(x), comparison["configuration"].astype(str), rotation=35, ha="right")
        ax.set_title(f"Confronto metriche — {fase} — {dataset}/{split}")
        ax.set_ylabel("Valore della metrica (unità non combinate)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        path = report_dir / "metric_comparison.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plot_paths.append(str(path))

    box_candidates = [
        "retrieval.sentence_strict.metrics.ndcg",
        "evidence_diagnostics.evidence_coverage_at_k",
        "chunking_metrics.gold.gold_span_coverage",
    ]
    box_column = next(
        (
            column for column in box_candidates
            if column in task_frame.columns
            and pd.to_numeric(task_frame[column], errors="coerce").notna().any()
        ),
        None,
    )
    if box_column and not task_frame.empty:
        grouped, labels = [], []
        for config_name, group in task_frame.groupby("configuration"):
            values = pd.to_numeric(group[box_column], errors="coerce").dropna().tolist()
            if values:
                grouped.append(values)
                labels.append(str(config_name))
        if grouped:
            fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.4), 5))
            ax.boxplot(grouped, showmeans=True)
            ax.set_xticks(range(1, len(labels) + 1), labels)
            ax.set_title(f"Distribuzione per task — {box_column}")
            ax.set_ylabel(box_column)
            ax.tick_params(axis="x", rotation=35)
            fig.tight_layout()
            path = report_dir / "per_task_boxplot.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            plot_paths.append(str(path))

    # Never mix partial/cached timings with complete end-to-end latency.
    full_latency_column = "latency.full_pipeline.mean"
    retrieval_latency_column = "latency.retrieval_only.mean"
    if (
        full_latency_column in comparison.columns
        and pd.to_numeric(comparison[full_latency_column], errors="coerce").notna().any()
    ):
        latency_column = full_latency_column
        latency_label = "Latenza end-to-end media (s)"
    elif (
        retrieval_latency_column in comparison.columns
        and pd.to_numeric(comparison[retrieval_latency_column], errors="coerce").notna().any()
    ):
        latency_column = retrieval_latency_column
        latency_label = "Latenza retrieval-only senza cache (s)"
    elif (
        "latency.retrieval_only_partial_reuse.mean" in comparison.columns
        and pd.to_numeric(
            comparison["latency.retrieval_only_partial_reuse.mean"],
            errors="coerce",
        ).notna().any()
    ):
        latency_column = "latency.retrieval_only_partial_reuse.mean"
        latency_label = "Latenza retrieval-only con riuso parziale artefatti (s)"
    else:
        latency_column = None
        latency_label = None
    quality_column = next(
        (column for column, _ in metric_columns if "ndcg" in column or "coverage_at_k" in column),
        None,
    )
    if latency_column and quality_column:
        x_values = pd.to_numeric(comparison[latency_column], errors="coerce")
        y_values = pd.to_numeric(comparison[quality_column], errors="coerce")
        valid = x_values.notna() & y_values.notna()
        if valid.any():
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(x_values[valid], y_values[valid])
            for _, row in comparison.loc[valid].iterrows():
                ax.annotate(str(row["configuration"]), (row[latency_column], row[quality_column]))
            ax.set_xlabel(latency_label)
            ax.set_ylabel(quality_column)
            ax.set_title("Qualità vs latenza nello stesso perimetro")
            ax.grid(alpha=0.2)
            fig.tight_layout()
            path = report_dir / "quality_vs_latency.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            plot_paths.append(str(path))

    tradeoff_paths = _plot_tradeoffs(
        comparison,
        report_dir,
        latency_column=latency_column,
        latency_label=latency_label,
    )
    plot_paths.extend(tradeoff_paths)

    # Relazione scientifica, ranking con IC, tabelle e grafici dedicati (phase_report.py).
    # Un errore qui non deve mai interrompere uno studio lungo: viene registrato nel payload.
    try:
        from ragbench.reporting.phase_report import genera_relazione_fase

        relazione_summary = genera_relazione_fase(
            fase=fase, dataset=dataset, split=split,
            comparison=comparison, task_frame=task_frame, results=results,
            report_dir=report_dir, latency_column=latency_column,
            latency_label=latency_label,
        )
    except Exception as exc:  # noqa: BLE001
        plt.close("all")
        relazione_summary = {"error": f"{type(exc).__name__}: {exc}"}

    payload = {
        "phase": fase,
        "dataset": dataset,
        "split": split,
        "n_configurations": len(config_rows),
        "n_task_results": len(task_rows),
        "configurations": config_rows,
        "rankings_per_metric": rankings,
        "paired_comparisons_vs_first_configuration": paired_comparisons,
        "paired_comparisons_note": (
            "Paired on task_id. CuAD contract bootstrap estimates an equal-weighted "
            "mean of contract-level task means; template and crossed-cluster results "
            "are sensitivity analyses. Intervals are not multiplicity-adjusted."
        ),
        "latency_comparison_scope": (
            latency_label if latency_column else "not_available"
        ),
        "ranking_policy_note": (
            "Only metrics with a defensible monotonic objective are ranked. "
            "Descriptive dimensions and ranking-change diagnostics remain visible "
            "but do not generate a misleading best-configuration label. No composite winner."
        ),
        "plots": plot_paths,
        "relazione_summary": relazione_summary,
        "files": {
            "configuration_comparison": str(csv_path),
            "per_task_metrics": str(task_csv_path),
        },
    }
    json_path = report_dir / "phase_report.json"
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)

    lines = [
        f"# Report fase — {fase}", "",
        f"- Dataset: {dataset}", f"- Split: {split}",
        f"- Configurazioni: {len(config_rows)}",
        f"- Risultati per task: {len(task_rows)}", "",
        "## Confronto delle configurazioni", "",
    ]
    if metric_columns:
        headers = ["Configurazione"] + [label for _, label in metric_columns]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for _, row in comparison.iterrows():
            cells = [str(row["configuration"])]
            for column, _ in metric_columns:
                value = row.get(column)
                cells.append("n/a" if pd.isna(value) else f"{float(value):.5f}")
            lines.append("| " + " | ".join(cells) + " |")
    else:
        lines.append("Nessuna metrica numerica disponibile per il ranking della fase.")

    lines.extend(["", "## Migliore configurazione per metrica", ""])
    if rankings:
        for label, item in rankings.items():
            lines.append(
                f"- **{label}** ({item['direction']}): "
                f"{item['best_configuration']} = {item['best_value']:.5f}"
            )
    else:
        lines.append("Nessuna metrica primaria calcolabile.")
    lines.extend([
        "", "## Confronti appaiati", "",
        "I delta e gli intervalli bootstrap sono calcolati rispetto alla prima configurazione; "
        "non sono corretti per confronti multipli e non costituiscono un punteggio composito.",
        "", "## Grafici", "",
    ])
    lines.extend([f"- {Path(path).name}" for path in plot_paths] or ["Nessun grafico generabile."])
    lines.extend([
        "", "## File", "",
        f"- {csv_path.name}: riepilogo per configurazione.",
        f"- {task_csv_path.name}: metriche per task.",
        f"- {json_path.name}: report completo e confronti statistici.",
    ])
    with (report_dir / "summary.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return payload

def main():
    store = RunStore()
    run_ids = [m["run_id"] for m in store.elenca() if m.get("status") == "completed"]
    if not run_ids:
        print(f"Nessuna run completata in {store.base_dir}.")
        return
    righe = [riepilogo_run(run_id) for run_id in run_ids]
    df = pd.DataFrame(righe)
    csv_path = os.path.join(config.RESULTS_DIR, "riepilogo.csv")
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Riepilogo salvato in {csv_path}")
    for run_id in run_ids:
        genera_report_run(run_id)


if __name__ == "__main__":
    main()
