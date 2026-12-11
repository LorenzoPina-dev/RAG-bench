"""Report e analisi statistica delle run RAG-bench."""

from __future__ import annotations

import json
import os
import random
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from statistical_analysis import (
    paired_bootstrap, paired_cluster_bootstrap, paired_crossed_cluster_bootstrap,
)
from metrics import percentile
from runs import RunStore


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
        out[f"{nome}_mean"] = stat.get("mean")
        out[f"{nome}_std"] = stat.get("std")
        out[f"{nome}_median"] = stat.get("median")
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
        riga[f"{nome}_mean"] = stat.get("mean")
        riga[f"{nome}_n"] = stat.get("n")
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
        "sentence_inclusive_recall_mean",
        "sentence_strict_mrr_mean",
        "sentence_strict_ndcg_mean",
        "sentence_strict_map_mean",
        "evidence_coverage_at_k_mean",
        "evidence_complete_recall_at_k_mean",
        "evidence_mrr_mean",
        "evidence_chunk_coverage_at_k_mean",
        "evidence_token_coverage_at_k_mean",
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
                for metrica in ("recall", "ndcg", "mrr", "map"):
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
    latenze = [
        r.get("total_latency_s") for r in details if r.get("total_latency_s") is not None
    ]
    if not latenze:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(latenze, bins=min(30, max(5, len(latenze) // 2)))
    ax.set_title(f"Latenza per query - {run_id}")
    ax.set_xlabel("secondi")
    ax.set_ylabel("query")
    p50 = percentile(latenze, 50)
    p95 = percentile(latenze, 95)
    ax.axvline(p50, color="orange", linestyle="--", label=f"p50={p50:.2f}s")
    ax.axvline(p95, color="red", linestyle="--", label=f"p95={p95:.2f}s")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "latency.png"), dpi=150)
    plt.close(fig)


def _grafico_metriche(riepilogo: Dict[str, Any], outdir: str) -> None:
    coppie = []
    for livello in (
        "chunk_strict",
        "chunk_inclusive",
        "sentence_strict",
        "sentence_inclusive",
    ):
        for metrica in ("recall", "precision", "mrr", "ndcg", "map", "hit_rate"):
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
