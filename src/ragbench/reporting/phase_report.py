"""Relazione scientifica, tabelle, ranking e grafici di fine fase.

Il modulo e' volutamente autonomo: dipende solo da pandas, matplotlib e da
``statistical_analysis`` (stdlib).  Riceve le tabelle gia' costruite da
``report.genera_report_fase`` (confronto per configurazione e metriche per
task) e produce, dentro la cartella del report di fase:

- ``relazione.md``: relazione narrativa generata dai dati (nessun numero
  scritto a mano; ogni affermazione e' condizionata ai risultati osservati);
- ``tables/*.csv`` e ``tables/*.md``: ranking con IC95%, confronti appaiati,
  viste di aggregazione, analisi per contratto/template/domanda;
- ``fig_*.png``: grafici con didascalia (dataset, split, coorte, N, configurazioni,
  aggregazione, intervallo di confidenza).

Un errore nella generazione di un singolo grafico o di una singola tabella non
interrompe mai lo studio: viene registrato in ``warnings``.
"""

from __future__ import annotations

import math
import random
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ragbench.analysis.statistical_tests import (
    paired_bootstrap,
    paired_cluster_bootstrap,
    summarize,
)

ALPHA = 0.05

# --------------------------------------------------------------------------
# Catalogo metriche (livello task).  Le colonne candidate coprono le varianti
# di naming presenti nel repository; la prima disponibile viene usata.
# direction: "max" / "min" / None (descrittiva: nessun valore e' "migliore").
# --------------------------------------------------------------------------


def _ret(level: str, metric: str) -> str:
    return f"retrieval.{level}.metrics.{metric}"


def _ev(*names: str) -> List[str]:
    return [f"evidence_diagnostics.{n}" for n in names]


CATALOG: Dict[str, Dict[str, Any]] = {
    "s_ndcg": {"cols": [_ret("sentence_strict", "ndcg")], "label": "Sentence nDCG@K (strict)", "dir": "max"},
    "s_recall": {"cols": [_ret("sentence_strict", "recall")], "label": "Sentence Recall@K (strict)", "dir": "max"},
    "s_f1": {"cols": [_ret("sentence_strict", "f1")], "label": "Sentence F1@K (strict)", "dir": "max"},
    "s_precision": {"cols": [_ret("sentence_strict", "precision")], "label": "Sentence Precision@K (strict)", "dir": "max"},
    "s_mrr": {"cols": [_ret("sentence_strict", "mrr")], "label": "Sentence MRR@K (strict)", "dir": "max"},
    "s_map": {"cols": [_ret("sentence_strict", "map")], "label": "Sentence MAP@K (strict)", "dir": "max"},
    "s_hit": {"cols": [_ret("sentence_strict", "hit_rate")], "label": "Sentence Hit Rate@K (strict)", "dir": "max"},
    "si_recall": {"cols": [_ret("sentence_inclusive", "recall")], "label": "Sentence Recall@K (inclusive)", "dir": "max"},
    "c_ndcg": {"cols": [_ret("chunk_strict", "ndcg")], "label": "Chunk nDCG@K (strict)", "dir": "max"},
    "c_recall": {"cols": [_ret("chunk_strict", "recall")], "label": "Chunk Recall@K (strict)", "dir": "max"},
    "ev_cov": {"cols": _ev("evidence_coverage_at_k"), "label": "Gold Evidence Coverage@K", "dir": "max"},
    "ev_complete": {"cols": _ev("evidence_complete_recall_at_k"), "label": "Gold Evidence Complete Recall@K", "dir": "max"},
    "ev_mrr": {"cols": _ev("evidence_mrr"), "label": "Evidence MRR@K", "dir": "max"},
    "ev_dup": {"cols": _ev("duplicate_evidence_rate_at_k", "duplicate_evidence_rate"), "label": "Duplicate Evidence Rate@K", "dir": "min"},
    "tok_cov": {"cols": _ev("token_coverage_at_k", "evidence_token_coverage_at_k"), "label": "Token Coverage@K (corpus)", "dir": None},
    "chunk_cov": {"cols": _ev("chunk_coverage_at_k", "evidence_chunk_coverage_at_k"), "label": "Chunk Coverage@K (corpus)", "dir": None},
    "requested_k": {"cols": _ev("requested_k"), "label": "Requested K", "dir": None},
    "ret_count": {"cols": _ev("retrieved_chunk_count"), "label": "Retrieved Chunks@K", "dir": None},
    "ret_tokens": {"cols": _ev("retrieved_token_count"), "label": "Retrieved Token Count", "dir": None},
    "g_single_integrity": {"cols": ["chunking_metrics.gold.gold_span_integrity_single_chunk"], "label": "Gold Span Integrity (single chunk)", "dir": "max"},
    "g_cov": {"cols": ["chunking_metrics.gold.gold_span_coverage"], "label": "Gold Span Coverage", "dir": "max"},
    "g_integrity": {"cols": ["chunking_metrics.gold.gold_span_integrity"], "label": "Gold Span Integrity", "dir": "max"},
    "g_preserv": {"cols": ["chunking_metrics.gold.complete_gold_sentence_preservation"], "label": "Complete Gold Preservation", "dir": "max"},
    "g_frag": {"cols": ["chunking_metrics.gold.gold_sentence_fragmentation_rate"], "label": "Gold Fragmentation Rate", "dir": "min"},
    "g_break": {"cols": ["chunking_metrics.gold.gold_boundary_break_rate"], "label": "Gold Boundary Break Rate", "dir": "min"},
    "g_dup": {"cols": ["chunking_metrics.gold.gold_duplicate_rate"], "label": "Gold Token Duplication Rate", "dir": "min"},
    "g_align": {"cols": ["chunking_metrics.gold.gold_alignment_success_rate"], "label": "Gold Alignment Success", "dir": "max"},
    "k_len": {"cols": ["chunking_metrics.dimensional.average_chunk_length"], "label": "Average Chunk Length (token)", "dir": None},
    "k_dup": {"cols": ["chunking_metrics.overlap_redundancy.token_duplication_rate"], "label": "Token Duplication Rate", "dir": None},
    "k_cov": {"cols": ["chunking_metrics.overlap_redundancy.source_token_coverage"], "label": "Source Token Coverage", "dir": "max"},
    "gen_f1": {"cols": ["generation_metrics.token_f1"], "label": "Answer Token F1 (vs risposta RAGBench)", "dir": "max"},
    "gen_em": {"cols": ["generation_metrics.exact_match"], "label": "Exact Match (vs risposta RAGBench)", "dir": "max"},
    "r_faith": {"cols": ["ragas.faithfulness"], "label": "Faithfulness (LLM-judge)", "dir": "max"},
    "r_rel": {"cols": ["ragas.answer_relevancy"], "label": "Answer Relevancy (LLM-judge)", "dir": "max"},
    "r_cp": {"cols": ["ragas.context_precision"], "label": "Context Precision (LLM-judge)", "dir": "max"},
    "r_cr": {"cols": ["ragas.context_recall"], "label": "Context Recall (LLM-judge)", "dir": "max"},
    "q_success": {"cols": ["query_processing_metrics.transform_success"], "label": "Query Transform Success Rate", "dir": "max"},
    "q_exp": {"cols": ["query_processing_metrics.query_expansion_ratio"], "label": "Query Expansion Ratio", "dir": None},
    "q_latency": {"cols": ["query_processing_metrics.transform_latency_s"], "label": "Query Transform Latency (s)", "dir": "min"},
    "e_invalid": {"cols": ["embedding_metrics.invalid_vector_rate"], "label": "Invalid Vector Rate", "dir": "min"},
    "e_dim": {"cols": ["embedding_metrics.embedding_dimension"], "label": "Embedding Dimension", "dir": None},
    "e_latency": {"cols": ["embedding_metrics.embedding_latency_s"], "label": "Embedding Latency (s)", "dir": "min"},
    "e_throughput": {"cols": ["embedding_metrics.embedding_throughput_unique_texts_s"], "label": "Embedding Throughput (texts/s)", "dir": "max"},
}

RETRIEVAL_SECONDARY = ["s_recall", "s_f1", "s_precision", "s_mrr", "s_map", "s_hit", "si_recall",
                       "ev_cov", "ev_complete", "ev_mrr", "ev_dup", "tok_cov", "chunk_cov",
                       "requested_k", "ret_count", "ret_tokens"]

# La metrica primaria e' dichiarata a priori per fase (nessuna scelta a posteriori).
PHASE_SPEC: Dict[str, Dict[str, Any]] = {
    "chunking": {
        "title": "Chunking: preservazione e segmentazione",
        "objective": (
            "Misurare esclusivamente gli effetti della strategia di segmentazione "
            "sulla struttura dei chunk, sulla copertura e sull'integrita' delle "
            "evidenze gold, sulla frammentazione e sulla ridondanza."
        ),
        "manipulated": "strategia e parametri di chunking (dimensione, overlap, soglie)",
        "controlled": "corpus sorgente, coorte di task, annotazioni gold per variante, versione del codice",
        "primary": "g_single_integrity",
        "primary_why": "misura la quota di frasi gold integralmente preservate all'interno di un singolo chunk, prima di embedding e retrieval",
        "secondary": ["g_cov", "g_integrity", "g_preserv", "g_frag", "g_break", "g_dup", "g_align", "k_len", "k_dup", "k_cov"],
        "caveats": [
            "Questa fase non calcola embedding downstream, indici, ranking o generazione. Le sole inferenze di embedding ammesse sono quelle interne al chunker semantico e sono contabilizzate separatamente.",
            "Copertura dell'unione dei chunk e integrita' in un singolo chunk sono proprieta' diverse e vanno lette entrambe.",
            "Le metriche gold sono calcolate separatamente per ciascuna variante di annotazione; le varianti non vengono mai unite.",
        ],
    },
    "embedding": {
        "title": "Embedding: materializzazione dei vettori",
        "objective": "Materializzare i vettori dei chunk persistiti con il modello configurato e verificarne validita', dimensioni e costi di calcolo.",
        "manipulated": "modello di embedding configurato (un solo modello per questa fase)",
        "controlled": "chunk artifact selezionato, testi dei chunk, cache e ambiente di esecuzione",
        "primary": "e_invalid",
        "primary_why": "e' un controllo di validita' dei vettori, non una misura di qualita' semantica; la qualita' downstream viene valutata nel retrieval",
        "secondary": ["e_dim", "e_latency", "e_throughput"],
        "caveats": [
            "La similarita' positiva/non-gold e' soltanto un proxy non supervisionato: i confronti non-gold non sono negativi verificati.",
            "La fase non costruisce ranking o genera risposte; salva vettori e diagnostiche che il retrieval deve consumare senza ricalcolarli.",
        ],
    },
    "retrieval": {
        "title": "Retrieval: dense, sparse e hybrid",
        "objective": "Confrontare strategia di retrieval (dense, sparse/BM25, hybrid) e K sulla capacita' di portare in alto e recuperare le evidenze gold.",
        "manipulated": "strategia di retrieval e K",
        "controlled": "corpus per-task, chunking, modello di embedding, coorte comune",
        "primary": "s_ndcg",
        "primary_why": "e' sensibile sia alla presenza sia alla posizione delle evidenze gold nel ranking",
        "secondary": RETRIEVAL_SECONDARY,
        "caveats": [
            "Recall@K cresce per costruzione con K: confrontare strategie solo a parita' di K, e leggere le curve in K come trade-off tra recall, precisione e contesto.",
            "Se un corpus ha meno candidati di K, il K effettivo e' inferiore a quello nominale (campo k_effettivo nelle run).",
        ],
    },
    "reranking": {
        "title": "Reranking",
        "objective": "Misurare il guadagno del reranking rispetto al ranking di base, a parita' di pool di candidati.",
        "manipulated": "reranker (baseline, cross-encoder, LLM-based, ...)",
        "controlled": "pool di candidati, corpus per-task, chunking, embedding, K finale",
        "primary": "s_ndcg",
        "primary_why": "il reranking modifica soprattutto l'ordine, che nDCG misura direttamente",
        "secondary": RETRIEVAL_SECONDARY,
        "caveats": [
            "Il reranking non puo' recuperare evidenze assenti dal pool: l'upper bound e' la recall del pool iniziale.",
            "La latenza del reranking va letta insieme al guadagno di qualita' (frontiera di Pareto).",
        ],
    },
    "query_processing": {
        "title": "Query processing",
        "objective": "Trasformare le domande originali e misurare affidabilita', costo e comportamento lessicale prima del retrieval.",
        "manipulated": "strategia e parametri di trasformazione della query",
        "controlled": "domande originali, modello LLM, versione del prompt e coorte",
        "primary": "q_success",
        "primary_why": "misura la quota di trasformazioni completate senza errori; l'efficacia semantica viene verificata nel retrieval successivo",
        "secondary": ["q_exp", "q_latency"],
        "caveats": [
            "Una trasformazione riuscita non implica una query migliore: il suo valore informativo viene misurato nel retrieval successivo.",
            "Le trasformazioni dipendono da un LLM: la variabilita' tra esecuzioni non e' controllata da un singolo seed.",
            "Il query processing e' distinto dal prompting di generazione e non deve invocare retrieval o generazione.",
        ],
    },
    "prompting": {
        "title": "Prompting e generazione",
        "objective": "Confrontare le strategie di prompt a retrieval invariato.",
        "manipulated": "strategia di prompting",
        "controlled": "retrieval, contesto, modello generatore",
        "primary": "gen_f1",
        "primary_why": "e' una metrica esatta (non LLM-judge) calcolabile su tutti i task",
        "secondary": ["gen_em", "r_faith", "r_rel", "r_cp", "r_cr"],
        "caveats": [
            "Il campo `response` di RAGBench e' una risposta generata, non una ground truth umana: le metriche basate su riferimento misurano la vicinanza a quella risposta, non la correttezza.",
            "Le metriche RAGAS sono LLM-as-a-judge: dipendono dal modello valutatore e dai suoi prompt e vanno tenute distinte dalle metriche esatte.",
        ],
    },
    "context_budget": {
        "title": "Budget di contesto fisso",
        "objective": "Valutare la capacita' di selezionare informazione utile a parita' di quantita' di contesto, contrapposta al confronto a K fisso.",
        "manipulated": "budget massimo di token di contesto",
        "controlled": "retriever, K di partenza, chunking, embedding, corpus per-task",
        "primary": "ev_cov",
        "primary_why": "misura la quota di token gold effettivamente presente nel contesto consentito",
        "secondary": RETRIEVAL_SECONDARY,
        "caveats": [
            "Il budget conta i token del testo recuperato e dei separatori, non il prompt di sistema; i chunk non vengono troncati ma esclusi interamente.",
        ],
    },
}
GENERIC_SPEC = {
    "title": "Fase sperimentale", "objective": "Confronto delle configurazioni della fase.",
    "manipulated": "configurazione della fase", "controlled": "non dichiarato", "primary": "s_ndcg",
    "primary_why": "metrica di ranking standard", "secondary": RETRIEVAL_SECONDARY, "caveats": [],
}
FALLBACK_PRIMARY = ["s_ndcg", "ev_cov", "s_recall", "gen_f1", "g_cov"]


# --------------------------------------------------------------------------
# Utilita'
# --------------------------------------------------------------------------

def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce")


def _find_col(frame: pd.DataFrame, key: str) -> Optional[str]:
    for column in CATALOG[key]["cols"]:
        if column in frame.columns and _num(frame, column).notna().any():
            return column
    # fallback: stesso suffisso sotto lo stesso prefisso (naming variabile)
    for column in CATALOG[key]["cols"]:
        prefix, _, suffix = column.rpartition(".")
        for candidate in frame.columns:
            if candidate.startswith(prefix + ".") and candidate.endswith(suffix) and _num(frame, candidate).notna().any():
                return candidate
    return None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/d"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    if frame.empty:
        return "_(nessun dato)_"
    headers = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = row[column]
            if isinstance(value, float):
                cells.append(_fmt(value, digits))
            else:
                cells.append("n/d" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value).replace("|", "/"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _percentile(sorted_values: List[float], p: float) -> float:
    position = (len(sorted_values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (position - lo)


def _estimate(values: pd.Series, clusters: Optional[Dict[str, str]], *, n_boot: int, seed: int) -> Dict[str, Any]:
    """Stima puntuale e IC95% bootstrap; per CuAD la media e' macro per contratto."""
    clean = values.dropna()
    base = summarize([float(v) for v in clean.tolist()])
    out: Dict[str, Any] = {
        "n": int(base["n"] or 0), "mean_task": base["mean"], "median": base["median"], "std": base["std"],
        "p25": base["p25"], "p75": base["p75"], "estimate": base["mean"], "ci_low": None, "ci_high": None,
        "estimand": "macro per task", "n_clusters": None,
    }
    if clean.empty:
        return out
    rng = random.Random(seed)
    if clusters:
        groups: Dict[str, List[float]] = {}
        for task_id, value in clean.items():
            groups.setdefault(str(clusters.get(str(task_id), "")), []).append(float(value))
        groups.pop("", None)
        labels = sorted(groups)
        if len(labels) >= 2:
            cluster_means = [mean(groups[label]) for label in labels]
            out["estimate"] = mean(cluster_means)
            out["estimand"] = "macro per contratto"
            out["n_clusters"] = len(labels)
            draws = sorted(mean(cluster_means[rng.randrange(len(labels))] for _ in labels) for _ in range(n_boot))
            out["ci_low"], out["ci_high"] = _percentile(draws, ALPHA / 2), _percentile(draws, 1 - ALPHA / 2)
            return out
    data = [float(v) for v in clean.tolist()]
    if len(data) >= 2:
        draws = sorted(mean(data[rng.randrange(len(data))] for _ in data) for _ in range(n_boot))
        out["ci_low"], out["ci_high"] = _percentile(draws, ALPHA / 2), _percentile(draws, 1 - ALPHA / 2)
    return out


def _paired(a: pd.Series, b: pd.Series, clusters: Optional[Dict[str, str]], *, alpha: float, n_boot: int, seed: int) -> Dict[str, Any]:
    """Delta appaiato (b - a) sull'intersezione dei task valutabili in entrambe."""
    common = a.dropna().index.intersection(b.dropna().index)
    dropped = int(len(a.dropna().index.union(b.dropna().index)) - len(common))
    if len(common) < 2:
        return {"available": False, "reason": "meno di 2 task appaiati", "n_paired": int(len(common))}
    va = {str(t): float(a[t]) for t in common}
    vb = {str(t): float(b[t]) for t in common}
    try:
        if clusters and len({clusters.get(t) for t in va}) >= 2 and all(t in clusters for t in va):
            stats = paired_cluster_bootstrap(va, vb, {t: clusters[t] for t in va}, n_boot=n_boot, alpha=alpha, seed=seed)
        else:
            stats = paired_bootstrap(va, vb, n_boot=n_boot, alpha=alpha, seed=seed)
    except ValueError as exc:
        return {"available": False, "reason": str(exc), "n_paired": int(len(common))}
    return {
        "available": True, "n_paired": int(len(common)), "n_dropped_unpaired": dropped,
        "delta": stats["delta_mean"], "ci_low": stats["ci_low"], "ci_high": stats["ci_high"],
        "unit": stats["bootstrap_unit"], "dz": stats.get("cluster_macro_cohens_dz", stats.get("cohens_dz")),
        "excludes_zero": bool(stats["ci_low"] > 0 or stats["ci_high"] < 0),
    }


class _Ctx:
    def __init__(self, fase, dataset, split, report_dir, manifest, n_tasks, n_boot, seed):
        self.fase, self.dataset, self.split = fase, dataset, split
        self.dir = Path(report_dir)
        self.tables = self.dir / "tables"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.manifest = manifest or {}
        self.n_tasks = n_tasks
        self.n_boot, self.seed = n_boot, seed
        self.warnings: List[str] = []
        self.figures: List[Dict[str, str]] = []
        self.table_files: List[str] = []
        self.labels: Dict[str, str] = {}
        cohort = str(self.manifest.get("cohort_hash") or "")
        self.cohort_label = f"{n_tasks} task" + (f", hash {cohort[:12]}" if cohort else "")

    def label(self, configuration: Any) -> str:
        return self.labels.get(str(configuration), str(configuration))

    def caption(self, n_obs: int, n_configs: int, aggregation: str, ci: str = "IC95% bootstrap") -> str:
        return (f"Dataset: {self.dataset} | Split: {self.split} | Coorte: {self.cohort_label} | "
                f"N osservazioni: {n_obs} | Configurazioni: {n_configs} | Aggregazione: {aggregation} | {ci}")

    def save_fig(self, fig, name: str, title: str, caption: str) -> None:
        wrapped = textwrap.fill(caption, 150)
        lines = wrapped.count("\n") + 1
        fig.text(0.01, 0.008, wrapped, fontsize=6.5, va="bottom", ha="left", color="#444444")
        fig.tight_layout(rect=(0, 0.02 + 0.022 * lines, 1, 1))
        fig.savefig(self.dir / name, dpi=160)
        plt.close(fig)
        self.figures.append({"file": name, "title": title, "caption": caption})

    def save_table(self, frame: pd.DataFrame, name: str) -> None:
        frame.to_csv(self.tables / f"{name}.csv", index=False)
        (self.tables / f"{name}.md").write_text(_md_table(frame) + "\n", encoding="utf-8")
        self.table_files.append(f"tables/{name}.csv")

    def guard(self, label: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - un report non deve mai far fallire lo studio
            plt.close("all")
            self.warnings.append(f"{label}: {type(exc).__name__}: {exc}")
            return None


# --------------------------------------------------------------------------
# Calcoli
# --------------------------------------------------------------------------

def _matrix(task_frame: pd.DataFrame, column: str, order: Sequence[str]) -> pd.DataFrame:
    sub = task_frame[["configuration", "task_id", column]].copy()
    sub[column] = pd.to_numeric(sub[column], errors="coerce")
    sub = sub.dropna(subset=["task_id"])
    pivot = sub.pivot_table(index="task_id", columns="configuration", values=column, aggfunc="mean", dropna=False)
    return pivot.reindex(columns=[c for c in order if c in pivot.columns])


def _cluster_map(task_frame: pd.DataFrame, column: str) -> Optional[Dict[str, str]]:
    if column not in task_frame.columns:
        return None
    sub = task_frame[["task_id", column]].dropna()
    sub = sub[sub[column].astype(str) != ""]
    if sub.empty:
        return None
    return {str(t): str(c) for t, c in zip(sub["task_id"], sub[column])}


def _pareto(quality: Dict[str, float], cost: Dict[str, float], direction: str) -> List[str]:
    names = [n for n in quality if n in cost and quality[n] is not None and cost[n] is not None]
    front = []
    sign = 1 if direction == "max" else -1
    for n in names:
        dominated = any(
            (sign * quality[m] >= sign * quality[n] and cost[m] <= cost[n])
            and (sign * quality[m] > sign * quality[n] or cost[m] < cost[n])
            for m in names if m != n
        )
        if not dominated:
            front.append(n)
    return front


def _trend(values: List[float], estimates: List[float]) -> str:
    pairs = sorted(zip(values, estimates))
    diffs = [b[1] - a[1] for a, b in zip(pairs, pairs[1:])]
    if not diffs:
        return "non valutabile"
    if all(d > 0 for d in diffs):
        return "monotona crescente"
    if all(d < 0 for d in diffs):
        return "monotona decrescente"
    if all(abs(d) < 1e-12 for d in diffs):
        return "costante"
    return "non monotona"


def _factor(comparison: pd.DataFrame) -> Optional[str]:
    for column in ("chunk_size", "top_k", "context_budget_tokens"):
        if column in comparison.columns and pd.to_numeric(comparison[column], errors="coerce").nunique() >= 2:
            return column
    return None


def _group_col(comparison: pd.DataFrame, factor: Optional[str]) -> Optional[str]:
    for column in ("retrieval", "reranker", "query_transform", "prompting", "chunker", "chunk_size"):
        if column == factor or column not in comparison.columns:
            continue
        if comparison[column].dropna().astype(str).nunique() >= 2:
            return column
    return None


_PHASE_STRATEGY_COLUMNS = {
    "retrieval": "retrieval",
    "reranking": "reranker",
    "query_processing": "query_transform",
    "prompting": "prompting",
    "chunking": "chunker",
}


def _configuration_labels(task_frame: pd.DataFrame, comparison: pd.DataFrame, order: Sequence[str]) -> Dict[str, str]:
    """Mappa configuration_id -> etichetta leggibile, con fallback all'ID."""
    labels: Dict[str, str] = {}
    for frame in (comparison, task_frame):
        if "configuration_label" not in frame.columns or "configuration" not in frame.columns:
            continue
        for cfg, label in zip(frame["configuration"], frame["configuration_label"]):
            if pd.isna(cfg) or pd.isna(label):
                continue
            text = str(label).strip()
            if text and str(cfg) not in labels:
                labels[str(cfg)] = text
    return {str(c): labels.get(str(c), str(c)) for c in order}


def _strategy_map(fase: str, task_frame: pd.DataFrame, comparison: pd.DataFrame, order: Sequence[str]) -> Dict[str, str]:
    strategies: Dict[str, str] = {}
    candidates = ["strategy"]
    phase_column = _PHASE_STRATEGY_COLUMNS.get(fase)
    if phase_column:
        candidates.append(phase_column)
    for column in candidates:
        for frame in (task_frame, comparison):
            if column not in frame.columns or "configuration" not in frame.columns:
                continue
            for cfg, strategy in zip(frame["configuration"], frame[column]):
                if pd.isna(cfg) or pd.isna(strategy):
                    continue
                text = str(strategy).strip()
                if text and str(cfg) not in strategies:
                    strategies[str(cfg)] = text
    return {str(c): strategies.get(str(c), "n/d") for c in order}


def _best_per_strategy(
    *, fase: str, configs: Sequence[str], strategies: Dict[str, str],
    estimates: Dict[str, Dict[str, Any]], direction: str, labels: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Per ogni strategia sceglie la configurazione con il valore migliore (max/min), non la media."""
    grouped: Dict[str, List[str]] = {}
    for c in configs:
        if estimates.get(c, {}).get("estimate") is None:
            continue
        grouped.setdefault(strategies.get(str(c), "n/d"), []).append(str(c))
    sign = 1 if direction == "min" else -1
    rows: List[Dict[str, Any]] = []
    for strategy in sorted(grouped):
        members = grouped[strategy]
        winner = min(members, key=lambda c: (sign * estimates[c]["estimate"], c))
        est = estimates[winner]
        rows.append({
            "fase": fase,
            "strategia": strategy,
            "configuration": winner,
            "configuration_label": labels.get(winner, winner),
            "stima": est["estimate"],
            "ic95_basso": est["ci_low"],
            "ic95_alto": est["ci_high"],
            "n": est["n"],
            "n_configurazioni": len(members),
        })
    return rows


# --------------------------------------------------------------------------
# Grafici
# --------------------------------------------------------------------------

def _fig_ranking(ctx: _Ctx, rank: pd.DataFrame, label: str, direction: str, n_obs: int) -> None:
    data = rank.sort_values("rank", ascending=False)
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.42 * len(data) + 1.5)))
    colors = ["#2a7ab0" if r == 1 else ("#8fbcd9" if tie else "#c4c4c4") for r, tie in zip(data["rank"], data["indistinguibile_dal_migliore"])]
    err = None
    if data["ci_low"].notna().all():
        err = [data["estimate"] - data["ci_low"], data["ci_high"] - data["estimate"]]
    ax.barh([ctx.label(c) for c in data["configuration"]], data["estimate"], xerr=err, color=colors, ecolor="#222222", capsize=3)
    ax.set_xlabel(label)
    better = "piu' alto" if direction == "max" else "piu' basso"
    ax.set_title(f"Ranking sulla metrica primaria ({better} = migliore)")
    ax.grid(axis="x", alpha=0.25)
    ax.text(0.99, 0.02, "blu scuro = migliore; blu chiaro = indistinguibile dal migliore", transform=ax.transAxes, ha="right", fontsize=7, color="#444444")
    ctx.save_fig(fig, "fig_ranking_primary.png", "Ranking metrica primaria", ctx.caption(n_obs, len(data), data["estimand"].iloc[0]))


def _fig_profile(ctx: _Ctx, profile: pd.DataFrame, n_obs: int) -> None:
    if profile.shape[0] < 1 or profile.shape[1] < 1:
        return
    values = profile.astype(float)
    constant = (values.max() - values.min()).abs() < 1e-12
    spans = (values.max() - values.min()).replace(0, 1)
    normalized = (values - values.min()) / spans
    normalized[constant.index[constant]] = 0.5  # riga costante: nessuna differenza da evidenziare
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * values.shape[0] + 3), max(3.5, 0.42 * values.shape[1] + 1.5)))
    image = ax.imshow(normalized.T.values, aspect="auto", cmap="Blues", vmin=0, vmax=1.15)
    ax.set_xticks(range(values.shape[0]), [ctx.label(c) for c in values.index], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(values.shape[1]), list(values.columns), fontsize=8)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            cell = values.iloc[i, j]
            shade = normalized.iloc[i, j]
            ax.text(i, j, "n/d" if pd.isna(cell) else f"{cell:.3f}", ha="center", va="center", fontsize=6.5,
                    color="white" if pd.notna(shade) and shade > 0.6 else "black")
    ax.set_title("Profilo delle metriche (valori reali; colore normalizzato per riga)")
    fig.colorbar(image, ax=ax, fraction=0.03)
    ctx.save_fig(fig, "fig_metric_profile.png", "Profilo metriche", ctx.caption(n_obs, values.shape[0], "macro per task", "senza IC (vedere tabelle)"))


def _fig_boxplot(ctx: _Ctx, matrix: pd.DataFrame, label: str, order: List[str], n_obs: int) -> None:
    data = [matrix[c].dropna().tolist() for c in order if c in matrix.columns]
    names = [c for c in order if c in matrix.columns]
    keep = [(d, n) for d, n in zip(data, names) if d]
    if not keep:
        return
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(keep) + 2), 5))
    ax.boxplot([d for d, _ in keep], showmeans=True)
    ax.set_xticks(range(1, len(keep) + 1), [ctx.label(n) for _, n in keep], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(label)
    ax.set_title("Distribuzione per task della metrica primaria (triangolo = media)")
    ax.grid(axis="y", alpha=0.25)
    ctx.save_fig(fig, "fig_boxplot_primary.png", "Boxplot per task", ctx.caption(n_obs, len(keep), "distribuzione per task", "nessun IC (distribuzione grezza)"))


def _fig_forest(ctx: _Ctx, paired: pd.DataFrame, label: str, baseline: str, n_obs: int) -> None:
    data = paired[paired["available"]].copy()
    if data.empty:
        return
    data = data.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, max(3, 0.42 * len(data) + 1.5)))
    colors = ["#2a7ab0" if s else "#999999" for s in data["significativo_bonferroni"]]
    ax.errorbar(data["delta"], range(len(data)), xerr=[data["delta"] - data["ci_low"], data["ci_high"] - data["delta"]], fmt="none", ecolor="#555555", capsize=3)
    ax.scatter(data["delta"], range(len(data)), c=colors, zorder=3)
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(range(len(data)), [ctx.label(c) for c in data["configuration"]], fontsize=8)
    ax.set_xlabel(f"Delta appaiato su {label} (configurazione - {ctx.label(baseline)})")
    ax.set_title("Confronti appaiati vs baseline (blu = significativo dopo Bonferroni)")
    ax.grid(axis="x", alpha=0.25)
    ctx.save_fig(fig, "fig_paired_deltas.png", "Delta appaiati vs baseline", ctx.caption(n_obs, len(data) + 1, "delta appaiato su task_id"))


def _fig_pareto(ctx: _Ctx, quality: Dict[str, float], cost: Dict[str, float], front: List[str], label: str, cost_label: str, n_obs: int) -> None:
    names = [n for n in quality if n in cost]
    if len(names) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for n in names:
        on_front = n in front
        ax.scatter(cost[n], quality[n], c="#2a7ab0" if on_front else "#aaaaaa", s=45 if on_front else 30, zorder=3)
        ax.annotate(ctx.label(n), (cost[n], quality[n]), fontsize=7, alpha=0.85, xytext=(3, 3), textcoords="offset points")
    pts = sorted((cost[n], quality[n]) for n in front)
    if len(pts) > 1:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#2a7ab0", linewidth=0.9, linestyle="--")
    ax.set_xlabel(cost_label)
    ax.set_ylabel(label)
    ax.set_title("Qualita' vs costo (blu = frontiera di Pareto)")
    ax.grid(alpha=0.25)
    ctx.save_fig(fig, "fig_pareto_quality_cost.png", "Frontiera di Pareto", ctx.caption(n_obs, len(names), "macro per task", "senza IC"))


def _curve_data(comparison: pd.DataFrame, matrices: Dict[str, pd.DataFrame], factor: str, group: Optional[str]) -> Dict[str, Dict[str, List]]:
    out: Dict[str, Dict[str, List]] = {}
    for key, matrix in matrices.items():
        series: Dict[str, List] = {}
        for _, row in comparison.iterrows():
            name = row["configuration"]
            if name not in matrix.columns or pd.isna(row.get(factor)):
                continue
            g = str(row.get(group)) if group else "tutte"
            series.setdefault(g, []).append((float(row[factor]), float(matrix[name].mean()) if matrix[name].notna().any() else math.nan))
        out[key] = {g: sorted(v) for g, v in series.items()}
    return out


def _fig_curves(ctx: _Ctx, name: str, title: str, keys: List[str], matrices: Dict[str, pd.DataFrame], comparison: pd.DataFrame,
                factor: str, group: Optional[str], n_obs: int) -> None:
    keys = [k for k in keys if k in matrices]
    if not keys:
        return
    curves = _curve_data(comparison, {k: matrices[k] for k in keys}, factor, group)
    cols = min(3, len(keys))
    rows = math.ceil(len(keys) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        for g, pts in curves[key].items():
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=g)
        ax.set_title(CATALOG[key]["label"], fontsize=9)
        ax.set_xlabel(factor)
        ax.grid(alpha=0.25)
        if group:
            ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    ctx.save_fig(fig, name, title, ctx.caption(n_obs, len(comparison), "macro per task", "senza IC (vedere tabelle)"))


def _fig_saturation(ctx: _Ctx, matrices: Dict[str, pd.DataFrame], comparison: pd.DataFrame, group: Optional[str], n_obs: int) -> None:
    if "tok_cov" not in matrices or "s_ndcg" not in matrices:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5))
    groups = sorted({str(v) for v in comparison[group].dropna()}) if group else ["tutte"]
    for g in groups:
        sub = comparison if not group else comparison[comparison[group].astype(str) == g]
        xs, ys, names = [], [], []
        for _, row in sub.iterrows():
            n = row["configuration"]
            if n in matrices["tok_cov"].columns and n in matrices["s_ndcg"].columns:
                xs.append(matrices["tok_cov"][n].mean())
                ys.append(matrices["s_ndcg"][n].mean())
                names.append(n)
        ax.scatter(xs, ys, label=g)
        for x, y, n in zip(xs, ys, names):
            ax.annotate(ctx.label(n), (x, y), fontsize=6.5, alpha=0.8, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Token Coverage@K del corpus (saturazione)")
    ax.set_ylabel("Sentence nDCG@K (strict)")
    ax.set_title("Qualita' del ranking vs saturazione del corpus")
    ax.grid(alpha=0.25)
    if group:
        ax.legend(fontsize=7)
    ctx.save_fig(fig, "fig_ranking_vs_saturation.png", "Ranking vs saturazione", ctx.caption(n_obs, len(comparison), "macro per task", "senza IC"))


def _fig_strategy_bars(ctx: _Ctx, matrices: Dict[str, pd.DataFrame], comparison: pd.DataFrame, group: str, factor: str, n_obs: int) -> None:
    key = "s_ndcg"
    if key not in matrices:
        return
    factors = sorted(pd.to_numeric(comparison[factor], errors="coerce").dropna().unique())
    groups = sorted({str(v) for v in comparison[group].dropna()})
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(factors) + 3), 4.5))
    width = 0.8 / max(1, len(groups))
    for gi, g in enumerate(groups):
        heights = []
        for f in factors:
            sub = comparison[(comparison[group].astype(str) == g) & (pd.to_numeric(comparison[factor], errors="coerce") == f)]
            vals = [matrices[key][n].mean() for n in sub["configuration"] if n in matrices[key].columns]
            heights.append(mean(vals) if vals else math.nan)
        ax.bar([i + (gi - (len(groups) - 1) / 2) * width for i in range(len(factors))], heights, width=width, label=g)
    ax.set_xticks(range(len(factors)), [f"{f:g}" for f in factors])
    ax.set_xlabel(factor)
    ax.set_ylabel(CATALOG[key]["label"])
    ax.set_title(f"Confronto tra {group} a parita' di {factor}")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ctx.save_fig(fig, "fig_strategy_comparison.png", f"Confronto {group}", ctx.caption(n_obs, len(comparison), "macro per task", "senza IC"))


def _grouped_bars(ctx: _Ctx, name: str, title: str, series: Dict[str, pd.Series], order: List[str], n_obs: int, ylabel: str = "valore") -> None:
    series = {k: v for k, v in series.items() if v.notna().any()}
    if not series:
        return
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(order) * max(1, len(series) / 2) + 2), 4.8))
    width = 0.8 / len(series)
    for i, (label, values) in enumerate(series.items()):
        ax.bar([j + (i - (len(series) - 1) / 2) * width for j in range(len(order))], [values.get(c, math.nan) for c in order], width=width, label=label)
    ax.set_xticks(range(len(order)), [ctx.label(c) for c in order], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)
    ctx.save_fig(fig, name, title, ctx.caption(n_obs, len(order), "macro per task", "senza IC (vedere tabelle)"))


def _fig_heatmap_questions(ctx: _Ctx, matrix: pd.DataFrame, label: str, order: List[str], cap: int = 60) -> None:
    sub = matrix[[c for c in order if c in matrix.columns]].dropna(how="all")
    if sub.empty:
        return
    shown = sub.assign(_m=sub.mean(axis=1)).sort_values("_m").drop(columns="_m").head(cap)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * shown.shape[1] + 3), max(4, 0.2 * shown.shape[0] + 2)))
    image = ax.imshow(shown.values.astype(float), aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(shown.shape[1]), [ctx.label(c) for c in shown.columns], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(shown.shape[0]), [str(t)[:10] for t in shown.index], fontsize=5)
    ax.set_title(f"{label} per singola domanda (le {shown.shape[0]} piu' difficili su {sub.shape[0]})")
    fig.colorbar(image, ax=ax, fraction=0.03)
    ctx.save_fig(fig, "fig_per_question.png", "Risultati per singola domanda", ctx.caption(int(sub.shape[0]), shown.shape[1], "valore per task (nessuna aggregazione)", "nessun IC"))


def _fig_template_bars(ctx: _Ctx, per_template: pd.DataFrame, best: str, baseline: str, label: str, n_obs: int) -> None:
    cols = [c for c in (baseline, best) if c in per_template.columns]
    if not cols or per_template.empty:
        return
    data = per_template[cols].dropna(how="all").sort_values(cols[-1])
    fig, ax = plt.subplots(figsize=(8, max(4, 0.22 * len(data) + 2)))
    height = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.barh([j + (i - (len(cols) - 1) / 2) * height for j in range(len(data))], data[c], height=height, label=ctx.label(c))
    ax.set_yticks(range(len(data)), [str(t)[:14] for t in data.index], fontsize=6)
    ax.set_xlabel(label)
    ax.set_title("Metrica primaria per template di domanda (CuAD)")
    ax.legend(fontsize=7)
    ctx.save_fig(fig, "fig_by_template.png", "Risultati per template", ctx.caption(n_obs, len(cols), "macro per template", "senza IC"))


def _fig_contract_scatter(ctx: _Ctx, per_contract: pd.DataFrame, best: str, baseline: str, label: str, n_obs: int) -> None:
    if best not in per_contract.columns or baseline not in per_contract.columns or best == baseline:
        return
    data = per_contract[[baseline, best]].dropna()
    if data.empty:
        return
    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(data[baseline], data[best], s=18)
    low, high = float(min(data.min())), float(max(data.max()))
    ax.plot([low, high], [low, high], color="#222222", linewidth=0.8, linestyle="--")
    ax.set_xlabel(f"{ctx.label(baseline)}: {label}")
    ax.set_ylabel(f"{ctx.label(best)}: {label}")
    ax.set_title("Risultato per contratto: migliore vs baseline (sopra la diagonale = migliora)")
    ctx.save_fig(fig, "fig_by_contract.png", "Risultati per contratto", ctx.caption(int(len(data)), 2, "macro per contratto", "senza IC"))


def _fig_latency_box(ctx: _Ctx, task_frame: pd.DataFrame, order: List[str]) -> Optional[str]:
    if "total_latency_s" not in task_frame.columns or "latency_scope" not in task_frame.columns:
        return None
    frame = task_frame.copy()
    frame["total_latency_s"] = pd.to_numeric(frame["total_latency_s"], errors="coerce")
    frame = frame.dropna(subset=["total_latency_s"])
    if frame.empty:
        return None
    scope = frame["latency_scope"].astype(str).value_counts().idxmax()  # mai mischiare scope diversi
    frame = frame[frame["latency_scope"].astype(str) == scope]
    groups = [(c, frame[frame["configuration"] == c]["total_latency_s"].tolist()) for c in order]
    groups = [(c, v) for c, v in groups if v]
    if not groups:
        return None
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(groups) + 2), 5))
    ax.boxplot([v for _, v in groups], showmeans=True)
    ax.set_xticks(range(1, len(groups) + 1), [ctx.label(c) for c, _ in groups], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("secondi per query")
    ax.set_title(f"Latenza per query (scope: {scope})")
    ax.grid(axis="y", alpha=0.25)
    ctx.save_fig(fig, "fig_latency.png", "Distribuzione della latenza", ctx.caption(int(sum(len(v) for _, v in groups)), len(groups), f"distribuzione per query, solo scope {scope}", "nessun IC"))
    return scope


def _fig_resources(ctx: _Ctx, comparison: pd.DataFrame) -> None:
    cols = [("performance.ram_max_sampled_mb", "RAM picco (MB)"), ("performance.gpu_memoria_max_sampled_mb", "GPU picco (MB)"),
            ("performance.process_cpu_percent_mean", "CPU media (%)")]
    cols = [(c, l) for c, l in cols if c in comparison.columns and _num(comparison, c).notna().any()]
    if not cols:
        return
    fig, axes = plt.subplots(1, len(cols), figsize=(4.6 * len(cols), 4), squeeze=False)
    names = [ctx.label(c) for c in comparison["configuration"].astype(str).tolist()]
    for ax, (c, l) in zip(axes[0], cols):
        ax.bar(range(len(names)), _num(comparison, c).fillna(0))
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=7)
        ax.set_title(l, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    ctx.save_fig(fig, "fig_resources.png", "Risorse", ctx.caption(int(ctx.n_tasks), len(names), "una misura per configurazione (campionata)", "nessun IC"))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def genera_relazione_fase(
    *, fase: str, dataset: str, split: str,
    comparison: pd.DataFrame, task_frame: pd.DataFrame,
    results: Sequence[Dict[str, Any]], report_dir: Path | str,
    latency_column: Optional[str] = None, latency_label: Optional[str] = None,
    n_boot: int = 2000, seed: int = 42,
) -> Dict[str, Any]:
    spec = PHASE_SPEC.get(fase, GENERIC_SPEC)
    manifest = (results[0].get("manifest") if results else None) or {}
    comparison = comparison.reset_index(drop=True)
    order = [str(c) for c in comparison["configuration"].tolist()]
    task_frame = task_frame.copy()
    if "task_id" not in task_frame.columns:
        task_frame["task_id"] = None
    task_frame["task_id"] = task_frame["task_id"].astype(object)
    task_frame["configuration"] = task_frame["configuration"].astype(str)
    n_tasks = int(task_frame["task_id"].nunique())
    ctx = _Ctx(fase, dataset, split, report_dir, manifest, n_tasks, n_boot, seed)
    ctx.labels = _configuration_labels(task_frame, comparison, order)

    is_cuad = str(dataset).lower() == "cuad"
    contract_map = _cluster_map(task_frame, "contract_id") if is_cuad else None
    template_map = _cluster_map(task_frame, "question_template_id") if is_cuad else None
    clusters = contract_map  # inferenza primaria CuAD: per contratto

    # ---- risoluzione metrica primaria (dichiarata a priori) -------------
    primary_key = spec["primary"]
    primary_col = _find_col(task_frame, primary_key)
    primary_note = None
    if primary_col is None:
        for alt in FALLBACK_PRIMARY:
            primary_col = _find_col(task_frame, alt)
            if primary_col:
                primary_note = f"La metrica primaria dichiarata ({CATALOG[primary_key]['label']}) non e' disponibile: usata {CATALOG[alt]['label']}."
                primary_key = alt
                break
    summary: Dict[str, Any] = {"phase": fase, "primary_metric": None, "warnings": ctx.warnings}
    if primary_col is None:
        ctx.warnings.append("Nessuna metrica primaria disponibile: relazione non generata.")
        return summary
    direction = CATALOG[primary_key]["dir"] or "max"
    label = CATALOG[primary_key]["label"]

    # ---- matrici task x configurazione per tutte le metriche disponibili -
    matrices: Dict[str, pd.DataFrame] = {}
    for key in CATALOG:
        column = _find_col(task_frame, key)
        if column:
            matrices[key] = _matrix(task_frame, column, order)
    primary = matrices[primary_key]
    configs = [c for c in order if c in primary.columns]
    n_obs = int(primary.notna().any(axis=1).sum())

    # ---- stime con IC per tutte le metriche, tabella lunga ---------------
    metric_rows: List[Dict[str, Any]] = []
    estimates: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for key, matrix in matrices.items():
        estimates[key] = {}
        headline = key == primary_key or key in spec["secondary"][:6]
        for c in configs:
            est = _estimate(matrix[c], clusters, n_boot=(n_boot if headline else max(200, n_boot // 5)), seed=seed)
            estimates[key][c] = est
            metric_rows.append({"metrica": CATALOG[key]["label"], "chiave": key, "configuration": c,
                                "configuration_label": ctx.label(c), "n": est["n"],
                                "stima": est["estimate"], "stimando": est["estimand"], "media_task": est["mean_task"],
                                "mediana": est["median"], "std": est["std"], "p25": est["p25"], "p75": est["p75"],
                                "ic95_basso": est["ci_low"], "ic95_alto": est["ci_high"]})
    ctx.guard("tabella metriche", lambda: ctx.save_table(pd.DataFrame(metric_rows), "metrics_ci"))

    # ---- baseline ------------------------------------------------------
    baseline = next((c for c in configs if str(c).lower() == "baseline" or str(c).lower().startswith("baseline")), configs[0])

    # ---- ranking sulla metrica primaria con tie-group vs migliore -------
    est_p = estimates[primary_key]
    ascending = direction == "min"
    ranked = sorted(configs, key=lambda c: (math.inf if est_p[c]["estimate"] is None else (est_p[c]["estimate"] if ascending else -est_p[c]["estimate"])))
    best = ranked[0]
    alpha_adj = ALPHA / max(1, len(configs) - 1)
    rank_rows = []
    for position, c in enumerate(ranked, start=1):
        row = {"rank": position, "configuration": c, "configuration_label": ctx.label(c), "estimate": est_p[c]["estimate"], "ci_low": est_p[c]["ci_low"],
               "ci_high": est_p[c]["ci_high"], "estimand": est_p[c]["estimand"], "n": est_p[c]["n"],
               "median": est_p[c]["median"], "std": est_p[c]["std"], "p25": est_p[c]["p25"], "p75": est_p[c]["p75"]}
        if c == best:
            row.update({"delta_vs_best": 0.0, "ci_delta_low": None, "ci_delta_high": None, "indistinguibile_dal_migliore": True})
        else:
            p = _paired(primary[best], primary[c], clusters, alpha=alpha_adj, n_boot=n_boot, seed=seed)
            row.update({"delta_vs_best": p.get("delta"), "ci_delta_low": p.get("ci_low"), "ci_delta_high": p.get("ci_high"),
                        "indistinguibile_dal_migliore": (not p["available"]) or (not p["excludes_zero"])})
        rank_rows.append(row)
    rank = pd.DataFrame(rank_rows)
    ties = rank[rank["indistinguibile_dal_migliore"]]["configuration"].tolist()
    ctx.guard("tabella ranking", lambda: ctx.save_table(rank, "ranking_primary"))

    best_strategy_rows = _best_per_strategy(
        fase=fase, configs=configs,
        strategies=_strategy_map(fase, task_frame, comparison, configs),
        estimates=est_p, direction=direction, labels=ctx.labels,
    )
    best_strategy_df = pd.DataFrame(best_strategy_rows)
    if not best_strategy_df.empty:
        ctx.guard("tabella migliore per strategia", lambda: ctx.save_table(best_strategy_df, "best_config_per_strategy"))

    # ---- rango medio descrittivo su tutte le metriche con direzione -----
    rank_metrics = [k for k in matrices if CATALOG[k]["dir"] in ("max", "min") and (k == primary_key or k in spec["secondary"])]
    rank_table = pd.DataFrame({CATALOG[k]["label"]: pd.Series({c: estimates[k][c]["estimate"] for c in configs}).rank(
        ascending=(CATALOG[k]["dir"] == "min"), method="average", na_option="keep") for k in rank_metrics})
    mean_rank = rank_table.mean(axis=1).sort_values() if not rank_table.empty else pd.Series(dtype=float)
    if not rank_table.empty:
        out = rank_table.copy()
        out.insert(0, "rango_medio", out.mean(axis=1))
        out = out.sort_values("rango_medio").reset_index().rename(columns={"index": "configuration"})
        ctx.guard("tabella rank medio", lambda: ctx.save_table(out, "mean_rank_descriptive"))

    # ---- confronti appaiati vs baseline (Bonferroni) ---------------------
    others = [c for c in configs if c != baseline]
    alpha_b = ALPHA / max(1, len(others))
    paired_rows = []
    for key in dict.fromkeys([primary_key] + [k for k in spec["secondary"] if k in matrices][:4]):
        for c in others:
            p = _paired(matrices[key][baseline], matrices[key][c], clusters, alpha=ALPHA, n_boot=n_boot, seed=seed)
            padj = _paired(matrices[key][baseline], matrices[key][c], clusters, alpha=alpha_b, n_boot=n_boot, seed=seed) if p["available"] else p
            good = None
            if p["available"] and CATALOG[key]["dir"]:
                good = (p["delta"] > 0) == (CATALOG[key]["dir"] == "max") if p["delta"] != 0 else None
            paired_rows.append({"metrica": CATALOG[key]["label"], "chiave": key, "baseline": baseline,
                                "baseline_label": ctx.label(baseline), "configuration": c,
                                "configuration_label": ctx.label(c),
                                "available": p["available"], "n_paired": p.get("n_paired"), "n_dropped_unpaired": p.get("n_dropped_unpaired"),
                                "delta": p.get("delta"), "ci_low": p.get("ci_low"), "ci_high": p.get("ci_high"),
                                "dz": p.get("dz"), "unita_bootstrap": p.get("unit"),
                                "ic_bonferroni_basso": padj.get("ci_low"), "ic_bonferroni_alto": padj.get("ci_high"),
                                "significativo_nominale": p.get("excludes_zero"), "significativo_bonferroni": padj.get("excludes_zero"),
                                "migliora_baseline": good})
    paired_df = pd.DataFrame(paired_rows)
    if not paired_df.empty:
        ctx.guard("tabella appaiati", lambda: ctx.save_table(paired_df, "paired_vs_baseline"))

    # ---- viste di aggregazione ------------------------------------------
    agg_rows = []
    for c in configs:
        row = {"configuration": c, "configuration_label": ctx.label(c), "macro_task": float(primary[c].mean()) if primary[c].notna().any() else None}
        if is_cuad and contract_map:
            tf = primary[c].dropna().to_frame("v")
            tf["contratto"] = [contract_map.get(str(t)) for t in tf.index]
            row["macro_contratto"] = float(tf.groupby("contratto")["v"].mean().mean()) if tf["contratto"].notna().any() else None
        if is_cuad and template_map:
            tf = primary[c].dropna().to_frame("v")
            tf["template"] = [template_map.get(str(t)) for t in tf.index]
            row["macro_template"] = float(tf.groupby("template")["v"].mean().mean()) if tf["template"].notna().any() else None
        agg_rows.append(row)
    micro_note = "Micro per evidenza: non disponibile (pesi dei token gold assenti nei dettagli)."
    weight_col = next((col for col in task_frame.columns if col.startswith("evidence_diagnostics.") and (col.endswith("gold_token_count") or col.endswith("gold_tokens_total") or col.endswith("n_gold_tokens"))), None)
    if weight_col and primary_key == "ev_cov":
        weights = task_frame.assign(_w=pd.to_numeric(task_frame[weight_col], errors="coerce")).groupby("task_id")["_w"].first()
        for row in agg_rows:
            vals = primary[row["configuration"]].dropna()
            w = weights.reindex(vals.index).fillna(0)
            row["micro_evidenza_token_gold"] = float((vals * w).sum() / w.sum()) if w.sum() > 0 else None
        micro_note = f"Micro per evidenza: media pesata sui token gold ({weight_col})."
    agg_df = pd.DataFrame(agg_rows)
    ctx.guard("tabella aggregazioni", lambda: ctx.save_table(agg_df, "aggregation_views"))

    # ---- esclusioni / non valutabili -----------------------------------
    total_by_config = task_frame.groupby("configuration")["task_id"].nunique()
    excl = pd.DataFrame([{"configuration": c, "configuration_label": ctx.label(c), "task_totali": int(total_by_config.get(c, 0)), "task_valutabili": est_p[c]["n"],
                          "task_non_valutabili": int(total_by_config.get(c, 0)) - est_p[c]["n"]} for c in configs])
    ctx.guard("tabella esclusioni", lambda: ctx.save_table(excl, "evaluability"))

    # ---- costo: latenza e Pareto ----------------------------------------
    quality = {c: est_p[c]["estimate"] for c in configs if est_p[c]["estimate"] is not None}
    cost, front = {}, []
    if latency_column and latency_column in comparison.columns:
        lat = _num(comparison, latency_column)
        cost = {str(n): float(v) for n, v in zip(comparison["configuration"], lat) if pd.notna(v)}
        front = _pareto(quality, cost, direction)

    # ---- analisi per domanda / contratto / template -----------------------
    per_q = primary.copy()
    per_q.insert(0, "media_configurazioni", per_q.mean(axis=1))
    ctx.guard("tabella per domanda", lambda: ctx.save_table(per_q.reset_index(), "per_question_primary"))
    hard_zero = int((primary.fillna(math.nan).max(axis=1) <= 0).sum()) if not primary.empty else 0
    all_perfect = int((primary.min(axis=1) >= 1.0 - 1e-12).sum()) if not primary.empty else 0
    per_contract = per_template = None
    if is_cuad and contract_map:
        tmp = primary.copy()
        tmp["_c"] = [contract_map.get(str(t)) for t in tmp.index]
        per_contract = tmp.dropna(subset=["_c"]).groupby("_c")[configs].mean()
        ctx.guard("tabella per contratto", lambda: ctx.save_table(per_contract.reset_index().rename(columns={"_c": "contract_id"}), "per_contract_primary"))
    if is_cuad and template_map:
        tmp = primary.copy()
        tmp["_t"] = [template_map.get(str(t)) for t in tmp.index]
        per_template = tmp.dropna(subset=["_t"]).groupby("_t")[configs].mean()
        ctx.guard("tabella per template", lambda: ctx.save_table(per_template.reset_index().rename(columns={"_t": "question_template_id"}), "per_template_primary"))

    # ---- grafici --------------------------------------------------------
    ctx.guard("fig ranking", lambda: _fig_ranking(ctx, rank, label, direction, n_obs))
    profile_keys = [k for k in dict.fromkeys([primary_key] + spec["secondary"]) if k in matrices]
    profile = pd.DataFrame({CATALOG[k]["label"]: pd.Series({c: estimates[k][c]["estimate"] for c in configs}) for k in profile_keys})
    ctx.guard("fig profilo", lambda: _fig_profile(ctx, profile, n_obs))
    ctx.guard("fig boxplot", lambda: _fig_boxplot(ctx, primary, label, ranked, n_obs))
    if not paired_df.empty:
        ctx.guard("fig forest", lambda: _fig_forest(ctx, paired_df[paired_df["chiave"] == primary_key], label, baseline, n_obs))
    if front:
        ctx.guard("fig pareto", lambda: _fig_pareto(ctx, quality, cost, front, label, latency_label or latency_column, n_obs))
    factor = _factor(comparison)
    group = _group_col(comparison, factor)
    if factor in ("top_k", "chunk_size", "context_budget_tokens") and factor:
        ctx.guard("fig curve", lambda: _fig_curves(ctx, "fig_k_curves.png", f"Metriche di ranking in funzione di {factor}", ["s_recall", "s_f1", "s_ndcg", "s_mrr", "s_precision"], matrices, comparison, factor, group, n_obs))
        ctx.guard("fig coverage", lambda: _fig_curves(ctx, "fig_coverage_curves.png", f"Copertura in funzione di {factor}", ["chunk_cov", "tok_cov", "ev_cov"], matrices, comparison, factor, group, n_obs))
        ctx.guard("fig saturazione", lambda: _fig_saturation(ctx, matrices, comparison, group, n_obs))
    if fase == "retrieval" and group == "retrieval" and "top_k" in comparison.columns:
        ctx.guard("fig strategie", lambda: _fig_strategy_bars(ctx, matrices, comparison, "retrieval", "top_k", n_obs))
    if fase == "chunking":
        gold_series = {CATALOG[k]["label"]: pd.Series({c: estimates[k][c]["estimate"] for c in configs}) for k in ("g_cov", "g_integrity", "g_preserv", "g_frag", "g_break", "g_dup") if k in matrices}
        ctx.guard("fig chunking gold", lambda: _grouped_bars(ctx, "fig_chunking_gold.png", "Preservazione delle evidenze gold per configurazione", gold_series, configs, n_obs))
        dim_series = {CATALOG[k]["label"]: pd.Series({c: estimates[k][c]["estimate"] for c in configs}) for k in ("k_dup", "k_cov") if k in matrices}
        ctx.guard("fig chunking dim", lambda: _grouped_bars(ctx, "fig_chunking_dimensions.png", "Ridondanza e copertura dei token sorgente", dim_series, configs, n_obs))
    before_prefix = "retrieval_before_reranking" if fase == "reranking" else ("retrieval_before_context_budget" if fase == "context_budget" else None)
    before_after: Dict[str, Dict[str, pd.Series]] = {}
    if before_prefix:
        for metric in ("ndcg", "mrr", "recall"):
            col = f"{before_prefix}.sentence_strict.metrics.{metric}"
            after_col = _ret("sentence_strict", metric)
            if col in task_frame.columns and after_col in task_frame.columns and _num(task_frame, col).notna().any():
                before_after[metric] = {
                    "prima": _matrix(task_frame, col, order).mean(),
                    "dopo": _matrix(task_frame, after_col, order).mean(),
                }
        if fase == "context_budget":
            col_b = "evidence_before_context_budget.evidence_coverage_at_k"
            col_a = "evidence_diagnostics.evidence_coverage_at_k"
            if col_b in task_frame.columns and col_a in task_frame.columns and _num(task_frame, col_b).notna().any():
                before_after["evidence_coverage"] = {"prima": _matrix(task_frame, col_b, order).mean(), "dopo": _matrix(task_frame, col_a, order).mean()}
        title = "Prima e dopo il reranking" if fase == "reranking" else "K fisso (prima del budget) vs budget di contesto fisso"
        series = {f"{m} - {w}": v for m, d in before_after.items() for w, v in d.items()}
        ctx.guard("fig prima/dopo", lambda: _grouped_bars(ctx, "fig_before_after.png", title, series, configs, n_obs))
    if fase == "context_budget" and "ret_tokens" in matrices:
        ctx.guard("fig token budget", lambda: _grouped_bars(ctx, "fig_retrieved_tokens.png", "Token di contesto effettivamente recuperati", {"retrieved_token_count": pd.Series({c: estimates["ret_tokens"][c]["estimate"] for c in configs})}, configs, n_obs, "token"))
    ctx.guard("fig per domanda", lambda: _fig_heatmap_questions(ctx, primary, label, ranked))
    latency_scope = ctx.guard("fig latenza", lambda: _fig_latency_box(ctx, task_frame, ranked))
    ctx.guard("fig risorse", lambda: _fig_resources(ctx, comparison))
    if per_template is not None:
        ctx.guard("fig template", lambda: _fig_template_bars(ctx, per_template, best, baseline, label, int(len(per_template))))
    if per_contract is not None:
        ctx.guard("fig contratto", lambda: _fig_contract_scatter(ctx, per_contract, best, baseline, label, int(len(per_contract))))

    # ---- relazione -------------------------------------------------------
    relazione = ctx.guard("relazione", lambda: _scrivi_relazione(
        ctx, spec, primary_key, label, direction, primary_note, configs, baseline, best, ranked, rank, ties, alpha_adj,
        paired_df, agg_df, micro_note, excl, mean_rank, rank_metrics, quality, cost, front, latency_label, latency_scope,
        before_after, factor, group, comparison, estimates, matrices, hard_zero, all_perfect, n_obs, is_cuad,
        per_contract, per_template, profile, task_frame, best_strategy_df))
    summary.update({
        "primary_metric": label, "primary_metric_direction": direction, "primary_metric_declared_a_priori": primary_note is None,
        "best_configuration": best, "best_configuration_label": ctx.label(best),
        "best_estimate": est_p[best]["estimate"],
        "best_ci": [est_p[best]["ci_low"], est_p[best]["ci_high"]],
        "configuration_labels": dict(ctx.labels),
        "best_per_strategy": best_strategy_rows,
        "statistically_indistinguishable_from_best": ties, "baseline": baseline,
        "ranking": [{"rank": int(r["rank"]), "configuration": r["configuration"],
                     "configuration_label": r["configuration_label"],
                     "estimate": r["estimate"]} for r in rank_rows],
        "pareto_front": front, "n_tasks": n_tasks, "n_evaluable_primary": n_obs,
        "relazione": relazione, "figures": ctx.figures, "tables": ctx.table_files, "warnings": ctx.warnings,
    })
    return summary


# --------------------------------------------------------------------------
# Relazione narrativa
# --------------------------------------------------------------------------

def _ci_txt(est: Dict[str, Any]) -> str:
    return f"[{_fmt(est['ci_low'])}, {_fmt(est['ci_high'])}]" if est.get("ci_low") is not None else "[n/d]"


def _scrivi_relazione(ctx, spec, primary_key, label, direction, primary_note, configs, baseline, best, ranked, rank, ties, alpha_adj,
                      paired_df, agg_df, micro_note, excl, mean_rank, rank_metrics, quality, cost, front, latency_label, latency_scope,
                      before_after, factor, group, comparison, estimates, matrices, hard_zero, all_perfect, n_obs, is_cuad,
                      per_contract, per_template, profile, task_frame, best_strategy_df) -> str:
    est = estimates[primary_key]
    m = ctx.manifest
    L: List[str] = []
    add = L.append
    def cfg(name: Any) -> str:
        return ctx.label(name)
    verb = "piu' alto" if direction == "max" else "piu' basso"
    add(f"# Relazione di fase — {spec['title']}")
    add("")
    add(f"*Generata automaticamente il {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} dai risultati della fase; "
        "ogni numero proviene dalle tabelle in `tables/`.*")
    add("")
    add("| Campo | Valore |\n| --- | --- |")
    add(f"| Dataset | {ctx.dataset} |\n| Split | {ctx.split} |\n| Revision dataset | {m.get('dataset_revision', 'n/d')} |")
    add(f"| Coorte | {ctx.cohort_label} |\n| Task con metrica primaria valutabile | {n_obs} |\n| Configurazioni | {len(configs)} |")
    add(f"| Seed campionamento | {m.get('sampling_seed', 'n/d')} |\n| Bootstrap | {ctx.n_boot} repliche, seed {ctx.seed} |")
    add("")
    add("## 1. Obiettivo")
    add("")
    add(spec["objective"])
    add("")
    add("## 2. Disegno sperimentale")
    add("")
    add(f"- **Variabile manipolata:** {spec['manipulated']}.")
    add(f"- **Variabili controllate:** {spec['controlled']}.")
    add("- **Unita' di analisi:** il task canonico (`task_id`); le righe duplicate del dataset non sono osservazioni indipendenti.")
    if is_cuad:
        add("- **Dipendenza dei dati (CuAD):** le coppie domanda-contratto condividono contratti e template di domanda; l'inferenza primaria e' un bootstrap per cluster di contratto, il template e' un'analisi di sensibilita'.")
    add(f"- **Metrica primaria (dichiarata a priori):** {label} ({verb} = migliore). Motivazione: {spec['primary_why']}.")
    if primary_note:
        add(f"- **Attenzione:** {primary_note}")
    add("- **Metriche secondarie:** riportate per descrivere il profilo di ciascuna configurazione; non vengono usate per scegliere il vincitore.")
    add("- **Dataset non aggregati:** TechQA e CuAD non vengono mai combinati in un unico punteggio.")
    add("")
    add("## 3. Dati e coorte")
    add("")
    add(f"La fase e' stata eseguita su {ctx.n_tasks} task distinti. La tabella riporta, per configurazione, i task con metrica primaria valutabile; "
        "i task non valutabili sono esclusi dalla media (mai contati come zero).")
    add("")
    add(_md_table(excl.drop(columns=["configuration", "configuration_label"]).assign(
        Configurazione=excl["configuration_label"].astype(str).values
    )[["Configurazione", "task_totali", "task_valutabili", "task_non_valutabili"]]))
    add("")
    add("## 4. Metodo statistico")
    add("")
    estimand = est[best]["estimand"]
    add(f"- **Stima:** {estimand}. Per ogni configurazione si riportano stima, mediana, deviazione standard, quartili e IC95% bootstrap percentile ({ctx.n_boot} repliche).")
    add("- **Confronti:** sempre appaiati sullo stesso `task_id`, sull'intersezione dei task valutabili in entrambe le configurazioni (i task scartati sono riportati in `n_dropped_unpaired`). Delta = configurazione − riferimento.")
    add(f"- **Molteplicita':** gli IC nominali al 95% non sono corretti; la colonna Bonferroni usa alpha/m. Per il confronto col migliore m = {max(1, len(configs) - 1)} (alpha = {alpha_adj:.4f}).")
    add("- **Dimensione dell'effetto:** d_z appaiato (media dei delta / deviazione standard dei delta); non e' un test di ipotesi.")
    add("- **Ranking:** l'ordine finale dipende solo dalla metrica primaria. Il rango medio sulle altre metriche e' solo descrittivo e non designa un vincitore.")
    add("")
    add("## 5. Risultati")
    add("")
    add(f"### 5.1 Ranking sulla metrica primaria — {label}")
    add("")
    view = rank[["rank", "configuration_label", "estimate", "ci_low", "ci_high", "median", "std", "delta_vs_best", "ci_delta_low", "ci_delta_high", "indistinguibile_dal_migliore"]].copy()
    view.columns = ["Rank", "Configurazione", "Stima", "IC95 basso", "IC95 alto", "Mediana", "Dev.std", "Delta vs migliore", "IC delta basso (Bonf.)", "IC delta alto (Bonf.)", "Indistinguibile dal migliore"]
    add(_md_table(view))
    add("")
    add("![Ranking](fig_ranking_primary.png)")
    add("")
    best_row = rank.iloc[0]
    second = rank.iloc[1] if len(rank) > 1 else None
    para = (f"La configurazione **{cfg(best)}** ottiene {label} = {_fmt(best_row['estimate'])} (IC95% {_ci_txt(est[best])}, {estimand})")
    if second is not None:
        para += (f"; la seconda, **{cfg(second['configuration'])}**, ottiene {_fmt(second['estimate'])}. "
                 f"La differenza appaiata e' {_fmt(second['delta_vs_best'])} con IC Bonferroni [{_fmt(second['ci_delta_low'])}, {_fmt(second['ci_delta_high'])}]: ")
        para += ("il primo posto e' **statisticamente distinguibile** dal secondo." if not second["indistinguibile_dal_migliore"]
                 else "il primo posto **non e' statisticamente distinguibile** dal secondo con questi dati.")
    add(para)
    add("")
    if len(ties) > 1:
        add(f"Il gruppo di configurazioni non distinguibili dal migliore e' composto da: {', '.join(f'`{cfg(t)}`' for t in ties)}. "
            "Entro questo gruppo la scelta va fatta su costo e vincoli operativi, non sul punteggio.")
    else:
        add("Nessuna altra configurazione e' indistinguibile dal migliore dopo la correzione di Bonferroni.")
    add("")
    add("### 5.2 Profilo completo delle metriche")
    add("")
    add("Valori medi (stima della sezione 4) di tutte le metriche disponibili; il colore del grafico e' normalizzato per riga, i numeri sono reali.")
    add("")
    profile_view = profile.copy()
    profile_view.index = [cfg(c) for c in profile_view.index]
    add(_md_table(profile_view.reset_index().rename(columns={"index": "Configurazione"})))
    add("")
    add("![Profilo](fig_metric_profile.png)")
    add("")
    add("![Distribuzione per task](fig_boxplot_primary.png)")
    add("")
    if len(mean_rank):
        top3 = ", ".join(f"{cfg(n)} ({_fmt(v, 2)})" for n, v in mean_rank.head(3).items())
        add(f"Rango medio descrittivo su {len(rank_metrics)} metriche (1 = migliore): {top3}. Tabella completa in `tables/mean_rank_descriptive.csv`. "
            "Non sostituisce il ranking della sezione 5.1.")
        add("")
    add("### 5.3 Confronti appaiati con la baseline")
    add("")
    named = str(baseline).lower().startswith("baseline")
    add(f"Riferimento: `{cfg(baseline)}`"
        + ("." if named else " (nessuna configurazione e' denominata baseline: e' stata usata la prima della fase come riferimento, non come scelta di merito)."))
    add("")
    add("Delta = configurazione − riferimento; per le metriche da minimizzare un delta negativo e' un miglioramento.")
    add("")
    if not paired_df.empty:
        pv = paired_df[paired_df["chiave"] == primary_key][["configuration_label", "n_paired", "delta", "ci_low", "ci_high", "ic_bonferroni_basso", "ic_bonferroni_alto", "dz", "significativo_bonferroni", "migliora_baseline"]].copy()
        pv.columns = ["Configurazione", "N appaiati", "Delta", "IC95 basso", "IC95 alto", "IC Bonf. basso", "IC Bonf. alto", "d_z", "Significativo (Bonf.)", "Migliora la baseline"]
        add(_md_table(pv))
        add("")
        add("![Delta appaiati](fig_paired_deltas.png)")
        sig = paired_df[(paired_df["chiave"] == primary_key) & (paired_df["significativo_bonferroni"] == True) & (paired_df["migliora_baseline"] == True)]  # noqa: E712
        worse = paired_df[(paired_df["chiave"] == primary_key) & (paired_df["significativo_bonferroni"] == True) & (paired_df["migliora_baseline"] == False)]  # noqa: E712
        add("")
        add(f"Sulla metrica primaria, {len(sig)} configurazioni migliorano la baseline in modo significativo dopo Bonferroni"
            + (f" ({', '.join(f'`{cfg(c)}`' for c in sig['configuration'])})" if len(sig) else "")
            + f"; {len(worse)} la peggiorano in modo significativo"
            + (f" ({', '.join(f'`{cfg(c)}`' for c in worse['configuration'])})" if len(worse) else "") + ".")
    else:
        add("Confronti appaiati non disponibili (una sola configurazione o dati insufficienti).")
    add("")
    add("### 5.4 Analisi specifica della fase")
    add("")
    if factor:
        sub = []
        groups = sorted({str(v) for v in comparison[group].dropna()}) if group else [None]
        for g in groups:
            part = comparison if g is None else comparison[comparison[group].astype(str) == g]
            xs, ys = [], []
            for _, row in part.iterrows():
                n = row["configuration"]
                if n in estimates[primary_key] and estimates[primary_key][n]["estimate"] is not None and pd.notna(row.get(factor)):
                    xs.append(float(row[factor]))
                    ys.append(float(estimates[primary_key][n]["estimate"]))
            if len(xs) >= 2:
                sub.append(f"- {('`' + g + '`: ') if g else ''}al variare di `{factor}` ({', '.join(f'{x:g}' for x in sorted(xs))}) la metrica primaria ha andamento **{_trend(xs, ys)}**; "
                           f"variazione tra estremi: {_fmt(ys[xs.index(max(xs))] - ys[xs.index(min(xs))])}.")
        add("\n".join(sub) if sub else f"Il fattore `{factor}` ha meno di due livelli per gruppo: nessun andamento valutabile.")
        add("")
        for name in ("fig_k_curves.png", "fig_coverage_curves.png", "fig_ranking_vs_saturation.png", "fig_strategy_comparison.png"):
            if any(f["file"] == name for f in ctx.figures):
                add(f"![{name}]({name})")
                add("")
        if "tok_cov" in estimates and "s_ndcg" in estimates:
            add("Token Coverage@K e Chunk Coverage@K misurano quanta parte del corpus viene recuperata (saturazione e ridondanza), "
                "Gold Evidence Coverage@K quanta parte dei soli token gold: sono grandezze distinte e non intercambiabili. "
                "Il grafico `fig_ranking_vs_saturation.png` mostra se un'alta copertura del corpus si accompagna o meno a un buon ranking.")
            add("")
    if ctx.fase == "chunking":
        for name in ("fig_chunking_gold.png", "fig_chunking_dimensions.png"):
            if any(f["file"] == name for f in ctx.figures):
                add(f"![{name}]({name})")
                add("")
    if before_after:
        rows = []
        for metric, d in before_after.items():
            for c in configs:
                b, a = d["prima"].get(c), d["dopo"].get(c)
                rows.append({"metrica": metric, "configuration": c, "configuration_label": cfg(c), "prima": b, "dopo": a, "delta": (a - b) if pd.notna(a) and pd.notna(b) else None})
        add(_md_table(pd.DataFrame(rows)))
        add("")
        add("![Prima/dopo](fig_before_after.png)")
        add("")
    if not factor and not before_after and ctx.fase != "chunking":
        add("Per questa fase il confronto principale e' quello tra configurazioni nominali delle sezioni precedenti.")
        add("")
    add("### 5.5 Costo computazionale")
    add("")
    if cost and front:
        lat_best = cost.get(best)
        lat_base = cost.get(baseline)
        sentence = f"Scope della latenza: {latency_label}. Configurazioni sulla frontiera di Pareto qualita'/latenza: {', '.join(f'`{cfg(c)}`' for c in front)}."
        if lat_best and lat_base and lat_base > 0:
            sentence += f" Il migliore ({cfg(best)}) ha latenza media {lat_best:.3f} s contro {lat_base:.3f} s della baseline ({lat_best / lat_base:.2f}x)."
        add(sentence)
        add("")
        add("![Pareto](fig_pareto_quality_cost.png)")
    else:
        add("Latenza non confrontabile in un unico scope per questa fase (o dati assenti): nessuna frontiera di Pareto calcolata. "
            "Le latenze con riuso di cache non vengono mai mescolate con quelle complete.")
    add("")
    for name in ("fig_latency.png", "fig_resources.png"):
        if any(f["file"] == name for f in ctx.figures):
            add(f"![{name}]({name})")
            add("")
    add("### 5.6 Viste di aggregazione")
    add("")
    add(_md_table(agg_df.drop(columns=["configuration", "configuration_label"]).assign(
        Configurazione=agg_df["configuration_label"].astype(str).values
    )[["Configurazione"] + [c for c in agg_df.columns if c not in ("configuration", "configuration_label")]]))
    add("")
    add(micro_note)
    add("")
    if is_cuad and (per_contract is not None or per_template is not None):
        add("### 5.7 CuAD: risultati per contratto e per template")
        add("")
        if per_contract is not None:
            deltas = (per_contract[best] - per_contract[baseline]).dropna() if best != baseline and baseline in per_contract.columns else pd.Series(dtype=float)
            if len(deltas):
                add(f"Su {len(per_contract)} contratti, `{cfg(best)}` supera la baseline in {int((deltas > 0).sum())}, pareggia in {int((deltas == 0).sum())} e perde in {int((deltas < 0).sum())}.")
            add("")
            add("![Per contratto](fig_by_contract.png)")
        if per_template is not None:
            add("")
            add(f"I template analizzati sono {len(per_template)}; i risultati completi sono in `tables/per_template_primary.csv`. Le differenze tra template riflettono la difficolta' intrinseca del tipo di domanda e vanno lette come sensibilita', non come campioni indipendenti.")
            add("")
            add("![Per template](fig_by_template.png)")
        add("")
    add("### 5.8 Analisi per domanda ed errori")
    add("")
    add(f"Su {n_obs} task valutabili, {hard_zero} hanno metrica primaria nulla in **tutte** le configurazioni (task intrattabili con questa famiglia di tecniche) e {all_perfect} hanno punteggio massimo in tutte. "
        "L'elenco completo per task e' in `tables/per_question_primary.csv`.")
    add("")
    add("![Per domanda](fig_per_question.png)")
    add("")
    add("### 5.9 Migliore configurazione per strategia (massimo, non media tra configurazioni)")
    add("")
    if not best_strategy_df.empty:
        best_view = best_strategy_df.drop(columns=["fase"]).rename(columns={
            "strategia": "Strategia", "configuration_label": "Configurazione",
            "stima": "Stima", "ic95_basso": "IC95 basso", "ic95_alto": "IC95 alto",
            "n": "N task", "n_configurazioni": "Configurazioni nella strategia",
        }).drop(columns=["configuration"])
        add("Per ogni strategia si riporta la configurazione con il valore migliore della metrica primaria "
            "(massimo; minimo per le metriche da minimizzare), scelta tra le configurazioni della strategia senza mediarle tra loro.")
        add("")
        add(_md_table(best_view))
        add("")
        add("Tabella completa con gli ID di provenienza in `tables/best_config_per_strategy.csv`.")
    else:
        add("Nessuna strategia con configurazioni valutabili per la metrica primaria.")
    add("")
    add("## 6. Discussione")
    add("")
    add(f"1. **Tecnica migliore.** Secondo la metrica primaria dichiarata a priori, la configurazione migliore e' `{cfg(best)}`. "
        + ("Il margine sul secondo posto e' statisticamente solido." if second is not None and not second["indistinguibile_dal_migliore"]
           else "Il margine sul secondo posto non e' statisticamente solido: il ranking va letto come gruppo di pari merito."))
    if len(rank) > 1:
        add(f"2. **Ordine completo.** {' > '.join(f'`{cfg(c)}`' for c in ranked)}.")
    if not paired_df.empty:
        prim = paired_df[(paired_df["chiave"] == primary_key) & (paired_df["available"] == True)]  # noqa: E712
        if len(prim):
            top = prim.loc[prim["delta"].abs().idxmax()]
            add(f"3. **Effetto piu' ampio rispetto alla baseline.** `{cfg(top['configuration'])}` con delta {_fmt(top['delta'])} (IC95% [{_fmt(top['ci_low'])}, {_fmt(top['ci_high'])}], d_z = {_fmt(top['dz'])}).")
    if len(mean_rank) and mean_rank.index[0] != best:
        add(f"4. **Divergenza tra criteri.** Il rango medio descrittivo sulle altre metriche premia `{cfg(mean_rank.index[0])}`, non `{cfg(best)}`: la scelta dipende dall'obiettivo (ranking vs copertura/ridondanza).")
    if cost and front and best not in front:
        add(f"5. **Costo.** `{cfg(best)}` non e' sulla frontiera di Pareto qualita'/latenza: esistono configurazioni con qualita' simile e costo inferiore ({', '.join(f'`{cfg(c)}`' for c in front)}).")
    add("")
    add("## 7. Minacce alla validita' e limiti")
    add("")
    add(f"- **Potenza statistica:** {n_obs} task valutabili; IC ampi indicano differenze non risolte, non assenza di effetto.")
    add("- **Confronti multipli:** la correzione di Bonferroni e' conservativa; gli IC nominali sono riportati accanto a quelli corretti.")
    add("- **Una sola esecuzione per configurazione:** la variabilita' dovuta a componenti non deterministici (LLM, hardware) non e' stimata.")
    add("- **Validita' esterna:** i risultati valgono per questo dataset, questo split e i modelli utilizzati; non si generalizzano all'altro dataset ne' ad altri modelli.")
    add("- **Ground truth:** gold derivato dalle annotazioni di RAGBench; le frasi non allineate sono riportate e non contate come successi.")
    for caveat in spec["caveats"]:
        add(f"- {caveat}")
    if ctx.warnings:
        add(f"- **Avvisi di generazione del report:** {len(ctx.warnings)} (vedere `phase_report.json`).")
    add("")
    add("## 8. Conclusioni")
    add("")
    add(f"Nella fase *{spec['title']}* su {ctx.dataset}/{ctx.split}, `{cfg(best)}` e' la configurazione con {label} {verb} "
        f"({_fmt(est[best]['estimate'])}, IC95% {_ci_txt(est[best])}). "
        + (f"Le configurazioni {', '.join(f'`{cfg(t)}`' for t in ties if t != best)} non sono distinguibili da essa con i dati disponibili. " if len(ties) > 1 else "")
        + "La raccomandazione operativa va confermata nella fase di composizione, dove le scelte vincenti delle singole fasi sono combinate e rivalutate insieme.")
    add("")
    add("## Appendice A — Figure")
    add("")
    for f in ctx.figures:
        add(f"- `{f['file']}` — {f['title']}. {f['caption']}")
    add("")
    add("## Appendice B — Riproducibilita'")
    add("")
    keys = ["git_commit", "dataset_revision", "split", "sampling_seed", "sampling_strategy", "num_samples", "cohort_hash", "source_fingerprint", "retrieval_mode"]
    add("| Campo | Valore |\n| --- | --- |")
    for key in keys:
        if key in m:
            add(f"| {key} | {str(m[key])[:80]} |")
    run_ids = [str(r) for r in comparison["run_id"].dropna().tolist()] if "run_id" in comparison.columns else []
    if run_ids:
        add("")
        add("Run incluse: " + ", ".join(f"`{r}`" for r in run_ids) + ".")
    path = ctx.dir / "relazione.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------
# Report finale per dataset (riassume i report di fase gia' prodotti)
# --------------------------------------------------------------------------

PHASE_ORDER = ["chunking", "embedding", "retrieval", "reranking", "query_processing", "context_budget", "prompting"]


def genera_report_finale(*, dataset: str, split: str, output_root: Path | str) -> Optional[Dict[str, Any]]:
    """Riassume l'ultimo report di ciascuna fase in ``<dataset>/final_report/<stamp>/``.

    Non ricalcola metriche: legge ``phase_report.json``.  TechQA e CuAD non
    vengono mai combinati: la funzione lavora su un solo dataset per volta.
    """
    import json

    root = Path(output_root) / dataset
    phases_root = root / "phase_reports"
    if not phases_root.exists():
        return None
    rows: List[Dict[str, Any]] = []
    for phase_dir in sorted(p for p in phases_root.iterdir() if p.is_dir()):
        stamps = sorted((d for d in phase_dir.iterdir() if d.is_dir()), key=lambda d: d.name)
        for stamp_dir in reversed(stamps):  # ultimo report con relazione valida
            report = stamp_dir / "phase_report.json"
            if not report.exists():
                continue
            payload = json.loads(report.read_text(encoding="utf-8"))
            info = payload.get("relazione_summary") or {}
            if payload.get("split") != split or not info.get("best_configuration"):  # mai mescolare split
                continue
            ci = info.get("best_ci") or [None, None]
            labels = info.get("configuration_labels") or {}
            ties = info.get("statistically_indistinguishable_from_best", [])
            best_id = info.get("best_configuration")
            rows.append({
                "fase": payload.get("phase", phase_dir.name), "metrica_primaria": info.get("primary_metric"),
                "migliore": info.get("best_configuration_label") or best_id,
                "migliore_id": best_id, "stima": info.get("best_estimate"),
                "ic95_basso": ci[0], "ic95_alto": ci[1],
                "indistinguibili_dal_migliore": ", ".join(
                    str(labels.get(t, t)) for t in ties if t != best_id
                ),
                "n_configurazioni": payload.get("n_configurations"), "n_task": info.get("n_tasks"),
                "relazione": str((stamp_dir / "relazione.md").relative_to(root)) if (stamp_dir / "relazione.md").exists() else "",
            })
            break
    if not rows:
        return None
    rows.sort(key=lambda r: PHASE_ORDER.index(r["fase"]) if r["fase"] in PHASE_ORDER else 99)
    frame = pd.DataFrame(rows)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out_dir = root / "final_report" / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    frame.to_csv(out_dir / "phases_summary.csv", index=False)
    solid = [r["fase"] for r in rows if not r["indistinguibili_dal_migliore"]]
    tied = [r["fase"] for r in rows if r["indistinguibili_dal_migliore"]]
    lines = [
        f"# Report finale — {dataset} / {split}", "",
        f"*Generato il {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} dai report di fase; nessuna metrica e' stata ricalcolata.*", "",
        "## 1. Sintesi per fase", "",
        "Ogni riga e' la tecnica migliore della fase secondo la metrica primaria dichiarata a priori per quella fase. "
        "Le metriche primarie differiscono tra fasi: i valori **non sono confrontabili tra righe**.", "",
        _md_table(frame.drop(columns=["relazione"])), "",
        "## 2. Solidita' dei risultati", "",
        f"- Fasi con un vincitore statisticamente distinguibile dal secondo/gruppo (Bonferroni): {', '.join(solid) if solid else 'nessuna'}.",
        f"- Fasi in cui il vincitore e' in un gruppo di pari merito: {', '.join(tied) if tied else 'nessuna'}.", "",
        "## 3. Configurazione suggerita", "",
        "Combinando le tecniche migliori di ciascuna fase si ottiene la seguente pipeline candidata:", "",
    ]
    for r in rows:
        lines.append(f"- **{r['fase']}**: `{r['migliore']}`" + (f" (pari merito con: {r['indistinguibili_dal_migliore']})" if r["indistinguibili_dal_migliore"] else ""))
    lines += [
        "", "**Questa composizione non e' un risultato misurato.** Ogni fase ha variato un solo fattore tenendo fissi gli altri; "
        "le interazioni tra fattori (ad esempio chunk size x K, o reranker x strategia di retrieval) non sono state valutate e la pipeline "
        "composta va rieseguita come configurazione a se' e confrontata in modo appaiato con la baseline prima di essere raccomandata.", "",
        "## 4. Limiti", "",
        "- Le fasi usano metriche primarie diverse e coorti che possono differire; verificare `cohort_hash` nei manifest prima di confrontare fasi.",
        "- Nessun confronto o aggregazione tra TechQA e CuAD: i due dataset hanno struttura statistica diversa.",
        "- Gli intervalli non sono corretti per la molteplicita' tra fasi.", "",
        "## 5. Relazioni di fase", "",
    ]
    lines += [f"- {r['fase']}: `{r['relazione']}`" for r in rows if r["relazione"]]
    (out_dir / "relazione_finale.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"directory": str(out_dir), "report": str(out_dir / "relazione_finale.md"), "phases": [r["fase"] for r in rows]}
