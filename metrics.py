"""Metriche di valutazione RAG-bench.

Il modulo separa nettamente:

* **retrieval metrics** — chunk-level e sentence-level, con le stesse metriche
  (Recall, Precision, MRR, nDCG, MAP, Hit Rate) ma su unità diverse;
* **RAG metrics** — RAGAS, con import lazy;
* **performance metrics** — profiler per fase, con metriche mancanti a ``None``.

Regola comune: un campione senza annotazioni valide non produce zeri fittizi.
Le metriche non calcolabili sono ``None`` con un ``reason`` esplicito.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from llama_index.core.schema import NodeWithScore

from data import estrai_relevant_ids as _estrai_relevant_ids

# ============================================================
# Utilità
# ============================================================


def deduplica_ids(ids: Iterable[str]) -> List[str]:
    """Deduplica preservando l'ordine (ranking)."""
    visti: set[str] = set()
    out: List[str] = []
    for rid in ids:
        if rid and rid not in visti:
            visti.add(rid)
            out.append(rid)
    return out


def estrai_retrieved_ids(nodes: Sequence[NodeWithScore], deduplica: bool = True) -> List[str]:
    ids = []
    for node in nodes:
        metadata = getattr(getattr(node, "node", None), "metadata", {}) or {}
        if chunk_id := metadata.get("chunk_id"):
            ids.append(str(chunk_id))
        else:
            ids.append(str(metadata.get("doc_id", "")))
    return deduplica_ids(ids) if deduplica else ids


def estrai_relevant_ids(
    sample: Dict[str, Any], question_idx: int, nodes: Optional[List] = None
) -> List[str]:
    return _estrai_relevant_ids(sample, question_idx, nodes=nodes)


# ============================================================
# Metriche retrieval (implementazione verificata)
# ============================================================


@dataclass
class MetricheRetrieval:
    """Metriche per una singola query."""

    level: str
    k: int
    retrieved_ids: List[str]
    relevant_ids: List[str]
    metrics: Dict[str, Optional[float]] = field(default_factory=dict)
    evaluable: bool = True
    reason: Optional[str] = None
    n_available_chunks: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "k": self.k,
            "evaluable": self.evaluable,
            "reason": self.reason,
            "retrieved_ids": list(self.retrieved_ids),
            "relevant_ids": list(self.relevant_ids),
            "metrics": dict(self.metrics),
            "n_available_chunks": self.n_available_chunks,
        }


NOMI_METRICHE = ("precision", "recall", "mrr", "ndcg", "map", "hit_rate")


def _vuote(reason: Optional[str]) -> Dict[str, Optional[float]]:
    return {nome: None for nome in NOMI_METRICHE} | {"_reason": reason}


def _precision_at_k(
    retrieved: List[str],
    relevant: set[str],
    k: int,
    n_available: Optional[int] = None,
) -> float:
    """Precision@K con K effettivo = min(K, unità disponibili nel corpus).

    Se il corpus della domanda ha meno di K unità (es. 4 chunk con K=5) il
    massimo ottenibile con il K nominale sarebbe n/K < 1: si divide invece
    per il numero di unità che il retriever poteva davvero restituire.
    """
    if k <= 0:
        return 0.0
    k_eff = k if not n_available else min(k, int(n_available))
    retrieved_k = retrieved[:k_eff]
    return sum(1 for rid in retrieved_k if rid in relevant) / max(k_eff, 1)


def _recall_at_k(retrieved: List[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    retrieved_k = set(retrieved[:k])
    return len(relevant & retrieved_k) / len(relevant)


def _mrr(retrieved: List[str], relevant: set[str]) -> float:
    return next(
        (
            1.0 / rank
            for rank, rid in enumerate(retrieved, 1)
            if rid in relevant
        ),
        0.0,
    )


def _ndcg_at_k(retrieved: List[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for rank, rid in enumerate(retrieved[:k], 1):
        if rid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideale = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideale + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _average_precision_at_k(retrieved: List[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    hits = 0
    somma = 0.0
    for rank, rid in enumerate(retrieved[:k], 1):
        if rid in relevant:
            hits += 1
            somma += hits / rank
    return somma / min(len(relevant), k)


def _hit_rate_at_k(retrieved: List[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(rid in relevant for rid in retrieved[:k]) else 0.0


def calcola_metriche_livello(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
    level: str,
    n_available: Optional[int] = None,
) -> MetricheRetrieval:
    """Calcola Precision/Recall/MRR/nDCG/MAP/HitRate@K su un ranking.

    ``retrieved_ids`` e ``relevant_ids`` devono essere già espressi nella
    stessa unità (chunk oppure frasi). La deduplica avviene qui: una stessa
    unità non viene contata due volte.
    """
    retrieved = deduplica_ids(retrieved_ids)
    relevant = set(deduplica_ids(relevant_ids))
    if not relevant:
        return MetricheRetrieval(
            level=level,
            k=k,
            retrieved_ids=retrieved,
            relevant_ids=sorted(relevant),
            metrics=_vuote("no_relevant_annotations"),
            evaluable=False,
            reason="no_relevant_annotations",
            n_available_chunks=n_available,
        )

    metrics = {
        "precision": _precision_at_k(retrieved, relevant, k, n_available),
        "recall": _recall_at_k(retrieved, relevant, k),
        "mrr": _mrr(retrieved[:k], relevant),
        "ndcg": _ndcg_at_k(retrieved, relevant, k),
        "map": _average_precision_at_k(retrieved, relevant, k),
        "hit_rate": _hit_rate_at_k(retrieved, relevant, k),
    }
    return MetricheRetrieval(
        level=level,
        k=k,
        retrieved_ids=retrieved,
        relevant_ids=sorted(relevant),
        metrics=metrics,
        evaluable=True,
        n_available_chunks=n_available,
    )


def calcola_metriche_retrieval(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> Dict[str, float]:
    """Compatibilità: metriche chunk-level come dict semplice."""
    risultato = calcola_metriche_livello(retrieved_ids, relevant_ids, k, level="chunk")
    return {
        nome: (valore if valore is not None else float("nan"))
        for nome, valore in risultato.metrics.items()
        if not nome.startswith("_")
    }


# ============================================================
# Adapter ir-measures (opzionale, verificato con fallback)
# ============================================================


def _ir_measures_disponibile() -> bool:
    try:
        import ir_measures  # noqa: F401
        return True
    except Exception:
        return False


def calcola_con_ir_measures(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> Optional[Dict[str, float]]:
    """Calcola le metriche con ir-measures, se installato.

    I qrels/run usano un singolo query id e rilevanza binaria. In caso di
    errore o assenza della libreria restituisce ``None`` e il chiamante usa
    l'implementazione interna.
    """
    if not _ir_measures_disponibile():
        return None
    try:
        import ir_measures
        from ir_measures import AP, HitRate, Precision, Recall, RR, nDCG

        retrieved = deduplica_ids(retrieved_ids)
        relevant = set(deduplica_ids(relevant_ids))
        qrels = {"q": {rid: 1 for rid in relevant}}
        run = {f"q": {rid: float(len(retrieved) - i) for i, rid in enumerate(retrieved)}}
        misure = [
            Precision @ k,
            Recall @ k,
            RR,
            nDCG @ k,
            AP @ k,
            HitRate @ k,
        ]
        risultati = ir_measures.calc_aggregate(misure, qrels, run)
        mapping = {
            "precision": "Precision",
            "recall": "Recall",
            "mrr": "RR",
            "ndcg": "nDCG",
            "map": "AP",
            "hit_rate": "HitRate",
        }
        out = {}
        for chiave, nome in mapping.items():
            valore = None
            for metrica, v in risultati.items():
                if str(metrica).lower().startswith(nome.lower()):
                    valore = float(v)
                    break
            out[chiave] = valore
        return out
    except Exception:
        return None


def valuta_retrieval_campione(
    retrieved_chunk_ids: Sequence[str],
    alignment: Any,
    k: int,
) -> Dict[str, Any]:
    """Valuta un campione a livello chunk e a livello frase.

    ``alignment`` è un ``ground_truth.AlignmentResult``. I due livelli sono
    restituiti separatamente e non vanno mediati insieme.
    """
    retrieved_chunks = deduplica_ids(retrieved_chunk_ids)
    retrieved_chunks_k = retrieved_chunks[:k] if k > 0 else retrieved_chunks

    def _eval_chunk(gold_chunks: List[str], level: str) -> Dict[str, Any]:
        m = calcola_metriche_livello(
            retrieved_chunks,
            gold_chunks,
            k,
            level=level,
            n_available=len(alignment.chunks),
        )
        if not gold_chunks and alignment.gold_sentence_ids:
            m.evaluable = False
            m.reason = "no_gold_chunk_mapped"
            m.metrics = _vuote("no_gold_chunk_mapped")
        return m.as_dict()

    def _eval_sentence(retrieved_sentences: List[str], level: str) -> Dict[str, Any]:
        sentence_k = len(retrieved_sentences) if retrieved_sentences else k
        m = calcola_metriche_livello(
            retrieved_sentences,
            alignment.gold_sentence_ids,
            sentence_k,
            level=level,
            n_available=len(alignment.sentence_records),
        )
        if not alignment.evaluable:
            m.evaluable = False
            m.reason = alignment.reason or "gold_alignment_not_evaluable"
            m.metrics = _vuote(m.reason)
        return m.as_dict()

    strict_chunk = _eval_chunk(alignment.gold_chunk_ids_strict, "chunk_strict")
    inclusive_chunk = _eval_chunk(alignment.gold_chunk_ids_inclusive, "chunk_inclusive")
    strict_sentence = _eval_sentence(
        alignment.sentence_ranking_strict(retrieved_chunks_k), "sentence_strict"
    )
    inclusive_sentence = _eval_sentence(
        alignment.sentence_ranking_inclusive(retrieved_chunks_k), "sentence_inclusive"
    )
    # Compatibilità: chiavi storiche = strict, con level storico.
    chunk_compat = dict(strict_chunk, level="chunk")
    sentence_compat = dict(strict_sentence, level="sentence")

    return {
        "chunk": chunk_compat,
        "sentence": sentence_compat,
        "chunk_strict": strict_chunk,
        "chunk_inclusive": inclusive_chunk,
        "sentence_strict": strict_sentence,
        "sentence_inclusive": inclusive_sentence,
        "gold_sentence_coverage": alignment.gold_sentence_coverage,
        "sentence_evaluation_policy":
            "all_unique_sentences_inside_top_k_chunks",
        "sentence_evaluation_k":
            len(
                alignment.sentence_ranking_strict(
                    retrieved_chunks_k
                )
            ),
        "mapping_evaluable": alignment.evaluable,
        "mapping_reason": alignment.reason,
        "n_gold_chunks": len(alignment.gold_chunk_ids_strict),
        "n_gold_chunks_strict": len(alignment.gold_chunk_ids_strict),
        "n_gold_chunks_inclusive": len(alignment.gold_chunk_ids_inclusive),
        "n_gold_sentences": len(alignment.gold_sentence_ids),
        "n_unmapped_gold_sentences": len(alignment.unmapped_gold_sentence_ids),
    }


def aggrega_metriche(risultati: Sequence[Dict[str, Any]], level: str) -> Dict[str, Any]:
    """Aggrega metriche per livello, ignorando i campioni non valutabili.

    Restituisce media, deviazione standard, mediana, conteggi e motivazioni
    dei campioni esclusi.
    """
    valori: Dict[str, List[float]] = {nome: [] for nome in NOMI_METRICHE}
    n_valutabili = 0
    motivi: Dict[str, int] = {}
    for risultato in risultati:
        blocco = risultato.get(level) or {}
        # compat: risultati vecchi possono avere solo chunk/sentence strict
        if not blocco and level in {"chunk_strict", "sentence_strict"}:
            blocco = risultato.get(level.split("_")[0]) or {}
        if not blocco.get("evaluable"):
            motivo = blocco.get("reason") or "not_evaluable"
            motivi[motivo] = motivi.get(motivo, 0) + 1
            continue
        n_valutabili += 1
        for nome in NOMI_METRICHE:
            valore = (blocco.get("metrics") or {}).get(nome)
            if isinstance(valore, (int, float)) and not math.isnan(float(valore)):
                valori[nome].append(float(valore))

    def _stat(lst: List[float]) -> Dict[str, Optional[float]]:
        if not lst:
            return {"mean": None, "std": None, "median": None}
        media = sum(lst) / len(lst)
        varianza = sum((v - media) ** 2 for v in lst) / len(lst) if len(lst) > 1 else 0.0
        ordinati = sorted(lst)
        n = len(ordinati)
        mediana = (
            ordinati[n // 2]
            if n % 2
            else (ordinati[n // 2 - 1] + ordinati[n // 2]) / 2
        )
        return {"mean": media, "std": math.sqrt(varianza), "median": mediana}

    out: Dict[str, Any] = {
        "level": level,
        "n_valutabili": n_valutabili,
        "n_non_valutabili": len(risultati) - n_valutabili,
        "motivi_esclusione": motivi,
        "metriche": {},
    }
    for nome, lst in valori.items():
        out["metriche"][nome] = _stat(lst)
    return out

# ============================================================
# Metriche RAGAS (import lazy: il benchmark deve partire anche senza RAGAS)
# ============================================================


def costruisci_campioni_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
):
    from ragas import EvaluationDataset, SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=q,
            response=r,
            retrieved_contexts=c,
            reference=ref,
        )
        for q, r, c, ref in zip(domande, risposte, contesti, riferimenti)
    ]
    return EvaluationDataset(samples=samples)


def _converti_risultato_ragas(risultato):
    scores = getattr(risultato, "scores", None)
    if not scores:
        return {}, []
    per_sample = []
    for row in scores:
        converted = {
            nome: float(valore) if isinstance(valore, (int, float)) else None
            for nome, valore in row.items()
        }
        per_sample.append(converted)
    nomi_metriche = (
        per_sample[0].keys()
        if per_sample
        else []
    )
    medie = {}
    for nome in nomi_metriche:
        valori = [
            row[nome]
            for row in per_sample
            if row.get(nome) is not None
            and not math.isnan(row[nome])
        ]
        medie[nome] = (
            sum(valori) / len(valori)
            if valori
            else None
        )
    return medie, per_sample


def costruisci_llm_ragas():
    import config
    from instructor import Mode
    from openai import OpenAI
    from ragas.llms import llm_factory

    base_url = config.LLM_BASE_URL.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    client = OpenAI(base_url=base_url, api_key="ollama")
    return llm_factory(
        config.RAGAS_LLM_MODEL,
        provider="openai",
        client=client,
        mode=Mode.JSON,
        temperature=config.RAGAS_TEMPERATURE,
        max_tokens=config.RAGAS_MAX_TOKENS,
        reasoning_effort="none",
    )


def valuta_con_ragas(
    dataset,
    llm=None,
    embeddings=None,
    metriche: Optional[List] = None,
    batch_size: int = 4,
    raise_exceptions: bool = False,
) -> Tuple[
    Dict[str, Optional[float]],
    List[Dict[str, Optional[float]]]
]:
    import warnings

    from ragas import evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.metrics import (
        answer_correctness,
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    try:
        answer_relevancy.strictness = 1
    except Exception:
        pass

    if embeddings is None:
        from framework_base import get_embed_model

        embeddings = get_embed_model()
    llm = llm or costruisci_llm_ragas()
    campioni = getattr(dataset, "samples", [])

    has_verified_references = (
        bool(campioni)
        and all(
            getattr(sample, "reference", None)
            for sample in campioni
        )
    )
    if metriche is None:
        metriche = [
            faithfulness,
            answer_relevancy,
        ]
        if has_verified_references:
            metriche.extend([
                context_precision,
                context_recall,
                answer_correctness,
            ])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        risultato = evaluate(
            dataset=dataset,
            metrics=metriche,
            llm=llm,
            embeddings=LlamaIndexEmbeddingsWrapper(embeddings),
            batch_size=batch_size,
            raise_exceptions=raise_exceptions,
            show_progress=True,
        )
    return _converti_risultato_ragas(risultato)


def calcola_metriche_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
    llm=None,
    embeddings=None,
    metriche: Optional[List] = None,
    batch_size: int = 4,
) -> Tuple[
    Dict[str, Optional[float]],
    List[Dict[str, Optional[float]]]
]:
    dataset = costruisci_campioni_ragas(domande, risposte, contesti, riferimenti)
    return valuta_con_ragas(
        dataset,
        llm=llm,
        embeddings=embeddings,
        metriche=metriche,
        batch_size=batch_size,
    )

def calcola_trace_sentence_proxy(
    all_sentence_ids,
    relevant_sentence_ids,
    utilized_sentence_ids,
):
    """
    Calcola una versione sentence-level delle metriche TRACe.

    ATTENZIONE:
    Sono proxy basati sul numero di frasi, non una replica esatta
    delle metriche TRACe originali basate sulla lunghezza degli span.
    """

    D = set(all_sentence_ids)
    R = set(relevant_sentence_ids) & D
    U = set(utilized_sentence_ids) & D

    relevance = (
        len(R) / len(D)
        if D else None
    )

    utilization = (
        len(U) / len(D)
        if D else None
    )

    completeness = (
        len(R & U) / len(R)
        if R else None
    )

    return {
        "relevance_sentence_proxy": relevance,
        "utilization_sentence_proxy": utilization,
        "completeness_sentence_proxy": completeness,
        "n_context_sentences": len(D),
        "n_relevant_sentences": len(R),
        "n_utilized_sentences": len(U),
    }

# ============================================================
# Metriche di performance
# ============================================================


def percentile(valori: Iterable[Optional[float]], p: float) -> Optional[float]:
    puliti = sorted(
        float(v)
        for v in valori
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    )
    if not puliti:
        return None
    if len(puliti) == 1:
        return puliti[0]
    k = (len(puliti) - 1) * (p / 100.0)
    basso = math.floor(k)
    alto = math.ceil(k)
    if basso == alto:
        return puliti[int(k)]
    return puliti[basso] * (alto - k) + puliti[alto] * (k - basso)


class _GpuAdapter:
    """Adapter GPU con disponibilità esplicita.

    Ogni adapter restituisce ``None`` quando la metrica non è ottenibile:
    nessun valore 0 usato come sostituto.
    """

    nome = "none"

    def disponibile(self) -> bool:
        return False

    def memoria_usata_mb(self) -> Optional[float]:
        return None

    def memoria_totale_mb(self) -> Optional[float]:
        return None


class _NvidiaAdapter(_GpuAdapter):
    nome = "nvidia"

    def __init__(self, index: int = 0):
        import pynvml

        pynvml.nvmlInit()
        self._pynvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)

    def disponibile(self) -> bool:
        return True

    def memoria_usata_mb(self) -> Optional[float]:
        try:
            return self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024**2)
        except Exception:
            return None

    def memoria_totale_mb(self) -> Optional[float]:
        try:
            return self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).total / (1024**2)
        except Exception:
            return None


class _AmdLinuxAdapter(_GpuAdapter):
    nome = "amd_linux"

    def __init__(self, used_path: str, total_path: str):
        self._used_path = used_path
        self._total_path = total_path

    def disponibile(self) -> bool:
        return True

    def memoria_usata_mb(self) -> Optional[float]:
        try:
            with open(self._used_path, encoding="utf-8") as handle:
                return int(handle.read().strip()) / (1024**2)
        except Exception:
            return None

    def memoria_totale_mb(self) -> Optional[float]:
        try:
            with open(self._total_path, encoding="utf-8") as handle:
                return int(handle.read().strip()) / (1024**2)
        except Exception:
            return None


def rileva_gpu(gpu_index: Optional[int] = None) -> _GpuAdapter:
    """Rileva NVIDIA (se disponibile) o AMD Linux via sysfs.

    Su CPU-only o driver non supportati restituisce un adapter inattivo; il
    benchmark continua a funzionare.
    """
    try:
        return _NvidiaAdapter(gpu_index or 0)
    except Exception:
        pass

    import glob

    candidates = []
    for total_path in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
        used_path = total_path.replace("mem_info_vram_total", "mem_info_vram_used")
        try:
            with open(total_path, encoding="utf-8") as handle:
                total = int(handle.read().strip())
            candidates.append((total, used_path, total_path))
        except Exception:
            continue
    if candidates:
        _, used_path, total_path = max(candidates)
        return _AmdLinuxAdapter(used_path, total_path)
    return _GpuAdapter()


class PerformanceProfiler:
    """Profiler per fase, con metriche mancanti a ``None``."""

    def __init__(self, gpu_index: Optional[int] = None):
        self._process = None
        self._gpu = rileva_gpu(gpu_index)
        self.fasi: Dict[str, List[float]] = {}
        self.metriche: Dict[str, Any] = {}
        self._t0: Optional[float] = None
        self._ram0: Optional[float] = None
        self._gpu0: Optional[float] = None
        self._peak_ram: Optional[float] = None
        self._campioni_ram: List[float] = []

    def _processo(self):
        if self._process is None:
            import psutil

            self._process = psutil.Process(os.getpid())
        return self._process

    def ram_mb(self) -> Optional[float]:
        try:
            return self._processo().memory_info().rss / (1024**2)
        except Exception:
            return None

    def inizia(self) -> None:
        self._t0 = time.perf_counter()
        self._ram0 = self.ram_mb()
        self._gpu0 = self._gpu.memoria_usata_mb()
        self._peak_ram = self._ram0
        self._campioni_ram = [self._ram0] if self._ram0 is not None else []

    def termina(self) -> None:
        if self._t0 is None:
            return
        self.metriche["run_duration_s"] = (
            time.perf_counter() - self._t0
        )
        ram = self.ram_mb()
        if ram is not None:
            self._campioni_ram.append(ram)
            self._peak_ram = max(self._peak_ram or ram, ram)
        self.metriche["ram_end_mb"] = ram
        self._t0 = None

    def registra(self, fase: str, secondi: float) -> None:
        self.fasi.setdefault(fase, []).append(secondi)

    def fase(self, nome: str):
        profiler = self

        class _Fase:
            def __enter__(self):
                self._t = time.perf_counter()
                return self

            def __exit__(self, exc_type, exc, tb):
                profiler.registra(nome, time.perf_counter() - self._t)
                return False

        return _Fase()

    def imposta(self, nome: str, valore: Any) -> None:
        self.metriche[nome] = valore

    def riepilogo(self) -> Dict[str, Any]:
        latenze = self.fasi.get("total", [])
        gpu_usata = self._gpu.memoria_usata_mb()
        gpu_totale = self._gpu.memoria_totale_mb()
        ram_delta = None
        if self._ram0 is not None and self._campioni_ram:
            ram_delta = self._campioni_ram[-1] - self._ram0
        out: Dict[str, Any] = {
            "gpu_tipo": self._gpu.nome,
            "gpu_memoria_usata_mb": gpu_usata,
            "gpu_memoria_totale_mb": gpu_totale,
            "gpu_memoria_delta_mb": (
                (gpu_usata - self._gpu0)
                if gpu_usata is not None and self._gpu0 is not None
                else None
            ),
            "ram_start_mb": self._ram0,
            "ram_max_sampled_mb": self._peak_ram,
            "ram_delta_mb": ram_delta,
            "latenza_media_s": (sum(latenze) / len(latenze)) if latenze else None,
            "latenza_mediana_s": percentile(latenze, 50) if latenze else None,
            "latenza_p95_s": percentile(latenze, 95) if latenze else None,
            "latenza_min_s": min(latenze) if latenze else None,
            "latenza_max_s": max(latenze) if latenze else None,
        }
        for fase, valori in self.fasi.items():
            out[f"{fase}_media_s"] = sum(valori) / len(valori) if valori else None
            out[f"{fase}_mediana_s"] = percentile(valori, 50) if valori else None
            out[f"{fase}_p95_s"] = percentile(valori, 95) if valori else None
        out.update(self.metriche)
        return out


# Compatibilità con il vecchio runner.
class ProfilerPerformance:
    def __init__(self, gpu_index: Optional[int] = None):
        self._p = PerformanceProfiler(gpu_index)

    def inizia(self):
        self._p.inizia()

    def termina(self):
        self._p.termina()

    def riepilogo(self):
        return self._p.riepilogo()
