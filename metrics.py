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
import threading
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


NOMI_METRICHE = (
    "precision", "recall", "mrr", "reciprocal_rank", "ndcg", "dcg",
    "map", "hit_rate", "retrieved_count_at_k", "relevant_count_at_k",
    "first_relevant_rank", "first_relevant_rank_min",
    "first_relevant_rank_max", "first_relevant_rank_at_k",
)


def _vuote(reason: Optional[str]) -> Dict[str, Optional[float]]:
    return {nome: None for nome in NOMI_METRICHE} | {"_reason": reason}


def _dcg_at_k(relevances: Sequence[float], k: int) -> float:
    return sum(
        float(rel) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[:max(0, k)], 1)
    )


def calcola_metriche_ranking_con_pareggi(
    ranked_groups: Sequence[Sequence[str]],
    relevant_ids: Sequence[str],
    k: int,
    *,
    level: str = "sentence",
    n_available: Optional[int] = None,
) -> MetricheRetrieval:
    """IR metrics for ranked groups with equal rank (ties).

    Each group contains items returned by the same parent chunk/rank. Metrics
    use the expected value over all permutations inside a tie group; they do
    not arbitrarily order sentences that came from the same chunk.
    Precision@K uses the standard fixed denominator K. MAP@K uses
    min(number_of_relevant_items, K).
    """
    if k < 1:
        raise ValueError("K deve essere >= 1")

    groups: List[List[str]] = []
    seen: set[str] = set()
    for group in ranked_groups:
        current = []
        for item in group:
            item = str(item)
            if item and item not in seen:
                seen.add(item)
                current.append(item)
        if current:
            groups.append(current)

    retrieved = [item for group in groups for item in group]
    relevant = set(deduplica_ids(relevant_ids))
    if not relevant:
        return MetricheRetrieval(
            level=level, k=k, retrieved_ids=retrieved, relevant_ids=[],
            metrics=_vuote("no_relevant_annotations"), evaluable=False,
            reason="no_relevant_annotations", n_available_chunks=n_available,
        )

    total_relevant = len(relevant)
    position = 0
    expected_hits = 0.0
    expected_dcg = 0.0
    expected_ap_sum = 0.0
    expected_mrr = 0.0
    hit_probability_none = 1.0
    resolved_mrr = False

    # A tie group has no deterministic within-chunk order. Report the expected
    # first relevant position under a uniform random permutation of that group.
    first_relevant_rank = None
    first_relevant_rank_min = None
    first_relevant_rank_max = None
    first_relevant_rank_at_k = None
    offset_before_group = 0
    for group in groups:
        group_relevant = sum(item in relevant for item in group)
        group_size = len(group)
        if group_relevant:
            first_relevant_rank_min = float(offset_before_group + 1)
            first_relevant_rank_max = float(
                offset_before_group + group_size - group_relevant + 1
            )
            first_relevant_rank = (
                offset_before_group + (group_size + 1) / (group_relevant + 1)
            )

            # The expected first-relevant rank within K must be conditional
            # on a hit occurring in the visible prefix. Comparing the global
            # expected rank with K is incorrect for a tie group cut by K.
            visible_slots = min(group_size, max(0, k - offset_before_group))
            first_hit_probabilities = []
            for offset in range(1, min(visible_slots, group_size - group_relevant + 1) + 1):
                p_no_relevant_before = (
                    math.comb(group_size - group_relevant, offset - 1)
                    / math.comb(group_size, offset - 1)
                    if offset > 1 else 1.0
                )
                p_relevant_now = group_relevant / (group_size - offset + 1)
                first_hit_probabilities.append(
                    (offset_before_group + offset,
                     p_no_relevant_before * p_relevant_now)
                )
            hit_probability = sum(probability for _, probability in first_hit_probabilities)
            if hit_probability > 0:
                first_relevant_rank_at_k = sum(
                    rank * probability
                    for rank, probability in first_hit_probabilities
                ) / hit_probability
            break
        offset_before_group += group_size

    for group in groups:
        m = len(group)
        r = sum(item in relevant for item in group)
        if position >= k:
            break
        t = min(m, k - position)
        if t <= 0:
            break

        hits_before_group = expected_hits
        expected_hits += t * r / m
        probability_no_hit_in_top_t = (
            math.comb(m - r, t) / math.comb(m, t)
            if (m - r) >= t else 0.0
        )
        hit_probability_none *= probability_no_hit_in_top_t

        discounts = [
            1.0 / math.log2(position + offset + 1)
            for offset in range(1, t + 1)
        ]
        if r:
            expected_dcg += (r / m) * sum(discounts)

            # Expected AP contribution conditional on a relevant item at each
            # tied position, including expected hits in earlier rank groups.
            for offset in range(1, t + 1):
                expected_previous_relevant = (
                    (offset - 1) * (r - 1) / (m - 1) if m > 1 else 0.0
                )
                probability_current_relevant = r / m
                precision_if_relevant = (
                    hits_before_group + expected_previous_relevant + 1
                ) / (position + offset)
                expected_ap_sum += (
                    probability_current_relevant * precision_if_relevant
                )

        # Expected reciprocal rank of the first relevant item in this group.
        if r and not resolved_mrr:
            max_offset = min(t, m - r + 1)
            for offset in range(1, max_offset + 1):
                probability_no_relevant_before = (
                    math.comb(m - r, offset - 1) / math.comb(m, offset - 1)
                    if offset > 1 else 1.0
                )
                probability_relevant_now = r / (m - offset + 1)
                expected_mrr += (
                    probability_no_relevant_before
                    * probability_relevant_now
                    / (position + offset)
                )
            resolved_mrr = True

        position += m

    idcg = _dcg_at_k([1.0] * min(total_relevant, k), k)
    metrics = {
        "precision": expected_hits / k,
        "recall": expected_hits / total_relevant,
        "mrr": expected_mrr,
        "reciprocal_rank": expected_mrr,
        "ndcg": expected_dcg / idcg if idcg else 0.0,
        "dcg": expected_dcg,
        "map": expected_ap_sum / min(total_relevant, k),
        "hit_rate": 1.0 - hit_probability_none,
        "retrieved_count_at_k": min(len(retrieved), k),
        "relevant_count_at_k": expected_hits,
        "first_relevant_rank": first_relevant_rank,
        "first_relevant_rank_min": first_relevant_rank_min,
        "first_relevant_rank_max": first_relevant_rank_max,
        "first_relevant_rank_at_k": first_relevant_rank_at_k,
    }
    return MetricheRetrieval(
        level=level, k=k, retrieved_ids=retrieved,
        relevant_ids=sorted(relevant), metrics=metrics, evaluable=True,
        n_available_chunks=n_available,
    )


def calcola_metriche_livello(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
    level: str,
    n_available: Optional[int] = None,
) -> MetricheRetrieval:
    """Metriche IR standard per un ranking senza pareggi.

    Precision@K mantiene il denominatore nominale K anche quando il sistema
    restituisce meno di K risultati. Il numero realmente disponibile e quello
    effettivamente restituito sono conservati separatamente nel risultato.
    """
    if k < 1:
        raise ValueError("K deve essere >= 1")
    retrieved = deduplica_ids(retrieved_ids)
    return calcola_metriche_ranking_con_pareggi(
        [[item] for item in retrieved],
        relevant_ids,
        k,
        level=level,
        n_available=n_available,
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
            RR @ k,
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
    """Valuta retrieval su chunk e frasi con ranking sentence ties-aware."""
    retrieved_chunks = deduplica_ids(retrieved_chunk_ids)
    retrieved_chunks_k = retrieved_chunks[:k]

    def _eval_chunk(gold_chunks: List[str], level: str) -> Dict[str, Any]:
        m = calcola_metriche_livello(
            retrieved_chunks, gold_chunks, k, level=level,
            n_available=len(alignment.chunks),
        )
        if not gold_chunks and alignment.gold_sentence_ids:
            m.evaluable = False
            m.reason = "no_gold_chunk_mapped"
            m.metrics = _vuote("no_gold_chunk_mapped")
        return m.as_dict()

    def _sentence_groups(policy: str) -> List[List[str]]:
        method = getattr(alignment, f"sentence_ranking_groups_{policy}", None)
        if callable(method):
            return method(retrieved_chunks_k)
        # Backward compatibility: use singleton ranks when an older alignment
        # object does not expose tied sentence groups.
        method_flat = getattr(alignment, f"sentence_ranking_{policy}", None)
        flat = method_flat(retrieved_chunks_k) if callable(method_flat) else []
        return [[item] for item in flat]

    def _eval_sentence(groups: List[List[str]], level: str) -> Dict[str, Any]:
        metric = calcola_metriche_ranking_con_pareggi(
            groups,
            alignment.gold_sentence_ids,
            k,
            level=level,
            n_available=len(alignment.sentence_records),
        )
        if not alignment.evaluable:
            metric.evaluable = False
            metric.reason = alignment.reason or "gold_alignment_not_evaluable"
            metric.metrics = _vuote(metric.reason)
        result = metric.as_dict()
        result["rank_ties"] = [list(group) for group in groups]
        result["tie_policy"] = "expected_uniform_permutation_within_first_chunk_rank"
        return result

    strict_chunk = _eval_chunk(alignment.gold_chunk_ids_strict, "chunk_strict")
    inclusive_chunk = _eval_chunk(alignment.gold_chunk_ids_inclusive, "chunk_inclusive")
    strict_groups = _sentence_groups("strict")
    inclusive_groups = _sentence_groups("inclusive")
    strict_sentence = _eval_sentence(strict_groups, "sentence_strict")
    inclusive_sentence = _eval_sentence(inclusive_groups, "sentence_inclusive")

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
        "sentence_evaluation_policy": (
            "top_k_unique_sentences_with_expected_metrics_for_same_chunk_rank_ties"
        ),
        "sentence_evaluation_k": k,
        "sentence_rank_ties_strict": strict_groups,
        "sentence_rank_ties_inclusive": inclusive_groups,
        "mapping_evaluable": alignment.evaluable,
        "mapping_reason": alignment.reason,
        "n_gold_chunks": len(alignment.gold_chunk_ids_strict),
        "n_gold_chunks_strict": len(alignment.gold_chunk_ids_strict),
        "n_gold_chunks_inclusive": len(alignment.gold_chunk_ids_inclusive),
        "n_gold_sentences": len(set(alignment.gold_sentence_ids)),
        "n_unmapped_gold_sentences": len(set(alignment.unmapped_gold_sentence_ids)),
    }


def aggrega_metriche(risultati: Sequence[Dict[str, Any]], level: str) -> Dict[str, Any]:
    """Aggregate query-level metrics with explicit sample counts and quantiles."""
    nomi = (
        "precision", "recall", "mrr", "reciprocal_rank", "ndcg", "dcg",
        "map", "hit_rate", "retrieved_count_at_k", "relevant_count_at_k",
        "first_relevant_rank", "first_relevant_rank_min",
        "first_relevant_rank_max", "first_relevant_rank_at_k",
    )
    values: Dict[str, List[float]] = {name: [] for name in nomi}
    n_evaluable = 0
    excluded: Dict[str, int] = {}
    for result in risultati:
        block = result.get(level) or {}
        if not block.get("evaluable"):
            reason = block.get("reason") or "not_evaluable"
            excluded[reason] = excluded.get(reason, 0) + 1
            continue
        n_evaluable += 1
        for name in nomi:
            value = (block.get("metrics") or {}).get(name)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values[name].append(float(value))

    def stats(items: List[float]) -> Dict[str, Optional[float]]:
        if not items:
            return {
                "n": 0, "mean": None, "std": None, "median": None,
                "min": None, "max": None, "p25": None, "p50": None,
                "p75": None, "p90": None, "p95": None,
            }
        ordered = sorted(items)
        return {
            "n": len(ordered),
            "mean": sum(ordered) / len(ordered),
            "std": __import__("statistics").stdev(ordered) if len(ordered) > 1 else 0.0,
            "median": percentile(ordered, 50),
            "min": ordered[0],
            "max": ordered[-1],
            "p25": percentile(ordered, 25),
            "p50": percentile(ordered, 50),
            "p75": percentile(ordered, 75),
            "p90": percentile(ordered, 90),
            "p95": percentile(ordered, 95),
        }

    return {
        "level": level,
        "n_total": len(risultati),
        "n_valutabili": n_evaluable,
        "n_non_valutabili": len(risultati) - n_evaluable,
        "motivi_esclusione": excluded,
        "metriche": {name: stats(items) for name, items in values.items()},
    }


# ============================================================
# Metriche RAGAS (import lazy: il benchmark deve partire anche senza RAGAS)
# ============================================================


def costruisci_campioni_ragas(
    domande: List[str],
    risposte: List[str],
    contesti: List[List[str]],
    riferimenti: List[str],
):
    lengths = {len(domande), len(risposte), len(contesti), len(riferimenti)}
    if len(lengths) != 1:
        raise ValueError(
            "RAGAS richiede liste allineate: domande, risposte, contesti e riferimenti "
            "devono avere la stessa lunghezza."
        )
    from ragas import EvaluationDataset, SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=q,
            response=r,
            retrieved_contexts=c,
            reference=ref if ref and str(ref).strip() else None,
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
        converted = {}
        for nome, valore in row.items():
            try:
                number = float(valore) if valore is not None else None
            except (TypeError, ValueError):
                number = None
            converted[nome] = number if number is not None and math.isfinite(number) else None
        per_sample.append(converted)
    nomi_metriche = sorted({
        nome for row in per_sample for nome in row
    })
    medie = {}
    for nome in nomi_metriche:
        valori = [
            row[nome]
            for row in per_sample
            if row.get(nome) is not None
            and math.isfinite(row[nome])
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
    if not 0 <= p <= 100:
        raise ValueError("p deve essere compreso tra 0 e 100")
    puliti = sorted(
        float(v)
        for v in valori
        if isinstance(v, (int, float)) and math.isfinite(float(v))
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
        self._campioni_gpu: List[float] = []
        self._campioni_cpu_percent: List[float] = []
        self._ram_end: Optional[float] = None
        self._gpu_end: Optional[float] = None
        self._cpu_start_s: Optional[float] = None
        self._sample_interval_s = 0.1
        self._sample_stop = threading.Event()
        self._sample_thread: Optional[threading.Thread] = None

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

    def _cpu_time_s(self) -> Optional[float]:
        try:
            times = self._processo().cpu_times()
            return float(times.user + times.system)
        except Exception:
            return None

    def _process_cpu_percent(self) -> Optional[float]:
        try:
            return float(self._processo().cpu_percent(interval=None))
        except Exception:
            return None

    def _campiona_risorse(self) -> None:
        cpu_percent = self._process_cpu_percent()
        if cpu_percent is not None and math.isfinite(cpu_percent):
            self._campioni_cpu_percent.append(cpu_percent)
        ram = self.ram_mb()
        if ram is not None:
            self._campioni_ram.append(ram)
            self._peak_ram = max(self._peak_ram or ram, ram)
        gpu = self._gpu.memoria_usata_mb()
        if gpu is not None and math.isfinite(float(gpu)):
            self._campioni_gpu.append(float(gpu))

    def _ciclo_campionamento(self) -> None:
        while not self._sample_stop.wait(self._sample_interval_s):
            self._campiona_risorse()

    def inizia(self) -> None:
        self._sample_stop.set()
        if self._sample_thread and self._sample_thread.is_alive():
            self._sample_thread.join(timeout=1.0)
        self._sample_stop.clear()
        self._t0 = time.perf_counter()
        self._ram0 = self.ram_mb()
        self._gpu0 = self._gpu.memoria_usata_mb()
        self._ram_end = self._ram0
        self._gpu_end = self._gpu0
        self._cpu_start_s = self._cpu_time_s()
        # Prime psutil's interval-less process CPU counter; discard this first
        # reading because it represents time since process creation.
        self._process_cpu_percent()
        self._peak_ram = self._ram0
        self._campioni_ram = [self._ram0] if self._ram0 is not None else []
        self._campioni_gpu = [float(self._gpu0)] if self._gpu0 is not None else []
        self._campioni_cpu_percent = []
        self._sample_thread = threading.Thread(
            target=self._ciclo_campionamento,
            name="ragbench-resource-profiler",
            daemon=True,
        )
        self._sample_thread.start()

    def termina(self) -> None:
        if self._t0 is None:
            return
        self._sample_stop.set()
        if self._sample_thread and self._sample_thread.is_alive():
            self._sample_thread.join(timeout=2.0)
        self._campiona_risorse()
        duration = time.perf_counter() - self._t0
        self.metriche["run_duration_s"] = duration
        self._ram_end = self.ram_mb()
        self._gpu_end = self._gpu.memoria_usata_mb()
        cpu_end = self._cpu_time_s()
        cpu_delta = (
            max(0.0, cpu_end - self._cpu_start_s)
            if cpu_end is not None and self._cpu_start_s is not None
            else None
        )
        self.metriche["process_cpu_time_s"] = cpu_delta
        self.metriche["cpu_core_equivalents_mean"] = (
            cpu_delta / duration if cpu_delta is not None and duration > 0 else None
        )
        self.metriche["ram_end_mb"] = self._ram_end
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
        gpu_usata = self._gpu_end if self._t0 is None else self._gpu.memoria_usata_mb()
        gpu_totale = self._gpu.memoria_totale_mb()
        ram_finale = self._ram_end if self._t0 is None else self.ram_mb()
        ram_delta = (
            ram_finale - self._ram0
            if ram_finale is not None and self._ram0 is not None else None
        )
        out: Dict[str, Any] = {
            "gpu_tipo": self._gpu.nome,
            "gpu_memoria_usata_mb": gpu_usata,
            "gpu_memoria_totale_mb": gpu_totale,
            "gpu_memoria_delta_mb": (
                (gpu_usata - self._gpu0)
                if gpu_usata is not None and self._gpu0 is not None
                else None
            ),
            "gpu_memoria_max_sampled_mb": max(self._campioni_gpu) if self._campioni_gpu else None,
            "gpu_samples_count": len(self._campioni_gpu),
            "ram_start_mb": self._ram0,
            "ram_end_mb": ram_finale,
            "ram_max_sampled_mb": self._peak_ram,
            "ram_samples_count": len(self._campioni_ram),
            "resource_sample_interval_ms": int(self._sample_interval_s * 1000),
            "ram_delta_mb": ram_delta,
            "latenza_media_s": (sum(latenze) / len(latenze)) if latenze else None,
            "latenza_mediana_s": percentile(latenze, 50) if latenze else None,
            "latenza_p90_s": percentile(latenze, 90) if latenze else None,
            "latenza_p95_s": percentile(latenze, 95) if latenze else None,
            "process_cpu_percent_mean": (
                sum(self._campioni_cpu_percent) / len(self._campioni_cpu_percent)
                if self._campioni_cpu_percent else None
            ),
            "process_cpu_percent_peak": (
                max(self._campioni_cpu_percent) if self._campioni_cpu_percent else None
            ),
            "process_cpu_samples_count": len(self._campioni_cpu_percent),
            "process_cpu_percent_scope": "per-process percentage; can exceed 100% on multiple cores",
            "latenza_min_s": min(latenze) if latenze else None,
            "latenza_max_s": max(latenze) if latenze else None,
        }
        for fase, valori in self.fasi.items():
            out[f"{fase}_media_s"] = sum(valori) / len(valori) if valori else None
            out[f"{fase}_mediana_s"] = percentile(valori, 50) if valori else None
            out[f"{fase}_p90_s"] = percentile(valori, 90) if valori else None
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
