"""Chunk- and sentence-level retrieval metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from importlib.util import find_spec
from typing import Any

from llama_index.core.schema import NodeWithScore

from ..common import descriptive_stats


def deduplica_ids(ids: Iterable[str]) -> list[str]:
    """Deduplica preservando l'ordine (ranking)."""
    visti: set[str] = set()
    out: list[str] = []
    for rid in ids:
        if rid and rid not in visti:
            visti.add(rid)
            out.append(rid)
    return out


def estrai_retrieved_ids(
    nodes: Sequence[NodeWithScore], deduplica: bool = True
) -> list[str]:
    ids = []
    for node in nodes:
        metadata = getattr(getattr(node, "node", None), "metadata", {}) or {}
        if chunk_id := metadata.get("chunk_id"):
            ids.append(str(chunk_id))
        else:
            ids.append(str(metadata.get("doc_id", "")))
    return deduplica_ids(ids) if deduplica else ids


def estrai_relevant_ids(
    sample: dict[str, Any], question_idx: int, nodes: list | None = None
) -> list[str]:
    from ragbench.datasets.loader import estrai_relevant_ids as extract_ids

    return extract_ids(sample, question_idx, nodes=nodes)


@dataclass
class MetricheRetrieval:
    """Metriche per una singola query."""

    level: str
    k: int
    retrieved_ids: list[str]
    relevant_ids: list[str]
    metrics: dict[str, float | None] = field(default_factory=dict)
    evaluable: bool = True
    reason: str | None = None
    n_available_chunks: int | None = None

    def as_dict(self) -> dict[str, Any]:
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
    "precision",
    "recall",
    "f1",
    "mrr",
    "reciprocal_rank",
    "ndcg",
    "dcg",
    "map",
    "hit_rate",
    "retrieved_count_at_k",
    "relevant_count_at_k",
    "first_relevant_rank",
    "first_relevant_rank_min",
    "first_relevant_rank_max",
    "first_relevant_rank_at_k",
)


def _vuote(reason: str | None) -> dict[str, float | None]:
    return {nome: None for nome in NOMI_METRICHE} | {"_reason": reason}


def _dcg_at_k(relevances: Sequence[float], k: int) -> float:
    return sum(
        float(rel) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[: max(0, k)], 1)
    )


def calcola_metriche_ranking_con_pareggi(
    ranked_groups: Sequence[Sequence[str]],
    relevant_ids: Sequence[str],
    k: int,
    *,
    level: str = "sentence",
    n_available: int | None = None,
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

    groups: list[list[str]] = []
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
            level=level,
            k=k,
            retrieved_ids=retrieved,
            relevant_ids=[],
            metrics=_vuote("no_relevant_annotations"),
            evaluable=False,
            reason="no_relevant_annotations",
            n_available_chunks=n_available,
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
            first_relevant_rank = offset_before_group + (group_size + 1) / (
                group_relevant + 1
            )

            # The expected first-relevant rank within K must be conditional
            # on a hit occurring in the visible prefix. Comparing the global
            # expected rank with K is incorrect for a tie group cut by K.
            visible_slots = min(group_size, max(0, k - offset_before_group))
            first_hit_probabilities = []
            for offset in range(
                1, min(visible_slots, group_size - group_relevant + 1) + 1
            ):
                p_no_relevant_before = (
                    math.comb(group_size - group_relevant, offset - 1)
                    / math.comb(group_size, offset - 1)
                    if offset > 1
                    else 1.0
                )
                p_relevant_now = group_relevant / (group_size - offset + 1)
                first_hit_probabilities.append(
                    (
                        offset_before_group + offset,
                        p_no_relevant_before * p_relevant_now,
                    )
                )
            hit_probability = sum(
                probability for _, probability in first_hit_probabilities
            )
            if hit_probability > 0:
                first_relevant_rank_at_k = (
                    sum(
                        rank * probability
                        for rank, probability in first_hit_probabilities
                    )
                    / hit_probability
                )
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
            math.comb(m - r, t) / math.comb(m, t) if (m - r) >= t else 0.0
        )
        hit_probability_none *= probability_no_hit_in_top_t

        discounts = [
            1.0 / math.log2(position + offset + 1) for offset in range(1, t + 1)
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
                expected_ap_sum += probability_current_relevant * precision_if_relevant

        # Expected reciprocal rank of the first relevant item in this group.
        if r and not resolved_mrr:
            max_offset = min(t, m - r + 1)
            for offset in range(1, max_offset + 1):
                probability_no_relevant_before = (
                    math.comb(m - r, offset - 1) / math.comb(m, offset - 1)
                    if offset > 1
                    else 1.0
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
    retrieved_count_at_k = 0
    rank_position = 0
    for group in groups:
        if rank_position >= k:
            break
        retrieved_count_at_k += len(group)
        rank_position += len(group)

    precision = expected_hits / k
    recall = expected_hits / total_relevant
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mrr": expected_mrr,
        "reciprocal_rank": expected_mrr,
        "ndcg": expected_dcg / idcg if idcg else 0.0,
        "dcg": expected_dcg,
        "map": expected_ap_sum / min(total_relevant, k),
        "hit_rate": 1.0 - hit_probability_none,
        "retrieved_count_at_k": retrieved_count_at_k,
        "relevant_count_at_k": expected_hits,
        "first_relevant_rank": first_relevant_rank,
        "first_relevant_rank_min": first_relevant_rank_min,
        "first_relevant_rank_max": first_relevant_rank_max,
        "first_relevant_rank_at_k": first_relevant_rank_at_k,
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


def calcola_metriche_livello(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
    level: str,
    n_available: int | None = None,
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
) -> dict[str, float]:
    """Compatibilità: metriche chunk-level come dict semplice."""
    risultato = calcola_metriche_livello(retrieved_ids, relevant_ids, k, level="chunk")
    return {
        nome: (valore if valore is not None else float("nan"))
        for nome, valore in risultato.metrics.items()
        if not nome.startswith("_")
    }


def calcola_con_ir_measures(
    retrieved_ids: Sequence[str],
    relevant_ids: Sequence[str],
    k: int,
) -> dict[str, float] | None:
    """Calcola le metriche con ir-measures, se installato.

    I qrels/run usano un singolo query id e rilevanza binaria. Se la libreria
    opzionale non è installata restituisce ``None``; errori di calcolo vengono
    propagati invece di essere confusi con l'assenza del pacchetto.
    """
    if find_spec("ir_measures") is None:
        return None
    import ir_measures
    from ir_measures import AP, RR, HitRate, Precision, Recall, nDCG

    retrieved = deduplica_ids(retrieved_ids)
    relevant = set(deduplica_ids(relevant_ids))
    qrels = {"q": {rid: 1 for rid in relevant}}
    run = {"q": {rid: float(len(retrieved) - i) for i, rid in enumerate(retrieved)}}
    # Keep measure objects as keys because the library abbreviates their names.
    measures = {
        "precision": Precision @ k,
        "recall": Recall @ k,
        "mrr": RR @ k,
        "ndcg": nDCG @ k,
        "map": AP @ k,
        "hit_rate": HitRate @ k,
    }
    results = ir_measures.calc_aggregate(list(measures.values()), qrels, run)
    output = {
        name: float(results[metric])
        for name, metric in measures.items()
        if metric in results
    }
    if "precision" in output and "recall" in output:
        p, r = output["precision"], output["recall"]
        output["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return output


def valuta_retrieval_campione(
    retrieved_chunk_ids: Sequence[str],
    alignment: Any,
    k: int,
) -> dict[str, Any]:
    """Valuta retrieval su chunk e frasi con ranking sentence ties-aware."""
    retrieved_chunks = deduplica_ids(retrieved_chunk_ids)
    retrieved_chunks_k = retrieved_chunks[:k]

    def _eval_chunk(gold_chunks: list[str], level: str) -> dict[str, Any]:
        m = calcola_metriche_livello(
            retrieved_chunks,
            gold_chunks,
            k,
            level=level,
            n_available=len(alignment.chunks),
        )
        if not alignment.evaluable:
            # Invalid or ambiguous source annotations must not be scored as a
            # retrieval failure, even when accidental chunk matches exist.
            m.evaluable = False
            m.reason = alignment.reason or "gold_alignment_not_evaluable"
            m.metrics = _vuote(m.reason)
        elif not gold_chunks and alignment.gold_sentence_ids:
            # The source gold is valid, but this chunker preserved none of it.
            # Keep the query in the denominator with zero chunk-level quality.
            m.evaluable = True
            m.reason = "no_gold_chunk_mapped"
            m.metrics = {name: 0.0 for name in m.metrics}
        return m.as_dict()

    def _sentence_groups(policy: str) -> list[list[str]]:
        method = getattr(alignment, f"sentence_ranking_groups_{policy}", None)
        if callable(method):
            return method(retrieved_chunks_k)
        # Backward compatibility: use singleton ranks when an older alignment
        # object does not expose tied sentence groups.
        method_flat = getattr(alignment, f"sentence_ranking_{policy}", None)
        flat = method_flat(retrieved_chunks_k) if callable(method_flat) else []
        return [[item] for item in flat]

    def _eval_sentence(groups: list[list[str]], level: str) -> dict[str, Any]:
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


def aggrega_metriche(risultati: Sequence[dict[str, Any]], level: str) -> dict[str, Any]:
    """Aggregate query-level metrics with explicit sample counts and quantiles."""
    nomi = NOMI_METRICHE
    values: dict[str, list[float]] = {name: [] for name in nomi}
    n_evaluable = 0
    excluded: dict[str, int] = {}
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

    return {
        "level": level,
        "n_total": len(risultati),
        "n_valutabili": n_evaluable,
        "n_non_valutabili": len(risultati) - n_evaluable,
        "motivi_esclusione": excluded,
        "metriche": {name: descriptive_stats(items) for name, items in values.items()},
    }
