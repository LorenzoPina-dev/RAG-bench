"""Per-sample evaluation grouped by the RAG pipeline stage."""

from __future__ import annotations

from typing import Any, Dict, Optional

import ragbench.config as config
from ragbench.evaluation.metrics import (
    calcola_metriche_chunking,
    calcola_metriche_embedding,
    calcola_metriche_generazione,
    calcola_metriche_query_processing,
    valuta_retrieval_campione,
)
from ragbench.pipeline.evidence import diagnostiche_evidenza
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline


_RETRIEVAL_LEVELS = (
    "chunk",
    "sentence",
    "chunk_strict",
    "chunk_inclusive",
    "sentence_strict",
    "sentence_inclusive",
)


def valuta_retrieval(
    retrieved_ids: list[str],
    alignment: Any,
    k: int,
    retrieval_mode: str,
) -> Dict[str, Any]:
    if retrieval_mode in ("controlled", "per_question"):
        return valuta_retrieval_campione(retrieved_ids, alignment, k=k)

    reason = "global_mode_requires_pooled_qrels"
    result = {
        level: {
            "level": level,
            "evaluable": False,
            "reason": reason,
            "metrics": {},
        }
        for level in _RETRIEVAL_LEVELS
    }
    result["evaluation_scope"] = "global_without_pooled_relevance_judgments"
    return result


def valuta_chunking(
    documents: list[str],
    task_nodes: list[Any],
    cfg: ConfigEsperimento,
    alignment: Any,
    task_id: str,
) -> Dict[str, Any]:
    target_chunk_size = (
        cfg.chunker_kwargs.get("chunk_size")
        or cfg.chunker_kwargs.get("max_chunk_size")
    )
    return calcola_metriche_chunking(
        documents,
        task_nodes,
        target_chunk_size=int(target_chunk_size) if target_chunk_size else None,
        expected_task_id=task_id,
        alignment=alignment,
    )


def valuta_embedding(
    task_nodes: list[Any],
    alignment: Any,
) -> Dict[str, Any]:
    task_vector_nodes = [
        node for node in task_nodes
        if getattr(node, "embedding", None) is not None
    ]
    task_vectors = [list(node.embedding) for node in task_vector_nodes]
    metrics = calcola_metriche_embedding(
        task_vectors,
        n_input_texts=len(task_nodes),
        nodes=task_vector_nodes,
        alignment=alignment,
    )
    metrics["embedding_model"] = config.EMBED_MODEL
    metrics["embedding_latency_scope"] = (
        "index_build; see run.embedding_build_metrics"
    )
    return metrics


def valuta_query_processing(question: str, esito: EsitoPipeline) -> Dict[str, Any]:
    return esito.query_processing_metrics or calcola_metriche_query_processing(
        question, esito.transformed_query, esito.subquestions, []
    )


def valuta_reranking(esito: EsitoPipeline) -> Dict[str, Any]:
    return esito.reranking_metrics or {
        "candidate_pool_size": None,
        "final_retrieved_count": len(esito.pre_budget_retrieved or esito.retrieved),
        "reranker_pool_integrity": None,
        "reason": "candidate_pool_not_available_from_legacy_cache",
    }


def valuta_generazione(
    answer: str,
    reference: Optional[str],
    cfg: ConfigEsperimento,
) -> Dict[str, Any]:
    return calcola_metriche_generazione(
        answer,
        reference,
        structured_output=(cfg.prompting == "structured"),
        generation_enabled=not cfg.retrieval_only,
    )


def valuta_retrieval_intermedio(
    esito: EsitoPipeline,
    alignment: Any,
    cfg: ConfigEsperimento,
    documents: list[str],
    k: int,
) -> Dict[str, Any]:
    candidate_pool = None
    before_reranking = None
    before_budget = None
    before_budget_evidence = None
    reranking_delta = None

    if (
        cfg.retrieval_mode in ("controlled", "per_question")
        and esito.candidate_ids is not None
    ):
        candidate_pool = valuta_retrieval_campione(
            esito.candidate_ids, alignment, k=cfg.pool_size
        )
        before_reranking = valuta_retrieval_campione(
            esito.candidate_ids[:k], alignment, k=k
        )

    pre_budget_results = (
        esito.pre_budget_retrieved
        if esito.pre_budget_retrieved is not None
        else esito.retrieved
    )
    if cfg.retrieval_mode in ("controlled", "per_question"):
        before_budget = valuta_retrieval_campione(
            [item.chunk_id for item in pre_budget_results], alignment, k=k
        )
        before_budget_evidence = diagnostiche_evidenza(
            alignment,
            pre_budget_results,
            source_documents=documents,
            requested_k=k,
        )

    if before_reranking is not None and before_budget is not None:
        reranking_delta = delta_metriche_retrieval(
            before_reranking, before_budget
        )

    return {
        "candidate_pool": candidate_pool,
        "before_reranking": before_reranking,
        "before_budget": before_budget,
        "before_budget_evidence": before_budget_evidence,
        "reranking_delta": reranking_delta,
    }


def delta_metriche_retrieval(
    baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Dict[str, Optional[float]]]:
    """Return candidate-minus-baseline deltas paired by task."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for level in _RETRIEVAL_LEVELS:
        left = (baseline.get(level) or {}).get("metrics") or {}
        right = (candidate.get(level) or {}).get("metrics") or {}
        out[level] = {}
        for metric in ("precision", "recall", "mrr", "map", "ndcg", "hit_rate"):
            a, b = left.get(metric), right.get(metric)
            out[level][metric] = (
                float(b) - float(a)
                if isinstance(a, (int, float)) and isinstance(b, (int, float))
                else None
            )
    return out
