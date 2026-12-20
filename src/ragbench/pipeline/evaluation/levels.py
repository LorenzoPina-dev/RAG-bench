"""Per-sample evaluation grouped by the RAG pipeline stage."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from threading import RLock
from typing import Any, Callable, Dict, Optional

import ragbench.config as config
from ragbench.evaluation.metrics import (
    calcola_metriche_generazione,
    calcola_metriche_query_processing,
    valuta_retrieval_campione,
)
from ragbench.pipeline.evidence import diagnostiche_evidenza
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline
from ragbench.utils.hashing import stable_hash
from ragbench.evaluation.metrics.chunking import (
    calcola_metriche_chunking_comune,
    calcola_metriche_chunking_gold,
)
from ragbench.evaluation.metrics.embedding import (
    calcola_metriche_embedding_comune,
    calcola_metriche_embedding_gold,
)


# Metric computation is deterministic for fixed source documents, chunk
# records, embeddings and gold alignment. Share results across staged
# configurations without changing retrieval/generation timing measurements.
_METRIC_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_METRIC_CACHE_MAXSIZE = 2048
_METRIC_CACHE_LOCK = RLock()


def _alignment_fingerprint(alignment: Any) -> Any:
    if alignment is None:
        return None

    def sentence_payload(sentence: Any) -> dict[str, Any]:
        return {
            "sentence_id": getattr(sentence, "sentence_id", None),
            "document_id": getattr(sentence, "document_id", None),
            "question_id": getattr(sentence, "question_id", None),
            "doc_idx": getattr(sentence, "doc_idx", None),
            "sentence_text": getattr(sentence, "sentence_text", None),
            "original_position": getattr(sentence, "original_position", None),
            "metadata": dict(getattr(sentence, "metadata", {}) or {}),
            "source_start": getattr(sentence, "source_start", None),
            "source_end": getattr(sentence, "source_end", None),
            "normalized_text": getattr(sentence, "normalized_text", None),
        }

    chunks = []
    for chunk in getattr(alignment, "chunks", []) or []:
        as_dict = getattr(chunk, "as_dict", None)
        if callable(as_dict):
            chunks.append(as_dict())
        elif isinstance(chunk, dict):
            chunks.append(dict(chunk))
        else:
            chunks.append({
                "chunk_id": getattr(chunk, "chunk_id", None),
                "sentence_ids": getattr(chunk, "sentence_ids", None),
                "sentence_matches": getattr(chunk, "sentence_matches", None),
                "text": getattr(chunk, "text", None),
            })

    return {
        "question_id": getattr(alignment, "question_id", None),
        "gold_sentence_ids": list(getattr(alignment, "gold_sentence_ids", []) or []),
        "utilized_sentence_ids": list(getattr(alignment, "utilized_sentence_ids", []) or []),
        "evaluable": bool(getattr(alignment, "evaluable", False)),
        "reason": getattr(alignment, "reason", None),
        "ambiguous_gold_sentence_ids": list(
            getattr(alignment, "ambiguous_gold_sentence_ids", []) or []
        ),
        "sentence_to_chunks": dict(
            getattr(alignment, "sentence_to_chunks", {}) or {}
        ),
        "unmatched_chunk_ids": list(
            getattr(alignment, "unmatched_chunk_ids", []) or []
        ),
        "unmapped_gold_sentence_ids": list(
            getattr(alignment, "unmapped_gold_sentence_ids", []) or []
        ),
        "unaligned_sentence_ids": list(
            getattr(alignment, "unaligned_sentence_ids", []) or []
        ),
        "sentence_coverage_by_id": dict(
            getattr(alignment, "sentence_coverage_by_id", {}) or {}
        ),
        "gold_chunk_ids": list(getattr(alignment, "gold_chunk_ids", []) or []),
        "gold_chunk_ids_inclusive": list(
            getattr(alignment, "gold_chunk_ids_inclusive", []) or []
        ),
        "chunks": chunks,
        "sentence_records": [
            sentence_payload(item)
            for item in (getattr(alignment, "sentence_records", []) or [])
        ],
    }


def _node_payload(node: Any, *, include_embedding: bool = False) -> dict[str, Any]:
    if isinstance(node, dict):
        metadata = dict(node.get("metadata") or {})
        text = node.get("text", node.get("content", ""))
        embedding = node.get("embedding")
    else:
        metadata = dict(getattr(node, "metadata", {}) or {})
        text = node.get_content() if hasattr(node, "get_content") else str(node)
        embedding = getattr(node, "embedding", None)
    payload = {
        "metadata": metadata,
        "text": str(text or ""),
        "node_id": getattr(node, "node_id", None),
        "start_char_idx": getattr(node, "start_char_idx", None),
        "end_char_idx": getattr(node, "end_char_idx", None),
    }
    if include_embedding:
        try:
            payload["embedding"] = list(embedding) if embedding is not None else None
        except TypeError:
            payload["embedding"] = repr(embedding)
    return payload


def _cached_metric(
    namespace: str, payload: Any, compute: Callable[[], dict[str, Any]]
) -> dict[str, Any]:
    key = stable_hash(
        {"cache_schema": 1, "namespace": namespace, "payload": payload}, 48
    )
    with _METRIC_CACHE_LOCK:
        cached = _METRIC_CACHE.get(key)
        if cached is not None:
            _METRIC_CACHE.move_to_end(key)
            return deepcopy(cached)
        result = compute()
        _METRIC_CACHE[key] = deepcopy(result)
        while len(_METRIC_CACHE) > _METRIC_CACHE_MAXSIZE:
            _METRIC_CACHE.popitem(last=False)
        return deepcopy(result)


def _cached_retrieval_metrics(
    retrieved_ids: list[str], alignment: Any, k: int
) -> Dict[str, Any]:
    ordered_ids = [str(value) for value in retrieved_ids]
    return _cached_metric(
        "retrieval",
        {
            "ordered_chunk_ids": ordered_ids,
            "k": int(k),
            "alignment": _alignment_fingerprint(alignment),
        },
        lambda: valuta_retrieval_campione(ordered_ids, alignment, k=k),
    )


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
        return _cached_retrieval_metrics(retrieved_ids, alignment, k)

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


def valuta_chunking_comune(
    documents: list[str],
    task_nodes: list[Any],
    cfg: ConfigEsperimento,
    alignment: Any,
    task_id: str,
) -> Dict[str, Any]:
    """Compute task-level chunk structure once, before annotator gold scoring."""
    target_chunk_size = (
        cfg.chunker_kwargs.get("chunk_size")
        or cfg.chunker_kwargs.get("max_chunk_size")
    )
    effective_target = int(target_chunk_size) if target_chunk_size else None
    payload = {
        "documents": [str(value or "") for value in documents],
        "nodes": [_node_payload(node) for node in task_nodes],
        "target_chunk_size": effective_target,
        "expected_task_id": task_id,
        "alignment": _alignment_fingerprint(alignment),
    }

    def compute() -> dict[str, Any]:
        metrics, exact_ranges = calcola_metriche_chunking_comune(
            documents,
            task_nodes,
            target_chunk_size=effective_target,
            expected_task_id=task_id,
            alignment=alignment,
        )
        return {
            "metrics": metrics,
            "exact_ranges": [list(item) for item in exact_ranges],
        }

    cached = _cached_metric("chunking_common", payload, compute)
    return {
        "metrics": dict(cached["metrics"]),
        "exact_ranges": [tuple(item) for item in cached["exact_ranges"]],
    }


def valuta_chunking_gold(
    documents: list[str],
    task_nodes: list[Any],
    alignment: Any,
    common_state: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute only the gold-span metrics for one annotator."""
    exact_ranges = [tuple(item) for item in common_state.get("exact_ranges") or []]
    payload = {
        "documents": [str(value or "") for value in documents],
        "nodes": [_node_payload(node) for node in task_nodes],
        "alignment": _alignment_fingerprint(alignment),
        "exact_ranges": exact_ranges,
    }
    return _cached_metric(
        "chunking_gold",
        payload,
        lambda: calcola_metriche_chunking_gold(
            documents, task_nodes, alignment, exact_ranges
        ),
    )


def valuta_chunking(
    documents: list[str],
    task_nodes: list[Any],
    cfg: ConfigEsperimento,
    alignment: Any,
    task_id: str,
) -> Dict[str, Any]:
    common = valuta_chunking_comune(
        documents, task_nodes, cfg, alignment, task_id
    )
    gold = valuta_chunking_gold(documents, task_nodes, alignment, common)
    return {**common["metrics"], "gold": gold}


def valuta_embedding_comune(task_nodes: list[Any]) -> Dict[str, Any]:
    """Compute vector-health metrics once, independently of annotator gold."""
    task_vector_nodes = [
        node for node in task_nodes
        if getattr(node, "embedding", None) is not None
    ]
    task_vectors = [list(node.embedding) for node in task_vector_nodes]
    payload = {
        "n_input_texts": len(task_nodes),
        "nodes": [
            _node_payload(node, include_embedding=True)
            for node in task_vector_nodes
        ],
        "embedding_model": config.EMBED_MODEL,
    }

    def compute() -> dict[str, Any]:
        metrics, expected_dim = calcola_metriche_embedding_comune(
            task_vectors,
            n_input_texts=len(task_nodes),
            nodes=task_vector_nodes,
        )
        metrics["embedding_model"] = config.EMBED_MODEL
        metrics["embedding_latency_scope"] = (
            "index_build; see run.embedding_build_metrics"
        )
        return {"metrics": metrics, "expected_dim": expected_dim}

    cached = _cached_metric("embedding_common", payload, compute)
    return {
        "metrics": dict(cached["metrics"]),
        "expected_dim": cached.get("expected_dim"),
    }


def valuta_embedding_gold(
    task_nodes: list[Any],
    alignment: Any,
    common_state: Mapping[str, Any],
) -> Dict[str, Any]:
    """Score only the gold-alignment diagnostics for one annotator."""
    task_vector_nodes = [
        node for node in task_nodes
        if getattr(node, "embedding", None) is not None
    ]
    task_vectors = [list(node.embedding) for node in task_vector_nodes]
    payload = {
        "nodes": [
            _node_payload(node, include_embedding=True)
            for node in task_vector_nodes
        ],
        "alignment": _alignment_fingerprint(alignment),
        "expected_dim": common_state.get("expected_dim"),
    }
    return _cached_metric(
        "embedding_gold",
        payload,
        lambda: calcola_metriche_embedding_gold(
            task_vectors,
            nodes=task_vector_nodes,
            alignment=alignment,
            expected_dim=common_state.get("expected_dim"),
        ),
    )


def valuta_embedding(
    task_nodes: list[Any],
    alignment: Any,
) -> Dict[str, Any]:
    common = valuta_embedding_comune(task_nodes)
    gold = valuta_embedding_gold(task_nodes, alignment, common)
    return {**common["metrics"], **gold}


def valuta_evidenza(
    alignment: Any,
    retrieved: list[Any],
    *,
    source_documents: list[str],
    requested_k: int,
) -> Dict[str, Any]:
    """Memoize evidence diagnostics only when all inputs match exactly."""
    retrieved_payload = [
        item.as_dict() if callable(getattr(item, "as_dict", None))
        else _node_payload(item)
        for item in retrieved
    ]
    return _cached_metric(
        "evidence",
        {
            "alignment": _alignment_fingerprint(alignment),
            "retrieved": retrieved_payload,
            "source_documents": [str(value or "") for value in source_documents],
            "requested_k": int(requested_k),
        },
        lambda: diagnostiche_evidenza(
            alignment,
            retrieved,
            source_documents=source_documents,
            requested_k=requested_k,
        ),
    )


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
        candidate_pool = _cached_retrieval_metrics(
            esito.candidate_ids, alignment, cfg.pool_size
        )
        before_reranking = _cached_retrieval_metrics(
            esito.candidate_ids[:k], alignment, k
        )

    pre_budget_results = (
        esito.pre_budget_retrieved
        if esito.pre_budget_retrieved is not None
        else esito.retrieved
    )
    if cfg.retrieval_mode in ("controlled", "per_question"):
        before_budget = _cached_retrieval_metrics(
            [item.chunk_id for item in pre_budget_results], alignment, k
        )
        before_budget_evidence = valuta_evidenza(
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
        for metric in ("precision", "recall", "f1", "mrr", "map", "ndcg", "hit_rate"):
            a, b = left.get(metric), right.get(metric)
            out[level][metric] = (
                float(b) - float(a)
                if isinstance(a, (int, float)) and isinstance(b, (int, float))
                else None
            )
    return out
