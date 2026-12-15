"""Cache deterministiche per indici e retriever.

La chiave dipende solo da ingredienti che cambiano il risultato: dataset,
split, campioni, documenti, chunker, parametri, modello di embedding.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Optional


def _hash(testo: str) -> str:
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()[:16]


def chiave_cache(componente: str, configurazione: Dict[str, Any]) -> str:
    """Chiave deterministica e leggibile per una cache."""
    payload = json.dumps(configurazione, sort_keys=True, default=str, ensure_ascii=False)
    return f"{componente}_{_hash(payload)}"


def chiave_indice(
    documents: Iterable[Any],
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
    dataset_id: str,
    dataset_config: str,
    split: str,
    sample_ids: Optional[Iterable[str]] = None,
) -> str:
    document_fingerprints = []
    for doc in documents:
        testo = doc.get_content() if hasattr(doc, "get_content") else str(doc)
        metadata = dict(getattr(doc, "metadata", {}) or {})
        document_fingerprints.append(
            {
                # Preserve all provenance/filter fields, not just qid/doc_idx.
                # A collection with identical text but different task IDs must
                # never be reused: Qdrant payloads contain those identifiers.
                "metadata": metadata,
                "text": testo,
            }
        )
    config = {
        "kind": "vector_index",
        "index_cache_schema": 3,
        "qdrant_sparse_model": "Qdrant/bm25",
        "documents": document_fingerprints,
        "chunker_type": chunker_type,
        "chunker_params": chunker_params,
        "embed_model": embed_model,
        "dataset_id": dataset_id,
        "dataset_config": dataset_config,
        "split": split,
        "sample_ids": list(sample_ids or []),
    }
    return chiave_cache("idx", config)


class BM25Cache:
    """Cache dei retriever BM25 per (domanda, firma del corpus).

    Il retriever BM25 viene costruito una sola volta per domanda e riusato in
    tutte le configurazioni che condividono lo stesso corpus chunkato.
    """

    def __init__(self):
        self._cache: Dict[str, Any] = {}

    @staticmethod
    def chiave(question_id: Any, nodes: Iterable[Any]) -> str:
        firma = []
        for node in nodes:
            metadata = getattr(node, "metadata", {}) or {}
            testo = node.get_content() if hasattr(node, "get_content") else str(node)
            firma.append([metadata.get("chunk_id"), testo])
        payload = json.dumps(
            {"q": str(question_id), "nodes": firma},
            sort_keys=True,
            default=str,
            ensure_ascii=False,
        )
        return _hash(payload)

    def get(self, question_id: Any, nodes: Iterable[Any]):
        return self._cache.get(self.chiave(question_id, nodes))

    def put(self, question_id: Any, nodes: Iterable[Any], retriever: Any) -> Any:
        self._cache[self.chiave(question_id, nodes)] = retriever
        return retriever

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
