"""Select a retrieval strategy without coupling callers to LlamaIndex details."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .dense import build_dense_retriever
from .hybrid import build_hybrid_retriever
from .sparse import build_sparse_retriever


def build_retriever(
    index: Any,
    strategy: str = "dense",
    top_k: int = 5,
    *,
    sparse_top_k: int | None = None,
    filters: Any = None,
    fusion: str = "RRF",
    dense_weight: float = 0.5,
    weighted_fusion_method: str = "normalized_scores",
    nodes: Sequence[Any] | None = None,
) -> Any:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if strategy == "dense":
        if index is None:
            raise ValueError(
                "dense retrieval requires a vector index built from persisted embeddings."
            )
        return build_dense_retriever(index, top_k, filters)
    if strategy == "sparse":
        return build_sparse_retriever(index, top_k, filters, nodes=nodes)
    if strategy == "hybrid":
        return build_hybrid_retriever(
            index,
            top_k,
            sparse_top_k=sparse_top_k,
            filters=filters,
            fusion=fusion,
            dense_weight=dense_weight,
            weighted_fusion_method=weighted_fusion_method,
            nodes=nodes,
        )
    raise ValueError(f"Retriever sconosciuto: {strategy}")


costruisci_retriever = build_retriever

__all__ = ["build_retriever", "costruisci_retriever"]
