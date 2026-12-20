"""Dense/sparse hybrid retrieval and weighted score fusion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from llama_index.core.schema import NodeWithScore

from .dense import build_dense_retriever
from .fusion import normalized_scores, reciprocal_rank_scores
from .sparse import build_sparse_retriever


class WeightedHybridRetriever:
    """Fuse dense and sparse rankings with normalized scores or weighted RRF."""

    def __init__(
        self,
        dense_retriever: Any,
        sparse_retriever: Any,
        *,
        top_k: int,
        dense_weight: float,
        method: str,
        rrf_constant: int = 60,
    ):
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError("dense_weight must be between 0 and 1.")
        if method not in {"normalized_scores", "weighted_rrf"}:
            raise ValueError(
                "weighted fusion method must be normalized_scores or weighted_rrf."
            )
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.top_k = top_k
        self.dense_weight = dense_weight
        self.method = method
        self.rrf_constant = rrf_constant

    @staticmethod
    def _key(item: Any) -> str:
        node = getattr(item, "node", item)
        metadata = getattr(node, "metadata", {}) or {}
        return str(metadata.get("chunk_id") or getattr(node, "node_id", id(node)))

    def retrieve(self, query: Any) -> list[NodeWithScore]:
        dense = self.dense_retriever.retrieve(query)
        sparse = self.sparse_retriever.retrieve(query)
        weighted: dict[str, float] = {}
        nodes: dict[str, Any] = {}
        rankings = (
            (dense, self.dense_weight),
            (sparse, 1.0 - self.dense_weight),
        )
        for items, weight in rankings:
            scores = (
                normalized_scores(items)
                if self.method == "normalized_scores"
                else reciprocal_rank_scores(items, self.rrf_constant)
            )
            for item, score in zip(items, scores):
                key = self._key(item)
                weighted[key] = weighted.get(key, 0.0) + weight * score
                nodes.setdefault(key, getattr(item, "node", item))
        ranked = sorted(weighted.items(), key=lambda pair: pair[1], reverse=True)
        return [
            NodeWithScore(node=nodes[key], score=score)
            for key, score in ranked[: self.top_k]
        ]


def build_hybrid_retriever(
    index: Any,
    top_k: int,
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
    if index is None:
        raise ValueError(
            "hybrid retrieval requires a vector index built from persisted embeddings."
        )
    if fusion.lower() not in {"rrf", "weighted"}:
        raise ValueError("fusion must be 'RRF' or 'weighted'.")
    dense_retriever = build_dense_retriever(index, top_k, filters)
    sparse_retriever = build_sparse_retriever(
        index,
        sparse_top_k or top_k,
        filters,
        nodes=nodes,
    )
    if fusion.lower() == "weighted":
        return WeightedHybridRetriever(
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
            top_k=top_k,
            dense_weight=dense_weight,
            method=weighted_fusion_method,
        )
    # Runtime RRF uses balanced dense/BM25 weights and weighted RRF scores.
    return WeightedHybridRetriever(
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        top_k=top_k,
        dense_weight=0.5,
        method="weighted_rrf",
    )
