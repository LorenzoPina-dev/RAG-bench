"""BM25 sparse retrieval construction over explicitly scoped nodes."""

from collections.abc import Sequence
from typing import Any

from .bm25 import build_bm25_retriever
from .filters import filter_nodes, nodes_from_index


def build_sparse_retriever(
    index: Any,
    top_k: int,
    filters: Any = None,
    *,
    nodes: Sequence[Any] | None = None,
) -> Any:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    scoped = list(nodes) if nodes is not None else nodes_from_index(index)
    scoped = filter_nodes(scoped, filters)
    return build_bm25_retriever(scoped, top_k)
