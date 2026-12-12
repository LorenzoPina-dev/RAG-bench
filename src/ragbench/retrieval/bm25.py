"""BM25 retrieval over an explicitly scoped node collection."""

from collections.abc import Sequence
from typing import Any

from llama_index.retrievers.bm25 import BM25Retriever


def build_bm25_retriever(nodes: Sequence[Any], top_k: int) -> Any:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if not nodes:
        raise ValueError("BM25 requires at least one node.")
    return BM25Retriever.from_defaults(nodes=list(nodes), similarity_top_k=top_k)


def nodes_for_question(nodes: Sequence[Any], question_id: int) -> list[Any]:
    return [
        node
        for node in nodes
        if int((getattr(node, "metadata", {}) or {}).get("question_id", -1))
        == question_id
    ]
