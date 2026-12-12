"""Sparse vector retrieval construction."""

from typing import Any

from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.vector_stores.types import VectorStoreQueryMode


def build_sparse_retriever(index: Any, top_k: int, filters: Any = None) -> Any:
    return VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
        vector_store_query_mode=VectorStoreQueryMode.SPARSE,
        filters=filters,
    )
