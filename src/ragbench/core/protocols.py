"""Structural contracts implemented by RAG components."""

from __future__ import annotations

from typing import Any, Protocol, Sequence


class Chunker(Protocol):
    def get_nodes_from_documents(self, documents: Sequence[Any], **kwargs: Any) -> list[Any]:
        ...


class Retriever(Protocol):
    def retrieve(self, query: Any) -> list[Any]:
        ...


class Reranker(Protocol):
    def postprocess_nodes(self, nodes: Sequence[Any], query_bundle: Any = None) -> list[Any]:
        ...


class QueryTransform(Protocol):
    def run(self, query_bundle: Any) -> Any:
        ...


class Metric(Protocol):
    def compute(self, **inputs: Any) -> Any:
        ...
