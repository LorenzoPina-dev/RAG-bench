"""Compatibility adapters for LlamaIndex retrieval and query engines."""

from __future__ import annotations

from typing import Any

from llama_index.core import get_response_synthesizer
from llama_index.core.query_engine import RetrieverQueryEngine, SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.tools import QueryEngineTool, ToolMetadata

from ragbench.integrations.llamaindex.models import get_llm
from ragbench.reranking import costruisci_postprocessors
from ragbench.retrieval import WeightedHybridRetriever
from ragbench.retrieval.bm25 import build_bm25_retriever, nodes_for_question
from ragbench.retrieval.factory import build_retriever
from ragbench.retrieval.filters import question_filter


def costruisci_retriever(
    indice: Any,
    strategy: str = "dense",
    top_k: int = 5,
    sparse_top_k: int | None = None,
    filters: Any = None,
    fusion: str = "RRF",
    dense_weight: float = 0.5,
    weighted_fusion_method: str = "normalized_scores",
) -> Any:
    return build_retriever(
        indice.index,
        strategy=strategy,
        top_k=top_k,
        sparse_top_k=sparse_top_k,
        filters=filters,
        fusion=fusion,
        dense_weight=dense_weight,
        weighted_fusion_method=weighted_fusion_method,
    )


def costruisci_subquestion_engine(
    indice: Any,
    retrieval: str,
    top_k: int,
    sparse_top_k: int | None,
    postprocessors: list[Any],
    question_id: int | None = None,
) -> SubQuestionQueryEngine:
    filters = question_filter(question_id) if question_id is not None else None
    if retrieval == "sparse" and question_id is not None:
        nodes = nodes_for_question(indice.nodes, question_id)
        retriever = build_bm25_retriever(nodes, top_k)
    else:
        retriever = costruisci_retriever(
            indice,
            strategy=retrieval,
            top_k=top_k,
            sparse_top_k=sparse_top_k,
            filters=filters,
        )
    base_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=postprocessors,
        llm=get_llm(),
        response_mode=ResponseMode.COMPACT,
    )
    tool = QueryEngineTool(
        query_engine=base_engine,
        metadata=ToolMetadata(
            name="ragbench_docs",
            description="Corpus di documenti relativo alla domanda.",
        ),
    )
    synthesizer = get_response_synthesizer(
        llm=get_llm(),
        response_mode=ResponseMode.COMPACT,
    )
    question_gen = LLMQuestionGenerator.from_defaults(llm=get_llm())
    return SubQuestionQueryEngine.from_defaults(
        query_engine_tools=[tool],
        llm=get_llm(),
        question_gen=question_gen,
        response_synthesizer=synthesizer,
        use_async=False,
    )


__all__ = [
    "WeightedHybridRetriever",
    "costruisci_postprocessors",
    "costruisci_retriever",
    "costruisci_subquestion_engine",
]
