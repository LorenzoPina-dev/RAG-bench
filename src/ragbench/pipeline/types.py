"""Shared configuration and result types for RAG pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ragbench.retrieval import RetrievedChunk


@dataclass
class ConfigEsperimento:
    nome: str
    chunker: str = "recursive"
    chunker_kwargs: Dict[str, Any] = field(default_factory=dict)
    retrieval: str = "hybrid"
    retrieval_similarity: str = "cosine"
    hybrid_fusion: str = "RRF"
    dense_weight: float = 0.5
    weighted_fusion_method: str = "normalized_scores"
    top_k: int = 5
    candidate_k: Optional[int] = None
    sparse_top_k: Optional[int] = None
    reranker: Optional[str] = None
    reranker_model: Optional[str] = None
    reranker_scoring_method: str = "relevance_score"
    rerank_top_n: int = 3
    query_transform: Optional[str] = None
    query_processing_kwargs: Dict[str, Any] = field(default_factory=dict)
    prompting: str = "zero_shot"
    prompting_kwargs: Dict[str, Any] = field(default_factory=dict)
    retrieval_mode: str = "controlled"
    retrieval_only: bool = False
    context_budget_tokens: Optional[int] = None

    @property
    def k_effettivo(self) -> int:
        if self.reranker not in (None, "none", "baseline"):
            return self.rerank_top_n
        return self.top_k

    @property
    def pool_size(self) -> int:
        """Dimensione del candidate pool prima del reranking."""
        return self.candidate_k or max(self.top_k, self.rerank_top_n)

@dataclass
class EsitoPipeline:
    retrieved: List[RetrievedChunk]
    answer: str
    transformed_query: str
    timings: Dict[str, Optional[float]] = field(default_factory=dict)
    subquestions: Optional[List[str]] = None
    cache_hit: bool = False
    context_budget: Optional[Dict[str, Any]] = None
    candidate_ids: Optional[List[str]] = None
    query_processing_metrics: Optional[Dict[str, Any]] = None
    reranking_metrics: Optional[Dict[str, Any]] = None
    pre_budget_retrieved: Optional[List[RetrievedChunk]] = None
    retrieval_cache_hit: bool = False
    reranking_cache_hit: bool = False
    generation_cache_hit: Optional[bool] = None
    candidate_pool: Optional[List[RetrievedChunk]] = None
    generation_prompts: Optional[List[Dict[str, Any]]] = None
    prompt_capture_status: str = "not_requested"
