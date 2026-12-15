"""Retrieval runtime: selects/builds retrievers and owns per-question index lifecycle.

Separated from PipelineRAG so execution orchestration does not also manage
retriever caches, temporary indices, and task-isolation checks.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from llama_index.core.vector_stores import (
    ExactMatchFilter,
    MetadataFilters,
)

from ragbench.framework import costruisci_retriever


class RetrievalRuntime:
    def __init__(
        self,
        indice: Any,
        cfg: Any,
        *,
        nodes_by_question: Dict[int, List[Any]],
        task_ids: Dict[int, str],
        alignments: Dict[int, Any],
        alignment_engine: Any = None,
    ):
        self.indice = indice
        self.cfg = cfg
        self._nodes_by_question = nodes_by_question
        self._task_ids = task_ids
        self._alignments = alignments
        self._engine = alignment_engine
        self._retrievers: Dict[Any, Any] = {}
        self._temp_indices: Dict[int, Any] = {}

    def filters(self, question_id: int):
        return MetadataFilters(filters=[ExactMatchFilter(key="question_id", value=question_id)])

    def nodes_for_question(self, question_id: int) -> List[Any]:
        return self._nodes_by_question.get(question_id, [])

    def verify_task_isolation(self, nodes: List[Any], question_id: int) -> None:
        """Fail closed if any candidate/result belongs to another task."""
        expected_task = self._task_ids.get(question_id)
        for node_with_score in nodes:
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            actual_question = metadata.get("question_id")
            if actual_question is None or int(actual_question) != question_id:
                raise RuntimeError(
                    "Retrieval contamination: candidate has question_id="
                    f"{actual_question}, expected={question_id}"
                )
            actual_task = metadata.get("task_id")
            if expected_task and str(actual_task or "") != expected_task:
                raise RuntimeError(
                    "Retrieval contamination: candidate task_id does not match "
                    f"the active task ({expected_task}); got {actual_task!r}."
                )

    def _build(self, *, filters=None, index=None):
        return costruisci_retriever(
            index or self.indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=filters,
            fusion=self.cfg.hybrid_fusion,
            dense_weight=self.cfg.dense_weight,
            weighted_fusion_method=self.cfg.weighted_fusion_method,
        )

    def retriever_for_question_controlled(self, question_id: int):
        if not self.nodes_for_question(question_id):
            raise ValueError(
                f"No chunks belong to question_id={question_id}; refusing to "
                "fall back to the shared corpus."
            )
        key = (
            self.cfg.retrieval,
            question_id,
            self.cfg.pool_size,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if key in self._retrievers:
            return self._retrievers[key]
        retriever = self._build(filters=self.filters(question_id))
        self._retrievers[key] = retriever
        return retriever

    def retriever_for_question_isolated(self, question_id: int):
        """Temporary index with only this question's nodes."""
        from ragbench.framework import costruisci_indice_da_nodi

        nodi = self.nodes_for_question(question_id)
        if not nodi:
            raise ValueError(f"Nessun nodo per la domanda {question_id}")
        indice = costruisci_indice_da_nodi(
            nodi,
            alignment_engine=self._engine,
            alignments={question_id: self._alignments.get(question_id)},
            vector_similarity=self.cfg.retrieval_similarity,
        )
        self._temp_indices[question_id] = indice
        return self._build(filters=None, index=indice)

    def close_temp_index(self, question_id: int) -> None:
        indice = self._temp_indices.pop(question_id, None)
        if indice is not None:
            indice.chiudi()

    def global_retriever(self):
        if self._nodes_by_question:
            raise ValueError(
                "Global retrieval is disabled for benchmark samples; "
                "retrieve through the active question filter."
            )
        key = (
            "global",
            self.cfg.retrieval,
            self.cfg.pool_size,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if key in self._retrievers:
            return self._retrievers[key]
        retriever = self._build(filters=None)
        self._retrievers[key] = retriever
        return retriever

    def retriever_for(self, question_id: Optional[int]):
        # A runtime initialized with task nodes is an evaluation runtime. A
        # missing question ID must never silently search the complete index.
        if question_id is None:
            if self._nodes_by_question:
                raise ValueError(
                    "question_id is required when the runtime contains benchmark "
                    "samples; global retrieval is not valid for per-question evaluation."
                )
            return self.global_retriever()
        if self.cfg.retrieval_mode == "controlled":
            return self.retriever_for_question_controlled(question_id)
        if self.cfg.retrieval_mode == "per_question":
            return self.retriever_for_question_isolated(question_id)
        if self.cfg.retrieval_mode == "global":
            raise ValueError(
                "Global retrieval is disabled for benchmark samples. "
                "Use retrieval_mode='controlled' to filter the shared index "
                "to the active question, or 'per_question' for a temporary "
                "question-only index."
            )
        raise ValueError(f"retrieval_mode sconosciuto: {self.cfg.retrieval_mode}")
