"""Retrieval runtime: selects/builds retrievers and owns per-question index lifecycle.

Separated from PipelineRAG so execution orchestration does not also manage
retriever caches, temporary indices, and task-isolation checks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from llama_index.core.vector_stores import (
    ExactMatchFilter,
    MetadataFilters,
)

import ragbench.config as config
from ragbench.retrieval.bm25 import build_bm25_retriever, nodes_for_question
from ragbench.retrieval.dense import build_dense_retriever
from ragbench.retrieval.hybrid import WeightedHybridRetriever
from ragbench.utils.hashing import stable_hash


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
        shared_retriever_cache: Dict[str, Any] | None = None,
    ):
        self.indice = indice
        self.cfg = cfg
        self._nodes_by_question = nodes_by_question
        self._task_ids = task_ids
        self._alignments = alignments
        self._engine = alignment_engine
        self._retrievers: Dict[Any, Any] = {}
        self._temp_indices: Dict[int, Any] = {}
        self._shared_retriever_cache = (
            shared_retriever_cache
            if shared_retriever_cache is not None
            else {}
        )

    def filters(self, question_id: int):
        return MetadataFilters(filters=[ExactMatchFilter(key="question_id", value=question_id)])

    def nodes_for_question(self, question_id: int) -> List[Any]:
        return self._nodes_by_question.get(question_id, [])

    def _all_nodes(self) -> List[Any]:
        return [node for nodes in self._nodes_by_question.values() for node in nodes]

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

    def _bm25_persist_dir(self, scoped_nodes: List[Any]) -> Optional[Path]:
        chunk_ids = [
            str((getattr(n, "metadata", {}) or {}).get("chunk_id") or "")
            for n in scoped_nodes
        ]
        if not chunk_ids or not all(chunk_ids):
            return None
        entries = []
        for node, chunk_id in zip(scoped_nodes, chunk_ids):
            getter = getattr(node, "get_content", None)
            if callable(getter):
                try:
                    text = getter()
                except TypeError:
                    text = getter()
            else:
                text = getattr(node, "text", "") or ""
            entries.append(
                {
                    "chunk_id": chunk_id,
                    "text": str(text or ""),
                    "metadata": dict(getattr(node, "metadata", {}) or {}),
                }
            )
        digest = stable_hash({"nodes": entries}, 16)
        return Path(config.RESULTS_DIR) / ".bm25-cache" / digest

    def _shared_bm25_retriever(self, scoped_nodes: List[Any], top_k: int):
        """Reuse one task-local BM25 index across compatible technique configs."""
        persist_dir = self._bm25_persist_dir(scoped_nodes)
        cache_key = (
            str(persist_dir)
            if persist_dir is not None
            else stable_hash([
                {
                    "chunk_id": str((getattr(node, "metadata", {}) or {}).get("chunk_id") or ""),
                    "text": (
                        node.get_content()
                        if callable(getattr(node, "get_content", None))
                        else str(getattr(node, "text", "") or "")
                    ),
                }
                for node in scoped_nodes
            ], 32)
        )
        retriever = self._shared_retriever_cache.get(cache_key)
        if retriever is None:
            retriever = build_bm25_retriever(
                scoped_nodes,
                top_k,
                persist_dir=persist_dir,
            )
            self._shared_retriever_cache[cache_key] = retriever
        else:
            retriever.similarity_top_k = top_k
        return retriever

    def _build(self, *, filters=None, index=None, nodes=None):
        """Build a retriever from the strategy's actual, explicitly scoped inputs."""
        target = index or self.indice
        scoped_nodes = list(nodes if nodes is not None else getattr(target, "nodes", []))
        if self.cfg.retrieval == "sparse":
            return self._shared_bm25_retriever(
                scoped_nodes,
                self.cfg.pool_size,
            )
        if target is None or getattr(target, "index", None) is None:
            raise ValueError(
                f"{self.cfg.retrieval} retrieval requires a vector index built from persisted embeddings."
            )
        dense = build_dense_retriever(target.index, self.cfg.pool_size, filters)
        if self.cfg.retrieval == "dense":
            return dense
        if self.cfg.retrieval == "hybrid":
            sparse = self._shared_bm25_retriever(
                scoped_nodes,
                self.cfg.sparse_top_k or self.cfg.pool_size,
            )
            use_rrf = str(self.cfg.hybrid_fusion).lower() == "rrf"
            return WeightedHybridRetriever(
                dense,
                sparse,
                top_k=self.cfg.pool_size,
                dense_weight=0.5 if use_rrf else self.cfg.dense_weight,
                method="weighted_rrf" if use_rrf else self.cfg.weighted_fusion_method,
            )
        raise ValueError(f"Unknown retrieval strategy: {self.cfg.retrieval!r}")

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
            self.cfg.sparse_top_k,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if key in self._retrievers:
            return self._retrievers[key]
        retriever = self._build(
            filters=self.filters(question_id),
            nodes=nodes_for_question(self._all_nodes(), question_id),
        )
        self._retrievers[key] = retriever
        return retriever

    def retriever_for_question_isolated(self, question_id: int):
        """Retrieve from an index already materialized for exactly one question.

        Staged question-major execution prebuilds one physical index per task
        and similarity, then reuses it across compatible Dense/Hybrid configs.
        Legacy callers still get the temporary-index fallback below.
        """
        nodi = self.nodes_for_question(question_id)
        if not nodi:
            raise ValueError(f"Nessun nodo per la domanda {question_id}")
        if getattr(self.indice, "_question_scoped", False):
            # The index contains only this task: no global filter or fallback
            # is required, and no second temporary Qdrant index is created.
            return self._build(filters=None, index=self.indice, nodes=nodi)
        if self.cfg.retrieval == "sparse":
            return self._build(nodes=nodi)
        from ragbench.framework import costruisci_indice_da_nodi

        indice = costruisci_indice_da_nodi(
            nodi,
            alignment_engine=self._engine,
            alignments={question_id: self._alignments.get(question_id)},
            vector_similarity=self.cfg.retrieval_similarity,
        )
        self._temp_indices[question_id] = indice
        return self._build(filters=None, index=indice, nodes=nodi)

    def close_temp_index(self, question_id: int) -> None:
        indice = self._temp_indices.pop(question_id, None)
        if indice is not None:
            indice.chiudi()

    def global_retriever(self):
        if self._task_ids:
            raise ValueError(
                "Global retrieval is disabled for benchmark samples; "
                "retrieve through the active question filter."
            )
        key = (
            "global",
            self.cfg.retrieval,
            self.cfg.pool_size,
            self.cfg.sparse_top_k,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if key in self._retrievers:
            return self._retrievers[key]
        retriever = self._build(filters=None, nodes=self._all_nodes())
        self._retrievers[key] = retriever
        return retriever

    def retriever_for(self, question_id: Optional[int]):
        # A runtime initialized with task nodes is an evaluation runtime. A
        # missing question ID must never silently search the complete index.
        if question_id is None:
            if self._task_ids:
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
