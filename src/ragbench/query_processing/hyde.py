"""Hypothetical Document Embeddings query transformation."""

from __future__ import annotations

from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform

from .base import PromptMixinCompat, require_response_items
from .query_validation import validate_query

HYDE_PROMPT = (
    "Write {document_count} distinct short hypothetical passages that could "
    "directly answer the question. Return one passage per line. These passages "
    "are retrieval aids, not factual claims.\n\nQuestion: {query_str}\n"
    "Hypothetical passages:"
)


class LLMHyDEQueryTransform(PromptMixinCompat, BaseQueryTransform):
    def __init__(self, llm: Any, document_count: int = 1):
        if document_count < 1:
            raise ValueError("hypothetical_document_count must be positive.")
        super().__init__()
        self._llm = llm
        self.document_count = document_count
        self.last_subquestions: list[str] = []

    def _run(self, query_bundle: QueryBundle, metadata: dict) -> QueryBundle:
        query = validate_query(query_bundle.query_str)
        prompt = HYDE_PROMPT.format(query_str=query, document_count=self.document_count)
        response = self._llm.complete(prompt)
        documents = require_response_items(
            response,
            expected_count=self.document_count,
            output_name="HyDE hypothetical document(s)",
        )
        self.last_subquestions = documents
        return QueryBundle(
            query_str=query,
            custom_embedding_strs=documents,
        )
