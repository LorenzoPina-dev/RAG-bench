"""Bounded LLM-based query decomposition."""

from __future__ import annotations

from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform

from .base import PromptMixinCompat, response_lines
from .query_validation import validate_query

DECOMPOSITION_PROMPT = (
    "Decompose the following question into at most {max_subquestions} concise, "
    "self-contained sub-questions, one per line, without numbering and without "
    "answering. If the question is already atomic, return it unchanged.\n\n"
    "Question: {query_str}\nSub-questions:"
)


class LLMQueryDecomposition(PromptMixinCompat, BaseQueryTransform):
    def __init__(
        self,
        llm: Any,
        prompt: str = DECOMPOSITION_PROMPT,
        max_subquestions: int = 3,
    ):
        if max_subquestions < 1:
            raise ValueError("max_subquestions must be positive.")
        super().__init__()
        self._llm = llm
        self._prompt = prompt
        self.max_subquestions = max_subquestions
        self.last_subquestions: list[str] = []

    def _run(self, query_bundle: QueryBundle, metadata: dict) -> QueryBundle:
        query = validate_query(query_bundle.query_str)
        prompt = self._prompt.format(
            query_str=query,
            max_subquestions=self.max_subquestions,
        )
        # A decomposition is bounded by max_subquestions, not required to
        # produce exactly that many. An atomic question may yield one item.
        response = self._llm.complete(prompt)
        subquestions = response_lines(response)[: self.max_subquestions]
        if not subquestions:
            raise ValueError("LLM returned no decomposed questions.")
        self.last_subquestions = subquestions
        return QueryBundle(
            query_str=query,
            custom_embedding_strs=subquestions,
        )
