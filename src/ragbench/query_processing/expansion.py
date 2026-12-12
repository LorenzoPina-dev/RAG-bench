"""LLM-based query expansion."""

from __future__ import annotations

from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform

from .base import PromptMixinCompat, response_lines
from .query_validation import validate_query

EXPANSION_PROMPT = (
    "Produce {num_expansions} search queries using {method}. Preserve the "
    "question's intent and do not answer it. Return one query per line.\n\n"
    "Question: {query_str}\nExpanded queries:"
)


class LLMQueryExpansion(PromptMixinCompat, BaseQueryTransform):
    def __init__(
        self,
        llm: Any,
        prompt: str = EXPANSION_PROMPT,
        num_expansions: int = 1,
        method: str = "llm_expansion",
    ):
        if num_expansions < 1:
            raise ValueError("num_expansions must be positive.")
        super().__init__()
        self._llm = llm
        self._prompt = prompt
        self.num_expansions = num_expansions
        self.method = method
        self.last_subquestions: list[str] = []

    def _run(self, query_bundle: QueryBundle, metadata: dict) -> QueryBundle:
        query = validate_query(query_bundle.query_str)
        prompt = self._prompt.format(
            query_str=query,
            num_expansions=self.num_expansions,
            method=self.method.replace("_", " "),
        )
        expansions = response_lines(self._llm.complete(prompt).text)
        if not expansions:
            raise ValueError("LLM returned no expanded queries.")
        self.last_subquestions = expansions[: self.num_expansions]
        if self.num_expansions > 1:
            return QueryBundle(
                query_str=query,
                custom_embedding_strs=self.last_subquestions,
            )
        expanded = self.last_subquestions[0]
        return QueryBundle(query_str=expanded, custom_embedding_strs=[expanded])
