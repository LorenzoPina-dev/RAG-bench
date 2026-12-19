"""Faithful LLM-based query rewriting."""

from __future__ import annotations

from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform

from .base import PromptMixinCompat, require_response_items
from .query_validation import validate_query

REWRITE_PROMPT = (
    "Produce {num_rewrites} distinct, faithful rewrites of the question. "
    "Do not add information or answer it. Return one rewrite per line.\n\n"
    "Question: {query_str}\nRewrites:"
)


class LLMQueryRewrite(PromptMixinCompat, BaseQueryTransform):
    def __init__(self, llm: Any, prompt: str = REWRITE_PROMPT, num_rewrites: int = 1):
        if num_rewrites < 1:
            raise ValueError("num_rewrites must be positive.")
        super().__init__()
        self._llm = llm
        self._prompt = prompt
        self.num_rewrites = num_rewrites
        self.last_subquestions: list[str] = []

    def _run(self, query_bundle: QueryBundle, metadata: dict) -> QueryBundle:
        query = validate_query(query_bundle.query_str)
        prompt = self._prompt.format(query_str=query, num_rewrites=self.num_rewrites)
        response = self._llm.complete(prompt)
        rewrites = require_response_items(
            response,
            expected_count=self.num_rewrites,
            output_name="query rewrite(s)",
        )
        self.last_subquestions = rewrites
        if self.num_rewrites > 1:
            return QueryBundle(
                query_str=query,
                custom_embedding_strs=rewrites,
            )
        rewritten = rewrites[0]
        return QueryBundle(query_str=rewritten, custom_embedding_strs=[rewritten])
