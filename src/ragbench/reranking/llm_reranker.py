"""LLM-based reranker construction."""

from collections.abc import Callable
from typing import Any


def build_llm_reranker(
    get_llm: Callable[[], Any] | None,
    top_n: int = 3,
) -> Any:
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    if get_llm is None:
        raise ValueError("Il reranker LLM richiede una factory get_llm.")
    from llama_index.core.postprocessor import LLMRerank

    return LLMRerank(llm=get_llm(), top_n=top_n)
