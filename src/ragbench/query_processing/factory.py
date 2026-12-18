"""Build a query transformation from its configured strategy name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .decomposition import DECOMPOSITION_PROMPT, LLMQueryDecomposition
from .expansion import EXPANSION_PROMPT, LLMQueryExpansion
from .hyde import HYDE_PROMPT, LLMHyDEQueryTransform
from .rewriting import REWRITE_PROMPT, LLMQueryRewrite


def costruisci_query_transform(
    nome: str | None,
    get_llm: Callable[[], Any],
    **kwargs: Any,
) -> Any:
    if nome in (None, "none", "baseline"):
        return None
    if nome == "hyde":
        return LLMHyDEQueryTransform(
            llm=get_llm(),
            document_count=kwargs.get("hypothetical_document_count", 1),
        )
    if nome == "rewriting":
        return LLMQueryRewrite(get_llm(), num_rewrites=kwargs.get("num_rewrites", 1))
    if nome == "expansion":
        raw_method = kwargs.get("method", kwargs.get("methods", "llm_expansion"))
        if isinstance(raw_method, (list, tuple)):
            raw_method = raw_method[0] if raw_method else "llm_expansion"
        return LLMQueryExpansion(
            get_llm(),
            num_expansions=kwargs.get("num_expansions", 1),
            method=str(raw_method),
        )
    if nome in ("decomposition", "subquestion", "sub_question"):
        return LLMQueryDecomposition(
            get_llm(),
            max_subquestions=kwargs.get(
                "max_subquestions", kwargs.get("max_subqueries", 3)
            ),
        )
    raise ValueError(f"Query transform sconosciuto: {nome}")


def build_query_transform(
    strategy: str | None, get_llm: Callable[[], Any], **kwargs: Any
) -> Any:
    return costruisci_query_transform(strategy, get_llm, **kwargs)


__all__ = [
    "DECOMPOSITION_PROMPT",
    "EXPANSION_PROMPT",
    "HYDE_PROMPT",
    "REWRITE_PROMPT",
    "build_query_transform",
    "costruisci_query_transform",
]
