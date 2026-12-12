"""Lazy public exports for the focused RAG framework modules."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CONTEXT_FORMATTING_PROMPT": ".prompts",
    "DECOMPOSITION_PROMPT": ".prompts",
    "EXPANSION_PROMPT": ".prompts",
    "FEW_SHOT_PROMPT": ".prompts",
    "IndiceRAG": ".indexing",
    "LLMQueryDecomposition": ".prompts",
    "LLMQueryExpansion": ".prompts",
    "LLMHyDEQueryTransform": ".prompts",
    "LLMQueryRewrite": ".prompts",
    "REWRITE_PROMPT": ".prompts",
    "STRUCTURED_PROMPT": ".prompts",
    "_annota_provenienza": ".indexing",
    "costruisci_indice": ".indexing",
    "costruisci_indice_da_chunk_records": ".chunk_artifacts",
    "costruisci_indice_da_nodi": ".indexing",
    "costruisci_nodi": ".indexing",
    "costruisci_postprocessors": ".retrieval",
    "costruisci_prompt": ".prompts",
    "costruisci_query_transform": ".prompts",
    "costruisci_retriever": ".retrieval",
    "costruisci_subquestion_engine": ".retrieval",
    "crea_vector_store": ".indexing",
    "get_embed_model": ".models",
    "get_llm": ".models",
    "qdrant_point_id": ".indexing",
}


def __getattr__(name: str) -> Any:
    if name == "Settings":
        return import_module("llama_index.core").Settings
    module = _EXPORTS.get(name)
    if module:
        return getattr(import_module(module, __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted([*_EXPORTS, "Settings"])
