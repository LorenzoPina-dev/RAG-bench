"""Lazy factories for the fixed embedding and generation models."""

from __future__ import annotations

from typing import Any

from ragbench.config import (
    EMBED_MODEL,
    LLM_BASE_URL,
    LLM_CONTEXT_WINDOW,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_THINKING,
    LLM_TIMEOUT,
)

_LLM_CACHE: Any = None
_EMBED_CACHE: Any = None


def _create_ollama(**kwargs: Any) -> Any:
    from llama_index.llms.ollama import Ollama

    return Ollama(**kwargs)


def _create_embedding(**kwargs: Any) -> Any:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(**kwargs)


def get_llm() -> Any:
    """Create the configured LLM on first use."""
    global _LLM_CACHE
    if _LLM_CACHE is None:
        _LLM_CACHE = _create_ollama(
            model=LLM_MODEL,
            base_url=LLM_BASE_URL,
            temperature=LLM_TEMPERATURE,
            context_window=LLM_CONTEXT_WINDOW,
            request_timeout=LLM_TIMEOUT,
            thinking=LLM_THINKING,
        )
    return _LLM_CACHE


def get_embed_model() -> Any:
    """Create the configured embedding model on first use."""
    global _EMBED_CACHE
    if _EMBED_CACHE is None:
        _EMBED_CACHE = _create_embedding(model_name=EMBED_MODEL)
    return _EMBED_CACHE
