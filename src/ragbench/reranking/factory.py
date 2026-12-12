"""Create a configured LlamaIndex reranking postprocessor."""

from collections.abc import Callable
from typing import Any

from .cross_encoder import build_cross_encoder_reranker
from .llm_reranker import build_llm_reranker


def build_postprocessors(
    reranker: str | None,
    top_n: int = 3,
    device: str = "cpu",
    get_llm: Callable[[], Any] | None = None,
    model: str | None = None,
) -> list[Any]:
    if reranker in (None, "none", "baseline"):
        return []
    if reranker == "cross_encoder":
        return [build_cross_encoder_reranker(top_n, device, model)]
    if reranker == "flashrank":
        try:
            from llama_index.postprocessor.flashrank import FlashRankRerank
        except ImportError as exc:  # optional integration
            raise ImportError(
                "FlashRank requires 'llama-index-postprocessor-flashrank-rerank'. "
                "Install it with: uv add llama-index-postprocessor-flashrank-rerank"
            ) from exc
        if top_n < 1:
            raise ValueError("top_n must be positive.")
        return [FlashRankRerank(top_n=top_n)]
    if reranker == "llm":
        return [build_llm_reranker(get_llm, top_n)]
    raise ValueError(f"Reranker sconosciuto: {reranker}")


costruisci_postprocessors = build_postprocessors

__all__ = ["build_postprocessors", "costruisci_postprocessors"]
