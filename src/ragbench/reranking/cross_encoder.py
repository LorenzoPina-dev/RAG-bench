"""Cross-encoder reranker construction."""

from typing import Any


def build_cross_encoder_reranker(
    top_n: int = 3,
    device: str = "cpu",
    model: str | None = None,
) -> Any:
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    from llama_index.core.postprocessor import SentenceTransformerRerank

    return SentenceTransformerRerank(
        model=model or "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_n=top_n,
        device=device,
    )
