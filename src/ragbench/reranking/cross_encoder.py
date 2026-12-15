"""Cross-encoder reranker construction with shared model weights.

The model is expensive to load but top_n is a lightweight per-configuration
setting. A shallow copy gives each configuration its own wrapper/top_n while
sharing the immutable underlying CrossEncoder model instance.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from threading import RLock
from typing import Any

_MODEL_CACHE: OrderedDict[tuple[str, str], Any] = OrderedDict()
_MODEL_CACHE_MAXSIZE = 3
_MODEL_CACHE_LOCK = RLock()


def _new_reranker(model: str, top_n: int, device: str) -> Any:
    from llama_index.core.postprocessor import SentenceTransformerRerank

    return SentenceTransformerRerank(model=model, top_n=top_n, device=device)


def build_cross_encoder_reranker(
    top_n: int = 3,
    device: str = "cpu",
    model: str | None = None,
) -> Any:
    if top_n < 1:
        raise ValueError("top_n must be positive.")
    model_name = model or "cross-encoder/ms-marco-MiniLM-L-6-v2"
    normalized_device = str(device or "cpu")
    key = (model_name, normalized_device)

    with _MODEL_CACHE_LOCK:
        base = _MODEL_CACHE.get(key)
        if base is None:
            base = _new_reranker(model_name, top_n, normalized_device)
            _MODEL_CACHE[key] = base
        _MODEL_CACHE.move_to_end(key)

        # top_n belongs to the individual experiment configuration; the
        # underlying transformer is shared. Fall back to a fresh wrapper if
        # the installed LlamaIndex version does not support shallow copies.
        try:
            reranker = copy(base)
            reranker.top_n = top_n
        except Exception:
            reranker = _new_reranker(model_name, top_n, normalized_device)

        while len(_MODEL_CACHE) > _MODEL_CACHE_MAXSIZE:
            _MODEL_CACHE.popitem(last=False)
        return reranker


__all__ = ["build_cross_encoder_reranker"]
