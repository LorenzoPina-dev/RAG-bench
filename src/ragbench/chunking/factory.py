"""Select the focused implementation for a requested chunking strategy."""

from __future__ import annotations

from typing import Any

from llama_index.core.node_parser import HierarchicalNodeParser

from ragbench.config import DATASET_DEFAULTS

from .base import ContentSentenceSplitter, HierarchicalLeafChunker
from .fixed import FixedChunker
from .recursive import RecursiveChunker
from .semantic import SemanticChunker, get_default_embed_model
from .sentence import SentenceChunker, SentenceWindowChunker
from .tokenizer import (
    conta_token,
    count_tokens,
    get_tokenizer,
    split_frasi,
    split_sentences,
)


def create_chunker(
    chunker_type: str,
    embed_model: Any | None = None,
    **kwargs: Any,
):
    chunk_size = int(kwargs.get("chunk_size", DATASET_DEFAULTS["chunk_size"]))
    chunk_overlap = int(kwargs.get("chunk_overlap", DATASET_DEFAULTS["chunk_overlap"]))
    if chunker_type == "fixed":
        return FixedChunker(chunk_size, chunk_overlap)
    if chunker_type == "recursive":
        return RecursiveChunker(
            chunk_size,
            chunk_overlap,
            separators=kwargs.get("separators"),
        )
    if chunker_type in {"sentence", "sentence_oracle"}:
        if "chunk_size" in kwargs and "overlap_sentences" in kwargs:
            return SentenceChunker(
                overlap_sentences=int(kwargs["overlap_sentences"]),
                sentence_splitter=split_sentences,
                target_chunk_size=int(kwargs["chunk_size"]),
            )
        if "sentences_per_chunk" in kwargs or "overlap_sentences" in kwargs:
            return SentenceChunker(
                sentences_per_chunk=kwargs.get("sentences_per_chunk", 1),
                overlap_sentences=kwargs.get("overlap_sentences", 0),
                sentence_splitter=split_sentences,
            )
        return ContentSentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_tokenizer_fn=split_sentences,
        )
    if chunker_type in {"sentence_window", "sentence_window_oracle"}:
        return SentenceWindowChunker.from_defaults(
            window_size=kwargs.get(
                "window_size", kwargs.get("sentence_window", 1)
            ),
            sentence_splitter=split_sentences,
        )
    if chunker_type == "semantic":
        return SemanticChunker(
            embed_model=embed_model or get_default_embed_model(),
            similarity_threshold=float(
                kwargs.get(
                    "similarity_threshold",
                    kwargs.get(
                        "semantic_threshold", DATASET_DEFAULTS["semantic_threshold"]
                    ),
                )
            ),
            buffer_size=int(
                kwargs.get(
                    "buffer_size",
                    kwargs.get(
                        "semantic_buffer_size", DATASET_DEFAULTS["semantic_buffer_size"]
                    ),
                )
            ),
            max_chunk_size=kwargs.get("max_chunk_size"),
        )
    if chunker_type == "hierarchical":
        sizes = [int(value) for value in kwargs.get("chunk_sizes", [2048, 512, 128])]
        overlap = kwargs.get("chunk_overlap")
        if overlap is None:
            overlap = max(20, min(sizes) // 4)
        overlap = int(overlap)
        if not sizes or any(size < 1 for size in sizes):
            raise ValueError("Hierarchical chunk sizes must be positive.")
        if overlap < 0 or overlap >= min(sizes):
            raise ValueError("Hierarchical chunk overlap must be less than the smallest chunk size.")
        parser_ids = [f"chunk_size_{size}" for size in sizes]
        parser_map = {
            parser_id: ContentSentenceSplitter(
                chunk_size=size,
                chunk_overlap=overlap,
                chunking_tokenizer_fn=split_sentences,
            )
            for parser_id, size in zip(parser_ids, sizes)
        }
        parser = HierarchicalNodeParser.from_defaults(
            node_parser_ids=parser_ids,
            node_parser_map=parser_map,
            chunk_overlap=overlap,
        )
        return HierarchicalLeafChunker(parser)
    raise ValueError(f"Unknown chunker {chunker_type!r}.")


crea_splitter = create_chunker

__all__ = [
    "conta_token",
    "count_tokens",
    "crea_splitter",
    "create_chunker",
    "get_default_embed_model",
    "get_tokenizer",
    "split_frasi",
    "split_sentences",
]
