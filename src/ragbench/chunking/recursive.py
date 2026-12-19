"""Recursive separator-aware chunking with a content token budget."""

from __future__ import annotations

from collections.abc import Sequence

from llama_index.core.node_parser.text.utils import split_text_keep_separator

from .base import ContentSentenceSplitter
from .tokenizer import split_sentences


def _build_separator_splitter(separators: Sequence[str] | None):
    cleaned = [
        str(separator)
        for separator in (separators or ())
        if isinstance(separator, str) and separator
    ]

    def split(text: str) -> list[str]:
        if not text:
            return []
        for separator in cleaned:
            if separator in text:
                pieces = split_text_keep_separator(text, separator)
                if len(pieces) > 1:
                    return pieces
        return split_sentences(text)

    return split


class RecursiveChunker(ContentSentenceSplitter):
    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int = 0,
        *,
        separators: Sequence[str] | None = None,
    ):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")
        if separators is not None:
            if isinstance(separators, str):
                separators = [separators]
            if not isinstance(separators, Sequence) or not any(
                isinstance(item, str) and item for item in separators
            ):
                raise ValueError("separators must contain at least one non-empty string.")
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_tokenizer_fn=(
                _build_separator_splitter(separators)
                if separators is not None
                else split_sentences
            ),
        )
