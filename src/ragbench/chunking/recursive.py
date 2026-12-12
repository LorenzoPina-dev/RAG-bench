"""Recursive sentence-aware chunking."""

from .base import ContentSentenceSplitter
from .tokenizer import split_sentences


class RecursiveChunker(ContentSentenceSplitter):
    def __init__(self, chunk_size: int, chunk_overlap: int = 0):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size.")
        super().__init__(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_tokenizer_fn=split_sentences,
        )
