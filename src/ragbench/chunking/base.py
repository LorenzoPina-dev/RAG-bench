"""Shared token-budget and hierarchical chunker primitives."""

from __future__ import annotations

from typing import Any

from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceSplitter,
    TokenTextSplitter,
    get_leaf_nodes,
)

from .tokenizer import count_tokens

_TOKEN_MARGIN = 1


def split_with_token_limit(splitter: Any, text: str) -> list[str]:
    budget = max(1, splitter.chunk_size - _TOKEN_MARGIN)
    chunks = splitter._split_text(text, chunk_size=budget)
    if any(count_tokens(chunk) > splitter.chunk_size for chunk in chunks):
        chunks = splitter._split_text(
            text, chunk_size=max(1, splitter.chunk_size - 2 * _TOKEN_MARGIN)
        )
    return chunks


class ContentTokenSplitter(TokenTextSplitter):
    """Exclude serialized node metadata from the content token budget."""

    def split_text_metadata_aware(self, text: str, metadata_str: str) -> list[str]:
        return split_with_token_limit(self, text)


class ContentSentenceSplitter(SentenceSplitter):
    """Sentence splitter with a content-only token budget."""

    def split_text_metadata_aware(self, text: str, metadata_str: str) -> list[str]:
        return split_with_token_limit(self, text)


class HierarchicalLeafChunker:
    """Index leaf nodes only, avoiding duplicate parent/child retrieval."""

    def __init__(self, parser: HierarchicalNodeParser):
        self._parser = parser

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs
    ):
        nodes = self._parser.get_nodes_from_documents(
            documents, show_progress=show_progress, **kwargs
        )
        return get_leaf_nodes(nodes)
