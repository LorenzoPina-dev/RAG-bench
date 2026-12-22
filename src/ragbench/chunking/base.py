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


def _hard_split(text: str, limit: int) -> list[str]:
    """Return pieces whose measured token count never exceeds the limit.

    LlamaIndex's token splitter is the first pass. A character-bisection
    fallback handles tokenizer/version mismatches or pathological splitter
    output, and is verified with the exact counter used by our metrics.
    """

    budget = max(1, int(limit))
    splitter = TokenTextSplitter(chunk_size=budget, chunk_overlap=0)
    initial = [
        piece for piece in splitter._split_text(text, chunk_size=budget)
        if piece.strip()
    ]
    pending = list(reversed(initial or ([text] if text.strip() else [])))
    output: list[str] = []
    while pending:
        piece = pending.pop()
        if count_tokens(piece) <= budget:
            if piece.strip():
                output.append(piece)
            continue
        if len(piece) <= 1:
            raise ValueError(
                "Unable to enforce the hard token limit for a single-character chunk."
            )
        midpoint = len(piece) // 2
        # Push right before left so the stack emits fragments in source order.
        pending.extend((piece[midpoint:], piece[:midpoint]))
    if any(count_tokens(piece) > budget for piece in output):
        raise AssertionError("Hard chunk splitting emitted an oversized piece.")
    return output


def split_with_token_limit(splitter: Any, text: str) -> list[str]:
    """Split text and enforce ``splitter.chunk_size`` as a hard token cap.

    Sentence-aware splitters keep a whole sentence even when it exceeds the
    budget.  A second, token-level pass guarantees the declared maximum instead
    of silently producing oversized chunks.
    """

    limit = max(1, int(splitter.chunk_size))
    chunks = splitter._split_text(text, chunk_size=max(1, limit - _TOKEN_MARGIN))
    out: list[str] = []
    for chunk in chunks:
        if count_tokens(chunk) <= limit:
            out.append(chunk)
        else:
            out.extend(_hard_split(chunk, limit))
    return out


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
        """Parse content without metadata, then restore source metadata on leaves.

        LlamaIndex's built-in hierarchical parser subtracts serialized document
        metadata from every level's chunk budget. Provenance metadata can be
        longer than a small leaf chunk (for example 88 tokens vs 64), even
        though it is not part of the source text being segmented. Keep a
        metadata-free copy for parsing and reattach the original metadata only
        after leaf chunks have been created.
        """
        from llama_index.core.schema import Document

        content_documents = []
        metadata_by_source_id = {}
        for document in documents:
            source_id = str(getattr(document, "id_", "") or "")
            kwargs_for_document = {"id_": source_id} if source_id else {}
            content_document = Document(
                text=document.get_content(),
                **kwargs_for_document,
            )
            content_documents.append(content_document)
            metadata_by_source_id[content_document.id_] = dict(
                getattr(document, "metadata", {}) or {}
            )

        nodes = self._parser.get_nodes_from_documents(
            content_documents, show_progress=show_progress, **kwargs
        )
        leaves = get_leaf_nodes(nodes)
        for node in leaves:
            source_id = getattr(node, "ref_doc_id", None)
            if not source_id:
                source_node = getattr(node, "source_node", None)
                source_id = getattr(source_node, "node_id", None)
            source_metadata = metadata_by_source_id.get(str(source_id), {})
            node.metadata = {
                **source_metadata,
                **dict(getattr(node, "metadata", {}) or {}),
            }
        return leaves
