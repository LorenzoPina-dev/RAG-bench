"""Sentence-group and sentence-window chunking."""

from __future__ import annotations

from typing import Any

from llama_index.core.node_parser import SentenceWindowNodeParser
from llama_index.core.schema import BaseNode, TextNode

from .tokenizer import split_sentences


class SentenceChunker:
    def __init__(self, sentences_per_chunk: int = 1, overlap_sentences: int = 0):
        if sentences_per_chunk < 1:
            raise ValueError("sentences_per_chunk must be positive.")
        if not 0 <= overlap_sentences < sentences_per_chunk:
            raise ValueError("overlap_sentences must be less than sentences_per_chunk.")
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = overlap_sentences

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs
    ):
        nodes = []
        step = self.sentences_per_chunk - self.overlap_sentences
        for document in documents:
            text = getattr(document, "text", None) or document.get_content()
            sentences = split_sentences(text)
            for start in range(0, len(sentences), step):
                group = [
                    sentence.strip()
                    for sentence in sentences[start : start + self.sentences_per_chunk]
                    if sentence.strip()
                ]
                if not group:
                    continue
                metadata = dict(getattr(document, "metadata", {}) or {})
                metadata.update(
                    sentence_index=start,
                    sentence_count=len(group),
                    chunking_strategy="sentence",
                )
                nodes.append(TextNode(text=" ".join(group), metadata=metadata))
                if start + self.sentences_per_chunk >= len(sentences):
                    break
        return nodes


class SentenceWindowChunker(SentenceWindowNodeParser):
    """Expose the complete sentence window as the indexed node text."""

    def _parse_nodes(
        self, nodes, show_progress: bool = False, **kwargs: Any
    ) -> list[BaseNode]:
        parsed = super()._parse_nodes(nodes, show_progress=show_progress, **kwargs)
        for node in parsed:
            window = node.metadata.get(self.window_metadata_key)
            if window:
                node.text = " ".join(str(window).split())
        return parsed
