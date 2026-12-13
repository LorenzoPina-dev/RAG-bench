"""Sentence-group and sentence-window chunking."""

from __future__ import annotations

from typing import Any, Callable

from llama_index.core.schema import BaseNode, TextNode

from .tokenizer import split_sentences

_SOURCE_SENTENCES_KEY = "source_sentences"


def _document_sentences(
    document: Any,
    sentence_splitter: Callable[[str], list[str]],
) -> tuple[list[str], str]:
    """Return per-document sentences and the segmentation source.

    ``documents_sentences`` from RAGBench is the authoritative sentence
    segmentation for the benchmark.  The study passes it in the document
    metadata; when it is absent we fall back to the regex splitter.
    """

    metadata = dict(getattr(document, "metadata", {}) or {})
    provided = metadata.get(_SOURCE_SENTENCES_KEY)
    if isinstance(provided, (list, tuple)):
        sentences = [str(item).strip() for item in provided if str(item).strip()]
        if sentences:
            return sentences, "dataset_sentences"
    text = getattr(document, "text", None) or document.get_content()
    sentences = [str(item).strip() for item in sentence_splitter(text) if str(item).strip()]
    return sentences, "regex"


def _node_metadata(document: Any) -> dict[str, Any]:
    metadata = dict(getattr(document, "metadata", {}) or {})
    metadata.pop(_SOURCE_SENTENCES_KEY, None)
    return metadata


class SentenceChunker:
    def __init__(
        self,
        sentences_per_chunk: int = 1,
        overlap_sentences: int = 0,
        sentence_splitter: Callable[[str], list[str]] | None = None,
    ):
        if sentences_per_chunk < 1:
            raise ValueError("sentences_per_chunk must be positive.")
        if not 0 <= overlap_sentences < sentences_per_chunk:
            raise ValueError("overlap_sentences must be less than sentences_per_chunk.")
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = overlap_sentences
        self.sentence_splitter = sentence_splitter or split_sentences

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs
    ):
        nodes = []
        step = self.sentences_per_chunk - self.overlap_sentences
        for document in documents:
            sentences, source = _document_sentences(
                document, self.sentence_splitter
            )
            for start in range(0, len(sentences), step):
                group = sentences[start : start + self.sentences_per_chunk]
                if not group:
                    continue
                metadata = _node_metadata(document)
                metadata.update(
                    sentence_index=start,
                    sentence_count=len(group),
                    chunking_strategy="sentence",
                    segmentation_source=source,
                )
                nodes.append(TextNode(text=" ".join(group), metadata=metadata))
                if start + self.sentences_per_chunk >= len(sentences):
                    break
        return nodes


class SentenceWindowChunker:
    """Expose the complete sentence window as the indexed node text.

    ``window_size`` is the number of sentences on each side, as in LlamaIndex.
    A configuration named ``sentence_window_5`` therefore covers
    ``2 * 2 + 1 = 5`` sentences and overlaps its neighbour by four sentences.
    """

    def __init__(
        self,
        window_size: int = 1,
        sentence_splitter: Callable[[str], list[str]] | None = None,
    ):
        if window_size < 1:
            raise ValueError("window_size must be positive.")
        self.window_size = int(window_size)
        self.sentence_splitter = sentence_splitter or split_sentences

    @classmethod
    def from_defaults(
        cls,
        *,
        window_size: int = 1,
        sentence_splitter: Callable[[str], list[str]] | None = None,
        **_: Any,
    ) -> "SentenceWindowChunker":
        return cls(
            window_size=window_size,
            sentence_splitter=sentence_splitter,
        )

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs: Any
    ) -> list[BaseNode]:
        nodes: list[BaseNode] = []
        for document in documents:
            sentences, source = _document_sentences(
                document, self.sentence_splitter
            )
            if not sentences:
                continue
            for index in range(len(sentences)):
                left = max(0, index - self.window_size)
                right = min(len(sentences), index + self.window_size + 1)
                window_text = " ".join(sentences[left:right])
                metadata = _node_metadata(document)
                metadata.update(
                    sentence_index=index,
                    sentence_count=right - left,
                    window_start=left,
                    window_end=right,
                    window_size=self.window_size,
                    window=window_text,
                    chunking_strategy="sentence_window",
                    segmentation_source=source,
                )
                nodes.append(TextNode(text=window_text, metadata=metadata))
        return nodes
