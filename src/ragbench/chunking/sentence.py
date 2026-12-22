"""Sentence-group and sentence-window chunking with source offsets."""

from __future__ import annotations

from typing import Any, Callable

from llama_index.core.schema import BaseNode, TextNode

from ragbench.offsets import collapse_ws, locate_span, normalize_with_map, source_offsets

from .base import ContentSentenceSplitter, split_with_token_limit
from .tokenizer import count_tokens, split_sentences

_SOURCE_SENTENCES_KEY = "source_sentences"


def _document_sentences(
    document: Any,
    sentence_splitter: Callable[[str], list[str]],
) -> tuple[list[str], str]:
    """Return sentences and whether they came from an oracle or a local splitter.

    Dataset-provided sentence annotations are used only when the caller
    explicitly supplies them (the study exposes those strategies as *_oracle).
    """
    metadata = dict(getattr(document, "metadata", {}) or {})
    provided = metadata.get(_SOURCE_SENTENCES_KEY)
    if isinstance(provided, (list, tuple)):
        sentences = [str(item).strip() for item in provided if str(item).strip()]
        if sentences:
            return sentences, "dataset_sentences_oracle"
    text = getattr(document, "text", None) or document.get_content()
    sentences = [
        str(item).strip()
        for item in sentence_splitter(text)
        if str(item).strip()
    ]
    return sentences, "regex"


def _sentence_offsets(source_text: str, sentences: list[str]):
    """Map sentence strings to exact source offsets, without rewriting content."""
    normalized_source, index_map = normalize_with_map(source_text)
    cursor = 0
    result: list[tuple[int | None, int | None]] = []
    for sentence in sentences:
        normalized_sentence = collapse_ws(sentence)
        start, end, _mode = locate_span(normalized_source, normalized_sentence, cursor)
        source_start, source_end = source_offsets(index_map, start, end)
        result.append((source_start, source_end))
        if start is not None and end is not None:
            cursor = end
    return result


def _node_metadata(document: Any) -> dict[str, Any]:
    metadata = dict(getattr(document, "metadata", {}) or {})
    metadata.pop(_SOURCE_SENTENCES_KEY, None)
    return metadata


def _span_for_group(
    offsets: list[tuple[int | None, int | None]],
    start: int,
    end: int,
) -> tuple[int | None, int | None]:
    selected = offsets[start:end]
    if not selected or any(left is None or right is None for left, right in selected):
        return None, None
    return int(selected[0][0]), int(selected[-1][1])


class SentenceChunker:
    def __init__(
        self,
        sentences_per_chunk: int = 1,
        overlap_sentences: int = 0,
        sentence_splitter: Callable[[str], list[str]] | None = None,
        target_chunk_size: int | None = None,
    ):
        if target_chunk_size is not None:
            if int(target_chunk_size) < 1:
                raise ValueError("target_chunk_size must be positive.")
            if overlap_sentences < 0:
                raise ValueError("overlap_sentences cannot be negative.")
        else:
            if sentences_per_chunk < 1:
                raise ValueError("sentences_per_chunk must be positive.")
            if not 0 <= overlap_sentences < sentences_per_chunk:
                raise ValueError("overlap_sentences must be less than sentences_per_chunk.")
        self.sentences_per_chunk = sentences_per_chunk
        self.overlap_sentences = overlap_sentences
        self.sentence_splitter = sentence_splitter or split_sentences
        self.target_chunk_size = int(target_chunk_size) if target_chunk_size is not None else None

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs
    ):
        nodes = []
        step = max(1, self.sentences_per_chunk - self.overlap_sentences)
        for document in documents:
            sentences, source = _document_sentences(document, self.sentence_splitter)
            offsets = _sentence_offsets(document.get_content(), sentences)
            start = 0
            while start < len(sentences):
                if self.target_chunk_size is not None:
                    end = start + 1
                    while end < len(sentences):
                        candidate = " ".join(sentences[start : end + 1])
                        if count_tokens(candidate) > self.target_chunk_size:
                            break
                        end += 1
                    next_start = end if end >= len(sentences) else max(start + 1, end - self.overlap_sentences)
                else:
                    end = min(len(sentences), start + self.sentences_per_chunk)
                    next_start = start + step
                group = sentences[start:end]
                if not group:
                    break

                chunk_text = " ".join(group)
                if (
                    self.target_chunk_size is not None
                    and count_tokens(chunk_text) > self.target_chunk_size
                ):
                    # The normal grouping loop already keeps combinations of
                    # sentences within the budget. This branch handles the
                    # important edge case where one source sentence alone is
                    # longer than the requested maximum.
                    splitter = ContentSentenceSplitter(
                        chunk_size=self.target_chunk_size,
                        chunk_overlap=0,
                        chunking_tokenizer_fn=self.sentence_splitter,
                    )
                    pieces = split_with_token_limit(splitter, chunk_text)

                    from bisect import bisect_left

                    normalized_source, index_map = normalize_with_map(
                        document.get_content()
                    )
                    source_start, source_end = _span_for_group(offsets, start, end)
                    if source_start is not None and source_end is not None:
                        normalized_start = bisect_left(index_map, source_start)
                        normalized_end = bisect_left(index_map, source_end)
                        normalized_sentence = normalized_source[
                            normalized_start:normalized_end
                        ]
                    else:
                        # Without a verified source span, do not infer offsets
                        # from a text search: repeated sentences are ambiguous.
                        normalized_sentence = collapse_ws(chunk_text)
                        normalized_start = None

                    fragment_cursor = 0
                    for fragment_index, piece in enumerate(pieces):
                        normalized_piece = collapse_ws(piece)
                        relative_start = normalized_sentence.find(
                            normalized_piece, fragment_cursor
                        )
                        if relative_start >= 0 and normalized_start is not None:
                            normalized_piece_start = normalized_start + relative_start
                            normalized_piece_end = (
                                normalized_piece_start + len(normalized_piece)
                            )
                            piece_start, piece_end = source_offsets(
                                index_map,
                                normalized_piece_start,
                                normalized_piece_end,
                            )
                            fragment_cursor = relative_start + len(normalized_piece)
                        else:
                            # Defensive fallback for splitter/tokenizer text
                            # normalization differences. Keep offsets absent
                            # rather than recording an incorrect source span.
                            piece_start, piece_end = None, None

                        metadata = _node_metadata(document)
                        metadata.update(
                            sentence_index=start,
                            sentence_count=1,
                            chunking_strategy="sentence",
                            segmentation_source=source,
                            sentence_fragmented=True,
                            sentence_fragment_index=fragment_index,
                            sentence_fragment_count=len(pieces),
                        )
                        nodes.append(
                            TextNode(
                                text=piece,
                                metadata=metadata,
                                start_char_idx=piece_start,
                                end_char_idx=piece_end,
                            )
                        )
                else:
                    metadata = _node_metadata(document)
                    metadata.update(
                        sentence_index=start,
                        sentence_count=len(group),
                        chunking_strategy="sentence",
                        segmentation_source=source,
                    )
                    start_char, end_char = _span_for_group(offsets, start, end)
                    nodes.append(
                        TextNode(
                            text=chunk_text,
                            metadata=metadata,
                            start_char_idx=start_char,
                            end_char_idx=end_char,
                        )
                    )
                if end >= len(sentences):
                    break
                start = next_start
        return nodes


class SentenceWindowChunker:
    """Emit one sentence-centred window per source sentence, with exact offsets."""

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
        return cls(window_size=window_size, sentence_splitter=sentence_splitter)

    def get_nodes_from_documents(
        self, documents, show_progress: bool = False, **kwargs: Any
    ) -> list[BaseNode]:
        nodes: list[BaseNode] = []
        for document in documents:
            sentences, source = _document_sentences(document, self.sentence_splitter)
            if not sentences:
                continue
            offsets = _sentence_offsets(document.get_content(), sentences)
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
                start_char, end_char = _span_for_group(offsets, left, right)
                nodes.append(
                    TextNode(
                        text=window_text,
                        metadata=metadata,
                        start_char_idx=start_char,
                        end_char_idx=end_char,
                    )
                )
        return nodes
