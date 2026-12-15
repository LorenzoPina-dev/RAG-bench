"""Cosine-boundary semantic chunking."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any
import time

from llama_index.core.schema import BaseNode, Document, TextNode

from ragbench.config import EMBED_MODEL
from ragbench.offsets import collapse_ws, locate_span, normalize_with_map, source_offsets

from .base import ContentSentenceSplitter, split_with_token_limit
from .tokenizer import count_tokens, split_sentences

_EMBED_MODEL = None
# Bounded process-local cache shared by semantic chunker configurations.
# The threshold is intentionally absent from the key: it changes only grouping,
# not the sentence-context vectors. Buffer size is reflected in context text.
_SENTENCE_EMBEDDING_CACHE: OrderedDict[
    tuple[int, str], tuple[Any, tuple[float, ...]]
] = OrderedDict()
_SENTENCE_EMBEDDING_CACHE_MAXSIZE = 8192


def get_default_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        _EMBED_MODEL = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    return _EMBED_MODEL


class SemanticChunker:
    def __init__(
        self,
        *,
        embed_model: Any,
        similarity_threshold: float,
        buffer_size: int = 0,
        max_chunk_size: int | None = None,
    ):
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1.")
        if buffer_size < 0:
            raise ValueError("buffer_size cannot be negative.")
        self.embed_model = embed_model
        self.similarity_threshold = float(similarity_threshold)
        self.buffer_size = int(buffer_size)
        self.max_chunk_size = max_chunk_size
        self.embedding_inference_time_s = 0.0
        self.embedding_batch_calls = 0
        self.embeddings_created = 0

    @staticmethod
    def _similarity(left: Sequence[float], right: Sequence[float]) -> float:
        dot = sum(float(a) * float(b) for a, b in zip(left, right))
        left_norm = sum(float(value) ** 2 for value in left) ** 0.5
        right_norm = sum(float(value) ** 2 for value in right) ** 0.5
        return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0

    def _sentence_groups(self, sentences: list[str]) -> list[list[int]]:
        if len(sentences) < 2:
            return [list(range(len(sentences)))]
        contexts = [
            " ".join(
                sentences[
                    max(0, index - self.buffer_size) : min(
                        len(sentences), index + self.buffer_size + 1
                    )
                ]
            )
            for index in range(len(sentences))
        ]
        cache = _SENTENCE_EMBEDDING_CACHE
        model_key = id(self.embed_model)
        embeddings_by_context: dict[str, tuple[float, ...]] = {}
        missing: list[str] = []
        for context in contexts:
            key = (model_key, context)
            cached = cache.get(key)
            if cached is None or cached[0] is not self.embed_model:
                if context not in embeddings_by_context and context not in missing:
                    missing.append(context)
            else:
                cache.move_to_end(key)
                embeddings_by_context[context] = cached[1]

        if missing:
            embedding_started = time.perf_counter()
            try:
                computed = self.embed_model.get_text_embedding_batch(missing)
            finally:
                self.embedding_inference_time_s += time.perf_counter() - embedding_started
                self.embedding_batch_calls += 1
            if len(computed) != len(missing):
                raise ValueError(
                    "Embedding model returned an unexpected number of vectors."
                )
            self.embeddings_created += len(computed)
            for context, vector in zip(missing, computed):
                frozen = tuple(float(value) for value in vector)
                key = (model_key, context)
                # Holding the model reference prevents id(self.embed_model)
                # from being recycled while a corresponding cache entry lives.
                cache[key] = (self.embed_model, frozen)
                cache.move_to_end(key)
                embeddings_by_context[context] = frozen
            while len(cache) > _SENTENCE_EMBEDDING_CACHE_MAXSIZE:
                cache.popitem(last=False)

        embeddings = [embeddings_by_context[context] for context in contexts]
        groups: list[list[int]] = [[0]]
        for index in range(len(sentences) - 1):
            if (
                self._similarity(embeddings[index], embeddings[index + 1])
                < self.similarity_threshold
            ):
                groups.append([])
            groups[-1].append(index + 1)
        return groups

    def get_nodes_from_documents(
        self, documents: list[Document], show_progress: bool = False, **kwargs: Any
    ) -> list[BaseNode]:
        nodes: list[BaseNode] = []
        for document in documents:
            text = document.get_content()
            sentences = [
                sentence.strip()
                for sentence in split_sentences(text)
                if sentence.strip()
            ]
            if not sentences:
                continue
            norm_source, index_map = normalize_with_map(text)
            cursor = 0
            for group in self._sentence_groups(sentences):
                chunk_text = " ".join(sentences[index] for index in group)
                pieces = [chunk_text]
                if (
                    self.max_chunk_size
                    and count_tokens(chunk_text) > self.max_chunk_size
                ):
                    splitter = ContentSentenceSplitter(
                        chunk_size=self.max_chunk_size,
                        chunk_overlap=0,
                        chunking_tokenizer_fn=split_sentences,
                    )
                    pieces = split_with_token_limit(splitter, chunk_text)
                for piece in pieces:
                    position, end_position, _mode = locate_span(
                        norm_source, collapse_ws(piece), cursor
                    )
                    piece_start, piece_end = source_offsets(
                        index_map, position, end_position
                    )
                    if position is not None:
                        cursor = position + 1
                    nodes.append(
                        TextNode(
                            text=piece,
                            metadata=dict(document.metadata or {}),
                            start_char_idx=piece_start,
                            end_char_idx=piece_end,
                        )
                    )
        return nodes
