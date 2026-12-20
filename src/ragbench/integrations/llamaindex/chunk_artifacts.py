"""Rebuild LlamaIndex indexes from persisted benchmark chunk artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from llama_index.core import Settings
from llama_index.core.schema import TextNode

from .indexing import (
    IndiceRAG,
    _annota_provenienza,
    costruisci_indice_da_nodi,
    qdrant_point_id,
)
from .models import get_embed_model


def _cached_embeddings(
    nodes: Sequence[TextNode],
    samples: Sequence[Any] | None,
    chunker_type: str,
    chunker_kwargs: Mapping[str, Any],
) -> dict[str, list[float]]:
    if samples is None:
        return {}
    from ragbench.storage import chunk_cache
    from ragbench.storage.chunk_cache import validate_embedding
    from ragbench.config import EMBED_MODEL

    buckets: dict[int, dict[str, list[float]]] = {}
    checked_sources = set()
    for node in nodes:
        metadata = node.metadata
        question_id = metadata["question_id"]
        doc_idx = metadata.get("doc_idx")
        try:
            source = samples[question_id].documents[int(doc_idx)]
        except (AttributeError, IndexError, TypeError, ValueError):
            continue
        if not isinstance(source, str) or not source or source in checked_sources:
            continue
        checked_sources.add(source)
        cached = chunk_cache.carica(
            source, chunker_type, dict(chunker_kwargs), EMBED_MODEL
        )
        if not isinstance(cached, Mapping) or not cached.get("embeddings"):
            continue
        texts = cached.get("texts")
        embeddings = cached["embeddings"]
        if (
            not isinstance(texts, Sequence)
            or isinstance(texts, (str, bytes, bytearray))
            or not isinstance(embeddings, Sequence)
            or len(texts) != len(embeddings)
        ):
            continue
        for text, embedding in zip(texts, embeddings):
            if not isinstance(text, str) or not text:
                continue
            vector = validate_embedding(embedding)
            if vector is None:
                continue
            buckets.setdefault(len(vector), {})[text] = vector
    if not buckets:
        return {}
    dimensions = sorted(buckets, key=lambda size: (-len(buckets[size]), size))
    return dict(buckets[dimensions[0]])


def costruisci_indice_da_chunk_records(
    records: Sequence[Mapping[str, Any]],
    *,
    samples: Sequence[Any] | None = None,
    chunker_type: str = "recursive",
    chunker_kwargs: Mapping[str, Any] | None = None,
    collection_prefix: str = "ragbench_saved_chunks",
    vector_similarity: str = "cosine",
    embedding_records: Sequence[Mapping[str, Any]] | None = None,
    build_vector_index: bool = True,
) -> IndiceRAG:
    """Build an index from saved chunks without executing a chunking strategy."""
    if not records:
        raise ValueError("At least one persisted chunk record is required.")

    nodes = []
    seen_chunk_ids = set()
    for row_number, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Chunk record {row_number} must be a mapping.")
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk record {row_number} must contain non-empty text.")
        metadata_value = record.get("metadata") or {}
        if not isinstance(metadata_value, Mapping):
            raise TypeError(f"Chunk record {row_number} metadata must be a mapping.")
        metadata = dict(metadata_value)
        for field in (
            "chunk_id",
            "task_id",
            "question_id",
            "document_id",
            "doc_idx",
            "sentence_ids",
        ):
            if record.get(field) is not None:
                metadata[field] = record[field]
        chunk_id = str(metadata.get("chunk_id") or "")
        task_id = str(metadata.get("task_id") or "")
        question_id = metadata.get("question_id")
        if not chunk_id or not task_id or question_id is None:
            raise ValueError(
                f"Chunk record {row_number} requires chunk_id, task_id and question_id."
            )
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate persisted chunk_id: {chunk_id!r}.")
        seen_chunk_ids.add(chunk_id)
        try:
            metadata["question_id"] = int(question_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Chunk record {row_number} has invalid question_id {question_id!r}."
            ) from exc
        if samples is not None:
            question_index = metadata["question_id"]
            if not 0 <= question_index < len(samples):
                raise ValueError(
                    f"Chunk record {row_number} question_id is outside the sample list."
                )
            sample = samples[question_index]
            expected_task_id = str(
                getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
            )
            if task_id != expected_task_id:
                raise ValueError(
                    f"Chunk record {row_number} task_id does not match sample "
                    f"{question_index}."
                )
        node = TextNode(
            id_=qdrant_point_id(chunk_id),
            text=text,
            metadata=metadata,
        )
        node.excluded_embed_metadata_keys = list(metadata)
        node.excluded_llm_metadata_keys = list(metadata)
        nodes.append(node)

    params = dict(chunker_kwargs or {})
    engine, alignments = _annota_provenienza(
        nodes, chunker_type, params, list(samples) if samples is not None else None
    )

    embedding_model = None
    if embedding_records is not None:
        from ragbench.storage.chunk_cache import validate_embedding

        vectors_by_chunk: dict[str, list[float]] = {}
        model_names: set[str] = set()
        for row_number, record in enumerate(embedding_records):
            if not isinstance(record, Mapping):
                raise TypeError(f"Embedding record {row_number} must be a mapping.")
            chunk_id = str(record.get("chunk_id") or "")
            if not chunk_id or chunk_id in vectors_by_chunk:
                raise ValueError(
                    f"Embedding record {row_number} has a missing or duplicate chunk_id."
                )
            values = validate_embedding(record.get("vector"))
            if values is None:
                raise ValueError(
                    f"Embedding record {row_number} has a missing, non-numeric or "
                    "non-finite vector."
                )
            declared_dimension = record.get("embedding_dimension")
            if declared_dimension is not None:
                if (
                    isinstance(declared_dimension, bool)
                    or not isinstance(declared_dimension, int)
                    or declared_dimension != len(values)
                ):
                    raise ValueError(
                        f"Embedding record {row_number} embedding_dimension does not "
                        "match its vector length."
                    )
            model_value = record.get("embedding_model")
            if model_value is not None:
                if not isinstance(model_value, str):
                    raise ValueError(
                        f"Embedding record {row_number} has invalid embedding_model."
                    )
                if model_value.strip():
                    model_names.add(model_value.strip())
            vectors_by_chunk[chunk_id] = values
        if len(model_names) > 1:
            raise ValueError(
                "Embedding artifact mixes embedding models: "
                + ", ".join(sorted(model_names))
            )
        if set(vectors_by_chunk) != seen_chunk_ids:
            missing = sorted(seen_chunk_ids - set(vectors_by_chunk))
            extra = sorted(set(vectors_by_chunk) - seen_chunk_ids)
            raise ValueError(
                "Embedding artifact must match the selected chunk artifact exactly; "
                f"missing={missing[:5]}, extra={extra[:5]}."
            )
        dimensions = {len(vector) for vector in vectors_by_chunk.values()}
        if len(dimensions) != 1:
            raise ValueError("Embedding artifact contains inconsistent vector dimensions.")
        for node in nodes:
            chunk_id = str((node.metadata or {}).get("chunk_id") or "")
            node.embedding = vectors_by_chunk[chunk_id]
        from ragbench.config import EMBED_MODEL

        model_name = next(iter(model_names), "") or EMBED_MODEL
        if model_name != EMBED_MODEL:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            embedding_model = HuggingFaceEmbedding(model_name=model_name)
    elif build_vector_index:
        # Standalone index building has no persisted embedding artifact: reuse
        # vectors from the persistent cache, then embed only unseen chunks.
        cached_vectors = _cached_embeddings(
            nodes,
            samples,
            chunker_type,
            params,
        )
        for node in nodes:
            vector = cached_vectors.get(node.get_content())
            if vector is not None:
                node.embedding = list(vector)
        missing_nodes = [
            node for node in nodes if getattr(node, "embedding", None) is None
        ]
        if missing_nodes:
            from llama_index.core.indices.utils import embed_nodes
            from ragbench.storage.chunk_cache import validate_embedding

            embedding_model = embedding_model or get_embed_model()
            Settings.embed_model = embedding_model
            computed = embed_nodes(
                missing_nodes, embedding_model, show_progress=False
            )
            computed_vectors: dict[str, list[float]] = {}
            for node in missing_nodes:
                vector = validate_embedding(computed.get(node.node_id))
                if vector is None:
                    raise ValueError(
                        "Embedding model returned an invalid vector for a saved chunk."
                    )
                computed_vectors[node.node_id] = vector
            cached_dimensions = {
                len(node.embedding)
                for node in nodes
                if getattr(node, "embedding", None) is not None
            }
            computed_dimensions = {len(vector) for vector in computed_vectors.values()}
            if (
                cached_dimensions
                and len(computed_dimensions) == 1
                and cached_dimensions != computed_dimensions
            ):
                # Cached vectors carry a different dimension from the configured
                # model: discard them and embed every chunk with the model.
                recompute_all = [
                    node
                    for node in nodes
                    if getattr(node, "embedding", None) is not None
                ]
                if recompute_all:
                    all_computed = embed_nodes(
                        recompute_all, embedding_model, show_progress=False
                    )
                    for node in recompute_all:
                        vector = validate_embedding(all_computed.get(node.node_id))
                        if vector is None:
                            raise ValueError(
                                "Embedding model returned an invalid vector for a "
                                "saved chunk."
                            )
                        computed_vectors[node.node_id] = vector
            for node in nodes:
                vector = computed_vectors.get(node.node_id)
                if vector is not None:
                    node.embedding = vector
        dimensions = {
            len(node.embedding)
            for node in nodes
            if getattr(node, "embedding", None) is not None
        }
        if len(dimensions) > 1:
            raise ValueError("Index nodes contain inconsistent vector dimensions.")

    if not build_vector_index:
        return IndiceRAG(
            index=None,
            nodes=nodes,
            collection_name="",
            client=None,
            vector_store=None,
            chunker_type=chunker_type,
            chunker_kwargs=params,
            persist=False,
            alignment_engine=engine,
            alignments=alignments,
        )

    if embedding_model is None:
        embedding_model = get_embed_model()
    Settings.embed_model = embedding_model
    return costruisci_indice_da_nodi(
        nodes,
        collection_prefix=collection_prefix,
        alignment_engine=engine,
        alignments=alignments,
        vector_similarity=vector_similarity,
        embedding_model=embedding_model,
    )


__all__ = ["costruisci_indice_da_chunk_records"]
