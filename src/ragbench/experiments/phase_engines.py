"""Independent, artifact-first engines for the RAG benchmark phases.

Chunking, corpus embedding and query processing deliberately do not execute
retrieval, reranking or generation. Downstream phases consume the persisted
outputs produced here.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from collections import defaultdict
from statistics import mean
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import generate_phase_configs
from ragbench.datasets import assegna_chunk_ids, costruisci_documenti
from ragbench.datasets.normalization import generation_model_family
from ragbench.evaluation.metrics.chunking import (
    calcola_metriche_chunking_comune,
    calcola_metriche_chunking_gold,
)
from ragbench.evaluation.metrics.embedding import (
    calcola_metriche_embedding_comune,
    calcola_metriche_embedding_gold,
)
from ragbench.evaluation.metrics.query_processing import calcola_metriche_query_processing
from ragbench.storage.manager import ExperimentStore, make_result_record
from ragbench.utils.hashing import stable_hash


def _task_id(sample: Any) -> str:
    return str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))


def _dataset_input_id(
    samples: Sequence[Any],
    *,
    dataset_id: str | None = None,
    revision: str | None = None,
    phase: str = "chunking",
    model_name: str | None = None,
) -> str:
    """Fingerprint source content, not only task IDs, for safe artifact reuse."""
    payload = []
    for sample in samples:
        row = {
            "task_id": _task_id(sample),
            "sample_id": str(getattr(sample, "sample_id", "") or ""),
            "question": str(getattr(sample, "question", "") or ""),
        }
        if phase != "query_processing":
            # Chunk boundaries and alignment metrics depend on these source
            # documents and all independently stored annotation variants.
            row.update({
                "documents": [str(value or "") for value in (getattr(sample, "documents", None) or [])],
                "gold_variants": list(getattr(sample, "gold_variants", None) or []),
                "relevant_sentence_ids": list(getattr(sample, "relevant_sentence_ids", None) or []),
                "utilized_sentence_ids": list(getattr(sample, "utilized_sentence_ids", None) or []),
                "verified_reference_answer": getattr(sample, "verified_reference_answer", None),
                "original_generated_response": getattr(sample, "original_generated_response", None),
                "metadata": dict(getattr(sample, "metadata", {}) or {}),
            })
        payload.append(row)
    fingerprint = {
        "schema": "ragbench-source-input-v2",
        "dataset_id": dataset_id,
        "revision": revision,
        "phase": phase,
        "model_name": model_name,
        "samples": payload,
    }
    return "sha256:" + stable_hash(fingerprint, 64)


_QUERY_PROCESSING_IMPLEMENTATION_VERSION = "ragbench-query-transform-v4"


def _query_processing_runtime_identity(llm_model: str) -> dict[str, Any]:
    """Serializable identity for the generation runtime used by query transforms."""
    from ragbench import config as runtime_config

    return {
        "model": str(llm_model),
        "base_url": str(runtime_config.LLM_BASE_URL),
        "temperature": float(runtime_config.LLM_TEMPERATURE),
        "context_window": int(runtime_config.LLM_CONTEXT_WINDOW),
        "thinking": bool(runtime_config.LLM_THINKING),
        "request_timeout_s": float(runtime_config.LLM_TIMEOUT),
    }


def _query_processing_input_id(
    samples: Sequence[Any],
    benchmark_config: Any,
) -> str:
    """Versioned query-processing identity shared with downstream consumers."""
    source_input_id = _dataset_input_id(
        samples,
        dataset_id=benchmark_config.settings.dataset_id,
        revision=benchmark_config.settings.revision,
        phase="query_processing",
        model_name=benchmark_config.settings.llm,
    )
    return "sha256:" + stable_hash({
        "source_input_id": source_input_id,
        "implementation": _QUERY_PROCESSING_IMPLEMENTATION_VERSION,
        "llm_runtime": _query_processing_runtime_identity(
            benchmark_config.settings.llm
        ),
    }, 64)


def _phase_rows(benchmark_config: Any, phase: str,
                configuration_ids: Sequence[str] | None) -> list[dict[str, Any]]:
    all_rows = generate_phase_configs(benchmark_config, phase)
    selected = set(configuration_ids or [])
    known = {str(row["configuration_id"]) for row in all_rows}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown {phase} configuration IDs: {sorted(unknown)}")
    rows = [
        row for row in all_rows
        if row.get("runnable") and (not selected or row["configuration_id"] in selected)
    ]
    if not rows:
        raise ValueError(f"No runnable configurations selected for {phase}.")
    return rows


def _artifact_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    return stable_hash([row["configuration_id"] for row in rows], 64)


def _reusable(store: ExperimentStore, phase: str, names: Sequence[str],
              config_id: str, inputs: Sequence[str]) -> str | None:
    artifacts = [
        store.reusable_artifact(
            phase, name, configuration_id=config_id, input_artifact_ids=inputs
        )
        for name in names
    ]
    return artifacts[names.index("metrics")] if all(artifacts) else None


def _node_record(node: Any, configuration_id: str) -> dict[str, Any]:
    from ragbench.chunking.tokenizer import count_tokens

    metadata = dict(getattr(node, "metadata", {}) or {})
    text = node.get_content() if hasattr(node, "get_content") else str(node)
    return {
        "configuration_id": configuration_id,
        "chunk_id": str(metadata.get("chunk_id") or getattr(node, "node_id", "")),
        "task_id": str(metadata.get("task_id") or ""),
        "question_id": metadata.get("question_id"),
        "document_id": metadata.get("document_id"),
        "doc_idx": metadata.get("doc_idx"),
        "text": text,
        "start_offset": metadata.get("start_offset"),
        "end_offset": metadata.get("end_offset"),
        "token_count": count_tokens(text),
        "sentence_ids": list(metadata.get("sentence_ids") or []),
        "isGold": bool(metadata.get("isGold", False)),
        "isGoldByVariant": dict(metadata.get("isGoldByVariant") or {}),
        "goldOverlapByVariant": dict(metadata.get("goldOverlapByVariant") or {}),
        "document_hash": metadata.get("document_hash"),
        "metadata": metadata,
    }


def _gold_source_spans(sample: Any) -> dict[str, dict[int, list[tuple[int, int]]]]:
    """Resolve relevant sentence keys to exact source character spans per gold variant.

    The same source offsets are needed by snapshot persistence and chunk labeling.
    Keep the result on the in-memory sample so the run computes the mapping once.
    """
    cached = getattr(sample, "_ragbench_gold_source_spans_cache", None)
    if isinstance(cached, dict):
        return cached
    from ragbench.offsets import collapse_ws, locate_span, normalize_with_map, source_offsets

    documents = list(getattr(sample, "documents", None) or [])
    variants = list(
        getattr(sample, "gold_variants", None)
        or (getattr(sample, "metadata", None) or {}).get("gold_variants")
        or []
    )
    if not variants:
        variants = [{
            "annotating_model_name": "canonical",
            "relevant_sentence_ids": list(getattr(sample, "relevant_sentence_ids", None) or []),
            "documents_sentences": (
                getattr(sample, "original_data", {}) or {}
            ).get("documents_sentences", []),
            "source_record_ids": [getattr(sample, "sample_id", "")],
        }]
    result: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for variant_index, variant in enumerate(variants, start=1):
        variant = dict(variant or {})
        relevant = {
            str(value) for value in (
                variant.get("all_relevant_sentence_keys")
                or variant.get("relevant_sentence_ids")
                or []
            ) if value not in (None, "")
        }
        generation_model = generation_model_family(
            variant.get("generation_model_name")
            or variant.get("annotating_model_name")
        )
        source_ids = list(variant.get("source_record_ids") or [])
        variant_key = generation_model + (
            "|" + ",".join(str(value) for value in source_ids) if source_ids else ""
        )
        per_document: dict[int, list[tuple[int, int]]] = defaultdict(list)
        sentence_rows = variant.get("documents_sentences") or []
        for doc_idx, raw_sentences in enumerate(sentence_rows):
            if doc_idx >= len(documents):
                continue
            source_text = str(documents[doc_idx] or "")
            normalized_source, index_map = normalize_with_map(source_text)
            cursor = 0
            for sentence in raw_sentences or []:
                if not isinstance(sentence, (list, tuple)) or len(sentence) < 2:
                    continue
                sentence_id, sentence_text = sentence[0], sentence[1]
                if not isinstance(sentence_text, str) or not sentence_text.strip():
                    continue
                start_norm, end_norm, _mode = locate_span(
                    normalized_source, collapse_ws(sentence_text), cursor
                )
                start, end = source_offsets(index_map, start_norm, end_norm)
                if start_norm is not None:
                    cursor = start_norm + 1
                if str(sentence_id) in relevant and start is not None and end is not None:
                    per_document[doc_idx].append((int(start), int(end)))
        result[variant_key] = dict(per_document)
    try:
        setattr(sample, "_ragbench_gold_source_spans_cache", result)
    except (AttributeError, TypeError):
        pass
    return result


def _annotate_gold_overlap(nodes: Sequence[Any], samples: Sequence[Any], *, threshold: float = 0.05) -> dict[str, int]:
    """Attach variant-specific gold overlap labels using exact chunk/source offsets.

    isGold is an any-variant convenience flag only. Retrieval/evaluation continues
    to use the independent annotator gold variants; conflicting labels are never
    unioned into a single relevance target.
    """
    by_question: dict[int, list[Any]] = defaultdict(list)
    for node in nodes:
        metadata = dict(getattr(node, "metadata", {}) or {})
        question_id = metadata.get("question_id")
        try:
            qid = int(question_id)
        except (TypeError, ValueError):
            continue
        if 0 <= qid < len(samples):
            by_question[qid].append(node)

    labeled = 0
    total = 0
    for question_id, sample in enumerate(samples):
        spans_by_variant = _gold_source_spans(sample)
        for node in by_question.get(question_id, []):
            metadata = dict(getattr(node, "metadata", {}) or {})
            doc_idx = int(metadata.get("doc_idx", 0) or 0)
            start = metadata.get("start_offset")
            end = metadata.get("end_offset")
            try:
                start, end = int(start), int(end)
            except (TypeError, ValueError):
                start, end = None, None
            valid_offsets = start is not None and end is not None and end > start
            by_variant: dict[str, bool] = {}
            overlaps: dict[str, float] = {}
            for variant_key, per_document in spans_by_variant.items():
                # Score against the gold span. A chunk is positive for a gold
                # variant when it covers at least threshold of any relevant
                # sentence span, even when that span is a small part of a long chunk.
                ratios = []
                if valid_offsets:
                    for span_start, span_end in per_document.get(doc_idx, []):
                        span_length = span_end - span_start
                        if span_length <= 0:
                            continue
                        overlap = max(
                            0,
                            min(end, span_end) - max(start, span_start),
                        )
                        ratios.append(overlap / span_length)
                ratio = max(ratios, default=0.0)
                by_variant[variant_key] = ratio >= threshold
                overlaps[variant_key] = ratio
            metadata["isGoldByVariant"] = by_variant
            metadata["goldOverlapByVariant"] = overlaps
            metadata["isGold"] = any(by_variant.values())
            metadata["gold_overlap_threshold"] = threshold
            node.metadata = metadata
            total += 1
            labeled += int(metadata["isGold"])
    return {"chunks_labeled": total, "gold_chunks_any_variant": labeled}


def _chunk_documents_cached(
    documents: Sequence[Any],
    splitter: Any,
    *,
    strategy: str,
    params: Mapping[str, Any],
    cache_model_key: str,
) -> tuple[list[Any], dict[str, Any]]:
    """Chunk each unique document once and restore each task/document occurrence."""
    import ragbench.storage.chunk_cache as legacy_cache
    import ragbench.storage.content_cache as content_cache
    from ragbench.datasets.content_identity import content_hash
    from llama_index.core.schema import TextNode

    excluded_occurrence_keys = {
        "question_id", "doc_idx", "sample_id", "corpus_id", "num_source_docs",
        "document_id", "task_id", "contract_id", "question_template_id",
        "document_hash",
    }
    # Relevance labels and sentence mappings belong to a task/annotator, never
    # to the reusable document -> chunk cache. Recompute them after restoring
    # each document occurrence against its own question's annotations.
    task_annotation_keys = {
        "isGold", "isGoldByVariant", "goldOverlapByVariant",
        "gold_overlap_threshold", "sentence_ids",
        "gold_variants", "documents_sentences",
        "all_relevant_sentence_keys", "all_utilized_sentence_keys",
        "annotating_model_name",
    }
    cache_excluded_keys = excluded_occurrence_keys | task_annotation_keys
    groups: dict[str, dict[str, Any]] = {}
    for document in documents:
        source_text = document.get_content()
        document_hash = content_hash(source_text)
        group = groups.setdefault(
            document_hash,
            {"text": source_text, "document": document, "occurrences": []},
        )
        if group["text"] != source_text:
            raise ValueError(f"SHA-256 collision for document {document_hash}.")
        group["occurrences"].append(dict(document.metadata or {}))

    nodes: list[Any] = []
    active_splitter = (
        splitter if hasattr(splitter, "get_nodes_from_documents") else None
    )
    splitter_factory = splitter if active_splitter is None else None
    cache_hits = 0
    unique_documents_chunked = 0
    legacy_cache_hits = 0
    cache_paths: list[str] = []
    semantic_model = str(cache_model_key) if strategy == "semantic" else "none"
    target_chunk_size = params.get("chunk_size", params.get("max_chunk_size"))
    try:
        target_chunk_size = int(target_chunk_size) if target_chunk_size is not None else None
    except (TypeError, ValueError):
        target_chunk_size = None
    from ragbench.chunking.tokenizer import count_tokens

    for document_hash, group in groups.items():
        cached = content_cache.load_document_chunks(
            group["text"], strategy, dict(params), semantic_model
        )
        loaded_from_legacy_cache = False
        if cached is None:
            legacy = legacy_cache.carica(
                group["text"], strategy, dict(params), cache_model_key
            )
            if (
                legacy
                and isinstance(legacy.get("texts"), list)
                and isinstance(legacy.get("metadatas"), list)
                and len(legacy["texts"]) == len(legacy["metadatas"])
            ):
                cached = {
                    "texts": list(legacy["texts"]),
                    "metadatas": [dict(value or {}) for value in legacy["metadatas"]],
                }
                loaded_from_legacy_cache = True
        cached_texts = list((cached or {}).get("texts") or [])
        cached_metadata = (cached or {}).get("metadatas")
        cache_is_valid = (
            bool(cached_texts)
            and isinstance(cached_metadata, list)
            and len(cached_metadata) == len(cached_texts)
        )
        if cache_is_valid and target_chunk_size and target_chunk_size > 0:
            # Cache identities include configuration parameters, but older
            # cache generations did not encode splitter implementation version.
            # Reject pre-existing entries that violate today's hard size limit.
            cache_is_valid = all(
                count_tokens(str(value)) <= target_chunk_size
                for value in cached_texts
            )
        if cache_is_valid:
            chunk_texts = [str(value) for value in cached_texts]
            if loaded_from_legacy_cache:
                legacy_cache_hits += 1
            # Sanitize older cache entries as well as future ones: cache only
            # document/chunk-native metadata, not first-task provenance/gold.
            chunk_metadata = [
                {
                    key: value
                    for key, value in dict(metadata or {}).items()
                    if key not in cache_excluded_keys
                }
                for metadata in cached_metadata
            ]
            cache_hits += 1
        else:
            if active_splitter is None:
                if not callable(splitter_factory):
                    raise TypeError(
                        "splitter must expose get_nodes_from_documents or be a factory."
                    )
                active_splitter = splitter_factory()
                if not hasattr(active_splitter, "get_nodes_from_documents"):
                    raise TypeError("Splitter factory returned an invalid object.")
            split_nodes = list(
                active_splitter.get_nodes_from_documents(
                    [group["document"]], show_progress=False
                )
            )
            chunk_texts = [node.get_content() for node in split_nodes]
            chunk_metadata = [
                {
                    **{
                        key: value
                        for key, value in dict(node.metadata or {}).items()
                        if key not in cache_excluded_keys
                    },
                    "_source_start_char_idx": getattr(node, "start_char_idx", None),
                    "_source_end_char_idx": getattr(node, "end_char_idx", None),
                }
                for node in split_nodes
            ]
            if not chunk_texts:
                raise ValueError("A source document produced no chunks.")
            unique_documents_chunked += 1
        if target_chunk_size and target_chunk_size > 0:
            oversized = [
                count_tokens(str(value))
                for value in chunk_texts
                if count_tokens(str(value)) > target_chunk_size
            ]
            if oversized:
                raise ValueError(
                    f"{strategy} chunker emitted {len(oversized)} chunk(s) above "
                    f"the configured maximum of {target_chunk_size} tokens; "
                    f"largest={max(oversized)}."
                )
        cache_paths.append(content_cache.save_document_chunks(
            group["text"], strategy, dict(params), semantic_model,
            chunk_texts, chunk_metadata,
        ))

        for occurrence in group["occurrences"]:
            for chunk_text, base_metadata in zip(chunk_texts, chunk_metadata):
                clean_metadata = {
                    key: value
                    for key, value in base_metadata.items()
                    if key not in cache_excluded_keys
                }
                clean_occurrence = {
                    key: value
                    for key, value in occurrence.items()
                    if key not in task_annotation_keys
                }
                nodes.append(
                    TextNode(
                        text=chunk_text,
                        metadata={
                            **clean_metadata,
                            **clean_occurrence,
                            "document_hash": document_hash,
                        },
                    )
                )

    return nodes, {
        "unique_source_documents": len(groups),
        "unique_source_documents_chunked": unique_documents_chunked,
        "unique_source_documents_cache_hits": cache_hits,
        "legacy_document_cache_hits_migrated": legacy_cache_hits,
        "content_cache_entries": len(cache_paths),
        # The splitter is lazily instantiated, so all-cache-hit invocations
        # legitimately report zero internal semantic embedding work.
        "semantic_internal_embedding_s": float(
            getattr(active_splitter, "embedding_inference_time_s", 0.0) or 0.0
        ),
        "semantic_internal_embedding_batch_calls": int(
            getattr(active_splitter, "embedding_batch_calls", 0) or 0
        ),
        "semantic_internal_embeddings_created": int(
            getattr(active_splitter, "embeddings_created", 0) or 0
        ),
    }


def _embedding_resource_snapshot() -> dict[str, Any]:
    """Best-effort process/accelerator memory sample; unavailable stays None."""
    snapshot: dict[str, Any] = {
        "process_rss_bytes": None,
        "process_vms_bytes": None,
        "cuda_available": False,
        "cuda_memory_allocated_bytes": None,
        "cuda_memory_reserved_bytes": None,
        "cuda_device_name": None,
    }
    try:
        import os
        import psutil

        memory = psutil.Process(os.getpid()).memory_info()
        snapshot["process_rss_bytes"] = int(memory.rss)
        snapshot["process_vms_bytes"] = int(memory.vms)
    except (ImportError, OSError, AttributeError):
        pass
    try:
        import torch

        if torch.cuda.is_available():
            snapshot["cuda_available"] = True
            snapshot["cuda_memory_allocated_bytes"] = int(torch.cuda.memory_allocated())
            snapshot["cuda_memory_reserved_bytes"] = int(torch.cuda.memory_reserved())
            snapshot["cuda_device_name"] = str(torch.cuda.get_device_name())
    except (ImportError, RuntimeError, AttributeError):
        pass
    return snapshot


def _inspect_embedding_model(
    model: Any,
    model_name: str,
    texts: Sequence[str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Read model/tokenizer metadata only from the loaded model object."""
    inner = getattr(model, "_model", None)
    first_module = None
    get_first_module = getattr(inner, "_first_module", None)
    if callable(get_first_module):
        try:
            first_module = get_first_module()
        except Exception:
            first_module = None

    auto_model = (
        getattr(first_module, "auto_model", None)
        or getattr(inner, "auto_model", None)
    )
    model_config = (
        getattr(auto_model, "config", None)
        or getattr(inner, "config", None)
        or getattr(model, "config", None)
    )
    tokenizer = (
        getattr(model, "_tokenizer", None)
        or getattr(model, "tokenizer", None)
        or getattr(inner, "tokenizer", None)
        or getattr(first_module, "tokenizer", None)
    )
    tokenizer_kwargs = getattr(tokenizer, "init_kwargs", {}) if tokenizer is not None else {}
    revision = (
        getattr(model_config, "_commit_hash", None)
        or getattr(model_config, "commit_hash", None)
        or (tokenizer_kwargs.get("_commit_hash") if isinstance(tokenizer_kwargs, Mapping) else None)
    )
    model_identifier = (
        getattr(model_config, "_name_or_path", None)
        or getattr(tokenizer, "name_or_path", None)
        or model_name
    )
    max_length = (
        getattr(model, "max_length", None)
        or getattr(inner, "max_seq_length", None)
        or getattr(tokenizer, "model_max_length", None)
    )
    try:
        max_length = int(max_length) if max_length is not None else None
        if max_length is not None and not 1 <= max_length <= 1_000_000:
            max_length = None
    except (TypeError, ValueError, OverflowError):
        max_length = None

    token_details: dict[str, dict[str, Any]] = {}
    if tokenizer is not None and max_length is not None:
        for text_value in texts:
            try:
                encode = getattr(tokenizer, "encode", None)
                if callable(encode):
                    token_ids = encode(str(text_value), add_special_tokens=True)
                else:
                    encoded = tokenizer(
                        str(text_value), add_special_tokens=True, truncation=False
                    )
                    token_ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else None
                if token_ids is not None and len(token_ids) > 0 and isinstance(token_ids[0], list):
                    token_ids = token_ids[0]
                count = len(token_ids) if token_ids is not None else None
                token_details[str(text_value)] = {
                    "input_tokens": count,
                    "would_truncate": bool(count is not None and count > max_length),
                    "truncation_status": "estimated_from_loaded_tokenizer",
                }
            except Exception:
                token_details[str(text_value)] = {
                    "input_tokens": None,
                    "would_truncate": None,
                    "truncation_status": "tokenizer_count_failed",
                }
    else:
        status = "tokenizer_unavailable" if tokenizer is None else "max_input_length_unavailable"
        for text_value in texts:
            token_details[str(text_value)] = {
                "input_tokens": None,
                "would_truncate": None,
                "truncation_status": status,
            }

    device = "unknown"
    try:
        device = str(
            getattr(model, "device", None)
            or getattr(inner, "device", None)
            or "unknown"
        )
    except Exception:
        pass
    diagnostics = {
        "embedding_model": str(model_name),
        "model_identifier": str(model_identifier),
        "model_revision": str(revision) if revision else None,
        "model_revision_status": "resolved" if revision else "not_exposed_by_loaded_model",
        "device": device,
        "tokenizer_available": tokenizer is not None,
        "max_input_tokens": max_length,
        "truncation_diagnostic_status": (
            "estimated_from_loaded_tokenizer"
            if tokenizer is not None and max_length is not None
            else "unavailable"
        ),
    }
    return diagnostics, token_details


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float | None:
    if not left or not right or len(left) != len(right):
        return None
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return None
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    return dot / (left_norm * right_norm)


def _numeric_mean(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = {
        key for row in rows for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    return {
        key: mean(float(row[key]) for row in rows if isinstance(row.get(key), (int, float))
                  and not isinstance(row.get(key), bool)
                  and math.isfinite(float(row[key])))
        for key in sorted(keys)
        if any(isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
               and math.isfinite(float(row[key])) for row in rows)
    }


def _write_phase(store: ExperimentStore, phase: str,
                 rows: Sequence[Mapping[str, Any]],
                 input_artifact_ids: Sequence[str],
                 artifacts: Mapping[str, Sequence[Mapping[str, Any]]],
                 metrics: Sequence[Mapping[str, Any]],
                 summary: Mapping[str, Any]) -> str:
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_ids = {}
    for name, records in artifacts.items():
        artifact_ids[name] = store.write_parquet(
            phase, name, records,
            configuration_id=config_fingerprint,
            input_artifact_ids=input_artifact_ids,
        )
    metrics_id = store.write_parquet(
        phase, "metrics", metrics,
        configuration_id=config_fingerprint,
        input_artifact_ids=input_artifact_ids,
    )
    from .lineage import record_phase_configuration_nodes
    with store.batch_metadata_writes():
        record_phase_configuration_nodes(
            store, phase=phase, rows=rows,
            input_artifact_ids=input_artifact_ids,
            artifact_records=artifacts, metrics_records=metrics,
        )
    store.write_summary(
        phase,
        {
            **dict(summary),
            "phase": phase,
            "configuration_ids": [str(row["configuration_id"]) for row in rows],
            "input_artifact_ids": list(input_artifact_ids),
            "artifact_ids": artifact_ids,
            "metrics_artifact_id": metrics_id,
        },
    )
    store.update_phase_progress(
        phase, status="completed", total_configurations=len(rows),
        completed_configuration_ids=[str(row["configuration_id"]) for row in rows],
    )
    store.clear_checkpoints(phase)
    return metrics_id


def run_chunking_phase(
    samples: Sequence[Any], *, benchmark_config: Any,
    configuration_ids: Sequence[str] | None = None,
    store: ExperimentStore, input_artifact_id: str | None = None,
    resume: bool = False,
    include_ineligible: bool = False,
) -> dict[str, Any]:
    """Chunk source documents and evaluate chunk-native metrics only.

    When include_ineligible is enabled, configurations below the preferred
    20-chunk pool threshold are still persisted and can enter a grid search as
    long as every task produced at least one chunk. The threshold remains a
    diagnostic, not a reason to discard a candidate.
    """
    from ragbench.chunking import crea_splitter
    from ragbench.evaluation.validation import GroundTruthAlignmentEngine
    from ragbench.integrations.llamaindex.indexing import _annota_provenienza
    import ragbench.config as runtime
    from ragbench.integrations.llamaindex.models import get_embed_model

    samples = list(samples)
    rows = _phase_rows(benchmark_config, "chunking", configuration_ids)
    store.update_phase_progress("chunking", status="running", total_configurations=len(rows), completed_configuration_ids=[])
    input_id = input_artifact_id or _dataset_input_id(
        samples,
        dataset_id=benchmark_config.settings.dataset_id,
        revision=benchmark_config.settings.revision,
        phase="chunking",
        model_name=benchmark_config.settings.embedding_model,
    )
    base_config_fingerprint = _artifact_fingerprint(rows)
    config_fingerprint = (
        stable_hash({
            "configurations": base_config_fingerprint,
            "include_ineligible_chunkers": True,
        }, 64)
        if include_ineligible else base_config_fingerprint
    )
    artifact_names = ("eligibility", "chunks", "configuration_summary", "corpus_metrics", "metrics")
    if resume:
        reusable = _reusable(store, "chunking", artifact_names, config_fingerprint, [input_id])
        if reusable:
            from .lineage import record_phase_configuration_nodes
            record_phase_configuration_nodes(
                store,
                phase="chunking",
                rows=rows,
                input_artifact_ids=[input_id],
                artifact_records={
                    name: store.read_parquet("chunking", name)
                    for name in ("eligibility", "chunks", "configuration_summary", "corpus_metrics")
                },
                metrics_records=store.read_parquet("chunking", "metrics"),
            )
            store.update_phase_progress(
                "chunking", status="completed", total_configurations=len(rows),
                completed_configuration_ids=[str(item["configuration_id"]) for item in rows],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "chunking",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    documents = costruisci_documenti(samples)
    if not documents:
        raise ValueError("The selected cohort contains no source documents.")
    engine = GroundTruthAlignmentEngine(samples)
    semantic_model = None

    all_chunks: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    eligibility: list[dict[str, Any]] = []
    configuration_summaries: list[dict[str, Any]] = []
    all_corpus_metrics: list[dict[str, Any]] = []
    min_chunks = int(benchmark_config.settings.minimum_chunks_per_question)

    from .lineage import record_configuration_node, start_configuration_node

    for row in rows:
        configuration_id = str(row["configuration_id"])
        per_config_names = {
            "eligibility": f"eligibility_{configuration_id}",
            # A separate artifact name prevents resume from reusing a legacy
            # empty chunks_<id> artifact created when this candidate was skipped.
            "chunks": (
                f"chunks_grid_{configuration_id}"
                if include_ineligible else f"chunks_{configuration_id}"
            ),
            "configuration_summary": f"summary_{configuration_id}",
            "corpus_metrics": f"corpus_metrics_{configuration_id}",
            "metrics": f"metrics_{configuration_id}",
        }
        if resume:
            cached_ids = {
                name: store.reusable_artifact(
                    "chunking",
                    artifact_name,
                    configuration_id=configuration_id,
                    input_artifact_ids=[input_id],
                )
                for name, artifact_name in per_config_names.items()
            }
            if all(cached_ids.values()):
                eligibility.extend(store.read_parquet("chunking", per_config_names["eligibility"]))
                all_chunks.extend(store.read_parquet("chunking", per_config_names["chunks"]))
                configuration_summaries.extend(
                    store.read_parquet("chunking", per_config_names["configuration_summary"])
                )
                all_corpus_metrics.extend(
                    store.read_parquet("chunking", per_config_names["corpus_metrics"])
                )
                all_metrics.extend(store.read_parquet("chunking", per_config_names["metrics"]))
                store.update_phase_progress(
                    "chunking", status="running", total_configurations=len(rows),
                    completed_configuration_ids=[str(item["configuration_id"]) for item in eligibility],
                )
                continue

        start_configuration_node(
            store,
            phase="chunking",
            row=row,
            input_artifact_ids=[input_id],
        )
        strategy = str(row["strategy"])
        params = dict(row["configuration"])
        def build_splitter():
            nonlocal semantic_model
            if strategy == "semantic" and semantic_model is None:
                model_name = str(benchmark_config.settings.embedding_model)
                if model_name == runtime.EMBED_MODEL:
                    semantic_model = get_embed_model()
                else:
                    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
                    semantic_model = HuggingFaceEmbedding(model_name=model_name)
            return crea_splitter(
                strategy,
                embed_model=semantic_model if strategy == "semantic" else None,
                **params,
            )

        config_started = time.perf_counter()
        nodes, chunk_cache_stats = _chunk_documents_cached(
            documents,
            build_splitter,
            strategy=strategy,
            params=params,
            cache_model_key=str(benchmark_config.settings.embedding_model),
        )
        if not nodes:
            raise ValueError(f"Chunker {row['configuration_id']} produced no chunks.")
        nodes = assegna_chunk_ids(nodes)
        for node in nodes:
            metadata = dict(getattr(node, "metadata", {}) or {})
            metadata["chunker"] = strategy
            metadata["chunker_type"] = strategy
            metadata["chunker_params"] = params
            node.metadata = metadata
        alignment_engine, _ = _annota_provenienza(
            nodes, strategy, params, samples
        )
        gold_overlap_stats = _annotate_gold_overlap(nodes, samples, threshold=0.05)
        by_question: dict[int, list[Any]] = defaultdict(list)
        for node in nodes:
            question_id = int((getattr(node, "metadata", {}) or {}).get("question_id", -1))
            if 0 <= question_id < len(samples):
                by_question[question_id].append(node)

        task_rows: list[dict[str, Any]] = []
        task_chunk_counts: list[int] = []
        for question_id, sample in enumerate(samples):
            task_started = time.perf_counter()
            task = _task_id(sample)
            task_nodes = by_question.get(question_id, [])
            task_chunk_counts.append(len(task_nodes))
            variants = list(
                getattr(sample, "gold_variants", None)
                or (getattr(sample, "metadata", None) or {}).get("gold_variants")
                or []
            )
            variant_metrics: dict[str, Any] = {}
            computed: list[dict[str, Any]] = []
            task_documents = list(getattr(sample, "documents", None) or [])
            target_chunk_size = params.get("chunk_size", params.get("max_chunk_size"))
            if variants:
                first_alignment = alignment_engine.align_index(
                    question_id, task_nodes, gold_variant=variants[0]
                )
                common_metrics, exact_ranges = calcola_metriche_chunking_comune(
                    task_documents,
                    task_nodes,
                    target_chunk_size=target_chunk_size,
                    expected_task_id=task,
                    alignment=first_alignment,
                )
                for variant_index, variant in enumerate(variants, start=1):
                    alignment = (
                        first_alignment
                        if variant_index == 1
                        else alignment_engine.align_index(
                            question_id, task_nodes, gold_variant=variant
                        )
                    )
                    gold_metrics = calcola_metriche_chunking_gold(
                        task_documents, task_nodes, alignment, exact_ranges
                    )
                    metric = {**common_metrics, "gold": gold_metrics}
                    generation_model = generation_model_family(
                        variant.get("generation_model_name")
                        or variant.get("annotating_model_name")
                    )
                    key = generation_model or f"variant_{variant_index}"
                    if key in variant_metrics:
                        key = f"{key}#{variant_index}"
                    # Shared chunk structure is persisted once in
                    # the task-level block; keep only the gold-specific
                    # metrics in each annotator payload.
                    variant_metrics[key] = {"gold": gold_metrics}
                    computed.append(metric)
            else:
                alignment = alignment_engine.align_index(question_id, task_nodes)
                common_metrics, exact_ranges = calcola_metriche_chunking_comune(
                    task_documents,
                    task_nodes,
                    target_chunk_size=target_chunk_size,
                    expected_task_id=task,
                    alignment=alignment,
                )
                gold_metrics = calcola_metriche_chunking_gold(
                    task_documents, task_nodes, alignment, exact_ranges
                )
                metric = {**common_metrics, "gold": gold_metrics}
                variant_metrics["canonical"] = metric
                computed.append(metric)

            base = dict(computed[0]) if computed else {}
            if len(computed) > 1:
                # The shared chunking computation has one output, but there is
                # no canonical gold when annotators disagree. Keep the
                # gold-dependent results exclusively under by_annotator.
                base["gold"] = {
                    "evaluable": False,
                    "reason": "multiple_gold_variants_require_annotator_specific_metrics",
                    "n_gold_variants": len(computed),
                }
            elif computed:
                base["gold"] = dict(computed[0].get("gold") or {})
            else:
                base["gold"] = {"evaluable": False, "reason": "no_gold_variants"}
            n_chunks = len(task_nodes)
            elapsed = time.perf_counter() - task_started
            metric_record = make_result_record(
                experiment_id=store.experiment_id,
                example_id=task,
                phase="chunking",
                strategy=strategy,
                configuration_id=str(row["configuration_id"]),
                configuration=params,
                input_artifact_id=input_id,
                output_artifact_id="sha256:" + stable_hash(
                    {"phase": "chunking", "config": row["configuration_id"],
                     "task": task, "metrics": base}, 64
                ),
                metrics={"chunking": base, "chunking_metrics": base,
                         "by_annotator": variant_metrics, "n_chunks": n_chunks,
                         "annotation_variant_count": len(variants)},
                execution_time=elapsed,
                model_name=(benchmark_config.settings.embedding_model
                            if strategy == "semantic" else None),
                model_version="configured" if strategy == "semantic" else None,
                status="completed",
            )
            task_rows.append(metric_record)

        from ragbench.datasets.content_identity import content_hash, identity_hash
        config_corpus_metrics: list[dict[str, Any]] = []
        for question_id, sample in enumerate(samples):
            source_documents = [
                str(value or "") for value in (getattr(sample, "documents", None) or [])
            ]
            document_hashes = [content_hash(value) for value in source_documents]
            task_nodes = by_question.get(question_id, [])
            chunk_texts = [str(node.get_content() or "") for node in task_nodes]
            gold_counts: dict[str, int] = defaultdict(int)
            for node in task_nodes:
                for variant_key, is_gold in dict(
                    (getattr(node, "metadata", {}) or {}).get("isGoldByVariant") or {}
                ).items():
                    gold_counts[str(variant_key)] += int(bool(is_gold))
            source_characters = sum(len(value) for value in source_documents)
            chunk_characters = sum(len(value) for value in chunk_texts)
            config_corpus_metrics.append({
                "configuration_id": configuration_id,
                "task_id": _task_id(sample),
                "question_id": question_id,
                "corpus_hash": identity_hash({
                    "ordered_document_hashes": document_hashes,
                }),
                "document_hashes": document_hashes,
                "source_document_count": len(source_documents),
                "unique_source_document_count": len(set(document_hashes)),
                "source_character_count": source_characters,
                "source_utf8_byte_count": sum(
                    len(value.encode("utf-8")) for value in source_documents
                ),
                "source_word_count": sum(len(value.split()) for value in source_documents),
                "chunk_count": len(chunk_texts),
                "unique_chunk_count": len(set(chunk_texts)),
                "chunk_character_count": chunk_characters,
                "mean_chunk_character_count": (
                    chunk_characters / len(chunk_texts) if chunk_texts else None
                ),
                "gold_chunk_count_any_variant": sum(
                    bool((getattr(node, "metadata", {}) or {}).get("isGold"))
                    for node in task_nodes
                ),
                "gold_chunk_count_by_variant": dict(gold_counts),
                "gold_overlap_threshold": 0.05,
            })

        configuration_elapsed = time.perf_counter() - config_started
        has_chunks_for_every_task = (
            len(task_chunk_counts) == len(samples)
            and all(count > 0 for count in task_chunk_counts)
        )
        eligible_config = (
            has_chunks_for_every_task
            and all(count >= min_chunks for count in task_chunk_counts)
        )
        runnable_for_downstream = (
            has_chunks_for_every_task
            and (eligible_config or include_ineligible)
        )
        minimum_observed = min(task_chunk_counts) if task_chunk_counts else 0
        under_minimum_tasks = [
            {
                "task_id": _task_id(sample),
                "question_index": question_index,
                "n_chunks": task_chunk_counts[question_index],
                "required_minimum": min_chunks,
            }
            for question_index, sample in enumerate(samples)
            if task_chunk_counts[question_index] < min_chunks
        ]
        eligibility_reason = (
            None if eligible_config else
            f"minimum_chunks_per_question_not_met: observed minimum "
            f"{minimum_observed}, required {min_chunks}"
        )
        eligibility.append({
            "configuration_id": row["configuration_id"],
            "strategy": strategy,
            "eligible": eligible_config,
            "execution_eligible": has_chunks_for_every_task,
            "minimum_chunks_per_question": minimum_observed,
            "chunk_counts_by_question": task_chunk_counts,
            "under_minimum_tasks": under_minimum_tasks,
            "under_minimum_task_count": len(under_minimum_tasks),
            "required_minimum": min_chunks,
            "reason": eligibility_reason,
        })
        config_chunk_records = (
            [_node_record(node, configuration_id) for node in nodes]
            if runnable_for_downstream else []
        )
        for record in task_rows:
            record["metrics"]["chunking_eligibility"] = {
                "eligible": eligible_config,
                "execution_eligible": has_chunks_for_every_task,
                "minimum_chunks_per_question": minimum_observed,
                "required_minimum": min_chunks,
                "included_below_threshold_for_grid_search": bool(
                    include_ineligible and runnable_for_downstream and not eligible_config
                ),
                "reason": eligibility_reason,
            }
            record["status"] = (
                "completed" if runnable_for_downstream else "skipped"
            )

        metric_sections = [record["metrics"]["chunking"] for record in task_rows]
        gold_sections = [section.get("gold") or {} for section in metric_sections]
        config_summary = {
            "configuration_id": row["configuration_id"],
            "strategy": strategy,
            "eligible": eligible_config,
            "execution_eligible": has_chunks_for_every_task,
            "included_below_threshold_for_grid_search": bool(
                include_ineligible and runnable_for_downstream and not eligible_config
            ),
            "tasks": len(task_rows),
            "total_chunks": sum(task_chunk_counts),
            **chunk_cache_stats,
            **gold_overlap_stats,
            "gold_overlap_threshold": 0.05,
            "corpora": len(config_corpus_metrics),
            "total_source_characters": sum(
                int(item["source_character_count"]) for item in config_corpus_metrics
            ),
            "total_corpus_chunks": sum(
                int(item["chunk_count"]) for item in config_corpus_metrics
            ),
            "mean_chunks_per_task": (
                mean(task_chunk_counts) if task_chunk_counts else None
            ),
            "mean_gold_span_coverage": (
                mean(float(value["gold_span_coverage"]) for value in gold_sections
                     if isinstance(value.get("gold_span_coverage"), (int, float)))
                if any(isinstance(value.get("gold_span_coverage"), (int, float))
                       for value in gold_sections) else None
            ),
            "mean_gold_span_integrity_single_chunk": (
                mean(float(value["gold_span_integrity_single_chunk"])
                     for value in gold_sections
                     if isinstance(value.get("gold_span_integrity_single_chunk"), (int, float)))
                if any(isinstance(value.get("gold_span_integrity_single_chunk"), (int, float))
                       for value in gold_sections) else None
            ),
            "chunking_elapsed_s": configuration_elapsed,
            "semantic_internal_embedding_s": chunk_cache_stats[
                "semantic_internal_embedding_s"
            ],
            "semantic_internal_embedding_batch_calls": chunk_cache_stats[
                "semantic_internal_embedding_batch_calls"
            ],
            "semantic_internal_embeddings_created": chunk_cache_stats[
                "semantic_internal_embeddings_created"
            ],
        }
        # Persist every configuration independently before phase aggregation.
        # A resumed run can skip finished chunkers without recomputing them.
        per_config_artifact_ids = [
            store.write_parquet(
                "chunking", per_config_names["eligibility"], [eligibility[-1]],
                configuration_id=configuration_id, input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "chunking", per_config_names["chunks"], config_chunk_records,
                configuration_id=configuration_id, input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "chunking", per_config_names["configuration_summary"], [config_summary],
                configuration_id=configuration_id, input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "chunking", per_config_names["corpus_metrics"], config_corpus_metrics,
                configuration_id=configuration_id, input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "chunking", per_config_names["metrics"], task_rows,
                configuration_id=configuration_id, input_artifact_ids=[input_id],
            ),
        ]
        from .technique_summary import persist_technique_summary
        _technique_summary, technique_summary_id = persist_technique_summary(
            store,
            "chunking",
            row,
            task_rows,
            input_artifact_ids=[input_id],
        )
        per_config_artifact_ids.append(technique_summary_id)
        record_configuration_node(
            store,
            phase="chunking",
            configuration_id=configuration_id,
            configuration=params,
            input_artifact_ids=[input_id],
            output_artifact_ids=per_config_artifact_ids,
            metrics_artifact_id=per_config_artifact_ids[-1],
            status="completed" if runnable_for_downstream else "skipped",
            skip_reason=None if runnable_for_downstream else eligibility_reason,
        )
        store.update_phase_progress(
            "chunking", status="running", total_configurations=len(rows),
            completed_configuration_ids=[str(item["configuration_id"]) for item in eligibility],
        )
        all_chunks.extend(config_chunk_records)
        all_metrics.extend(task_rows)
        all_corpus_metrics.extend(config_corpus_metrics)
        configuration_summaries.append(config_summary)

    metrics_id = _write_phase(
        store, "chunking", rows, [input_id],
        {
            "eligibility": eligibility,
            "chunks": all_chunks,
            "configuration_summary": configuration_summaries,
            "corpus_metrics": all_corpus_metrics,
        },
        all_metrics,
        {
            "tasks": len(samples),
            "eligible_configurations": sum(bool(item["eligible"]) for item in eligibility),
            "ineligible_configurations": sum(not bool(item["eligible"]) for item in eligibility),
            "execution_eligible_configurations": sum(
                bool(item.get("execution_eligible"))
                for item in eligibility
            ),
            "grid_search_includes_below_minimum": bool(include_ineligible),
            "metrics_scope": "chunking_only_no_embedding_index_retrieval_reranking_or_generation",
            "gold_policy": "annotator_variants_evaluated_independently_no_union",
        },
    )
    return {
        "experiment_id": store.experiment_id, "phase": "chunking",
        "results": [], "artifact_id": metrics_id, "directory": str(store.root),
        "eligible_configurations": [x["configuration_id"] for x in eligibility if x["eligible"]],
        "execution_eligible_configurations": [
            x["configuration_id"]
            for x in eligibility
            if x.get("execution_eligible")
        ],
        "included_below_threshold_configurations": [
            x["configuration_id"]
            for x in eligibility
            if include_ineligible and x.get("execution_eligible") and not x["eligible"]
        ],
    }


def run_embedding_phase(
    samples: Sequence[Any], chunk_records: Sequence[Mapping[str, Any]], *,
    benchmark_config: Any, configuration_ids: Sequence[str] | None,
    store: ExperimentStore, input_artifact_id: str, resume: bool = False,
) -> dict[str, Any]:
    """Embed the selected persisted chunks with the single configured model."""
    from ragbench.integrations.llamaindex.models import get_embed_model
    import ragbench.config as runtime
    import ragbench.storage.chunk_cache as chunk_cache
    import ragbench.storage.content_cache as content_cache
    from ragbench.datasets.content_identity import content_hash

    samples = list(samples)
    chunks = [dict(row) for row in chunk_records]
    if not chunks:
        raise ValueError("Embedding requires persisted chunk records from chunking.")
    rows = _phase_rows(benchmark_config, "embedding", configuration_ids)
    if len(rows) != 1:
        raise ValueError("The embedding phase is intentionally fixed to one model.")
    row = rows[0]
    store.update_phase_progress(
        "embedding", status="running", total_configurations=1,
        completed_configuration_ids=[],
    )
    input_ids = [str(input_artifact_id)]
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_names = ("vectors", "query_vectors", "configuration_summary", "batches", "metrics")
    if resume:
        reusable = _reusable(store, "embedding", artifact_names, config_fingerprint, input_ids)
        legacy_reusable = _reusable(
            store,
            "embedding",
            ("vectors", "configuration_summary", "metrics"),
            config_fingerprint,
            input_ids,
        )
        if legacy_reusable and not reusable:
            from .lineage import record_phase_configuration_nodes
            record_phase_configuration_nodes(
                store,
                phase="embedding",
                rows=rows,
                input_artifact_ids=input_ids,
                artifact_records={
                    name: store.read_parquet("embedding", name)
                    for name in ("vectors", "configuration_summary")
                },
                metrics_records=store.read_parquet("embedding", "metrics"),
            )
            store.update_phase_progress(
                "embedding", status="completed", total_configurations=1,
                completed_configuration_ids=[str(row["configuration_id"])],
            )
            return {
                "experiment_id": store.experiment_id,
                "phase": "embedding",
                "results": [],
                "artifact_id": legacy_reusable,
                "directory": str(store.root),
                "resumed": True,
                "observability_status": "legacy_artifact_missing_batch_and_query_gold_diagnostics",
            }
        if reusable:
            from .lineage import record_phase_configuration_nodes
            record_phase_configuration_nodes(
                store,
                phase="embedding",
                rows=rows,
                input_artifact_ids=input_ids,
                artifact_records={
                    name: store.read_parquet("embedding", name)
                    for name in ("vectors", "query_vectors", "configuration_summary", "batches")
                },
                metrics_records=store.read_parquet("embedding", "metrics"),
            )
            store.update_phase_progress(
                "embedding", status="completed", total_configurations=1,
                completed_configuration_ids=[str(row["configuration_id"])],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "embedding",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    from .lineage import start_configuration_node

    start_configuration_node(
        store,
        phase="embedding",
        row=row,
        input_artifact_ids=input_ids,
    )
    model_name = str(row["configuration"]["model"])
    unique_texts = sorted({
        str(item.get("text") or "")
        for item in chunks
        if str(item.get("text") or "").strip()
    })
    if not unique_texts:
        raise ValueError("The selected chunk artifact contains no non-empty text.")

    saved_vectors_id = (
        store.reusable_artifact(
            "embedding", "vectors",
            configuration_id=config_fingerprint,
            input_artifact_ids=input_ids,
        )
        if resume else None
    )
    saved_summary_id = (
        store.reusable_artifact(
            "embedding", "configuration_summary",
            configuration_id=config_fingerprint,
            input_artifact_ids=input_ids,
        )
        if resume else None
    )
    saved_summary_rows = (
        store.read_parquet("embedding", "configuration_summary")
        if saved_summary_id else []
    )
    saved_summary = saved_summary_rows[0] if saved_summary_rows else {}
    saved_query_vectors_id = (
        store.reusable_artifact(
            "embedding", "query_vectors",
            configuration_id=config_fingerprint,
            input_artifact_ids=input_ids,
        )
        if resume else None
    )
    if (
        resume
        and saved_vectors_id
        and saved_summary_id
        and not store.metadata.get("stages", {}).get("embedding/batches")
    ):
        raise ValueError(
            "A partial legacy embedding artifact set has no batch diagnostics. "
            "Resume it in a new experiment ID to avoid overwriting immutable artifacts."
        )

    model = None

    def load_embedding_model():
        nonlocal model
        if model is None:
            if model_name == runtime.EMBED_MODEL:
                model = get_embed_model()
            else:
                from llama_index.embeddings.huggingface import HuggingFaceEmbedding
                model = HuggingFaceEmbedding(model_name=model_name)
        return model

    cache_hits = 0
    document_cache_hits = 0
    query_cache_hits = 0
    missing: list[str] = []
    batch_records: list[dict[str, Any]] = []
    model_diagnostics: dict[str, Any] = {}
    token_diagnostics_by_text: dict[str, dict[str, Any]] = {}
    embedding_config_hash: str | None = None
    if saved_vectors_id:
        vector_records = store.read_parquet("embedding", "vectors")
        expected_ids = {str(item.get("chunk_id") or "") for item in chunks}
        actual_ids = [str(item.get("chunk_id") or "") for item in vector_records]
        if set(actual_ids) != expected_ids or len(actual_ids) != len(set(actual_ids)):
            raise ValueError(
                "Persisted embedding vectors do not match the selected chunk artifact."
            )
        if any(str(item.get("embedding_model") or "") != model_name for item in vector_records):
            raise ValueError("Persisted vectors use a different embedding model.")
        chunks_by_id = {str(item.get("chunk_id") or ""): item for item in chunks}
        for vector_record in vector_records:
            chunk = chunks_by_id.get(str(vector_record.get("chunk_id") or ""))
            if chunk is None:
                continue
            token_diagnostics_by_text[str(chunk.get("text") or "")] = {
                "input_tokens": vector_record.get("input_token_count"),
                "would_truncate": vector_record.get("would_truncate"),
                "truncation_status": vector_record.get("truncation_status")
                    or "not_recorded_in_cached_artifact",
            }
        embedding_elapsed = float(saved_summary.get("embedding_elapsed_s") or 0.0)
        cache_hits = int(saved_summary.get("cache_hits") or len(unique_texts))
        model_diagnostics = {
            "embedding_model": model_name,
            "model_identifier": saved_summary.get("model_identifier", model_name),
            "model_revision": saved_summary.get("model_revision"),
            "model_revision_status": saved_summary.get(
                "model_revision_status", "not_recorded_in_cached_artifact"
            ),
            "device": saved_summary.get("device", "not_recorded"),
            "tokenizer_available": saved_summary.get("tokenizer_available"),
            "max_input_tokens": saved_summary.get("max_input_tokens"),
            "truncation_diagnostic_status": saved_summary.get(
                "truncation_diagnostic_status", "not_recorded_in_cached_artifact"
            ),
        }
        embedding_config_hash = str(saved_summary.get("embedding_config_hash") or "")
        batches_stage = store.metadata.get("stages", {}).get("embedding/batches")
        if isinstance(batches_stage, Mapping) and batches_stage.get("status") == "completed":
            batch_records = store.read_parquet("embedding", "batches")
    else:
        vectors_by_text: dict[str, list[float]] = {}
        # Load complete document-specific vector caches first, then fall back
        # to the cross-document chunk-text/model cache.
        chunks_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in chunks:
            metadata = dict(chunk.get("metadata") or {})
            document_hash = str(
                chunk.get("document_hash") or metadata.get("document_hash") or ""
            )
            if document_hash:
                chunks_by_document[document_hash].append(chunk)
        for document_hash, document_chunks in chunks_by_document.items():
            first_metadata = dict(document_chunks[0].get("metadata") or {})
            document_embeddings = content_cache.load_document_embeddings(
                document_hash,
                str(first_metadata.get("chunker") or ""),
                dict(first_metadata.get("chunker_params") or {}),
                model_name,
            )
            if not document_embeddings:
                continue
            cached_entries = {
                str(entry.get("text") or ""): [float(value) for value in entry.get("vector") or []]
                for entry in (document_embeddings.get("entries") or [])
                if entry.get("text") and entry.get("vector")
            }
            expected_document_texts = {
                str(chunk.get("text") or "") for chunk in document_chunks
                if str(chunk.get("text") or "").strip()
            }
            if not expected_document_texts.issubset(cached_entries):
                continue
            for text_value in expected_document_texts:
                vectors_by_text.setdefault(text_value, cached_entries[text_value])
            document_cache_hits += 1

        for text_value in unique_texts:
            if text_value in vectors_by_text:
                cache_hits += 1
                continue
            cached = chunk_cache.carica_embedding(text_value, model_name)
            if cached is None:
                missing.append(text_value)
            else:
                vectors_by_text[text_value] = [float(value) for value in cached]
                cache_hits += 1

        # Do not load a potentially large embedding model when all chunk vectors
        # are already cached. Token/truncation diagnostics are then explicitly
        # marked as not evaluated for this cache-only pass.
        if missing:
            model = load_embedding_model()
            model_diagnostics, token_diagnostics_by_text = _inspect_embedding_model(
                model, model_name, unique_texts
            )
        else:
            model_diagnostics = {
                "embedding_model": model_name,
                "model_identifier": model_name,
                "model_revision": None,
                "model_revision_status": "not_loaded_all_chunk_vectors_cached",
                "device": "not_loaded_all_chunk_vectors_cached",
                "tokenizer_available": False,
                "max_input_tokens": None,
                "truncation_diagnostic_status": "not_evaluated_all_chunk_vectors_cached",
            }
        embedding_config_hash = stable_hash({
            "model": model_name,
            "revision": model_diagnostics.get("model_revision"),
            "batch_size": max(1, int(row["configuration"].get("batch_size", 64))),
            "max_input_tokens": model_diagnostics.get("max_input_tokens"),
            "truncation_diagnostic_status": model_diagnostics.get(
                "truncation_diagnostic_status"
            ),
        }, 64)

        embedding_started = time.perf_counter()
        if missing:
            batch_size = max(1, int(row["configuration"].get("batch_size", 64)))
            for batch_index, offset in enumerate(range(0, len(missing), batch_size), start=1):
                batch_texts = missing[offset : offset + batch_size]
                resources_before = _embedding_resource_snapshot()
                started_at = datetime.now(timezone.utc).isoformat()
                batch_started = time.perf_counter()
                batch_vectors = model.get_text_embedding_batch(batch_texts)
                batch_elapsed = time.perf_counter() - batch_started
                resources_after = _embedding_resource_snapshot()
                if len(batch_vectors) != len(batch_texts):
                    raise ValueError(
                        "Embedding model returned an unexpected number of vectors."
                    )
                for text_value, vector in zip(batch_texts, batch_vectors):
                    values = [float(value) for value in vector]
                    vectors_by_text[text_value] = values
                    chunk_cache.salva_embedding(text_value, model_name, values)
                batch_records.append({
                    "configuration_id": row["configuration_id"],
                    "embedding_model": model_name,
                    "embedding_model_revision": model_diagnostics.get("model_revision"),
                    "embedding_config_hash": embedding_config_hash,
                    "batch_index": batch_index,
                    "batch_input_texts": len(batch_texts),
                    "configured_batch_size": batch_size,
                    "elapsed_s": batch_elapsed,
                    "texts_per_second": (
                        len(batch_texts) / batch_elapsed if batch_elapsed > 0 else None
                    ),
                    "started_at": started_at,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "resources_before": resources_before,
                    "resources_after": resources_after,
                })
        embedding_elapsed = time.perf_counter() - embedding_started

        # Persist an independent document -> chunk embeddings artifact. The
        # shared text/model cache remains useful across different documents.
        for document_hash, document_chunks in chunks_by_document.items():
            entries = []
            for chunk in document_chunks:
                text_value = str(chunk.get("text") or "")
                vector = vectors_by_text.get(text_value)
                if vector:
                    entries.append({"text": text_value, "vector": vector})
            if entries:
                metadata = dict(document_chunks[0].get("metadata") or {})
                content_cache.save_document_embeddings(
                    document_hash,
                    str(metadata.get("chunker") or ""),
                    dict(metadata.get("chunker_params") or {}),
                    model_name,
                    entries,
                )
        vector_records = []
        for chunk in chunks:
            text_value = str(chunk.get("text") or "")
            vector = vectors_by_text.get(text_value)
            if vector is None:
                raise ValueError(
                    f"Missing vector for persisted chunk {chunk.get('chunk_id')!r}."
                )
            chunk_metadata = dict(chunk.get("metadata") or {})
            vector_records.append({
                "configuration_id": row["configuration_id"],
                "chunk_id": str(chunk["chunk_id"]),
                "task_id": str(chunk["task_id"]),
                "question_id": chunk.get("question_id"),
                "document_hash": chunk.get("document_hash") or chunk_metadata.get("document_hash"),
                "chunk_hash": content_hash(text_value),
                "isGold": bool(chunk.get("isGold", chunk_metadata.get("isGold", False))),
                "isGoldByVariant": dict(chunk.get("isGoldByVariant", chunk_metadata.get("isGoldByVariant") or {})),
                "goldOverlapByVariant": dict(chunk.get("goldOverlapByVariant", chunk_metadata.get("goldOverlapByVariant") or {})),
                "gold_overlap_threshold": chunk_metadata.get("gold_overlap_threshold", 0.05),
                "embedding_model": model_name,
                "embedding_model_revision": model_diagnostics.get("model_revision"),
                "embedding_config_hash": embedding_config_hash,
                "input_token_count": token_diagnostics_by_text.get(text_value, {}).get("input_tokens"),
                "would_truncate": token_diagnostics_by_text.get(text_value, {}).get("would_truncate"),
                "truncation_status": token_diagnostics_by_text.get(text_value, {}).get("truncation_status"),
                "vector": vector,
                "embedding_dimension": len(vector),
                "vector_norm": math.sqrt(sum(float(value) ** 2 for value in vector)),
            })

    sample_indexes = {_task_id(sample): index for index, sample in enumerate(samples)}
    query_embedding_started = time.perf_counter()
    if saved_query_vectors_id:
        query_vector_records = store.read_parquet("embedding", "query_vectors")
        expected_tasks = {_task_id(sample) for sample in samples}
        actual_tasks = [str(record.get("task_id") or "") for record in query_vector_records]
        if set(actual_tasks) != expected_tasks or len(actual_tasks) != len(set(actual_tasks)):
            raise ValueError(
                "Persisted query embeddings do not match the current task cohort."
            )
        if any(str(record.get("embedding_model") or "") != model_name for record in query_vector_records):
            raise ValueError("Persisted query vectors use a different embedding model.")
        query_embedding_elapsed_s = float(
            saved_summary.get("query_embedding_elapsed_s") or 0.0
        )
        query_cache_hits = sum(bool(item.get("cache_hit")) for item in query_vector_records)
    else:
        query_vector_records = []
        query_embedding_started = time.perf_counter()
        query_vectors_by_hash: dict[str, tuple[list[float] | None, str | None, str | None]] = {}
        query_token_diagnostics: dict[str, dict[str, Any]] = {}
        query_model = None
        query_methods = None
        for sample in samples:
            task = _task_id(sample)
            question = str(getattr(sample, "question", "") or "")
            query_hash = content_hash(question)
            query_vector = None
            query_method = None
            query_error = None
            query_cache_hit = False
            query_started = time.perf_counter()
            cached_query = content_cache.load_query_embedding(question, model_name)
            if cached_query is not None:
                query_vector = [float(value) for value in cached_query["vector"]]
                query_method = str(cached_query.get("method") or "content_cache")
                query_cache_hit = True
            elif query_hash in query_vectors_by_hash:
                cached_vector, cached_method, cached_error = query_vectors_by_hash[query_hash]
                query_vector = list(cached_vector) if cached_vector else None
                query_method = cached_method
                query_error = cached_error
                query_cache_hit = True
            elif question.strip():
                if query_model is None:
                    query_model = load_embedding_model()
                    query_methods = [
                        ("get_query_embedding", getattr(query_model, "get_query_embedding", None)),
                        ("get_text_embedding", getattr(query_model, "get_text_embedding", None)),
                    ]
                _, query_diagnostics = _inspect_embedding_model(
                    query_model, model_name, [question]
                )
                query_token_diagnostics.update(query_diagnostics)
                for method_name_candidate, method in (query_methods or []):
                    if not callable(method):
                        continue
                    try:
                        query_vector = [float(value) for value in method(question)]
                        query_method = method_name_candidate
                        break
                    except Exception as exc:
                        query_error = f"{type(exc).__name__}: {exc}"
                if query_vector:
                    content_cache.save_query_embedding(
                        question, model_name, query_vector, query_method or "unknown"
                    )
                query_vectors_by_hash[query_hash] = (
                    list(query_vector) if query_vector else None,
                    query_method,
                    query_error,
                )
            query_cache_hits += int(query_cache_hit)
            query_elapsed = time.perf_counter() - query_started
            query_status = "completed" if query_vector else "unavailable"
            query_vector_records.append({
                "configuration_id": row["configuration_id"],
                "task_id": task,
                "question_id": sample_indexes.get(task),
                "query_text": question,
                "query_hash": query_hash,
                "cache_hit": query_cache_hit,
                "embedding_model": model_name,
                "embedding_model_revision": model_diagnostics.get("model_revision"),
                "embedding_config_hash": embedding_config_hash,
                "query_embedding_method": query_method,
                "query_input_token_count": query_token_diagnostics.get(question, {}).get("input_tokens"),
                "query_would_truncate": query_token_diagnostics.get(question, {}).get("would_truncate"),
                "query_truncation_status": query_token_diagnostics.get(question, {}).get("truncation_status"),
                "status": query_status,
                "unavailable_reason": (
                    None if query_vector
                    else query_error or "query_embedding_method_unavailable_or_empty_query"
                ),
                "embedding_latency_s": query_elapsed,
                "vector": query_vector,
                "embedding_dimension": len(query_vector) if query_vector else None,
                "vector_norm": (
                    math.sqrt(sum(float(value) ** 2 for value in query_vector))
                    if query_vector else None
                ),
            })

        query_embedding_elapsed_s = time.perf_counter() - query_embedding_started

    query_vectors_by_task = {
        str(record.get("task_id") or ""): [
            float(value) for value in record.get("vector") or []
        ]
        for record in query_vector_records
        if record.get("status") == "completed" and record.get("vector")
    }
    query_vector_records_by_task = {
        str(record.get("task_id") or ""): record for record in query_vector_records
    }
    vectors_by_chunk_id = {
        str(record.get("chunk_id") or ""): [float(value) for value in record.get("vector") or []]
        for record in vector_records
    }
    chunks_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_task[str(chunk.get("task_id") or "")].append(chunk)
    from llama_index.core.schema import TextNode
    from ragbench.evaluation.validation import GroundTruthAlignmentEngine

    alignment_engine = GroundTruthAlignmentEngine(samples)
    metrics = []
    unique_texts_by_task = {
        _task_id(sample): {
            str(chunk.get("text") or "")
            for chunk in chunks
            if str(chunk.get("task_id") or "") == _task_id(sample)
            and str(chunk.get("text") or "").strip()
        }
        for sample in samples
    }
    if saved_summary:
        computed_by_task = {
            str(task): int(count)
            for task, count in (saved_summary.get("computed_unique_texts_by_task") or {}).items()
        }
        task_latency_by_id = {
            str(task): float(value)
            for task, value in (saved_summary.get("task_latency_s") or {}).items()
        }
    else:
        # Count shared identical texts once, attributing their embedding cost to
        # the first task in stable dataset order.
        missing_owner: dict[str, str] = {}
        for sample in samples:
            task = _task_id(sample)
            for text_value in sorted(unique_texts_by_task.get(task, set())):
                if text_value in missing and text_value not in missing_owner:
                    missing_owner[text_value] = task
        computed_by_task: dict[str, int] = defaultdict(int)
        for owner in missing_owner.values():
            computed_by_task[owner] += 1
        task_latency_by_id = {
            task: embedding_elapsed * count / len(missing)
            for task, count in computed_by_task.items()
        } if missing else {}

    for sample in samples:
        task = _task_id(sample)
        task_chunks = chunks_by_task.get(task, [])
        task_vectors_by_chunk_id = {
            str(chunk.get("chunk_id") or ""): vectors_by_chunk_id[
                str(chunk.get("chunk_id") or "")
            ]
            for chunk in task_chunks
        }
        vectors = [
            vectors_by_chunk_id[str(chunk.get("chunk_id") or "")]
            for chunk in task_chunks
        ]
        alignment_nodes = []
        for chunk in task_chunks:
            metadata = dict(chunk.get("metadata") or {})
            metadata.setdefault("chunk_id", chunk.get("chunk_id"))
            metadata.setdefault("task_id", task)
            metadata.setdefault("question_id", chunk.get("question_id"))
            alignment_nodes.append(TextNode(
                text=str(chunk.get("text") or ""),
                metadata=metadata,
            ))
        task_missing = computed_by_task.get(task, 0)
        task_elapsed = task_latency_by_id.get(task, 0.0)
        sample_index = sample_indexes[task]
        variants = list(
            getattr(sample, "gold_variants", None)
            or (getattr(sample, "metadata", None) or {}).get("gold_variants")
            or []
        )
        common_embedding_metrics, expected_embedding_dim = calcola_metriche_embedding_comune(
            vectors,
            n_input_texts=len(vectors),
            nodes=alignment_nodes,
        )
        by_annotator: dict[str, Any] = {}
        alignments_by_annotator: dict[str, Any] = {}
        if variants:
            for variant_index, variant in enumerate(variants, start=1):
                alignment = alignment_engine.align_index(
                    sample_index, alignment_nodes, gold_variant=variant
                )
                variant_metrics = calcola_metriche_embedding_gold(
                    vectors,
                    nodes=alignment_nodes,
                    alignment=alignment,
                    expected_dim=expected_embedding_dim,
                )
                generation_model = generation_model_family(
                    variant.get("generation_model_name")
                    or variant.get("annotating_model_name")
                )
                key = generation_model or f"variant_{variant_index}"
                if key in by_annotator:
                    key = f"{key}#{variant_index}"
                by_annotator[key] = variant_metrics
                alignments_by_annotator[key] = alignment
        else:
            alignment = alignment_engine.align_index(sample_index, alignment_nodes)
            by_annotator["canonical"] = calcola_metriche_embedding_gold(
                vectors,
                nodes=alignment_nodes,
                alignment=alignment,
                expected_dim=expected_embedding_dim,
            )
            alignments_by_annotator["canonical"] = alignment
        query_vector = query_vectors_by_task.get(task)
        query_vector_record = query_vector_records_by_task.get(task)
        query_gold_by_annotator: dict[str, Any] = {}
        for annotator, alignment in alignments_by_annotator.items():
            gold_chunk_ids = [
                str(value) for value in (getattr(alignment, "gold_chunk_ids", None) or [])
            ]
            if not query_vector:
                query_gold = {
                    "status": "query_embedding_unavailable",
                    "unavailable_reason": (
                        query_vector_record.get("unavailable_reason")
                        if query_vector_record else "query_vector_record_missing"
                    ),
                    "n_gold_chunks": len(gold_chunk_ids),
                    "retrieval_performed": False,
                    "metric_scope": "query_embedding_vs_gold_aligned_chunk_vectors",
                }
            elif not gold_chunk_ids:
                query_gold = {
                    "status": "no_gold_aligned_chunks",
                    "n_gold_chunks": 0,
                    "mean_gold_chunk_cosine_similarity": None,
                    "max_gold_chunk_cosine_similarity": None,
                    "per_chunk": [],
                    "retrieval_performed": False,
                    "metric_scope": "query_embedding_vs_gold_aligned_chunk_vectors",
                }
            else:
                per_chunk = []
                missing_gold_vector_count = 0
                for chunk_id in gold_chunk_ids:
                    chunk_vector = task_vectors_by_chunk_id.get(chunk_id)
                    similarity = (
                        _cosine_similarity(query_vector, chunk_vector)
                        if chunk_vector is not None else None
                    )
                    if similarity is None:
                        missing_gold_vector_count += 1
                    else:
                        per_chunk.append({
                            "chunk_id": chunk_id,
                            "cosine_similarity": similarity,
                        })
                similarities = [
                    float(item["cosine_similarity"]) for item in per_chunk
                ]
                query_gold = {
                    "status": (
                        "completed" if similarities and not missing_gold_vector_count
                        else "partial" if similarities
                        else "gold_chunk_vectors_unavailable"
                    ),
                    "n_gold_chunks": len(gold_chunk_ids),
                    "n_compared_gold_chunks": len(similarities),
                    "missing_gold_vector_count": missing_gold_vector_count,
                    "mean_gold_chunk_cosine_similarity": (
                        mean(similarities) if similarities else None
                    ),
                    "max_gold_chunk_cosine_similarity": (
                        max(similarities) if similarities else None
                    ),
                    "per_chunk": per_chunk,
                    "retrieval_performed": False,
                    "metric_scope": "query_embedding_vs_gold_aligned_chunk_vectors",
                }
            query_gold_by_annotator[annotator] = query_gold
            by_annotator[annotator]["query_gold_similarity"] = query_gold

        diagnostic = dict(common_embedding_metrics)
        if len(by_annotator) == 1:
            # Preserve the legacy common block for a single gold annotation.
            diagnostic.update(next(iter(by_annotator.values())))
        task_unique_texts = sorted(unique_texts_by_task.get(task, set()))
        token_rows = [
            token_diagnostics_by_text.get(text_value, {})
            for text_value in task_unique_texts
        ]
        known_token_counts = [
            int(item["input_tokens"]) for item in token_rows
            if isinstance(item.get("input_tokens"), int)
        ]
        known_truncations = [
            item["would_truncate"] for item in token_rows
            if isinstance(item.get("would_truncate"), bool)
        ]
        diagnostic.update({
            "embedding_model": model_name,
            "embedding_model_revision": model_diagnostics.get("model_revision"),
            "embedding_model_revision_status": model_diagnostics.get("model_revision_status"),
            "embedding_config_hash": embedding_config_hash,
            "embedding_latency_s": task_elapsed,
            "embedding_throughput_unique_texts_s": (
                task_missing / task_elapsed if task_elapsed > 0 else None
            ),
            "unique_texts_in_task": len(unique_texts_by_task.get(task, set())),
            "computed_unique_texts_in_task": task_missing,
            "by_annotator": by_annotator,
            "query_gold_similarity_by_annotator": query_gold_by_annotator,
            "query_embedding_status": (
                query_vector_record.get("status") if query_vector_record
                else "query_vector_record_missing"
            ),
            "query_embedding_method": (
                query_vector_record.get("query_embedding_method")
                if query_vector_record else None
            ),
            "query_embedding_latency_s": (
                query_vector_record.get("embedding_latency_s")
                if query_vector_record else None
            ),
            "query_gold_similarity_scope": "diagnostic_only_no_retrieval_or_ranking",
            "input_token_count_total": sum(known_token_counts) if known_token_counts else None,
            "input_token_count_mean": (
                sum(known_token_counts) / len(known_token_counts) if known_token_counts else None
            ),
            "truncation_evaluable_texts": len(known_truncations),
            "truncated_text_count": sum(known_truncations) if known_truncations else None,
            "truncated_text_rate": (
                sum(known_truncations) / len(known_truncations) if known_truncations else None
            ),
            "truncation_diagnostic_status": model_diagnostics.get(
                "truncation_diagnostic_status", "unavailable"
            ),
        })
        metrics.append(make_result_record(
            experiment_id=store.experiment_id,
            example_id=task,
            phase="embedding",
            strategy="dense",
            configuration_id=str(row["configuration_id"]),
            configuration=dict(row["configuration"]),
            input_artifact_id=input_artifact_id,
            output_artifact_id="sha256:" + stable_hash(
                {"phase": "embedding", "config": row["configuration_id"],
                 "task": task, "diagnostics": diagnostic}, 64
            ),
            metrics={
                "embedding": diagnostic,
                "embedding_metrics": diagnostic,
                "annotation_variant_count": len(variants),
            },
            execution_time=task_elapsed,
            model_name=model_name,
            model_version="configured",
            status="completed",
        ))

    dimension_values = sorted({int(item["embedding_dimension"]) for item in vector_records})
    successful_query_embeddings = sum(
        1 for item in query_vector_records if item.get("status") == "completed"
    )
    token_rows_all = list(token_diagnostics_by_text.values())
    token_counts_all = [
        int(item["input_tokens"]) for item in token_rows_all
        if isinstance(item.get("input_tokens"), int)
    ]
    truncation_values_all = [
        item["would_truncate"] for item in token_rows_all
        if isinstance(item.get("would_truncate"), bool)
    ]
    resource_before = batch_records[0]["resources_before"] if batch_records else None
    resource_after = batch_records[-1]["resources_after"] if batch_records else None
    batch_elapsed_total = sum(
        float(item.get("elapsed_s") or 0.0) for item in batch_records
    )
    batch_text_total = sum(
        int(item.get("batch_input_texts") or 0) for item in batch_records
    )
    aggregate_batch_throughput = (
        batch_text_total / batch_elapsed_total if batch_elapsed_total > 0 else None
    )
    summary = saved_summary_rows or [{
        "configuration_id": row["configuration_id"],
        "embedding_model": model_name,
        **model_diagnostics,
        "embedding_config_hash": embedding_config_hash,
        "chunks": len(vector_records),
        "unique_texts": len(unique_texts),
        "computed_unique_texts": len(missing),
        "cache_hits": cache_hits,
        "document_embedding_cache_hits": document_cache_hits,
        "query_embedding_cache_hits": query_cache_hits,
        "embedding_elapsed_s": embedding_elapsed,
        "throughput_unique_texts_s": len(missing) / embedding_elapsed if embedding_elapsed > 0 else None,
        "embedding_dimensions": dimension_values,
        "batch_count": len(batch_records),
        "aggregate_batch_throughput_texts_s": aggregate_batch_throughput,
        "query_embeddings": successful_query_embeddings,
        "query_embedding_elapsed_s": query_embedding_elapsed_s,
        "query_embedding_throughput_tasks_s": (
            successful_query_embeddings / query_embedding_elapsed_s
            if query_embedding_elapsed_s > 0 else None
        ),
        "query_gold_similarity_scope": "diagnostic_only_no_retrieval_or_ranking",
        "input_token_count_total": sum(token_counts_all) if token_counts_all else None,
        "input_token_count_mean": (
            sum(token_counts_all) / len(token_counts_all) if token_counts_all else None
        ),
        "truncation_evaluable_texts": len(truncation_values_all),
        "truncated_text_count": sum(truncation_values_all) if truncation_values_all else None,
        "truncated_text_rate": (
            sum(truncation_values_all) / len(truncation_values_all)
            if truncation_values_all else None
        ),
        "resource_snapshot_before": resource_before,
        "resource_snapshot_after": resource_after,
        "resource_measurement_status": (
            "measured_during_embedding_batches"
            if batch_records else "no_embedding_batches_executed_cache_only"
        ),
        "invalid_vectors": sum(
            1 for item in vector_records
            if not item["vector"] or any(not math.isfinite(float(x)) for x in item["vector"])
        ),
        "computed_unique_texts_by_task": dict(computed_by_task),
        "task_latency_s": dict(task_latency_by_id),
    }]
    metrics_id = _write_phase(
        store, "embedding", rows, input_ids,
        {
            "vectors": vector_records,
            "query_vectors": query_vector_records,
            "configuration_summary": summary,
            "batches": batch_records,
        },
        metrics,
        {
            "tasks": len(samples), "chunks_embedded": len(vector_records),
            "unique_texts": len(unique_texts), "cache_hits": cache_hits,
            "document_embedding_cache_hits": document_cache_hits,
            "query_embedding_cache_hits": query_cache_hits,
            "computed_unique_texts": len(missing),
            "embedding_model": model_name,
            "embedding_model_revision": model_diagnostics.get("model_revision"),
            "embedding_config_hash": embedding_config_hash,
            "batch_count": len(batch_records),
            "query_embeddings": successful_query_embeddings,
            "metrics_scope": "corpus_and_query_vectors_with_batch_resource_truncation_independent_gold_alignment_and_query_gold_similarity_diagnostics",
        },
    )
    return {
        "experiment_id": store.experiment_id, "phase": "embedding",
        "results": [], "artifact_id": metrics_id, "directory": str(store.root),
        "embedding_configuration_id": row["configuration_id"],
        "embedding_model": model_name,
    }


def run_query_processing_phase(
    samples: Sequence[Any], *, benchmark_config: Any,
    configuration_ids: Sequence[str] | None = None,
    store: ExperimentStore, resume: bool = False,
) -> dict[str, Any]:
    """Transform questions only; record failures explicitly and never fake success."""
    from llama_index.core import QueryBundle
    from ragbench.integrations.llamaindex.models import get_llm
    from ragbench.query_processing.factory import costruisci_query_transform
    import ragbench.storage.content_cache as content_cache
    from ragbench.datasets.content_identity import content_hash

    implementation_version = _QUERY_PROCESSING_IMPLEMENTATION_VERSION
    passthrough_strategies = {"none", "baseline", ""}
    samples = list(samples)
    rows = _phase_rows(benchmark_config, "query_processing", configuration_ids)
    # Versioned identity invalidates artifacts/checkpoints created with the old
    # transform-success semantics and is shared by the downstream runner.
    input_id = _query_processing_input_id(samples, benchmark_config)
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_names = ("transformed_queries", "configuration_summary", "metrics")
    existing_metrics_stage = store.metadata.get("stages", {}).get(
        "query_processing/metrics"
    )
    if existing_metrics_stage:
        existing_inputs = list(existing_metrics_stage.get("input_artifact_ids") or [])
        if existing_inputs != [input_id]:
            raise ValueError(
                "This experiment already contains query-processing artifacts from "
                "an older transform implementation/protocol. Those immutable results "
                "cannot be overwritten or resumed with the new semantics; start a new "
                "experiment to rerun query processing."
            )
        if not resume:
            raise ValueError(
                "This experiment already contains query-processing results. Use "
                "resume=True to reuse the matching immutable artifacts, or start a "
                "new experiment for a fresh execution."
            )
    store.update_phase_progress(
        "query_processing", status="running", total_configurations=len(rows),
        completed_configuration_ids=[],
    )
    if resume:
        reusable = _reusable(
            store, "query_processing", artifact_names, config_fingerprint, [input_id]
        )
        if reusable:
            from .lineage import record_phase_configuration_nodes
            record_phase_configuration_nodes(
                store,
                phase="query_processing",
                rows=rows,
                input_artifact_ids=[input_id],
                artifact_records={
                    name: store.read_parquet("query_processing", name)
                    for name in ("transformed_queries", "configuration_summary")
                },
                metrics_records=store.read_parquet("query_processing", "metrics"),
            )
            store.update_phase_progress(
                "query_processing", status="completed", total_configurations=len(rows),
                completed_configuration_ids=[str(item["configuration_id"]) for item in rows],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "query_processing",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    transformed_rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    from .lineage import start_configuration_node

    for row in rows:
        configuration_id = str(row["configuration_id"])
        start_configuration_node(
            store,
            phase="query_processing",
            row=row,
            input_artifact_ids=[input_id],
        )
        strategy = str(row["strategy"] or "none").strip().lower()
        params = dict(row["configuration"])
        checkpoint_fingerprint = stable_hash({
            "input_artifact_id": input_id,
            "configuration_id": configuration_id,
            "implementation": implementation_version,
        }, 64)
        checkpoint = (
            store.read_checkpoint(
                "query_processing", configuration_id, checkpoint_fingerprint
            )
            if resume else None
        ) or {}
        config_transformed_rows = list(checkpoint.get("transformed_queries") or [])
        config_metric_rows = list(checkpoint.get("metrics") or [])
        completed_tasks = {
            str(item.get("example_id") or "")
            for item in config_transformed_rows
        }

        transform = None
        transform_initialized = False
        # Identical question strings share one inference within a configuration.
        transformed_by_query_hash: dict[str, dict[str, Any]] = {}
        transformed_rows.extend(config_transformed_rows)
        metrics.extend(config_metric_rows)

        successful = sum(
            bool(item.get("transform_success"))
            for item in config_transformed_rows
        )
        failed = sum(
            str(item.get("transform_status") or "") == "failed"
            or (
                item.get("transform_success") is False
                and strategy not in passthrough_strategies
            )
            for item in config_transformed_rows
        )
        attempts = 0 if strategy in passthrough_strategies else len(config_transformed_rows)
        cache_hits = sum(bool(item.get("cache_hit")) for item in config_transformed_rows)
        task_latencies = [
            float((item.get("metrics") or {}).get("query_processing", {}).get(
                "task_processing_latency_s", item.get("execution_time", 0.0)
            ) or 0.0)
            for item in config_metric_rows
        ]
        generation_latency_by_hash: dict[str, float] = {}
        for item in config_transformed_rows:
            query_hash = str(item.get("query_hash") or "")
            if query_hash and query_hash not in generation_latency_by_hash:
                generation_latency_by_hash[query_hash] = float(
                    (item.get("transform_generation_latency_s") or 0.0)
                )

        pending_since_checkpoint = 0
        for sample in samples:
            task = _task_id(sample)
            if task in completed_tasks:
                continue

            question = str(getattr(sample, "question", "") or "")
            query_hash = content_hash(question)
            task_started = time.perf_counter()
            cache_lookup_elapsed = 0.0
            error: str | None = None
            error_type: str | None = None
            subquestions: list[str] = []
            transformed = question
            cache_hit = False
            cache_source = "none"
            generation_latency = 0.0

            if strategy in passthrough_strategies:
                # The baseline intentionally does not call an LLM. It is not a
                # successful transformation and is excluded from success-rate
                # denominators.
                success: bool | None = None
                transform_status = "passthrough"
            else:
                cache_started = time.perf_counter()
                cached_transform = content_cache.load_query_transform(
                    question, strategy, params, str(benchmark_config.settings.llm)
                )
                cache_lookup_elapsed = time.perf_counter() - cache_started
                shared_result = cached_transform
                if shared_result is None:
                    shared_result = transformed_by_query_hash.get(query_hash)
                    if shared_result is not None:
                        cache_source = "in_run"
                else:
                    cache_source = "persistent"

                if shared_result is not None:
                    cache_hit = True
                    transformed = str(shared_result.get("transformed_query") or question)
                    subquestions = [
                        str(value).strip()
                        for value in (shared_result.get("subquestions") or [])
                        if str(value).strip()
                    ]
                    success = bool(shared_result.get("success", False))
                    error = shared_result.get("error")
                    generation_latency = float(
                        shared_result.get(
                            "generation_latency_s",
                            shared_result.get("elapsed_s", 0.0),
                        ) or 0.0
                    )
                    if success and (
                        not transformed.strip()
                        or not subquestions
                        or any(not value for value in subquestions)
                    ):
                        success = False
                        error = "Cached transform is missing a non-empty query/output list."
                        error_type = "InvalidCachedTransform"
                else:
                    cache_source = "inference"
                    inference_started = time.perf_counter()
                    try:
                        if not transform_initialized:
                            transform = costruisci_query_transform(strategy, get_llm, **params)
                            transform_initialized = True
                        if transform is None:
                            raise ValueError(
                                f"Strategy {strategy!r} did not create a query transform."
                            )
                        bundle = transform.run(QueryBundle(query_str=question))
                        transformed = str(bundle.query_str or "").strip()
                        subquestions = [
                            str(value).strip()
                            for value in (getattr(transform, "last_subquestions", None) or [])
                            if str(value).strip()
                        ]
                        if not transformed:
                            raise ValueError("Query transform returned an empty query_str.")
                        if not subquestions:
                            raise ValueError(
                                "Query transform returned no generated query/document strings."
                            )
                        embedding_inputs = [
                            str(value).strip()
                            for value in (getattr(bundle, "embedding_strs", None) or [])
                            if str(value).strip()
                        ]
                        if not embedding_inputs:
                            raise ValueError(
                                "Query transform returned no embedding strings for retrieval."
                            )
                        expected_count = {
                            "rewriting": int(params.get("num_rewrites", 1)),
                            "expansion": int(params.get("num_expansions", 1)),
                            "hyde": int(params.get("hypothetical_document_count", 1)),

                        }.get(strategy)
                        if expected_count is not None and len(subquestions) < expected_count:
                            raise ValueError(
                                f"Expected {expected_count} generated item(s), "
                                f"received {len(subquestions)}."
                            )
                        if embedding_inputs != subquestions:
                            raise ValueError(
                                "QueryBundle embedding inputs differ from the generated "
                                "query/document strings recorded for downstream retrieval."
                            )
                        success = True
                    except Exception as exc:
                        success = False
                        error_type = type(exc).__name__
                        error = f"{error_type}: {exc}"
                        transformed = question
                        subquestions = []
                    generation_latency = time.perf_counter() - inference_started

                    shared_result = {
                        "transformed_query": transformed,
                        "subquestions": list(subquestions),
                        "success": bool(success),
                        "error": error,
                        "generation_latency_s": generation_latency,
                    }
                    transformed_by_query_hash[query_hash] = shared_result

                    # Cache only successful results. Transient errors must be
                    # retried by a fresh experiment, not made sticky in cache.
                    if success:
                        content_cache.save_query_transform(
                            question,
                            strategy,
                            params,
                            str(benchmark_config.settings.llm),
                            transformed_query=transformed,
                            subquestions=subquestions,
                            success=True,
                            error=None,
                            elapsed_s=generation_latency,
                        )

                if success is None:
                    transform_status = "passthrough"
                elif success:
                    transform_status = "succeeded"
                else:
                    transform_status = "failed"
                    transformed = question
                    subquestions = []

            task_elapsed = time.perf_counter() - task_started
            attempts += int(strategy not in passthrough_strategies)
            successful += int(success is True)
            failed += int(success is False)
            cache_hits += int(cache_hit)
            task_latencies.append(task_elapsed)
            if query_hash not in generation_latency_by_hash:
                generation_latency_by_hash[query_hash] = generation_latency

            diagnostic = calcola_metriche_query_processing(
                question, transformed, subquestions, []
            )
            diagnostic.update({
                "transform_success": (
                    None if success is None else (1.0 if success else 0.0)
                ),
                "transform_attempted": (
                    0.0 if strategy in passthrough_strategies else 1.0
                ),
                "transform_status": transform_status,
                "transform_fallback_used": 1.0 if success is False else 0.0,
                "transform_error": error,
                "transform_error_type": error_type or (
                    error.split(":", 1)[0] if error and ":" in error else None
                ),
                "transform_latency_s": generation_latency,
                "transform_generation_latency_s": generation_latency,
                "task_processing_latency_s": task_elapsed,
                "cache_lookup_latency_s": cache_lookup_elapsed,
                "transform_cache_hit": 1.0 if cache_hit else 0.0,
                "transform_cache_source": cache_source,
                "generated_query_count": len(subquestions),
                "strategy": strategy,
            })
            transformed_record = {
                "configuration_id": configuration_id,
                "example_id": task,
                "original_query": question,
                "query_hash": query_hash,
                "cache_hit": cache_hit,
                "cache_source": cache_source,
                "transformed_query": transformed,
                "subquestions": subquestions,
                "transform_success": success,
                "transform_status": transform_status,
                "transform_fallback_used": success is False,
                "transform_error": error,
                "transform_error_type": diagnostic["transform_error_type"],
                "transform_generation_latency_s": generation_latency,
            }
            transformed_rows.append(transformed_record)
            config_transformed_rows.append(transformed_record)

            metric_record = make_result_record(
                experiment_id=store.experiment_id,
                example_id=task,
                phase="query_processing",
                strategy=strategy,
                configuration_id=configuration_id,
                configuration=params,
                input_artifact_id=input_id,
                output_artifact_id="sha256:" + stable_hash(
                    {
                        "phase": "query_processing",
                        "implementation": implementation_version,
                        "config": configuration_id,
                        "task": task,
                        "transformed_query": transformed,
                        "subquestions": subquestions,
                        "transform_success": success,
                        "transform_error": error,
                    }, 64
                ),
                metrics={
                    "query_processing": diagnostic,
                    "query_processing_metrics": diagnostic,
                },
                execution_time=task_elapsed,
                model_name=benchmark_config.settings.llm,
                model_version="configured",
                # Failed LLM transforms are failed task executions, even though
                # their fallback query is retained for post-mortem inspection.
                status="failed" if success is False else "completed",
            )
            metrics.append(metric_record)
            config_metric_rows.append(metric_record)
            completed_tasks.add(task)
            pending_since_checkpoint += 1

            if pending_since_checkpoint >= 25:
                store.write_checkpoint(
                    "query_processing",
                    configuration_id,
                    checkpoint_fingerprint,
                    {
                        "transformed_queries": config_transformed_rows,
                        "metrics": config_metric_rows,
                    },
                )
                pending_since_checkpoint = 0

        store.write_checkpoint(
            "query_processing",
            configuration_id,
            checkpoint_fingerprint,
            {
                "transformed_queries": config_transformed_rows,
                "metrics": config_metric_rows,
            },
        )

        unique_generation_latencies = list(generation_latency_by_hash.values())
        # Derive elapsed time only from persisted per-task measurements so a
        # resumed run writes byte-for-byte identical summary artifacts.
        configuration_elapsed = sum(task_latencies)
        failed_records = [
            item for item in config_transformed_rows
            if item.get("transform_status") == "failed"
        ]
        first_failure = failed_records[0] if failed_records else None
        failure_reason = None
        if failed_records:
            first_error = str(
                first_failure.get("transform_error") or "Unknown transform error"
            )
            failure_reason = (
                f"{len(failed_records)}/{attempts} query transformations failed. "
                f"First failure on task {first_failure.get('example_id')}: "
                f"{first_error[:400]}"
            )

        store.update_phase_progress(
            "query_processing",
            status="running",
            total_configurations=len(rows),
            completed_configuration_ids=[
                str(item["configuration_id"]) for item in summaries
            ] + [configuration_id],
        )
        config_summary = {
            "configuration_id": configuration_id,
            "strategy": strategy,
            "transform_mode": (
                "passthrough" if strategy in passthrough_strategies else "llm"
            ),
            "tasks": len(config_transformed_rows),
            "unique_queries": len({
                str(item.get("query_hash") or "")
                for item in config_transformed_rows
            }),
            "transform_attempts": attempts,
            "successful_transforms": successful,
            "failed_transforms": failed,
            "fallback_tasks": failed,
            "passthrough_tasks": (
                len(config_transformed_rows)
                if strategy in passthrough_strategies else 0
            ),
            "query_transform_cache_hits": cache_hits,
            "transform_success_rate": (
                successful / attempts if attempts else None
            ),
            "task_transform_success_rate": (
                successful / len(config_transformed_rows)
                if attempts and config_transformed_rows else None
            ),
            "mean_transform_latency_s": (
                mean(unique_generation_latencies)
                if unique_generation_latencies and strategy not in passthrough_strategies
                else None
            ),
            "total_transform_latency_s": (
                sum(unique_generation_latencies)
                if strategy not in passthrough_strategies else 0.0
            ),
            "mean_task_processing_latency_s": (
                mean(task_latencies) if task_latencies else None
            ),
            "configuration_elapsed_s": configuration_elapsed,
            "status": "failed" if failed else "completed",
            "failure_reason": failure_reason,
        }
        summaries.append(config_summary)

        per_config_artifact_ids = [
            store.write_parquet(
                "query_processing",
                f"transformed_queries_{configuration_id}",
                config_transformed_rows,
                configuration_id=configuration_id,
                input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "query_processing",
                f"configuration_summary_{configuration_id}",
                [config_summary],
                configuration_id=configuration_id,
                input_artifact_ids=[input_id],
            ),
            store.write_parquet(
                "query_processing",
                f"metrics_{configuration_id}",
                config_metric_rows,
                configuration_id=configuration_id,
                input_artifact_ids=[input_id],
            ),
        ]
        from .technique_summary import persist_technique_summary
        _technique_summary, technique_summary_id = persist_technique_summary(
            store,
            "query_processing",
            row,
            config_metric_rows,
            input_artifact_ids=[input_id],
        )
        per_config_artifact_ids.append(technique_summary_id)
        from .lineage import record_configuration_node
        record_configuration_node(
            store,
            phase="query_processing",
            configuration_id=configuration_id,
            configuration=params,
            input_artifact_ids=[input_id],
            output_artifact_ids=per_config_artifact_ids,
            metrics_artifact_id=per_config_artifact_ids[-1],
            status="failed" if failed else "completed",
            failure_reason=failure_reason,
        )

    metrics_id = _write_phase(
        store,
        "query_processing",
        rows,
        [input_id],
        {
            "transformed_queries": transformed_rows,
            "configuration_summary": summaries,
        },
        metrics,
        {
            "tasks": len(samples),
            "configurations": len(rows),
            "implementation": implementation_version,
            "llm_runtime": _query_processing_runtime_identity(
                benchmark_config.settings.llm
            ),
            "metrics_scope": (
                "query_transformation_only_no_retrieval_reranking_or_generation"
            ),
            "selection_note": (
                "Transform success and latency are operational metrics; semantic "
                "quality is measured downstream in retrieval. Baseline passthrough "
                "is not counted as a successful transform."
            ),
        },
    )
    return {
        "experiment_id": store.experiment_id,
        "phase": "query_processing",
        "results": [],
        "artifact_id": metrics_id,
        "directory": str(store.root),
    }

def prepare_embedding_input(
    store: ExperimentStore, samples: Sequence[Any],
    chunk_input: Mapping[str, Any], configuration_id: str | None = None,
    *, allow_task_subset: bool = False,
) -> dict[str, Any]:
    """Return one verified vector set whose input is the selected chunk artifact."""
    stage = store.metadata.get("stages", {}).get("embedding/vectors")
    metrics_stage = store.metadata.get("stages", {}).get("embedding/metrics")
    if not stage or not metrics_stage or stage.get("status") != "completed" or metrics_stage.get("status") != "completed":
        raise ValueError("A completed embedding phase is required before retrieval.")
    chunk_artifact_id = str(chunk_input.get("artifact_id") or "")
    if chunk_artifact_id not in (stage.get("input_artifact_ids") or []):
        raise ValueError("Saved vectors were computed from a different chunk artifact.")
    metrics = store.read_parquet("embedding", "metrics")
    available = {
        str(row.get("configuration_id") or "")
        for row in metrics if row.get("configuration_id")
    }
    if configuration_id is None:
        if len(available) != 1:
            raise ValueError("Embedding configuration must be selected explicitly.")
        configuration_id = next(iter(available))
    if configuration_id not in available:
        raise ValueError(f"Embedding configuration {configuration_id!r} is not available.")
    all_records = [
        row for row in store.read_parquet("embedding", "vectors")
        if str(row.get("configuration_id") or "") == configuration_id
    ]
    selected_chunks = list(chunk_input.get("records") or [])
    expected = {str(row.get("chunk_id") or "") for row in selected_chunks}
    records = [
        row for row in all_records
        if str(row.get("chunk_id") or "") in expected
    ]
    actual = [str(row.get("chunk_id") or "") for row in records]
    if not expected or set(actual) != expected or len(actual) != len(set(actual)):
        raise ValueError("Embedding vectors do not form a one-to-one match with selected chunks.")
    expected_tasks = {_task_id(sample) for sample in samples}
    actual_tasks = {str(row.get("task_id") or "") for row in records}
    if not actual_tasks.issubset(expected_tasks):
        raise ValueError("Embedding artifact contains vectors outside the current task cohort.")
    artifact_id = store.write_parquet(
        "embedding", f"selected_vectors_{configuration_id}", records,
        configuration_id=configuration_id,
        input_artifact_ids=[str(stage["artifact_id"]), chunk_artifact_id],
    )

    # Query vectors are optional for backwards compatibility, but when
    # available they are selected and validated with the same task cohort.
    # They are passed to the retriever as QueryBundle embeddings, never stored
    # as Qdrant corpus points.
    query_stage = store.metadata.get("stages", {}).get("embedding/query_vectors")
    query_records: list[dict[str, Any]] = []
    query_artifact_id = None
    if (
        query_stage
        and query_stage.get("status") == "completed"
        and chunk_artifact_id in (query_stage.get("input_artifact_ids") or [])
    ):
        query_records = [
            row for row in store.read_parquet("embedding", "query_vectors")
            if str(row.get("configuration_id") or "") == configuration_id
            and (
                not allow_task_subset
                or str(row.get("task_id") or "") in {
                    _task_id(sample) for sample in samples
                }
            )
        ]
        expected_task_order = [_task_id(sample) for sample in samples]
        actual_task_order = [
            str(row.get("task_id") or "") for row in query_records
        ]
        if (
            len(actual_task_order) != len(expected_task_order)
            or actual_task_order != expected_task_order
        ):
            raise ValueError(
                "Persisted query embeddings do not contain exactly one ordered "
                "record for every selected task."
            )
        if any(
            str(row.get("embedding_model") or "") != str(
                records[0].get("embedding_model") or ""
            )
            for row in query_records
        ):
            raise ValueError(
                "Chunk and query embeddings use different embedding models."
            )
        query_artifact_id = store.write_parquet(
            "embedding", f"selected_query_vectors_{configuration_id}",
            query_records,
            configuration_id=configuration_id,
            input_artifact_ids=[
                str(query_stage["artifact_id"]),
                chunk_artifact_id,
            ],
        )

    return {
        "configuration_id": configuration_id,
        "artifact_id": artifact_id,
        "records": records,
        "query_artifact_id": query_artifact_id,
        "query_records": query_records,
    }
