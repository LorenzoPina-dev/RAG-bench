"""Content-addressed identities for shared RAGBench source data.

The catalog deliberately separates reusable content (documents and queries)
from task-specific provenance and annotations. Hashes are based on exact UTF-8
source text: normalization is intentionally not applied to cache keys because
whitespace and tokenization can affect chunking and embedding outputs.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Mapping, Sequence


def content_hash(text: Any) -> str:
    """Return a SHA-256 digest of the exact string representation of text."""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def identity_hash(value: Any) -> str:
    """Hash a JSON-compatible identity payload deterministically."""
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _get(sample: Any, name: str, default: Any = None) -> Any:
    if isinstance(sample, Mapping):
        return sample.get(name, default)
    return getattr(sample, name, default)


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _source_annotation_records(sample: Any) -> list[dict[str, Any]]:
    """Reconstruct original response/annotation rows after task canonicalization."""
    metadata = _mapping(_get(sample, "metadata", {}))
    task_metadata = _mapping(metadata.get("task"))
    response_variants = task_metadata.get("response_variants") or []
    gold_variants = list(_get(sample, "gold_variants", None) or metadata.get("gold_variants") or [])

    records: list[dict[str, Any]] = []
    if response_variants:
        for index, raw in enumerate(response_variants):
            source = _mapping(raw)
            payload = _mapping(source.get("annotation_payload"))
            records.append({
                "source_record_id": source.get("source_record_id"),
                "response": source.get("response"),
                "generation_model_name": source.get("generation_model_name"),
                "annotating_model_name": payload.get("annotating_model_name"),
                "documents_sentences": payload.get("documents_sentences"),
                "all_relevant_sentence_keys": list(payload.get("all_relevant_sentence_keys") or []),
                "all_utilized_sentence_keys": list(payload.get("all_utilized_sentence_keys") or []),
                "source_variant_index": index,
            })
        return records

    original = _mapping(_get(sample, "original_data", {}))
    if original:
        records.append({
            "source_record_id": original.get("id") or _get(sample, "sample_id"),
            "response": original.get("response") or _get(sample, "original_generated_response", ""),
            "generation_model_name": original.get("generation_model_name"),
            "annotating_model_name": original.get("annotating_model_name"),
            "documents_sentences": original.get("documents_sentences"),
            "all_relevant_sentence_keys": list(original.get("all_relevant_sentence_keys") or []),
            "all_utilized_sentence_keys": list(original.get("all_utilized_sentence_keys") or []),
            "source_variant_index": 0,
        })
        return records

    if gold_variants:
        for index, variant_value in enumerate(gold_variants):
            variant = _mapping(variant_value)
            source_ids = list(variant.get("source_record_ids") or [variant.get("source_record_id") or _get(sample, "sample_id")])
            for source_id in source_ids:
                records.append({
                    "source_record_id": source_id,
                    "response": _get(sample, "original_generated_response", ""),
                    "generation_model_name": None,
                    "annotating_model_name": variant.get("annotating_model_name"),
                    "documents_sentences": variant.get("documents_sentences"),
                    "all_relevant_sentence_keys": list(
                        variant.get("all_relevant_sentence_keys")
                        or variant.get("relevant_sentence_ids")
                        or []
                    ),
                    "all_utilized_sentence_keys": list(
                        variant.get("utilized_sentence_ids") or []
                    ),
                    "source_variant_index": index,
                })
    if not records:
        records.append({
            "source_record_id": _get(sample, "sample_id"),
            "response": _get(sample, "original_generated_response", ""),
            "generation_model_name": metadata.get("generation_model_name"),
            "annotating_model_name": metadata.get("annotating_model_name"),
            "documents_sentences": None,
            "all_relevant_sentence_keys": list(_get(sample, "relevant_sentence_ids", []) or []),
            "all_utilized_sentence_keys": list(_get(sample, "utilized_sentence_ids", []) or []),
            "source_variant_index": 0,
        })
    return records


def build_content_catalog(samples: Sequence[Any]) -> dict[str, Any]:
    """Build unique document/query/corpus registries and task-to-source mappings.

    A task identity is the ordered pair (exact query hash, ordered document
    hashes). This preserves the distinction between the same query against
    different contracts/corpora, while allowing identical documents and
    identical queries to be cached independently.
    """
    unique_documents: dict[str, dict[str, Any]] = {}
    unique_queries: dict[str, dict[str, Any]] = {}
    unique_corpora: dict[str, dict[str, Any]] = {}
    duplicate_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_mappings: list[dict[str, Any]] = []

    for question_index, sample in enumerate(samples):
        task_id = str(_get(sample, "task_id", "") or _get(sample, "sample_id", "") or question_index)
        sample_id = str(_get(sample, "sample_id", "") or task_id)
        question = str(_get(sample, "question", "") or "")
        query_hash = content_hash(question)
        query_entry = unique_queries.setdefault(query_hash, {
            "query_hash": query_hash,
            "query": question,
            "task_ids": [],
            "question_indices": [],
        })
        query_entry["task_ids"].append(task_id)
        query_entry["question_indices"].append(question_index)

        document_hashes: list[str] = []
        documents = list(_get(sample, "documents", None) or [])
        for doc_idx, document_value in enumerate(documents):
            document = str(document_value or "")
            document_hash = content_hash(document)
            document_hashes.append(document_hash)
            document_entry = unique_documents.setdefault(document_hash, {
                "document_hash": document_hash,
                "text": document,
                "character_length": len(document),
                "utf8_byte_length": len(document.encode("utf-8")),
                "occurrences": [],
            })
            document_entry["occurrences"].append({
                "task_id": task_id,
                "sample_id": sample_id,
                "question_index": question_index,
                "doc_idx": doc_idx,
            })

        corpus_hash = identity_hash({"ordered_document_hashes": document_hashes})
        corpus_entry = unique_corpora.setdefault(corpus_hash, {
            "corpus_hash": corpus_hash,
            "document_hashes": list(document_hashes),
            "task_ids": [],
        })
        corpus_entry["task_ids"].append(task_id)

        task_content_hash = identity_hash({
            "query_hash": query_hash,
            "ordered_document_hashes": document_hashes,
        })
        source_records = _source_annotation_records(sample)
        mapping = {
            "task_content_hash": task_content_hash,
            "task_id": task_id,
            "sample_id": sample_id,
            "question_index": question_index,
            "query_hash": query_hash,
            "corpus_hash": corpus_hash,
            "document_hashes": document_hashes,
            "source_record_ids": [
                row.get("source_record_id") for row in source_records
                if row.get("source_record_id") not in (None, "")
            ],
            "source_records": source_records,
            "gold_variants": [
                {
                    "source_record_ids": list(_mapping(v).get("source_record_ids") or []),
                    "annotating_model_name": _mapping(v).get("annotating_model_name"),
                    "documents_sentences": _mapping(v).get("documents_sentences"),
                    "all_relevant_sentence_keys": list(
                        _mapping(v).get("all_relevant_sentence_keys")
                        or _mapping(v).get("relevant_sentence_ids")
                        or []
                    ),
                    "all_utilized_sentence_keys": list(
                        _mapping(v).get("utilized_sentence_ids") or []
                    ),
                }
                for v in (_get(sample, "gold_variants", None) or [])
            ],
        }
        task_mappings.append(mapping)
        duplicate_groups[task_content_hash].append(mapping)

    duplicate_task_groups = []
    for task_hash, members in duplicate_groups.items():
        source_records = [
            record
            for member in members
            for record in (member.get("source_records") or [])
        ]
        if len(members) <= 1 and len(source_records) <= 1:
            continue
        first = members[0]
        duplicate_task_groups.append({
            "task_content_hash": task_hash,
            "query_hash": first["query_hash"],
            "corpus_hash": first["corpus_hash"],
            "document_hashes": list(first["document_hashes"]),
            "task_ids": [member["task_id"] for member in members],
            "sample_ids": [member["sample_id"] for member in members],
            "source_records": source_records,
            "canonical_task_count": len(members),
            "original_source_record_count": len(source_records),
        })

    document_registry = {
        document_hash: {
            **item,
            "occurrence_count": len(item["occurrences"]),
            "task_ids": list(dict.fromkeys(
                row["task_id"] for row in item["occurrences"]
            )),
        }
        for document_hash, item in unique_documents.items()
    }
    query_registry = {
        query_hash: {
            **item,
            "occurrence_count": len(item["question_indices"]),
        }
        for query_hash, item in unique_queries.items()
    }

    return {
        "schema_version": 1,
        # These are actual primary-key registries: hash -> record.
        "unique_documents": document_registry,
        "unique_queries": query_registry,
        "unique_corpora": unique_corpora,
        "task_mappings": task_mappings,
        "duplicate_task_groups": duplicate_task_groups,
        "summary": {
            "tasks": len(samples),
            "unique_documents": len(document_registry),
            "unique_queries": len(query_registry),
            "unique_corpora": len(unique_corpora),
            "duplicate_document_occurrences": sum(
                max(0, row["occurrence_count"] - 1)
                for row in document_registry.values()
            ),
            "duplicate_query_occurrences": sum(
                max(0, row["occurrence_count"] - 1)
                for row in query_registry.values()
            ),
            "duplicate_task_groups": len(duplicate_task_groups),
            "original_source_records": sum(
                len(row.get("source_records") or []) for row in task_mappings
            ),
        },
    }


__all__ = ["build_content_catalog", "content_hash", "identity_hash"]
