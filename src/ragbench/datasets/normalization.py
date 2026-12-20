"""Stable task identities and deterministic duplicate reconciliation."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import unicodedata
from collections import defaultdict
from typing import Any, Iterable, Mapping


ANNOTATION_FIELDS = (
    "documents_sentences",
    "all_relevant_sentence_keys",
    "all_utilized_sentence_keys",
    "annotating_model_name",
    "relevance_score",
    "utilization_score",
    "completeness_score",
    "adherence_score",
    "unsupported_response_sentence_keys",
    "sentence_support_information",
    "overall_supported_explanation",
    "relevance_explanation",
)

# Only fields that define source evidence labels invalidate a canonical
# retrieval task. Annotator/model names, scores and explanations are retained
# as metadata variants but must not silently invalidate identical gold spans.
# Retrieval relevance is the gold target for chunk/sentence retrieval metrics.
# Utilization/support labels describe the original generated answer and must
# not invalidate retrieval when only those fields vary across annotators.
GOLD_ANNOTATION_FIELDS = (
    "documents_sentences",
    "all_relevant_sentence_keys",
)


def _jsonable(value: Any) -> Any:
    """Convert Arrow/numpy-like values and nested containers to JSON values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if hasattr(value, "as_py"):
        return _jsonable(value.as_py())
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def normalize_text(value: Any) -> str:
    """Unicode NFKC, typographic normalization, whitespace and case folding."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    return " ".join(text.split()).casefold()


def generation_model_family(value: Any) -> str:
    """Map response-generation model IDs to stable comparison labels."""
    name = str(value or "").strip()
    normalized = name.casefold()
    if "claude" in normalized:
        return "Claude"
    if "gpt" in normalized or "openai" in normalized:
        return "GPT"
    return name or "unknown"


def normalize_documents(value: Any) -> list[str]:
    if value is None:
        return []
    docs = [value] if isinstance(value, str) else list(value)
    return [normalize_text(doc) for doc in docs if doc is not None and str(doc).strip()]


def canonical_json(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: Any, *, namespace: str) -> str:
    payload = f"{namespace}\0{canonical_json(value)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def task_identity(
    record: Mapping[str, Any], *, dataset: str, split: str
) -> dict[str, str | None]:
    """Build deterministic IDs; split is metadata, not part of task identity."""
    question = normalize_text(record.get("question"))
    # Keep source-document order: document indices are referenced by gold
    # sentence IDs and provenance offsets, so sorting can merge non-equivalent
    # tasks whose documents happen to contain the same texts in another order.
    documents = normalize_documents(record.get("documents"))
    dataset_key = str(dataset).strip().lower()

    if dataset_key == "cuad":
        contract_id = stable_hash(
            {"dataset": dataset_key, "documents": documents},
            namespace="ragbench.contract.v1",
        )
        template_id = stable_hash(
            {"dataset": dataset_key, "question": question},
            namespace="ragbench.question-template.v1",
        )
        task_id = stable_hash(
            {
                "dataset": dataset_key,
                "contract_id": contract_id,
                "question_template_id": template_id,
                "question": question,
            },
            namespace="ragbench.task.cuad.v1",
        )
    else:
        contract_id = None
        template_id = None
        task_id = stable_hash(
            {"dataset": dataset_key, "question": question, "documents": documents},
            namespace="ragbench.task.question-corpus.v1",
        )

    return {
        "task_id": task_id,
        "contract_id": contract_id,
        "question_template_id": template_id,
        "dataset": dataset_key,
        "split": str(split).strip().lower(),
    }


def annotation_payload(record: Mapping[str, Any]) -> dict[str, Any]:
    return {field: _jsonable(record.get(field)) for field in ANNOTATION_FIELDS}


def _sentence_key_set(value: Any) -> set[str]:
    keys: set[str] = set()
    for document_sentences in value or []:
        for item in document_sentences or []:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                key, sentence = item[0], item[1]
                if key is not None and str(sentence or "").strip():
                    keys.add(str(key))
    return keys


def canonicalize_task_records(
    records: Iterable[Mapping[str, Any]], *, dataset: str, split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Group duplicate questions while retaining each annotation as a separate gold set.

    The canonical task is shared by all response/annotation variants. Conflicting
    gold labels are preserved independently in _ragbench_task.annotation_variants;
    disagreement is metadata, not a reason to discard the task or union the labels.
    The top-level annotation fields remain the first source row for legacy callers.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    identities: dict[str, dict[str, str | None]] = {}
    raw_count = 0

    for raw in records:
        record = _jsonable(dict(raw))
        identity = task_identity(record, dataset=dataset, split=split)
        task_id = str(identity["task_id"])
        groups[task_id].append(record)
        identities[task_id] = identity
        raw_count += 1

    canonical: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for task_id, variants in groups.items():
        base = copy.deepcopy(variants[0])
        payloads = [annotation_payload(row) for row in variants]
        signatures = [
            stable_hash(p, namespace="ragbench.annotations.v1") for p in payloads
        ]
        gold_payloads = [
            {field: payload[field] for field in GOLD_ANNOTATION_FIELDS}
            for payload in payloads
        ]
        gold_signatures = [
            stable_hash(payload, namespace="ragbench.gold-annotations.v1")
            for payload in gold_payloads
        ]
        conflict = len(set(gold_signatures)) > 1
        conflict_fields = [
            field for field in GOLD_ANNOTATION_FIELDS
            if len({canonical_json(payload[field]) for payload in payloads}) > 1
        ]
        metadata_variation_fields = [
            field for field in ANNOTATION_FIELDS
            if field not in GOLD_ANNOTATION_FIELDS
            and len({canonical_json(payload[field]) for payload in payloads}) > 1
        ]

        response_variants = [
            {
                "source_record_id": row.get("id"),
                "generation_model_name": row.get("generation_model_name"),
                "response": row.get("response"),
                # Keep response-specific traces even when their retrieval gold
                # is deduplicated into one annotator variant.
                "annotation_payload": payload,
            }
            for row, payload in zip(variants, payloads)
        ]
        identity = identities[task_id]
        # Retrieval metrics are compared by the model that generated the source
        # response, not by the model that annotated it. Identical gold labels on
        # GPT and Claude response rows remain two independently reported variants.
        # Repeated rows from the same generator with the same gold are deduplicated.
        unique_annotations: dict[str, dict[str, Any]] = {}
        for row, signature, gold_signature, payload in zip(
            variants, signatures, gold_signatures, payloads
        ):
            generation_model = generation_model_family(
                row.get("generation_model_name")
            )
            annotation_key = stable_hash(
                {
                    "generation_model_name": generation_model,
                    "gold_signature": gold_signature,
                },
                namespace="ragbench.gold-generation-variant.v1",
            )
            if annotation_key not in unique_annotations:
                unique_annotations[annotation_key] = {
                    "source_record_id": row.get("id"),
                    "source_record_ids": [row.get("id")],
                    "signature": signature,
                    "gold_signature": gold_signature,
                    "generation_model_name": generation_model,
                    "annotating_model_name": payload.get("annotating_model_name"),
                    "source_rows": [{
                        "source_record_id": row.get("id"),
                        "generation_model_name": row.get("generation_model_name"),
                        "annotating_model_name": payload.get("annotating_model_name"),
                    }],
                    "payload": payload,
                }
            else:
                unique_annotations[annotation_key]["source_record_ids"].append(row.get("id"))
                unique_annotations[annotation_key]["source_rows"].append({
                    "source_record_id": row.get("id"),
                    "generation_model_name": row.get("generation_model_name"),
                    "annotating_model_name": payload.get("annotating_model_name"),
                })

        annotation_variants = list(unique_annotations.values())
        task_metadata = {
            **identity,
            "task_id": task_id,
            "source_record_ids": [row.get("id") for row in variants],
            "raw_variant_count": len(variants),
            "gold_variant_count": len(annotation_variants),
            "response_variants": response_variants,
            "annotation_conflict": conflict,
            "annotation_conflict_fields": conflict_fields,
            "annotation_metadata_variation_fields": metadata_variation_fields,
            "annotation_variants": annotation_variants,
        }
        base["_ragbench_task"] = task_metadata
        base["task_id"] = task_id
        if identity["contract_id"] is not None:
            base["contract_id"] = identity["contract_id"]
        if identity["question_template_id"] is not None:
            base["question_template_id"] = identity["question_template_id"]

        # Keep each source annotation as an independent qrels set. Do not clear
        # source sentence annotations and do not synthesize a union/consensus.
        # Downstream evaluation aligns each payload independently and compares
        # the same retrieved ranking against every annotator. Top-level fields
        # remain those of the first row only for backwards compatibility.
        # Do not let legacy top-level fields silently select the first
        # annotator when gold conflicts, or the first response when its
        # utilization annotations differ. Independent values remain in the
        # variant lists above.
        if conflict:
            base["all_relevant_sentence_keys"] = []
        if "all_utilized_sentence_keys" in metadata_variation_fields:
            base["all_utilized_sentence_keys"] = []

        if conflict:
            conflicts.append(
                {
                    "task_id": task_id,
                    "source_record_ids": task_metadata["source_record_ids"],
                    "conflicting_fields": conflict_fields,
                    "annotation_signatures": sorted(set(signatures)),
                    "gold_annotation_signatures": sorted(set(gold_signatures)),
                }
            )

        canonical.append(base)

    return canonical, {
        "raw_rows": raw_count,
        "unique_tasks": len(canonical),
        "duplicate_rows": raw_count - len(canonical),
        "conflicting_annotation_tasks": len(conflicts),
        "conflicts": conflicts,
    }
