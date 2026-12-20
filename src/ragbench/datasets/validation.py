"""Dataset audit for RAGBench TechQA and CuAD."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

from ragbench.datasets.normalization import canonicalize_task_records, normalize_documents, normalize_text, task_identity, stable_hash
from ragbench.evaluation.metrics import descriptive_stats


def _sentence_keys(record: Mapping[str, Any]) -> set[str]:
    return {
        str(item[0])
        for doc in (record.get("documents_sentences") or [])
        for item in (doc or [])
        if isinstance(item, (list, tuple)) and len(item) >= 2
        and item[0] is not None and str(item[1] or "").strip()
    }


def _gold_keys(record: Mapping[str, Any]) -> set[str]:
    return {
        str(key) for key in (record.get("all_relevant_sentence_keys") or [])
        if key is not None and str(key).strip()
    }


def _source_sentence_index(record: Mapping[str, Any]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for document in (record.get("documents_sentences") or []):
        for item in (document or []):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                key, sentence = item[0], item[1]
                if key not in (None, "") and isinstance(sentence, str) and sentence.strip():
                    index.setdefault(str(key), []).append(sentence)
    return index


def _gold_is_evaluable(record: Mapping[str, Any]) -> bool:
    gold_keys = _gold_keys(record)
    if not gold_keys:
        return False
    sentence_index = _source_sentence_index(record)
    return all(len(sentence_index.get(key, [])) == 1 for key in gold_keys)


def _dataset_token_counter():
    try:
        from ragbench.chunking import conta_token
        return conta_token, "tiktoken_cl100k_base"
    except Exception:
        import re
        return lambda text: len(re.findall(r"\w+", text or "", re.UNICODE)), "unicode_word_fallback"


def audit_records(records: Iterable[Mapping[str, Any]], *, dataset: str, split: str):
    raw = [dict(row) for row in records]
    canonical, dedup = canonicalize_task_records(raw, dataset=dataset, split=split)
    raw_token_count, tokenizer_name = _dataset_token_counter()
    from ragbench.storage import content_cache
    from ragbench.datasets.content_identity import content_hash
    token_counts: dict[str, int] = {}

    def token_count(text: str) -> int:
        value = str(text or "")
        digest = content_hash(value)
        if digest in token_counts:
            return token_counts[digest]
        key = {
            "text_hash": digest,
            "metric": "tiktoken_cl100k_token_count",
            "metric_version": 1,
            "tokenizer": tokenizer_name,
        }
        cached_count = content_cache.load_analysis_artifact(
            "dataset_text_metric", key
        )
        if isinstance(cached_count, int) and cached_count >= 0:
            result = cached_count
        else:
            result = int(raw_token_count(value))
            content_cache.save_analysis_artifact(
                "dataset_text_metric", key, result
            )
        token_counts[digest] = result
        return result

    questions, documents, contracts, templates = set(), set(), set(), set()
    evaluable = non_evaluable = conflicts = missing_gold_tasks = 0
    evaluable_rows = sum(bool(_gold_keys(row)) for row in raw)
    source_aligned_rows = sum(_gold_is_evaluable(row) for row in raw)
    invalid_gold_references = total_gold_references = 0
    utilized_available_tasks = utilized_valid_references = total_utilized_references = 0
    documents_per_task: list[float] = []
    corpus_lengths: list[float] = []
    document_lengths: list[float] = []
    gold_sentences_per_task: list[float] = []
    gold_sentence_lengths: list[float] = []
    gold_token_count = 0
    alignment_failure_tasks = 0

    task_records = []
    for row in canonical:
        question = normalize_text(row.get("question"))
        questions.add(question)
        docs = normalize_documents(row.get("documents"))
        documents_per_task.append(float(len(docs)))
        document_lengths.extend(float(token_count(doc)) for doc in docs)
        corpus_lengths.append(float(token_count("\n\n".join(docs))))
        for doc in docs:
            documents.add(stable_hash(doc, namespace="ragbench.document.v1"))

        identity = task_identity(row, dataset=dataset, split=split)
        if identity["contract_id"]:
            contracts.add(identity["contract_id"])
        if identity["question_template_id"]:
            templates.add(identity["question_template_id"])

        metadata = row.get("_ragbench_task") or {}
        variants = metadata.get("annotation_variants") or []
        variant_evaluable_count = sum(
            bool(_gold_keys({**row, **variant.get("payload", {})}))
            for variant in variants
        ) if variants else int(bool(_gold_keys(row)))
        variant_source_aligned_count = sum(
            _gold_is_evaluable({**row, **variant.get("payload", {})})
            for variant in variants
        ) if variants else int(_gold_is_evaluable(row))
        conflict = bool(metadata.get("annotation_conflict"))
        if conflict:
            conflicts += 1

        sentence_index = _source_sentence_index(row)
        gold_keys = list(dict.fromkeys(
            str(key) for key in (row.get("all_relevant_sentence_keys") or [])
            if key is not None and str(key).strip()
        ))
        utilized_keys = list(dict.fromkeys(
            str(key) for key in (row.get("all_utilized_sentence_keys") or [])
            if key is not None and str(key).strip()
        ))
        gold_sentences_per_task.append(float(len(gold_keys)))
        variant_gold_sets = [
            _gold_keys({**row, **(variant.get("payload") or {})})
            for variant in variants
        ] or [gold_keys]
        task_has_gold = any(bool(keys) for keys in variant_gold_sets)
        if not task_has_gold:
            missing_gold_tasks += 1

        total_gold_references += len(gold_keys)
        invalid_refs_for_task = [
            key for key in gold_keys if len(sentence_index.get(key, [])) != 1
        ]
        invalid_gold_references += len(invalid_refs_for_task)
        valid_gold_texts = [
            sentence_index[key][0]
            for key in gold_keys
            if len(sentence_index.get(key, [])) == 1
        ]
        lengths = [float(token_count(text)) for text in valid_gold_texts]
        gold_sentence_lengths.extend(lengths)
        gold_token_count += sum(int(length) for length in lengths)

        if utilized_keys:
            utilized_available_tasks += 1
        total_utilized_references += len(utilized_keys)
        utilized_invalid = [
            key for key in utilized_keys if len(sentence_index.get(key, [])) != 1
        ]
        utilized_valid_references += len(utilized_keys) - len(utilized_invalid)

        task_evaluable = task_has_gold
        if task_evaluable:
            evaluable += 1
        else:
            non_evaluable += 1
        if invalid_refs_for_task:
            alignment_failure_tasks += 1

        task_records.append({
            "task_id": (row.get("_ragbench_task") or {}).get("task_id"),
            "contract_id": identity["contract_id"],
            "question_template_id": identity["question_template_id"],
            "annotation_conflict": conflict,
            "gold_evaluable": task_evaluable,
            "gold_variant_count": len(variant_gold_sets),
            "raw_variant_count": int(metadata.get("raw_variant_count") or len(variants) or 1),
            "gold_evaluable_variants": variant_evaluable_count,
            "gold_source_aligned_variants": variant_source_aligned_count,
            "gold_non_evaluable_variants": (
                int(metadata.get("raw_variant_count") or len(variants) or 1)
                - variant_evaluable_count
            ),
            "n_documents": len(docs),
            "corpus_tokens": int(corpus_lengths[-1]),
            "n_gold_sentences": len(gold_keys),
            "gold_tokens": sum(int(value) for value in lengths),
            "n_invalid_gold_references": len(invalid_refs_for_task),
            "n_utilized_sentences": len(utilized_keys),
            "n_invalid_utilized_references": len(utilized_invalid),
        })

    n_tasks = len(canonical)
    n_raw = len(raw)
    duplicate_rows = int(dedup["duplicate_rows"])
    summary = {
        "dataset": dataset,
        "split": split,
        "raw_rows": n_raw,
        "unique_tasks": n_tasks,
        "unique_questions": len(questions),
        "unique_documents": len(documents),
        "unique_contracts": len(contracts) if dataset.lower() == "cuad" else None,
        "unique_templates": len(templates) if dataset.lower() == "cuad" else None,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": duplicate_rows / n_raw if n_raw else None,
        "gold_evaluable_tasks": evaluable,
        "gold_non_evaluable_tasks": non_evaluable,
        "gold_evaluable_rows": evaluable_rows,
        "gold_non_evaluable_rows": n_raw - evaluable_rows,
        "gold_source_aligned_rows": source_aligned_rows,
        "gold_source_unaligned_rows": evaluable_rows - source_aligned_rows,
        "evaluable_row_rate": evaluable_rows / n_raw if n_raw else None,
        "non_evaluable_row_rate": (n_raw - evaluable_rows) / n_raw if n_raw else None,
        "evaluable_rate": evaluable / n_tasks if n_tasks else None,
        "non_evaluable_rate": non_evaluable / n_tasks if n_tasks else None,
        "gold_alignment_failures": alignment_failure_tasks,
        "gold_alignment_failure_task_rate": (
            alignment_failure_tasks / n_tasks if n_tasks else None
        ),
        "conflicting_annotations": conflicts,
        "annotation_conflict_rate": conflicts / n_tasks if n_tasks else None,
        "missing_gold_tasks": missing_gold_tasks,
        "missing_gold_rate": missing_gold_tasks / n_tasks if n_tasks else None,
        "total_gold_references": total_gold_references,
        "invalid_gold_references": invalid_gold_references,
        "invalid_reference_rate": (
            invalid_gold_references / total_gold_references
            if total_gold_references else None
        ),
        "utilized_annotation_available_tasks": utilized_available_tasks,
        "utilized_annotation_availability_rate": (
            utilized_available_tasks / n_tasks if n_tasks else None
        ),
        "total_utilized_references": total_utilized_references,
        "valid_utilized_references": utilized_valid_references,
        "utilized_reference_validity_rate": (
            utilized_valid_references / total_utilized_references
            if total_utilized_references else None
        ),
        "gold_token_count": gold_token_count,
        "tokenizer": tokenizer_name,
        "distributions": {
            "documents_per_task": descriptive_stats(documents_per_task),
            "corpus_length_tokens": descriptive_stats(corpus_lengths),
            "source_document_length_tokens": descriptive_stats(document_lengths),
            "gold_sentences_per_task": descriptive_stats(gold_sentences_per_task),
            "gold_sentence_length_tokens": descriptive_stats(gold_sentence_lengths),
        },
        "expected_counts": {
            "techqa_raw_rows": 304,
            "techqa_unique_tasks": 152,
            "cuad_tasks": 510,
            "cuad_contracts": 102,
            "cuad_templates": 41,
        },
        "count_checks": {},
    }
    if dataset.lower() == "techqa":
        summary["count_checks"] = {
            "raw_rows_304": n_raw == 304,
            "unique_tasks_152": n_tasks == 152,
            "unique_questions_152": len(questions) == 152,
            "sentence_gold_rows_272": evaluable_rows == 272,
            "generator_variants_not_independent": duplicate_rows == (n_raw - n_tasks),
        }
    elif dataset.lower() == "cuad":
        summary["count_checks"] = {
            "tasks_510": n_tasks == 510,
            "contracts_102": len(contracts) == 102,
            "templates_41": len(templates) == 41,
            "sentence_gold_rows_418": evaluable_rows == 418,
        }

    audit = {
        "schema_version": 2,
        "summary": summary,
        "conflicts": dedup["conflicts"],
        "task_records": task_records,
    }
    return audit, canonical


def audit_huggingface_dataset(
    *, dataset_id: str, dataset: str, split: str, revision: str | None = None,
    refresh: bool = False,
):
    """Audit a pinned Hugging Face split with a persistent whole-report cache."""
    from datasets import load_dataset
    from ragbench.storage import content_cache
    from ragbench.config import RAGBENCH_REVISION

    resolved_revision = revision or RAGBENCH_REVISION
    cache_key = {
        "dataset_id": dataset_id,
        "dataset": dataset,
        "split": split,
        "revision": resolved_revision,
        "audit_schema_version": 3,
        "tokenizer_metric_version": 1,
    }
    if not refresh:
        cached = content_cache.load_analysis_artifact("dataset_audit", cache_key)
        if isinstance(cached, dict) and isinstance(cached.get("audit"), dict):
            return dict(cached["audit"]), list(cached.get("canonical") or [])

    loaded = load_dataset(
        dataset_id, dataset, split=split, revision=resolved_revision
    )
    audit, canonical = audit_records(loaded, dataset=dataset, split=split)
    content_cache.save_analysis_artifact(
        "dataset_audit", cache_key,
        {"audit": audit, "canonical": canonical},
    )
    return audit, canonical


def write_audit_report(audit: Mapping[str, Any], output_dir: str | Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(audit["summary"])
    dataset, split = str(summary["dataset"]), str(summary["split"])
    json_path, md_path = (
        output / f"{dataset}_{split}_audit.json",
        output / f"{dataset}_{split}_audit.md",
    )
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(audit, handle, ensure_ascii=False, indent=2, default=str)
    fields = (
        "raw_rows", "unique_tasks", "unique_questions", "unique_documents",
        "unique_contracts", "unique_templates", "duplicate_rows", "duplicate_rate",
        "gold_evaluable_rows", "gold_non_evaluable_rows",
        "gold_source_aligned_rows", "gold_source_unaligned_rows",
        "evaluable_row_rate", "non_evaluable_row_rate",
        "gold_evaluable_tasks", "gold_non_evaluable_tasks", "evaluable_rate",
        "non_evaluable_rate", "gold_alignment_failures",
        "gold_alignment_failure_task_rate", "conflicting_annotations",
        "annotation_conflict_rate", "missing_gold_tasks", "missing_gold_rate",
        "total_gold_references", "invalid_gold_references", "invalid_reference_rate",
        "utilized_annotation_available_tasks", "utilized_annotation_availability_rate",
        "total_utilized_references", "valid_utilized_references",
        "utilized_reference_validity_rate", "gold_token_count", "tokenizer",
    )
    lines = [f"# Dataset audit — {dataset} ({split})", "", "| Metrica | Valore |", "|---|---:|"]
    lines += [f"| {key} | {summary[key]} |" for key in fields if summary.get(key) is not None]
    lines.extend(["", "## Distribuzioni", ""])
    for distribution_name, stats in (summary.get("distributions") or {}).items():
        lines.append(f"### {distribution_name}")
        lines.append("")
        lines.append("| Statistica | Valore |")
        lines.append("|---|---:|")
        for stat_name, value in (stats or {}).items():
            lines.append(f"| {stat_name} | {value} |")
        lines.append("")
    lines += ["", "## Expected count checks", ""]
    lines += [f"- {'PASS' if ok else 'CHECK'}: {key}" for key, ok in summary.get("count_checks", {}).items()]
    lines += ["", "## Annotation conflicts", ""]
    conflicts = audit.get("conflicts") or []
    lines += ["No conflicts detected."] if not conflicts else [
        f"- {item['task_id']}: {', '.join(item['conflicting_fields'])}"
        for item in conflicts
    ]
    with md_path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return json_path, md_path


def audit_cross_split_overlap(
    splits: Mapping[str, Iterable[Mapping[str, Any]]], *, dataset: str,
    refresh: bool = False,
) -> dict[str, Any]:
    from ragbench.storage import content_cache
    from ragbench.datasets.content_identity import identity_hash

    materialized = {
        str(split_name): [dict(record) for record in records]
        for split_name, records in splits.items()
    }
    cache_key = {
        "dataset": dataset,
        "split_records": {
            split_name: [identity_hash(record) for record in records]
            for split_name, records in sorted(materialized.items())
        },
        "cross_split_audit_version": 2,
    }
    if not refresh:
        cached = content_cache.load_analysis_artifact(
            "dataset_cross_split_audit", cache_key
        )
        if isinstance(cached, dict):
            return cached

    fingerprints: dict[str, dict[str, set[str]]] = {}
    counts = {}
    for split_name, records in materialized.items():
        canonical, _ = canonicalize_task_records(records, dataset=dataset, split=split_name)
        counts[split_name] = len(canonical)
        tasks, docs, contracts, questions = set(), set(), set(), set()
        for row in canonical:
            identity = task_identity(row, dataset=dataset, split=split_name)
            tasks.add(identity["task_id"])
            questions.add(stable_hash(normalize_text(row.get("question")), namespace="ragbench.question.v1"))
            for doc in normalize_documents(row.get("documents")):
                docs.add(stable_hash(doc, namespace="ragbench.document.v1"))
            if identity["contract_id"]:
                contracts.add(identity["contract_id"])
        fingerprints[split_name] = {
            "task_ids": tasks, "document_hashes": docs,
            "contract_ids": contracts, "question_hashes": questions,
        }
    pairwise = []
    for left, right in combinations(fingerprints, 2):
        record = {"split_a": left, "split_b": right}
        for field in ("task_ids", "document_hashes", "contract_ids", "question_hashes"):
            common = fingerprints[left][field] & fingerprints[right][field]
            record[field] = {"count": len(common), "examples": sorted(common)[:10]}
        pairwise.append(record)
    result = {
        "dataset": dataset,
        "split_task_counts": counts,
        "pairwise_overlaps": pairwise,
        "interpretation": "Shared document/contract content implies dependence even when task IDs differ.",
    }
    content_cache.save_analysis_artifact("dataset_cross_split_audit", cache_key, result)
    return result
