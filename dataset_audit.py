"""Dataset audit for RAGBench TechQA and CuAD."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

from task_identity import canonicalize_task_records, normalize_documents, normalize_text, task_identity, stable_hash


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


def audit_records(records: Iterable[Mapping[str, Any]], *, dataset: str, split: str):
    raw = [dict(row) for row in records]
    canonical, dedup = canonicalize_task_records(raw, dataset=dataset, split=split)
    questions, documents, contracts, templates = set(), set(), set(), set()
    evaluable = non_evaluable = alignment_failures = conflicts = 0
    docs_per_task, gold_per_task, source_words = [], [], []

    for row in canonical:
        question = normalize_text(row.get("question"))
        questions.add(question)
        docs = normalize_documents(row.get("documents"))
        docs_per_task.append(len(docs))
        source_words.extend(len(doc.split()) for doc in docs)
        for doc in docs:
            documents.add(stable_hash(doc, namespace="ragbench.document.v1"))
        identity = task_identity(row, dataset=dataset, split=split)
        if identity["contract_id"]:
            contracts.add(identity["contract_id"])
        if identity["question_template_id"]:
            templates.add(identity["question_template_id"])

        meta = row.get("_ragbench_task") or {}
        if meta.get("annotation_conflict"):
            conflicts += 1
            non_evaluable += 1
            continue
        gold, available = _gold_keys(row), _sentence_keys(row)
        gold_per_task.append(len(gold))
        if gold and gold.issubset(available):
            evaluable += 1
        else:
            non_evaluable += 1
            if gold:
                alignment_failures += 1

    summary = {
        "dataset": dataset, "split": split, "raw_rows": len(raw),
        "unique_tasks": len(canonical), "unique_questions": len(questions),
        "unique_documents": len(documents),
        "unique_contracts": len(contracts) if dataset.lower() == "cuad" else None,
        "unique_templates": len(templates) if dataset.lower() == "cuad" else None,
        "duplicate_rows": dedup["duplicate_rows"],
        "gold_evaluable_tasks": evaluable,
        "gold_non_evaluable_tasks": non_evaluable,
        "gold_alignment_failures": alignment_failures,
        "conflicting_annotations": conflicts,
        "distributions": {
            "documents_per_task_mean": sum(docs_per_task) / len(docs_per_task) if docs_per_task else None,
            "gold_sentences_per_task_mean": sum(gold_per_task) / len(gold_per_task) if gold_per_task else None,
            "source_document_words_mean": sum(source_words) / len(source_words) if source_words else None,
        },
        "expected_counts": {
            "techqa_raw_rows": 304, "techqa_unique_tasks": 152,
            "cuad_tasks": 510, "cuad_contracts": 102, "cuad_templates": 41,
        },
        "count_checks": {},
    }
    if dataset.lower() == "techqa":
        summary["count_checks"] = {
            "raw_rows_304": len(raw) == 304,
            "unique_tasks_152": len(canonical) == 152,
        }
    elif dataset.lower() == "cuad":
        summary["count_checks"] = {
            "tasks_510": len(canonical) == 510,
            "contracts_102": len(contracts) == 102,
            "templates_41": len(templates) == 41,
        }

    audit = {
        "schema_version": 1,
        "summary": summary,
        "conflicts": dedup["conflicts"],
        "task_records": [
            {
                "task_id": (row.get("_ragbench_task") or {}).get("task_id"),
                "contract_id": (row.get("_ragbench_task") or {}).get("contract_id"),
                "question_template_id": (row.get("_ragbench_task") or {}).get("question_template_id"),
                "annotation_conflict": bool((row.get("_ragbench_task") or {}).get("annotation_conflict")),
                "gold_evaluable": (
                    not (row.get("_ragbench_task") or {}).get("annotation_conflict")
                    and bool(_gold_keys(row))
                    and _gold_keys(row).issubset(_sentence_keys(row))
                ),
                "n_documents": len(row.get("documents") or []),
                "n_gold_sentences": len(_gold_keys(row)),
            }
            for row in canonical
        ],
    }
    return audit, canonical


def audit_huggingface_dataset(
    *, dataset_id: str, dataset: str, split: str, revision: str | None = None
):
    from datasets import load_dataset
    loaded = load_dataset(dataset_id, dataset, split=split, revision=revision)
    return audit_records(loaded, dataset=dataset, split=split)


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
        "unique_contracts", "unique_templates", "duplicate_rows",
        "gold_evaluable_tasks", "gold_non_evaluable_tasks",
        "gold_alignment_failures", "conflicting_annotations",
    )
    lines = [f"# Dataset audit — {dataset} ({split})", "", "| Metrica | Valore |", "|---|---:|"]
    lines += [f"| {key} | {summary[key]} |" for key in fields if summary.get(key) is not None]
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
    splits: Mapping[str, Iterable[Mapping[str, Any]]], *, dataset: str
) -> dict[str, Any]:
    fingerprints: dict[str, dict[str, set[str]]] = {}
    counts = {}
    for split_name, records in splits.items():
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
    for left, right in combinations(sorted(fingerprints), 2):
        record = {"split_a": left, "split_b": right}
        for field in ("task_ids", "document_hashes", "contract_ids", "question_hashes"):
            common = fingerprints[left][field] & fingerprints[right][field]
            record[field] = {"count": len(common), "examples": sorted(common)[:10]}
        pairwise.append(record)
    return {
        "dataset": dataset,
        "split_task_counts": counts,
        "pairwise_overlaps": pairwise,
        "interpretation": "Shared document/contract content implies dependence even when task IDs differ.",
    }
