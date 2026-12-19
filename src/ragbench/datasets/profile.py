"""Lightweight, reproducible dataset profiling for the standalone frontend.

The profile is descriptive only: it never uses test labels to select RAG
configurations and it does not load embedding or generation models.
"""
from __future__ import annotations

from collections import Counter
from statistics import mean, median
from typing import Any, Mapping, Sequence


def _percentile(values: Sequence[int], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(int(value) for value in values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize_dataset_samples(
    samples: Sequence[Any],
    *,
    subset: str,
    split: str,
    dataset_id: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Summarize normalized DatasetSample objects without model inference."""
    document_words: list[int] = []
    documents_per_task: list[int] = []
    sentences_per_task: list[int] = []
    question_words: list[int] = []
    task_rows: list[dict[str, Any]] = []
    annotators: Counter[str] = Counter()
    task_ids: set[str] = set()
    document_count = sentence_count = corpus_words = question_count = 0
    relevant_tasks = utilized_tasks = verified_answers = tasks_with_documents = 0
    gold_variant_count = 0

    for sample in samples:
        question = str(getattr(sample, "question", "") or "")
        documents = [str(value or "") for value in (getattr(sample, "documents", None) or [])]
        metadata = dict(getattr(sample, "metadata", {}) or {})
        sentences = list(metadata.get("sentences") or [])
        task_id = str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        if task_id:
            task_ids.add(task_id)

        docs_words = [len(text.split()) for text in documents]
        n_words = sum(docs_words)
        n_sentences = len(sentences)
        n_documents = len([text for text in documents if text.strip()])
        has_relevant = bool(getattr(sample, "relevant_sentence_ids", None))
        has_utilized = bool(getattr(sample, "utilized_sentence_ids", None))
        variants = list(getattr(sample, "gold_variants", None) or [])
        variant_names = []
        for variant in variants:
            name = str((variant or {}).get("annotating_model_name") or "unknown")
            annotators[name] += 1
            variant_names.append(name)
        if not variants:
            name = str(metadata.get("annotating_model_name") or "unknown")
            annotators[name] += 1
            variant_names.append(name)

        document_words.extend(value for value, text in zip(docs_words, documents) if text.strip())
        documents_per_task.append(n_documents)
        sentences_per_task.append(n_sentences)
        question_words.append(len(question.split()))
        document_count += n_documents
        sentence_count += n_sentences
        corpus_words += n_words
        question_count += bool(question.strip())
        relevant_tasks += has_relevant
        utilized_tasks += has_utilized
        verified_answers += bool(getattr(sample, "verified_reference_answer", None))
        tasks_with_documents += bool(n_documents)
        gold_variant_count += len(variants)

        task_rows.append({
            "task_id": task_id,
            "documents": n_documents,
            "sentences": n_sentences,
            "document_words": n_words,
            "question_words": len(question.split()),
            "relevant_annotations": len(getattr(sample, "relevant_sentence_ids", None) or []),
            "utilized_annotations": len(getattr(sample, "utilized_sentence_ids", None) or []),
            "gold_variants": len(variants),
            "annotators": ", ".join(sorted(set(variant_names))),
        })

    count = len(samples)
    return {
        "dataset": str(subset),
        "split": str(split),
        "dataset_id": dataset_id,
        "revision": revision,
        "summary": {
            "tasks": count,
            "unique_tasks": len(task_ids),
            "documents": document_count,
            "sentences": sentence_count,
            "corpus_words": corpus_words,
            "mean_documents_per_task": mean(documents_per_task) if documents_per_task else None,
            "mean_sentences_per_task": mean(sentences_per_task) if sentences_per_task else None,
            "mean_document_words": mean(document_words) if document_words else None,
            "median_document_words": median(document_words) if document_words else None,
            "p90_document_words": _percentile(document_words, 0.90),
            "mean_question_words": mean(question_words) if question_words else None,
            "tasks_with_documents": tasks_with_documents,
            "tasks_with_relevant_annotations": relevant_tasks,
            "tasks_with_utilized_annotations": utilized_tasks,
            "tasks_with_verified_reference": verified_answers,
            "gold_variants": gold_variant_count,
            "annotators": dict(sorted(annotators.items())),
            "question_coverage": question_count / count if count else 0.0,
            "relevant_annotation_coverage": relevant_tasks / count if count else 0.0,
            "utilized_annotation_coverage": utilized_tasks / count if count else 0.0,
            "verified_reference_coverage": verified_answers / count if count else 0.0,
        },
        "distributions": {
            "document_words": document_words,
            "documents_per_task": documents_per_task,
            "sentences_per_task": sentences_per_task,
        },
        "tasks": task_rows,
    }


def load_dataset_profile(
    subset: str,
    split: str,
    *,
    sample_limit: int = 0,
    seed: int = 42,
    dataset_id: str | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Load a pinned split through the public RAGBench API and profile it."""
    from ragbench import config
    from ragbench.api import load_samples

    resolved_dataset_id = dataset_id or config.RAGBENCH_DATASET_ID
    resolved_revision = revision or config.RAGBENCH_REVISION
    samples = load_samples(
        subset,
        split=split,
        num_samples=sample_limit,
        seed=seed,
        sampling="seeded",
        unique=True,
        dataset_id=resolved_dataset_id,
        revision=resolved_revision,
    )
    return summarize_dataset_samples(
        samples,
        subset=subset,
        split=split,
        dataset_id=resolved_dataset_id,
        revision=resolved_revision,
    )


__all__ = ["load_dataset_profile", "summarize_dataset_samples"]
