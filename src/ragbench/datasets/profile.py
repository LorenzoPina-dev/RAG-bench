"""Descriptive dataset profiling, Qwen token statistics, and gold inspection."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from statistics import mean, median
from typing import Any, Sequence

EMBEDDING_TOKENIZER_ID = "Qwen/Qwen3-Embedding-0.6B"
GENERATION_TOKENIZER_ID = "Qwen/Qwen3.5-9B"


@lru_cache(maxsize=2)
def _load_tokenizer(model_id: str):
    """Load tokenizer assets only; AutoTokenizer does not load model weights."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def _count_tokens(text: str) -> int:
    """Count using the actual embedding tokenizer (without special tokens)."""
    return len(_load_tokenizer(EMBEDDING_TOKENIZER_ID).encode(
        str(text or ""), add_special_tokens=False
    ))


def _count_generation_tokens(text: str) -> int:
    """Count using the actual generation tokenizer (without special tokens)."""
    return len(_load_tokenizer(GENERATION_TOKENIZER_ID).encode(
        str(text or ""), add_special_tokens=False
    ))


def _token_count(tokenizer: Any, text: str, cache: dict[str, int]) -> int:
    text = str(text or "")
    if text not in cache:
        cache[text] = len(tokenizer.encode(text, add_special_tokens=False))
    return cache[text]


def _percentile(values: Sequence[int], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(int(value) for value in values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _plain(value: Any) -> Any:
    if hasattr(value, "as_py"):
        return _plain(value.as_py())
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _sample_variants(sample: Any) -> list[dict[str, Any]]:
    return [dict(variant or {}) for variant in (getattr(sample, "gold_variants", None) or [])]


def summarize_dataset_samples(
    samples: Sequence[Any], *, subset: str, split: str,
    dataset_id: str | None = None, revision: str | None = None,
) -> dict[str, Any]:
    """Summarize normalized samples, including actual embedding/generation tokens."""
    document_words: list[int] = []
    documents_per_task: list[int] = []
    sentences_per_task: list[int] = []
    question_words: list[int] = []
    doc_emb: list[int] = []
    doc_gen: list[int] = []
    question_emb: list[int] = []
    question_gen: list[int] = []
    doc_emb_per_task: list[int] = []
    doc_gen_per_task: list[int] = []
    task_rows: list[dict[str, Any]] = []
    annotators: Counter[str] = Counter()
    generators: Counter[str] = Counter()
    task_ids: set[str] = set()
    document_count = sentence_count = corpus_words = question_count = 0
    relevant_tasks = utilized_tasks = verified_answers = tasks_with_documents = 0
    gold_variant_count = 0

    tokenizer_status: dict[str, dict[str, Any]] = {}
    tokenizers: dict[str, Any] = {}
    for key, model_id in (
        ("embedding", EMBEDDING_TOKENIZER_ID),
        ("generation", GENERATION_TOKENIZER_ID),
    ):
        try:
            tokenizers[key] = _load_tokenizer(model_id)
            tokenizer_status[key] = {"model": model_id, "available": True, "error": None}
        except Exception as exc:
            tokenizer_status[key] = {
                "model": model_id, "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    emb_cache: dict[str, int] = {}
    gen_cache: dict[str, int] = {}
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
        n_documents = sum(bool(text.strip()) for text in documents)
        variants = _sample_variants(sample)
        variant_names = []
        for variant in variants:
            annotator = str(variant.get("annotating_model_name") or "unknown")
            annotators[annotator] += 1
            variant_names.append(annotator)
            generator = variant.get("generation_model_name")
            if generator:
                generators[str(generator)] += 1
        if not variants:
            annotator = str(metadata.get("annotating_model_name") or "unknown")
            annotators[annotator] += 1
            variant_names.append(annotator)
            generator = metadata.get("generation_model_name")
            if generator:
                generators[str(generator)] += 1

        document_words.extend(
            value for value, text in zip(docs_words, documents) if text.strip()
        )
        documents_per_task.append(n_documents)
        sentences_per_task.append(n_sentences)
        question_words.append(len(question.split()))
        document_count += n_documents
        sentence_count += n_sentences
        corpus_words += n_words
        question_count += bool(question.strip())
        if variants:
            task_relevant_ids = [
                str(key)
                for variant in variants
                for key in (variant.get("all_relevant_sentence_keys") or variant.get("relevant_sentence_ids") or [])
                if key not in (None, "")
            ]
            task_utilized_ids = [
                str(key)
                for variant in variants
                for key in (variant.get("utilized_sentence_ids") or [])
                if key not in (None, "")
            ]
        else:
            task_relevant_ids = list(getattr(sample, "relevant_sentence_ids", None) or [])
            task_utilized_ids = list(getattr(sample, "utilized_sentence_ids", None) or [])
        relevant_tasks += bool(task_relevant_ids)
        utilized_tasks += bool(task_utilized_ids)
        verified_answers += bool(getattr(sample, "verified_reference_answer", None))
        tasks_with_documents += bool(n_documents)
        gold_variant_count += len(variants)

        emb_task_total = gen_task_total = 0
        for text in documents:
            if not text.strip():
                continue
            if "embedding" in tokenizers:
                value = _token_count(tokenizers["embedding"], text, emb_cache)
                doc_emb.append(value)
                emb_task_total += value
            if "generation" in tokenizers:
                value = _token_count(tokenizers["generation"], text, gen_cache)
                doc_gen.append(value)
                gen_task_total += value
        if "embedding" in tokenizers:
            doc_emb_per_task.append(emb_task_total)
            question_emb.append(_token_count(tokenizers["embedding"], question, emb_cache))
        if "generation" in tokenizers:
            doc_gen_per_task.append(gen_task_total)
            question_gen.append(_token_count(tokenizers["generation"], question, gen_cache))

        task_rows.append({
            "task_id": task_id, "question": question, "documents": n_documents,
            "sentences": n_sentences, "document_words": n_words,
            "question_words": len(question.split()),
            "relevant_annotations": len(task_relevant_ids),
            "utilized_annotations": len(task_utilized_ids),
            "gold_variants": len(variants),
            "annotators": ", ".join(sorted(set(variant_names))),
            "generators": ", ".join(sorted({
                str(v.get("generation_model_name")) for v in variants
                if v.get("generation_model_name")
            })),
        })

    count = len(samples)
    return {
        "dataset": str(subset), "split": str(split),
        "dataset_id": dataset_id, "revision": revision,
        "tokenizers": tokenizer_status,
        "summary": {
            "tasks": count, "unique_tasks": len(task_ids),
            "documents": document_count, "sentences": sentence_count,
            "corpus_words": corpus_words,
            "corpus_tokens_embedding": sum(doc_emb) if "embedding" in tokenizers else None,
            "corpus_tokens_generation": sum(doc_gen) if "generation" in tokenizers else None,
            "mean_documents_per_task": mean(documents_per_task) if documents_per_task else None,
            "mean_sentences_per_task": mean(sentences_per_task) if sentences_per_task else None,
            "mean_document_words": mean(document_words) if document_words else None,
            "median_document_words": median(document_words) if document_words else None,
            "p90_document_words": _percentile(document_words, 0.90),
            "mean_question_words": mean(question_words) if question_words else None,
            "mean_document_tokens_embedding": mean(doc_emb) if doc_emb else None,
            "p90_document_tokens_embedding": _percentile(doc_emb, 0.90),
            "mean_document_tokens_generation": mean(doc_gen) if doc_gen else None,
            "p90_document_tokens_generation": _percentile(doc_gen, 0.90),
            "tasks_with_documents": tasks_with_documents,
            "tasks_with_relevant_annotations": relevant_tasks,
            "tasks_with_utilized_annotations": utilized_tasks,
            "tasks_with_verified_reference": verified_answers,
            "gold_variants": gold_variant_count,
            "annotators": dict(sorted(annotators.items())),
            "generators": dict(sorted(generators.items())),
            "question_coverage": question_count / count if count else 0.0,
            "relevant_annotation_coverage": relevant_tasks / count if count else 0.0,
            "utilized_annotation_coverage": utilized_tasks / count if count else 0.0,
            "verified_reference_coverage": verified_answers / count if count else 0.0,
        },
        "distributions": {
            "document_words": document_words,
            "documents_per_task": documents_per_task,
            "sentences_per_task": sentences_per_task,
            "document_tokens_embedding": doc_emb,
            "document_tokens_generation": doc_gen,
            "question_tokens_embedding": question_emb,
            "question_tokens_generation": question_gen,
            "document_tokens_embedding_per_task": doc_emb_per_task,
            "document_tokens_generation_per_task": doc_gen_per_task,
        },
        "tasks": task_rows,
    }


def build_dataset_task_detail(sample: Any) -> dict[str, Any]:
    """Map all_relevant_sentence_keys to exact IDs in each variant's documents_sentences."""
    original_data = dict(getattr(sample, "original_data", {}) or {})
    task_metadata = dict(original_data.get("_ragbench_task") or {})
    variants = _sample_variants(sample)
    response_by_source = {
        str(item.get("source_record_id") or ""): item
        for item in (task_metadata.get("response_variants") or [])
    }
    if not variants:
        variants = [{
            "sample_id": getattr(sample, "sample_id", ""),
            "annotating_model_name": (getattr(sample, "metadata", {}) or {}).get("annotating_model_name"),
            "generation_model_name": (getattr(sample, "metadata", {}) or {}).get("generation_model_name"),
            "documents_sentences": original_data.get("documents_sentences") or [],
            "all_relevant_sentence_keys": getattr(sample, "relevant_sentence_ids", None) or [],
        }]

    detailed_variants = []
    for index, variant in enumerate(variants):
        source_id = str(variant.get("sample_id") or variant.get("source_record_id") or "")
        response = response_by_source.get(source_id, {})
        raw_keys = variant.get("all_relevant_sentence_keys")
        if raw_keys is None:
            raw_keys = variant.get("relevant_sentence_ids") or []
        gold_keys = sorted({str(key) for key in _plain(raw_keys or []) if key not in (None, "")})
        gold_set = set(gold_keys)
        raw_documents = variant.get("documents_sentences")
        if raw_documents is None:
            raw_documents = original_data.get("documents_sentences") or []
        raw_documents = _plain(raw_documents or [])

        documents = []
        matched: set[str] = set()
        for doc_index, raw_sentences in enumerate(raw_documents):
            sentences = []
            for item in _plain(raw_sentences or []):
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                sentence_id, sentence_text = item[0], item[1]
                if sentence_id is None or sentence_text is None:
                    continue
                sentence_id = str(sentence_id)
                is_gold = sentence_id in gold_set
                if is_gold:
                    matched.add(sentence_id)
                sentences.append({
                    "sentence_id": sentence_id, "text": str(sentence_text),
                    "is_gold": is_gold,
                })
            documents.append({"document_index": doc_index, "sentences": sentences})

        detailed_variants.append({
            "variant_index": index, "source_record_id": source_id,
            "annotating_model_name": variant.get("annotating_model_name"),
            "generation_model_name": (
                variant.get("generation_model_name") or response.get("generation_model_name")
            ),
            "gold_sentence_count": len(gold_keys),
            "matched_gold_keys": sorted(matched),
            "missing_gold_keys": sorted(gold_set - matched),
            "documents": documents,
        })

    return {
        "task_id": str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")),
        "question": str(getattr(sample, "question", "") or ""),
        "annotation_conflict": bool(task_metadata.get("annotation_conflict", False)),
        "annotation_conflict_fields": list(task_metadata.get("annotation_conflict_fields") or []),
        "gold_variants": detailed_variants,
    }


def load_dataset_profile(
    subset: str, split: str, *, sample_limit: int = 0, seed: int = 42,
    dataset_id: str | None = None, revision: str | None = None,
) -> dict[str, Any]:
    """Load a pinned split through the public RAGBench API and profile it."""
    from ragbench import config
    from ragbench.api import load_samples

    resolved_dataset_id = dataset_id or config.RAGBENCH_DATASET_ID
    resolved_revision = revision or config.RAGBENCH_REVISION
    samples = load_samples(
        subset, split=split, num_samples=sample_limit or None, seed=seed,
        sampling="seeded", unique=True, dataset_id=resolved_dataset_id,
        revision=resolved_revision,
    )
    return summarize_dataset_samples(
        samples, subset=subset, split=split,
        dataset_id=resolved_dataset_id, revision=resolved_revision,
    )


__all__ = ["build_dataset_task_detail", "load_dataset_profile", "summarize_dataset_samples"]
