"""Dataset profiling with persistent, content-addressed Qwen token counts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

EMBEDDING_TOKENIZER_ID = "Qwen/Qwen3-Embedding-0.6B"
GENERATION_TOKENIZER_ID = "Qwen/Qwen3.5-9B"
DEFAULT_RESPONSE_CHUNK_CONFIGS = (
    {"chunk_size": 64, "overlap_ratio": 0.20},
    {"chunk_size": 128, "overlap_ratio": 0.20},
    {"chunk_size": 128, "overlap_ratio": 0.0},
    {"chunk_size": 256, "overlap_ratio": 0.20},
)
_TOKEN_CACHE_LOCK = threading.RLock()
_TOKEN_CACHE_MEMORY: dict[str, dict[str, Any]] = {}
PROFILE_CACHE_VERSION = 1


@lru_cache(maxsize=2)
def _load_tokenizer(model_id: str):
    """Load tokenizer assets only; no model weights are loaded."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def _tokenizer_revision(tokenizer: Any) -> str | None:
    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    return init_kwargs.get("_commit_hash") or getattr(tokenizer, "name_or_path", None)


def _default_token_cache_dir() -> Path:
    configured = os.environ.get("RAGBENCH_TOKEN_CACHE_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    from ragbench.storage.content_cache import cache_root
    return cache_root() / "token_counts"


def _legacy_token_cache_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "results" / "dataset_analysis" / "token_counts"


def _token_cache_meta_file(cache_dir: Path, role: str, model_id: str) -> Path:
    return _token_cache_file(cache_dir, role, model_id).with_suffix(".meta.json")


def _write_token_cache_meta(
    cache_dir: Path, role: str, model_id: str, revision: str | None
) -> None:
    from ragbench.storage.json import write_json

    write_json(_token_cache_meta_file(cache_dir, role, model_id), {
        "schema_version": 1,
        "tokenizer": model_id,
        "tokenizer_revision": revision,
    })


def _known_tokenizer_revision(cache_dir: Path, role: str, model_id: str) -> str | None:
    """Read only a tiny tokenizer metadata sidecar; migrate older count files once."""
    meta_path = _token_cache_meta_file(cache_dir, role, model_id)
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        # Backward compatibility: old versions stored revision beside every
        # token count. Read that large file at most once and create the sidecar.
        path = _token_cache_file(cache_dir, role, model_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("schema_version") != 1 or payload.get("tokenizer") != model_id:
            return None
        revision = payload.get("tokenizer_revision")
        _write_token_cache_meta(cache_dir, role, model_id, revision)
        return str(revision) if revision else None
    if payload.get("schema_version") != 1 or payload.get("tokenizer") != model_id:
        return None
    revision = payload.get("tokenizer_revision")
    return str(revision) if revision else None


def _profile_cache_key(
    subset: str,
    split: str,
    sample_limit: int,
    seed: int,
    dataset_id: str,
    revision: str,
    cache_dir: Path,
) -> dict[str, Any]:
    return {
        "profile_version": PROFILE_CACHE_VERSION,
        "subset": str(subset),
        "split": str(split),
        "dataset_id": str(dataset_id),
        "dataset_revision": str(revision),
        "sample_limit": int(sample_limit),
        "seed": int(seed),
        "sampling": "seeded",
        "canonical_tasks": True,
        "embedding_tokenizer": EMBEDDING_TOKENIZER_ID,
        "embedding_tokenizer_revision": _known_tokenizer_revision(
            cache_dir, "embedding", EMBEDDING_TOKENIZER_ID
        ),
        "generation_tokenizer": GENERATION_TOKENIZER_ID,
        "generation_tokenizer_revision": _known_tokenizer_revision(
            cache_dir, "generation", GENERATION_TOKENIZER_ID
        ),
        "response_chunk_configs": list(_response_chunk_configs()),
    }


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _token_cache_file(cache_dir: Path, role: str, model_id: str) -> Path:
    model_key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{role}_{model_key}.json"


def _read_token_cache(path: Path, model_id: str, revision: str | None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"counts": {}, "reset": False}
    except (OSError, json.JSONDecodeError):
        return {"counts": {}, "reset": True}
    if (
        payload.get("schema_version") != 1
        or payload.get("tokenizer") != model_id
        or payload.get("tokenizer_revision") != revision
        or not isinstance(payload.get("counts"), dict)
    ):
        return {"counts": {}, "reset": True}
    counts = {
        str(key): int(value)
        for key, value in payload["counts"].items()
        if isinstance(value, int) and value >= 0
    }
    return {"counts": counts, "reset": False}


def _write_token_cache(
    path: Path, model_id: str, revision: str | None,
    counts: Mapping[str, int], *, role: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "tokenizer": model_id,
        "tokenizer_revision": revision,
        "counts": dict(sorted(counts.items())),
    }
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    _write_token_cache_meta(path.parent, role, model_id, revision)


def _persistent_token_counts(
    texts: Sequence[str],
    *,
    tokenizer: Any,
    model_id: str,
    role: str,
    cache_dir: Path,
) -> tuple[list[int], dict[str, Any]]:
    """Tokenize each distinct text once and persist hash -> token-count mappings."""
    normalized = [str(text or "") for text in texts]
    nonempty = [text for text in normalized if text.strip()]
    hashes = [_text_hash(text) if text.strip() else "" for text in normalized]
    path = _token_cache_file(cache_dir, role, model_id)
    revision = _tokenizer_revision(tokenizer)
    memory_key = str(path.resolve())

    with _TOKEN_CACHE_LOCK:
        memory = _TOKEN_CACHE_MEMORY.get(memory_key)
        if memory is None or memory.get("revision") != revision:
            loaded = _read_token_cache(path, model_id, revision)
            # Migrate token counts written by the previous dataset-profile
            # cache into the shared content-addressed cache.
            if not path.exists() and not loaded["counts"]:
                legacy_path = _token_cache_file(_legacy_token_cache_dir(), role, model_id)
                legacy = _read_token_cache(legacy_path, model_id, revision)
                if legacy["counts"] and not legacy["reset"]:
                    loaded = legacy
                    _write_token_cache(path, model_id, revision, loaded["counts"], role=role)
            memory = {
                "revision": revision,
                "counts": loaded["counts"],
                "reset": loaded["reset"],
            }
            _TOKEN_CACHE_MEMORY[memory_key] = memory

        counts: dict[str, int] = memory["counts"]
        unique_texts: dict[str, str] = {}
        for text, digest in zip(normalized, hashes):
            if digest and digest not in counts and digest not in unique_texts:
                unique_texts[digest] = text

        cache_hits = len({digest for digest in hashes if digest and digest in counts})
        for digest, text in unique_texts.items():
            counts[digest] = len(tokenizer.encode(text, add_special_tokens=False))

        if unique_texts or memory.get("reset"):
            _write_token_cache(path, model_id, revision, counts, role=role)
            memory["reset"] = False

        values = [counts[digest] if digest else 0 for digest in hashes]
        return values, {
            "file": str(path),
            "model": model_id,
            "tokenizer_revision": revision,
            "texts_in_request": len(nonempty),
            "unique_texts_in_request": len(unique_texts) + cache_hits,
            "cache_hits": cache_hits,
            "newly_tokenized": len(unique_texts),
            "cached_texts_total": len(counts),
        }


def _count_tokens(text: str) -> int:
    """Count document/query tokens using the embedding tokenizer."""
    tokenizer = _load_tokenizer(EMBEDDING_TOKENIZER_ID)
    values, _ = _persistent_token_counts(
        [text], tokenizer=tokenizer, model_id=EMBEDDING_TOKENIZER_ID,
        role="embedding", cache_dir=_default_token_cache_dir(),
    )
    return values[0]


def _count_generation_tokens(text: str) -> int:
    """Count generated-response tokens using the generation tokenizer."""
    tokenizer = _load_tokenizer(GENERATION_TOKENIZER_ID)
    values, _ = _persistent_token_counts(
        [text], tokenizer=tokenizer, model_id=GENERATION_TOKENIZER_ID,
        role="generation", cache_dir=_default_token_cache_dir(),
    )
    return values[0]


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


def _sample_task_metadata(sample: Any) -> dict[str, Any]:
    original = dict(getattr(sample, "original_data", {}) or {})
    task = original.get("_ragbench_task")
    if not isinstance(task, Mapping):
        metadata = dict(getattr(sample, "metadata", {}) or {})
        task = metadata.get("task")
    return dict(task or {}) if isinstance(task, Mapping) else {}


@lru_cache(maxsize=1)
def _response_chunk_configs() -> tuple[dict[str, Any], ...]:
    """Read the fixed chunk settings used by the project; fall back if unavailable."""
    repo_root = Path(__file__).resolve().parents[3]
    config_path = repo_root / "configs" / "chunking" / "default.yaml"
    try:
        import yaml

        content = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
        variants = content.get("chunking", {}).get("fixed", {}).get("variants", [])
        configs = []
        seen = set()
        for item in variants:
            size = int(item.get("chunk_size", 0))
            overlap = float(item.get("overlap_ratio", 0.0))
            key = (size, overlap)
            if size > 0 and key not in seen:
                seen.add(key)
                configs.append({"chunk_size": size, "overlap_ratio": overlap})
        if configs:
            return tuple(configs)
    except Exception:
        pass
    return DEFAULT_RESPONSE_CHUNK_CONFIGS


def _chunk_config_key(config: Mapping[str, Any]) -> str:
    size = int(config["chunk_size"])
    overlap = int(round(float(config.get("overlap_ratio", 0.0)) * 100))
    return f"{size}_overlap_{overlap}"


def _estimate_fixed_chunks(token_count: int, chunk_size: int, overlap_ratio: float) -> int:
    """Theoretical fixed-window count; not a substitute for running the chunker."""
    if token_count <= 0:
        return 0
    if token_count <= chunk_size:
        return 1
    overlap = min(max(float(overlap_ratio), 0.0), 0.95)
    stride = max(1, int(round(chunk_size * (1.0 - overlap))))
    return 1 + int(math.ceil((token_count - chunk_size) / stride))


def _response_variants_for_sample(sample: Any) -> list[dict[str, Any]]:
    task = _sample_task_metadata(sample)
    responses = []
    for item in task.get("response_variants") or []:
        if not isinstance(item, Mapping):
            continue
        text = str(item.get("response") or "")
        model = str(item.get("generation_model_name") or "unknown")
        if text.strip():
            responses.append({
                "generation_model_name": model,
                "response": text,
                "source_record_id": item.get("source_record_id"),
            })
    if responses:
        return responses
    text = str(getattr(sample, "original_generated_response", "") or "")
    if text.strip():
        metadata = dict(getattr(sample, "metadata", {}) or {})
        return [{
            "generation_model_name": str(metadata.get("generation_model_name") or "unknown"),
            "response": text,
            "source_record_id": getattr(sample, "sample_id", None),
        }]
    return []


def summarize_dataset_samples(
    samples: Sequence[Any],
    *,
    subset: str,
    split: str,
    dataset_id: str | None = None,
    revision: str | None = None,
    token_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Profile unique source documents with a persistent embedding-token cache.

    Document/question text uses only the embedding tokenizer. Generated answers
    use the generation tokenizer and receive theoretical fixed-chunker estimates.
    """
    cache_dir = Path(token_cache_dir).expanduser().resolve() if token_cache_dir else _default_token_cache_dir()

    task_records: list[dict[str, Any]] = []
    all_questions: list[str] = []
    all_responses: list[dict[str, Any]] = []
    documents_per_task: list[int] = []
    sentences_per_task: list[int] = []
    question_words: list[int] = []
    document_words_by_hash: dict[str, int] = {}
    document_text_by_hash: dict[str, str] = {}
    document_occurrences: Counter[str] = Counter()
    task_ids: set[str] = set()
    annotators: Counter[str] = Counter()
    generators: Counter[str] = Counter()
    response_chunk_configs = list(_response_chunk_configs())

    sentence_count = question_count = 0
    relevant_tasks = utilized_tasks = verified_answers = tasks_with_documents = 0
    gold_variant_count = response_variant_count = 0

    for sample in samples:
        question = str(getattr(sample, "question", "") or "")
        documents = [
            str(value or "")
            for value in (getattr(sample, "documents", None) or [])
            if str(value or "").strip()
        ]
        metadata = dict(getattr(sample, "metadata", {}) or {})
        sentences = list(metadata.get("sentences") or [])
        task_id = str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        if task_id:
            task_ids.add(task_id)
        variants = _sample_variants(sample)
        task_metadata = _sample_task_metadata(sample)
        responses = _response_variants_for_sample(sample)

        for variant in variants:
            annotator = variant.get("annotating_model_name")
            if annotator:
                annotators[str(annotator)] += 1
        if not variants and metadata.get("annotating_model_name"):
            annotators[str(metadata["annotating_model_name"])] += 1

        # A response is counted per task/model/output, not by joining it to an
        # annotation row ID (source IDs can be duplicated in the upstream data).
        seen_responses = set()
        for response in responses:
            response_key = (
                response["generation_model_name"],
                _text_hash(response["response"]),
            )
            if response_key in seen_responses:
                continue
            seen_responses.add(response_key)
            all_responses.append(response)
            generators[response["generation_model_name"]] += 1
            response_variant_count += 1

        unique_task_doc_hashes = set()
        for text in documents:
            digest = _text_hash(text)
            document_text_by_hash.setdefault(digest, text)
            document_words_by_hash.setdefault(digest, len(text.split()))
            document_occurrences[digest] += 1
            unique_task_doc_hashes.add(digest)
        documents_per_task.append(len(unique_task_doc_hashes))
        sentences_per_task.append(len(sentences))
        question_words.append(len(question.split()))
        sentence_count += len(sentences)
        question_count += bool(question.strip())
        tasks_with_documents += bool(unique_task_doc_hashes)
        verified_answers += bool(getattr(sample, "verified_reference_answer", None))
        gold_variant_count += len(variants)

        task_relevant_ids = [
            str(key)
            for variant in variants
            for key in (
                variant.get("all_relevant_sentence_keys")
                or variant.get("relevant_sentence_ids")
                or []
            )
            if key not in (None, "")
        ]
        raw_response_variants = task_metadata.get("response_variants") or []
        has_response_annotation_payload = any(
            isinstance(response_variant, Mapping)
            and isinstance(response_variant.get("annotation_payload"), Mapping)
            for response_variant in raw_response_variants
        )
        if has_response_annotation_payload:
            task_utilized_ids = [
                str(key)
                for response_variant in raw_response_variants
                for key in (
                    (response_variant.get("annotation_payload") or {}).get("all_utilized_sentence_keys")
                    or []
                )
                if key not in (None, "")
            ]
        else:
            task_utilized_ids = [
                str(key)
                for variant in variants
                for key in (variant.get("utilized_sentence_ids") or [])
                if key not in (None, "")
            ]
        if not variants:
            task_relevant_ids = list(getattr(sample, "relevant_sentence_ids", None) or [])
            if not has_response_annotation_payload:
                task_utilized_ids = list(getattr(sample, "utilized_sentence_ids", None) or [])
        relevant_tasks += bool(task_relevant_ids)
        utilized_tasks += bool(task_utilized_ids)

        task_records.append({
            "task_id": task_id,
            "question": question,
            "document_hashes": sorted(unique_task_doc_hashes),
            "document_words": sum(document_words_by_hash[digest] for digest in unique_task_doc_hashes),
            "question_words": len(question.split()),
            "sentences": len(sentences),
            "relevant_annotations": len(task_relevant_ids),
            "utilized_annotations": len(task_utilized_ids),
            "gold_variants": len(variants),
            "annotators": ", ".join(sorted({
                str(v.get("annotating_model_name") or "unknown") for v in variants
            })) if variants else str(metadata.get("annotating_model_name") or "unknown"),
        })
        all_questions.append(question)

    unique_document_texts = list(document_text_by_hash.values())
    embedding_texts = unique_document_texts + all_questions
    embedding_status: dict[str, Any] = {
        "model": EMBEDDING_TOKENIZER_ID, "available": False, "error": None,
    }
    generation_status: dict[str, Any] = {
        "model": GENERATION_TOKENIZER_ID, "available": False, "error": None,
    }
    embedding_cache_stats: dict[str, Any] = {}
    generation_cache_stats: dict[str, Any] = {}
    embedding_tokens_by_hash: dict[str, int] = {}
    response_tokens: list[int] = []
    response_chunk_counts: dict[str, list[int]] = {
        _chunk_config_key(config): [] for config in response_chunk_configs
    }

    if embedding_texts:
        try:
            embedding_tokenizer = _load_tokenizer(EMBEDDING_TOKENIZER_ID)
            embedding_values, embedding_cache_stats = _persistent_token_counts(
                embedding_texts,
                tokenizer=embedding_tokenizer,
                model_id=EMBEDDING_TOKENIZER_ID,
                role="embedding",
                cache_dir=cache_dir,
            )
            document_token_values = embedding_values[:len(unique_document_texts)]
            question_token_values = embedding_values[len(unique_document_texts):]
            embedding_tokens_by_hash = {
                digest: value
                for digest, value in zip(document_text_by_hash.keys(), document_token_values)
            }
            embedding_status = {
                "model": EMBEDDING_TOKENIZER_ID, "available": True, "error": None,
                "tokenizer_revision": embedding_cache_stats.get("tokenizer_revision"),
            }
        except Exception as exc:
            document_token_values = []
            question_token_values = []
            embedding_status["error"] = f"{type(exc).__name__}: {exc}"
    else:
        document_token_values = []
        question_token_values = []

    if all_responses:
        try:
            generation_tokenizer = _load_tokenizer(GENERATION_TOKENIZER_ID)
            response_tokens, generation_cache_stats = _persistent_token_counts(
                [item["response"] for item in all_responses],
                tokenizer=generation_tokenizer,
                model_id=GENERATION_TOKENIZER_ID,
                role="generation",
                cache_dir=cache_dir,
            )
            generation_status = {
                "model": GENERATION_TOKENIZER_ID, "available": True, "error": None,
                "tokenizer_revision": generation_cache_stats.get("tokenizer_revision"),
            }
            for response, token_count in zip(all_responses, response_tokens):
                response["tokens"] = token_count
                for config in response_chunk_configs:
                    key = _chunk_config_key(config)
                    response_chunk_counts[key].append(_estimate_fixed_chunks(
                        token_count,
                        int(config["chunk_size"]),
                        float(config.get("overlap_ratio", 0.0)),
                    ))
        except Exception as exc:
            generation_status["error"] = f"{type(exc).__name__}: {exc}"

    task_rows = []
    task_doc_token_counts = []
    for task_index, task in enumerate(task_records):
        hashes = task["document_hashes"]
        token_total = (
            sum(embedding_tokens_by_hash[digest] for digest in hashes)
            if embedding_status["available"] else None
        )
        task_doc_token_counts.append(token_total)
        task_rows.append({
            "task_id": task["task_id"],
            "question": task["question"],
            "documents": len(hashes),
            "sentences": task["sentences"],
            "document_words": task["document_words"],
            "question_words": task["question_words"],
            "question_tokens_embedding": (
                question_token_values[task_index]
                if embedding_status["available"] and task_index < len(question_token_values)
                else None
            ),
            "document_tokens_embedding": token_total,
            "relevant_annotations": task["relevant_annotations"],
            "utilized_annotations": task["utilized_annotations"],
            "gold_variants": task["gold_variants"],
            "annotators": task["annotators"],
        })

    response_stats: dict[str, dict[str, Any]] = {}
    if response_tokens:
        per_model_tokens: dict[str, list[int]] = defaultdict(list)
        per_model_chunks: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for response, token_count in zip(all_responses, response_tokens):
            model = response["generation_model_name"]
            per_model_tokens[model].append(token_count)
        for response, token_count in zip(all_responses, response_tokens):
            model = response["generation_model_name"]
            for config in response_chunk_configs:
                key = _chunk_config_key(config)
                per_model_chunks[model][key].append(
                    _estimate_fixed_chunks(
                        token_count,
                        int(config["chunk_size"]),
                        float(config.get("overlap_ratio", 0.0)),
                    )
                )
        for model, values in sorted(per_model_tokens.items()):
            response_stats[model] = {
                "responses": len(values),
                "total_tokens": sum(values),
                "mean_tokens": mean(values),
                "median_tokens": median(values),
                "p90_tokens": _percentile(values, 0.90),
                "mean_chunks": {
                    key: mean(counts) if counts else 0.0
                    for key, counts in sorted(per_model_chunks[model].items())
                },
            }

    unique_document_token_values = list(embedding_tokens_by_hash.values())
    occurrence_token_total = (
        sum(embedding_tokens_by_hash[digest] * count
            for digest, count in document_occurrences.items())
        if embedding_status["available"] else None
    )
    unique_corpus_token_total = (
        sum(unique_document_token_values) if embedding_status["available"] else None
    )
    summary = {
        "tasks": len(samples),
        "unique_tasks": len(task_ids),
        "documents": sum(document_occurrences.values()),
        "unique_documents": len(document_text_by_hash),
        "sentences": sentence_count,
        "corpus_words": sum(document_words_by_hash.values()),
        "corpus_tokens_embedding": unique_corpus_token_total,
        "document_occurrence_tokens_embedding": occurrence_token_total,
        "mean_documents_per_task": mean(documents_per_task) if documents_per_task else None,
        "mean_sentences_per_task": mean(sentences_per_task) if sentences_per_task else None,
        "mean_document_words": mean(document_words_by_hash.values()) if document_words_by_hash else None,
        "median_document_words": median(document_words_by_hash.values()) if document_words_by_hash else None,
        "p90_document_words": _percentile(list(document_words_by_hash.values()), 0.90),
        "mean_question_words": mean(question_words) if question_words else None,
        "mean_document_tokens_embedding": mean(unique_document_token_values) if unique_document_token_values else None,
        "p90_document_tokens_embedding": _percentile(unique_document_token_values, 0.90),
        "mean_task_document_tokens_embedding": mean(
            [value for value in task_doc_token_counts if value is not None]
        ) if any(value is not None for value in task_doc_token_counts) else None,
        "tasks_with_documents": tasks_with_documents,
        "tasks_with_relevant_annotations": relevant_tasks,
        "tasks_with_utilized_annotations": utilized_tasks,
        "tasks_with_verified_reference": verified_answers,
        "gold_variants": gold_variant_count,
        "response_variants": response_variant_count,
        "annotators": dict(sorted(annotators.items())),
        "generators": dict(sorted(generators.items())),
        "response_stats_by_generator": response_stats,
        "question_coverage": question_count / len(samples) if samples else 0.0,
        "relevant_annotation_coverage": relevant_tasks / len(samples) if samples else 0.0,
        "utilized_annotation_coverage": utilized_tasks / len(samples) if samples else 0.0,
        "verified_reference_coverage": verified_answers / len(samples) if samples else 0.0,
    }
    return {
        "dataset": str(subset),
        "split": str(split),
        "dataset_id": dataset_id,
        "revision": revision,
        "tokenizers": {
            "embedding": embedding_status,
            "generation": generation_status,
        },
        "token_cache": {
            "directory": str(cache_dir),
            "embedding": embedding_cache_stats,
            "generation": generation_cache_stats,
        },
        "response_chunk_configs": response_chunk_configs,
        "summary": summary,
        "distributions": {
            "document_words": list(document_words_by_hash.values()),
            "documents_per_task": documents_per_task,
            "sentences_per_task": sentences_per_task,
            "document_tokens_embedding": unique_document_token_values,
            "question_tokens_embedding": question_token_values,
            "document_tokens_embedding_per_task": [
                value for value in task_doc_token_counts if value is not None
            ],
            "response_tokens_generation": response_tokens,
            "response_chunks": response_chunk_counts,
        },
        "tasks": task_rows,
    }


def build_dataset_task_detail(sample: Any) -> dict[str, Any]:
    """Map each response generator's gold keys to its own sentence IDs."""
    from ragbench.storage.content_cache import load_analysis_artifact, save_analysis_artifact
    from ragbench.datasets.content_identity import identity_hash
    original_data = dict(getattr(sample, "original_data", {}) or {})
    task_metadata = dict(original_data.get("_ragbench_task") or {})
    variants = _sample_variants(sample)
    if not variants:
        variants = [{
            "sample_id": getattr(sample, "sample_id", ""),
            "source_generators": [{
                "source_record_id": str(getattr(sample, "sample_id", "") or ""),
                "generation_model_name": str(
                    (getattr(sample, "metadata", {}) or {}).get("generation_model_name") or ""
                ),
            }] if (getattr(sample, "metadata", {}) or {}).get("generation_model_name") else [],
            "generation_model_name": (getattr(sample, "metadata", {}) or {}).get("generation_model_name"),
            "annotating_model_name": (getattr(sample, "metadata", {}) or {}).get("annotating_model_name"),
            "documents_sentences": original_data.get("documents_sentences") or [],
            "all_relevant_sentence_keys": getattr(sample, "relevant_sentence_ids", None) or [],
        }]

    task_detail_key = {
        "task_id": str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")),
        "question": str(getattr(sample, "question", "") or ""),
        "annotation_conflict": bool(task_metadata.get("annotation_conflict", False)),
        "annotation_conflict_fields": list(task_metadata.get("annotation_conflict_fields") or []),
        "variants": variants,
    }
    cached_detail = load_analysis_artifact("dataset_task_detail", task_detail_key)
    if isinstance(cached_detail, dict):
        return cached_detail

    detailed_variants = []
    for index, variant in enumerate(variants):
        raw_keys = variant.get("all_relevant_sentence_keys")
        if raw_keys is None:
            raw_keys = variant.get("relevant_sentence_ids") or []
        gold_keys = sorted({
            str(key) for key in _plain(raw_keys or []) if key not in (None, "")
        })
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
                    "sentence_id": sentence_id,
                    "text": str(sentence_text),
                    "is_gold": is_gold,
                })
            documents.append({"document_index": doc_index, "sentences": sentences})

        detailed_variants.append({
            "variant_index": index,
            "source_record_ids": list(variant.get("source_record_ids") or []),
            "source_generators": list(variant.get("source_generators") or []),
            "generation_model_name": variant.get("generation_model_name"),
            "annotating_model_name": variant.get("annotating_model_name"),
            "gold_sentence_count": len(gold_keys),
            "matched_gold_keys": sorted(matched),
            "missing_gold_keys": sorted(gold_set - matched),
            "documents": documents,
        })

    detail = {
        "task_id": str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")),
        "question": str(getattr(sample, "question", "") or ""),
        "annotation_conflict": bool(task_metadata.get("annotation_conflict", False)),
        "annotation_conflict_fields": list(task_metadata.get("annotation_conflict_fields") or []),
        "gold_variants": detailed_variants,
    }
    save_analysis_artifact("dataset_task_detail", task_detail_key, detail)
    return detail


def load_dataset_profile(
    subset: str,
    split: str,
    *,
    sample_limit: int = 0,
    seed: int = 42,
    dataset_id: str | None = None,
    revision: str | None = None,
    samples: Sequence[Any] | None = None,
    token_cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Load or build a durable profile, optionally from samples already loaded by a run.

    The report cache is checked before loading Hugging Face rows or tokenizer
    assets. Supplying ``samples`` prevents a second dataset load when the run
    already has its normalized cohort in memory.
    """
    from ragbench import config
    from ragbench.api import load_samples
    from ragbench.storage.content_cache import (
        load_analysis_artifact,
        save_analysis_artifact,
    )

    resolved_dataset_id = dataset_id or config.RAGBENCH_DATASET_ID
    resolved_revision = revision or config.RAGBENCH_REVISION
    cache_dir = (
        Path(token_cache_dir).expanduser().resolve()
        if token_cache_dir
        else _default_token_cache_dir()
    )
    cache_key = _profile_cache_key(
        subset, split, sample_limit, seed,
        resolved_dataset_id, resolved_revision, cache_dir,
    )
    if not refresh:
        cached = load_analysis_artifact("dataset_profile", cache_key)
        if isinstance(cached, dict):
            result = dict(cached)
            result["analysis_cache"] = {"hit": True, "category": "dataset_profile"}
            return result

    if samples is None:
        samples = load_samples(
            subset,
            split=split,
            num_samples=sample_limit or None,
            seed=seed,
            sampling="seeded",
            unique=True,
            dataset_id=resolved_dataset_id,
            revision=resolved_revision,
        )
    profile = summarize_dataset_samples(
        samples,
        subset=subset,
        split=split,
        dataset_id=resolved_dataset_id,
        revision=resolved_revision,
        token_cache_dir=cache_dir,
    )
    # Rebuild the signature after first tokenization: actual tokenizer revisions
    # are now available from the persisted token-count cache metadata.
    cache_key = _profile_cache_key(
        subset, split, sample_limit, seed,
        resolved_dataset_id, resolved_revision, cache_dir,
    )
    errors = [
        str(status.get("error"))
        for status in (profile.get("tokenizers") or {}).values()
        if status.get("error")
    ]
    profile["analysis_cache"] = {
        "hit": False,
        "category": "dataset_profile",
        "persisted": not bool(errors),
    }
    if not errors:
        save_analysis_artifact("dataset_profile", cache_key, profile)
    return profile


__all__ = [
    "build_dataset_task_detail",
    "load_dataset_profile",
    "summarize_dataset_samples",
]
