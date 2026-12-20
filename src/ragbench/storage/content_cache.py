"""Persistent content-addressed cache for documents, chunks, queries and vectors.

Cache entries live below:
  documents/<sha256>/chunking/<configuration-hash>.json
  documents/<sha256>/embedding/<configuration-hash>.json
  questions/<sha256>/query_processing/<configuration-hash>.json
  questions/<sha256>/embedding/<model-hash>.json

The cache is an optimization only. Every entry is validated against its full
source/config identity before it is reused; missing or corrupt entries are
recomputed by the phase engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.datasets.content_identity import content_hash, identity_hash
from ragbench.storage.json import read_json, write_json

_CACHE_SCHEMA = 1


def cache_root() -> Path:
    custom = os.getenv("RAGBENCH_CONTENT_CACHE_DIR")
    if custom:
        root = Path(custom)
    else:
        from ragbench.config import RESULTS_DIR
        root = Path(RESULTS_DIR) / ".content-cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _configuration_hash(value: Mapping[str, Any]) -> str:
    return identity_hash({"schema": _CACHE_SCHEMA, **dict(value)})


def _read(path: Path, expected: Mapping[str, Any]) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != _CACHE_SCHEMA:
        return None
    for key, value in expected.items():
        if payload.get(key) != value:
            return None
    return payload


def load_document_chunks(
    document_text: str,
    chunker: str,
    chunker_params: Mapping[str, Any],
    semantic_model: str,
) -> dict[str, Any] | None:
    document_hash = content_hash(document_text)
    configuration = {
        "chunker": str(chunker),
        "chunker_params": dict(chunker_params),
        "semantic_model": str(semantic_model),
    }
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "documents" / document_hash / "chunking" / f"{configuration_hash}.json"
    expected = {
        "document_hash": document_hash,
        "configuration_hash": configuration_hash,
        **configuration,
    }
    payload = _read(path, expected)
    if payload is None:
        return None
    texts = payload.get("texts")
    metadatas = payload.get("metadatas")
    if (
        not isinstance(texts, list)
        or not texts
        or not isinstance(metadatas, list)
        or len(texts) != len(metadatas)
        or any(not isinstance(text, str) or not text for text in texts)
        or any(not isinstance(metadata, dict) for metadata in metadatas)
    ):
        return None
    return payload


def save_document_chunks(
    document_text: str,
    chunker: str,
    chunker_params: Mapping[str, Any],
    semantic_model: str,
    texts: Sequence[str],
    metadatas: Sequence[Mapping[str, Any]],
) -> str:
    document_hash = content_hash(document_text)
    configuration = {
        "chunker": str(chunker),
        "chunker_params": dict(chunker_params),
        "semantic_model": str(semantic_model),
    }
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "documents" / document_hash / "chunking" / f"{configuration_hash}.json"
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "document_hash": document_hash,
        "configuration_hash": configuration_hash,
        **configuration,
        "texts": [str(text) for text in texts],
        "metadatas": [dict(metadata) for metadata in metadatas],
    })
    return path.relative_to(cache_root()).as_posix()


def load_document_embeddings(
    document_hash: str,
    chunker: str,
    chunker_params: Mapping[str, Any],
    embedding_model: str,
) -> dict[str, Any] | None:
    configuration = {
        "chunker": str(chunker),
        "chunker_params": dict(chunker_params),
        "embedding_model": str(embedding_model),
    }
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "documents" / str(document_hash) / "embedding" / f"{configuration_hash}.json"
    expected = {
        "document_hash": str(document_hash),
        "configuration_hash": configuration_hash,
        **configuration,
    }
    payload = _read(path, expected)
    if payload is None:
        return None
    entries = payload.get("entries")
    if not isinstance(entries, list):
        return None
    valid = []
    for item in entries:
        if not isinstance(item, dict):
            return None
        text = item.get("text")
        vector = item.get("vector")
        if not isinstance(text, str) or content_hash(text) != item.get("chunk_hash"):
            return None
        if not isinstance(vector, list) or not vector:
            return None
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError):
            return None
        if any(not math.isfinite(value) for value in values):
            return None
        valid.append({**item, "vector": values})
    return {**payload, "entries": valid}


def save_document_embeddings(
    document_hash: str,
    chunker: str,
    chunker_params: Mapping[str, Any],
    embedding_model: str,
    entries: Sequence[Mapping[str, Any]],
) -> str:
    configuration = {
        "chunker": str(chunker),
        "chunker_params": dict(chunker_params),
        "embedding_model": str(embedding_model),
    }
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "documents" / str(document_hash) / "embedding" / f"{configuration_hash}.json"
    clean_entries = []
    for item in entries:
        text = str(item.get("text") or "")
        vector = [float(value) for value in (item.get("vector") or [])]
        if not text or not vector or any(not math.isfinite(value) for value in vector):
            continue
        clean_entries.append({
            "chunk_hash": content_hash(text),
            "text": text,
            "vector": vector,
            "embedding_dimension": len(vector),
        })
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "document_hash": str(document_hash),
        "configuration_hash": configuration_hash,
        **configuration,
        "entries": clean_entries,
    })
    return path.relative_to(cache_root()).as_posix()


def save_content_catalog(catalog: Mapping[str, Any], *, namespace: Mapping[str, Any]) -> str:
    """Persist the unique-content catalog for this dataset/cohort."""
    catalog_id = identity_hash({"schema": _CACHE_SCHEMA, **dict(namespace)})
    path = cache_root() / "catalogs" / catalog_id / "content_catalog.json"
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "catalog_id": catalog_id,
        "namespace": dict(namespace),
        "catalog": dict(catalog),
    })
    return path.relative_to(cache_root()).as_posix()


def load_content_catalog(*, namespace: Mapping[str, Any]) -> dict[str, Any] | None:
    catalog_id = identity_hash({"schema": _CACHE_SCHEMA, **dict(namespace)})
    path = cache_root() / "catalogs" / catalog_id / "content_catalog.json"
    payload = _read(path, {"catalog_id": catalog_id, "namespace": dict(namespace)})
    catalog = payload.get("catalog") if payload else None
    return dict(catalog) if isinstance(catalog, dict) else None


def _normalise_analysis_key(key: Mapping[str, Any]) -> dict[str, Any]:
    """Round-trip keys through JSON so tuples/Arrow scalars compare consistently."""
    return json.loads(json.dumps(dict(key), ensure_ascii=False, default=str))


def load_analysis_artifact(
    category: str, key: Mapping[str, Any]
) -> Any | None:
    """Load a persisted dataset-analysis/report artifact by deterministic identity.

    This is the shared cache for expensive dataset reports, per-task metrics,
    audit results and reusable text statistics. Artifacts are isolated by
    category and the complete semantic input key; changing the input identity
    naturally invalidates the old value without deleting it.
    """
    category = str(category).strip()
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError("Analysis cache category must be a simple path component.")
    normalised_key = _normalise_analysis_key(key)
    cache_id = identity_hash({
        "schema_version": _CACHE_SCHEMA,
        "category": category,
        "key": normalised_key,
    })
    path = cache_root() / "analysis" / category / f"{cache_id}.json"
    payload = _read(path, {
        "category": category,
        "cache_id": cache_id,
        "key": normalised_key,
    })
    return payload.get("artifact") if payload is not None else None


def save_analysis_artifact(
    category: str,
    key: Mapping[str, Any],
    artifact: Any,
) -> str:
    """Atomically persist any JSON-compatible dataset-analysis/report artifact."""
    category = str(category).strip()
    if not category or Path(category).name != category or category in {".", ".."}:
        raise ValueError("Analysis cache category must be a simple path component.")
    normalised_key = _normalise_analysis_key(key)
    cache_id = identity_hash({
        "schema_version": _CACHE_SCHEMA,
        "category": category,
        "key": normalised_key,
    })
    path = cache_root() / "analysis" / category / f"{cache_id}.json"
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "category": category,
        "cache_id": cache_id,
        "key": normalised_key,
        "artifact": artifact,
    })
    return path.relative_to(cache_root()).as_posix()


def _query_transform_configuration(
    strategy: str, params: Mapping[str, Any], llm_model: str
) -> dict[str, Any]:
    # Cache identity must include every configured generation parameter that
    # can change the output, not merely the Ollama model tag.
    from ragbench import config as runtime_config

    return {
        "strategy": str(strategy),
        "params": dict(params),
        "llm_model": str(llm_model),
        "llm_runtime": {
            "base_url": str(runtime_config.LLM_BASE_URL),
            "temperature": float(runtime_config.LLM_TEMPERATURE),
            "context_window": int(runtime_config.LLM_CONTEXT_WINDOW),
            "thinking": bool(runtime_config.LLM_THINKING),
            "request_timeout_s": float(runtime_config.LLM_TIMEOUT),
        },
        "implementation": "ragbench-query-transform-v4",
    }


def load_query_transform(
    query_text: str,
    strategy: str,
    params: Mapping[str, Any],
    llm_model: str,
) -> dict[str, Any] | None:
    query_hash = content_hash(query_text)
    configuration = _query_transform_configuration(strategy, params, llm_model)
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "questions" / query_hash / "query_processing" / f"{configuration_hash}.json"
    payload = _read(path, {
        "query_hash": query_hash,
        "configuration_hash": configuration_hash,
        **configuration,
    })
    if payload is None:
        return None
    transformed = payload.get("transformed_query")
    if payload.get("success") is not True:
        return None
    if not isinstance(transformed, str) or not transformed.strip():
        return None
    subquestions = payload.get("subquestions")
    if (
        not isinstance(subquestions, list)
        or not subquestions
        or any(not isinstance(value, str) or not value.strip() for value in subquestions)
    ):
        return None
    return payload


def save_query_transform(
    query_text: str,
    strategy: str,
    params: Mapping[str, Any],
    llm_model: str,
    *,
    transformed_query: str,
    subquestions: Sequence[str],
    success: bool,
    error: str | None,
    elapsed_s: float,
) -> str:
    query_hash = content_hash(query_text)
    configuration = _query_transform_configuration(strategy, params, llm_model)
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "questions" / query_hash / "query_processing" / f"{configuration_hash}.json"
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "query_hash": query_hash,
        "configuration_hash": configuration_hash,
        **configuration,
        "transformed_query": str(transformed_query),
        "subquestions": [str(value) for value in subquestions],
        "success": bool(success),
        "error": error,
        "elapsed_s": max(0.0, float(elapsed_s)),
    })
    return path.relative_to(cache_root()).as_posix()


def load_query_embedding(query_text: str, embedding_model: str) -> dict[str, Any] | None:
    query_hash = content_hash(query_text)
    configuration = {"embedding_model": str(embedding_model), "method_policy": "query_then_text"}
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "questions" / query_hash / "embedding" / f"{configuration_hash}.json"
    payload = _read(path, {
        "query_hash": query_hash,
        "configuration_hash": configuration_hash,
        **configuration,
    })
    if payload is None:
        return None
    vector = payload.get("vector")
    if not isinstance(vector, list) or not vector:
        return None
    try:
        values = [float(value) for value in vector]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) for value in values):
        return None
    return {**payload, "vector": values}


def save_query_embedding(
    query_text: str,
    embedding_model: str,
    vector: Sequence[float],
    method: str,
) -> str:
    query_hash = content_hash(query_text)
    configuration = {"embedding_model": str(embedding_model), "method_policy": "query_then_text"}
    configuration_hash = _configuration_hash(configuration)
    path = cache_root() / "questions" / query_hash / "embedding" / f"{configuration_hash}.json"
    values = [float(value) for value in vector]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Query embedding must contain only finite numbers.")
    write_json(path, {
        "schema_version": _CACHE_SCHEMA,
        "query_hash": query_hash,
        "configuration_hash": configuration_hash,
        **configuration,
        "method": str(method),
        "vector": values,
        "embedding_dimension": len(values),
    })
    return path.relative_to(cache_root()).as_posix()


__all__ = [
    "cache_root",
    "save_content_catalog",
    "load_content_catalog",
    "load_analysis_artifact",
    "save_analysis_artifact",
    "content_hash",
    "load_document_chunks",
    "save_document_chunks",
    "load_document_embeddings",
    "save_document_embeddings",
    "load_query_transform",
    "save_query_transform",
    "load_query_embedding",
    "save_query_embedding",
]
