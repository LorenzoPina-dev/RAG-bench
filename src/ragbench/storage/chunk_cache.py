"""Cache persistente di chunk ed embedding per testo di documento.

CuAD riusa lo stesso contratto per più domande (5 domande per contratto,
102 contratti unici su 510 task). Senza cache lo stesso contratto viene
chunkato ed embeddato 5 volte, in ogni configurazione e in ogni fase.

La chiave include il testo del documento, il tipo di chunker, i suoi parametri
e il modello di embedding, piu' eventuali metadati di segmentazione forniti dal
dataset (es. ``source_sentences`` per gli chunker oracle), quindi la cache e'
corretta anche cambiando configurazione. Il file e' un pickle con
``{"texts": [...], "embeddings": [...]}``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional

from ragbench.storage.json import read_json, write_json


def _sha(testo: str) -> str:
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def validate_embedding(
    value: Any, *, dimension: int | None = None
) -> Optional[List[float]]:
    """Return a finite float vector, or None when the value is unusable."""
    if (
        isinstance(value, (str, bytes, bytearray))
        or not isinstance(value, Sequence)
        or len(value) == 0
    ):
        return None
    vector: List[float] = []
    for item in value:
        if isinstance(item, (str, bytes, bytearray, bool)):
            return None
        try:
            number = float(item)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        vector.append(number)
    if dimension is not None and len(vector) != dimension:
        return None
    return vector


def cache_root() -> Path:
    radice = os.getenv("RAGBENCH_CHUNK_CACHE_DIR")
    if not radice:
        from ragbench.config import RESULTS_DIR

        radice = str(Path(RESULTS_DIR) / ".chunk-cache")
    percorso = Path(radice)
    percorso.mkdir(parents=True, exist_ok=True)
    return percorso


def embedding_cache_root() -> Path:
    """Persistent cache for vectors shared by different chunking strategies."""
    custom = os.getenv("RAGBENCH_EMBEDDING_CACHE_DIR")
    root = Path(custom) if custom else cache_root() / "embeddings"
    root.mkdir(parents=True, exist_ok=True)
    return root


def chiave_embedding(testo: str, embed_model: str) -> str:
    payload = json.dumps(
        {
            "schema": 1,
            "text_sha256": _sha(testo),
            "embed_model": embed_model,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return _sha(payload)[:40]


def carica_embedding(testo: str, embed_model: str) -> Optional[List[float]]:
    path = embedding_cache_root() / f"{chiave_embedding(testo, embed_model)}.json"
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
        if (
            not isinstance(payload, dict)
            or payload.get("schema") != 1
            or payload.get("text_sha256") != _sha(testo)
            or payload.get("embed_model") != embed_model
        ):
            return None
        vector = validate_embedding(payload.get("embedding"))
        if vector is None:
            return None
        return vector
    except (OSError, ValueError, TypeError):
        return None


def salva_embedding(
    testo: str, embed_model: str, embedding: Sequence[float]
) -> None:
    if isinstance(embedding, Sequence) and not isinstance(
        embedding, (str, bytes, bytearray)
    ):
        raw = embedding
    else:
        try:
            raw = list(embedding)
        except TypeError:
            return
    vector = validate_embedding(raw)
    if vector is None:
        return
    path = embedding_cache_root() / f"{chiave_embedding(testo, embed_model)}.json"
    # Keep a valid same-shape immutable entry, but replace corrupt or stale
    # wrong-dimension cache files.
    if path.is_file():
        existing = carica_embedding(testo, embed_model)
        if existing is not None and len(existing) == len(vector):
            return
    write_json(
        path,
        {
            "schema": 1,
            "text_sha256": _sha(testo),
            "embed_model": embed_model,
            "embedding": vector,
        },
    )


def chiave(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
    document_metadata: Mapping[str, Any] | None = None,
) -> str:
    payload_data: Dict[str, Any] = {
        "text": _sha(testo),
        "chunker": chunker_type,
        "params": chunker_params,
        "embed_model": embed_model,
    }
    if document_metadata:
        payload_data["document_metadata"] = dict(document_metadata)
    payload = json.dumps(
        payload_data,
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )
    return _sha(payload)[:40]


def carica(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
    document_metadata: Mapping[str, Any] | None = None,
) -> Optional[Dict[str, List[Any]]]:
    percorso = (
        cache_root()
        / f"{chiave(testo, chunker_type, chunker_params, embed_model, document_metadata)}.pkl"
    )
    if not percorso.exists():
        return None
    try:
        with percorso.open("rb") as fh:
            dato = pickle.load(fh)
    except Exception:
        # Cache corrotta o incompatibile: si ricalcola.
        return None
    if not isinstance(dato, Mapping) or "texts" not in dato:
        return None
    texts = dato.get("texts")
    if (
        not isinstance(texts, (list, tuple))
        or not texts
        or any(not isinstance(text, str) or not text for text in texts)
    ):
        return None
    result: Dict[str, Any] = {"texts": list(texts)}
    if "metadatas" in dato:
        metadatas = dato.get("metadatas")
        if metadatas is not None:
            if (
                not isinstance(metadatas, (list, tuple))
                or len(metadatas) != len(texts)
                or any(not isinstance(metadata, Mapping) for metadata in metadatas)
            ):
                return None
            metadatas = [dict(metadata) for metadata in metadatas]
        result["metadatas"] = metadatas
    if "embeddings" in dato:
        embeddings = dato.get("embeddings")
        if embeddings is not None:
            if not isinstance(embeddings, (list, tuple)) or len(embeddings) != len(texts):
                return None
            validated: List[List[float]] = []
            dimension: int | None = None
            for embedding in embeddings:
                vector = validate_embedding(embedding)
                if vector is None:
                    return None
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    return None
                validated.append(vector)
            embeddings = validated
        result["embeddings"] = embeddings
    return result


def salva(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
    texts: Sequence[str],
    metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    embeddings: Optional[Sequence[Sequence[float]]] = None,
    *,
    document_metadata: Mapping[str, Any] | None = None,
) -> None:
    percorso = (
        cache_root()
        / f"{chiave(testo, chunker_type, chunker_params, embed_model, document_metadata)}.pkl"
    )
    dato = {
        "texts": list(texts),
        "metadatas": [dict(m) for m in metadatas] if metadatas else None,
        "embeddings": list(embeddings) if embeddings else None,
    }
    temporaneo = percorso.with_suffix(".tmp")
    with temporaneo.open("wb") as fh:
        pickle.dump(dato, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporaneo, percorso)
