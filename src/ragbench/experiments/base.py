"""Pezzi comuni ai livelli della pipeline.

Un livello è una fase sperimentale (chunking, retrieval, reranking, ...) con
un proprio modulo, le proprie configurazioni e i propri risultati intermedi.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import ragbench.config as _config
from ragbench.pipeline.types import ConfigEsperimento

# Profili dei due subset del benchmark.
# (chunk_size, chunk_overlap, top_k, candidate_k, rerank_top_n, k_sweep)
SUBSET_PROFILES: Dict[str, Dict[str, Any]] = {
    "techqa": {
        "chunk_size": 128,
        "chunk_overlap": 26,
        "top_k": 10,
        "candidate_k": 20,
        "rerank_top_n": 10,
        "k_sweep": (5, 10, 20),
        "long_context": True,
    },
    "cuad": {
        "chunk_size": 256,
        "chunk_overlap": 51,
        "top_k": 20,
        "candidate_k": 30,
        "rerank_top_n": 20,
        "k_sweep": (5, 10, 20, 30),
        "long_context": True,
    },
}

BASELINE_RETRIEVAL = "hybrid"
BASELINE_TOP_K = 5


def profilo_subset(dataset_config: Optional[str] = None) -> Dict[str, Any]:
    nome = (dataset_config or _config.RAGBENCH_CONFIG or "").strip().lower()
    return dict(SUBSET_PROFILES.get(nome, SUBSET_PROFILES["techqa"]))


def chunking_scelto(
    default_chunker: str, default_kwargs: Dict[str, Any]
) -> Tuple[str, Dict[str, Any]]:
    """Applica l'override RAGBENCH_CHUNKER* alle fasi dopo la gridsearch."""
    nome = (_config.RAGBENCH_CHUNKER or "").strip().lower()
    if not nome:
        return default_chunker, dict(default_kwargs)
    size = _config.RAGBENCH_CHUNK_SIZE or default_kwargs.get("chunk_size") or 64
    if nome == "sentence":
        return "sentence", {}
    if nome == "semantic":
        return "semantic", {
            "semantic_buffer_size": 1,
            "semantic_threshold": 0.75,
            "max_chunk_size": int(size),
        }
    overlap = _config.RAGBENCH_CHUNK_OVERLAP
    if overlap is None:
        overlap = round(int(size) * 0.20)
    return nome, {"chunk_size": int(size), "chunk_overlap": int(overlap)}


def config(
    nome: str,
    *,
    chunker: str,
    chunker_kwargs: Dict[str, Any],
    retrieval: str = BASELINE_RETRIEVAL,
    top_k: int,
    **extra: Any,
) -> ConfigEsperimento:
    """Configurazione di un livello, con i campi comuni già impostati."""
    campi: Dict[str, Any] = {
        "chunker": chunker,
        "chunker_kwargs": dict(chunker_kwargs),
        "retrieval": retrieval,
        "top_k": top_k,
        "sparse_top_k": top_k,
    }
    campi.update(extra)
    return ConfigEsperimento(nome=nome, **campi)


def valori_env(nome: str, default: str) -> Tuple[str, ...]:
    grezzo = os.getenv(nome, default)
    return tuple(
        valore.strip().lower() for valore in grezzo.split(",") if valore.strip()
    )
