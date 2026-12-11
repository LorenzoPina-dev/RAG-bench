"""Livello 1 — chunking.

Misura l'effetto della granularità dei chunk. La grid usa sempre lo stesso
retriever e lo stesso K, così l'unica variabile è il chunking.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from .base import BASELINE_RETRIEVAL, config, valori_env

LIVELLO = "chunking"
NOMI = {"baseline", "chunking", "chunking_grid", "chunk_grid"}

DIMENSIONI_DEFAULT = "64,128,256"
METODI_DEFAULT = "fixed,recursive,semantic"


def _config_chunking(nome: str, chunker: str, kwargs: Dict[str, Any], k: int):
    return config(
        nome,
        chunker=chunker,
        chunker_kwargs=kwargs,
        retrieval=BASELINE_RETRIEVAL,
        top_k=k,
    )


def configurazioni(
    prof: Dict[str, Any],
    dataset_config: Optional[str],
    nome: str,
) -> List[Any]:
    nome = nome.lower()
    top_k = prof["top_k"]

    if nome == "baseline":
        return [
            _config_chunking(
                f"baseline_recursive{prof['chunk_size']}_hybrid_top{top_k}",
                "recursive",
                {
                    "chunk_size": prof["chunk_size"],
                    "chunk_overlap": prof["chunk_overlap"],
                },
                top_k,
            )
        ]

    # Grid: stesse dimensioni per entrambi i subset, override da ambiente.
    dimensioni = [
        int(x)
        for x in os.getenv("CHUNK_GRID_SIZES", DIMENSIONI_DEFAULT).split(",")
        if x.strip()
    ]
    metodi = set(valori_env("CHUNK_GRID_METHODS", METODI_DEFAULT))
    k_grid = int(os.getenv("CHUNK_GRID_TOP_K", str(top_k)))

    configs: List[Any] = []
    for size in dimensioni:
        overlap = round(size * 0.20)
        if "fixed" in metodi:
            configs.append(
                _config_chunking(
                    f"fixed_{size}_{overlap}",
                    "fixed",
                    {"chunk_size": size, "chunk_overlap": overlap},
                    k_grid,
                )
            )
        if "recursive" in metodi:
            configs.append(
                _config_chunking(
                    f"recursive_{size}_{overlap}",
                    "recursive",
                    {"chunk_size": size, "chunk_overlap": overlap},
                    k_grid,
                )
            )
        if "semantic" in metodi:
            configs.append(
                _config_chunking(
                    f"semantic_{size}_p85",
                    "semantic",
                    {
                        "semantic_buffer_size": 1,
                        "semantic_threshold": 85,
                        "max_chunk_size": size,
                    },
                    k_grid,
                )
            )
    return configs
