"""Livello 2 — retrieval.

Confronta dense, sparse e hybrid a parità di chunking, facendo uno sweep di K.
Produce il pool di candidati che il livello di reranking può riusare così com'è.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import chunking_scelto, config

LIVELLO = "retrieval"
NOMI = {"retrieval", "experiment_2", "esperimento_2"}


def configurazioni(
    prof: Dict[str, Any],
    dataset_config: Optional[str],
    nome: str,
) -> List[Any]:
    chunker, kwargs = chunking_scelto(
        "recursive",
        {
            "chunk_size": prof["chunk_size"],
            "chunk_overlap": prof["chunk_overlap"],
        },
    )
    return [
        config(
            f"{strategia}_top{top_k}",
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval=strategia,
            top_k=top_k,
        )
        for strategia in ("dense", "sparse", "hybrid")
        for top_k in prof["k_sweep"]
    ]
