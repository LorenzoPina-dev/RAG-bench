"""Livello 4 — query processing.

La query viene trasformata prima del retrieval (rewriting, espansione, HyDE,
decomposizione). Il corpus e il retriever restano fissi.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import chunking_scelto, config

LIVELLO = "query_processing"
NOMI = {"query_processing", "experiment_4", "esperimento_4"}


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
    top_k = prof["top_k"]

    def variante(nome_config: str, transform: Optional[str]):
        return config(
            nome_config,
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval="hybrid",
            top_k=top_k,
            query_transform=transform,
        )

    return [
        variante("baseline", None),
        variante("query_rewriting", "rewriting"),
        variante("query_expansion", "expansion"),
        variante("hyde", "hyde"),
        variante("query_decomposition", "decomposition"),
    ]
