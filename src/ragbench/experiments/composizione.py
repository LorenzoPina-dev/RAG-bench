"""Livello 6 — composizione cumulativa delle tecniche.

Ogni configurazione aggiunge una sola tecnica alla precedente, così si vede
quale gradino porta il guadagno. ``best_generation`` è la configurazione
descrittiva finale (solo prompt strutturato sul chunker vincente).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import ragbench.config as config
from .base import chunking_scelto, config as crea

LIVELLO = "composizione"
NOMI = {"best_pipeline", "top_pipeline", "best_generation", "best_of_study"}

CHUNKER_VINCENTE = {"techqa": (256, 51), "cuad": (256, 51)}
TOP_K_VINCENTE = {"techqa": 10, "cuad": 20}


def configurazioni(
    prof: Dict[str, Any],
    dataset_config: Optional[str],
    nome: str,
) -> List[Any]:
    subset = (dataset_config or config.RAGBENCH_CONFIG or "").strip().lower()
    nome = nome.lower()

    if nome in {"best_generation", "best_of_study"}:
        if subset not in CHUNKER_VINCENTE:
            raise ValueError(
                f"best_generation non ha un profilo per {subset!r}; "
                f"disponibili: {', '.join(sorted(CHUNKER_VINCENTE))}"
            )
        size, overlap = CHUNKER_VINCENTE[subset]
        k = TOP_K_VINCENTE[subset]
        if config.RAGBENCH_TOP_K:
            k = int(config.RAGBENCH_TOP_K)
        chunker, kwargs = chunking_scelto(
            "recursive", {"chunk_size": size, "chunk_overlap": overlap}
        )
        return [
            crea(
                "best_structured",
                chunker=chunker,
                chunker_kwargs=kwargs,
                retrieval="hybrid",
                top_k=k,
                prompting="structured",
            )
        ]

    if subset not in CHUNKER_VINCENTE:
        size, overlap = prof["chunk_size"], prof["chunk_overlap"]
        best_top_k = max(prof["k_sweep"])
    else:
        size, overlap = CHUNKER_VINCENTE[subset]
        best_top_k = TOP_K_VINCENTE[subset]
    if config.RAGBENCH_TOP_K:
        best_top_k = int(config.RAGBENCH_TOP_K)
    pool_k = max(prof["candidate_k"], best_top_k + 10)
    if config.RAGBENCH_POOL:
        pool_k = int(config.RAGBENCH_POOL)
    chunker, kwargs = chunking_scelto(
        "recursive", {"chunk_size": size, "chunk_overlap": overlap}
    )

    def variante(nome_config: str, **extra: Any):
        return crea(
            nome_config,
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval="hybrid",
            **extra,
        )

    top_k_base = prof["top_k"]
    return [
        variante(
            f"control_hybrid_top{top_k_base}",
            top_k=top_k_base,
            prompting="zero_shot",
        ),
        variante(
            f"retrieval_hybrid_top{best_top_k}",
            top_k=best_top_k,
            prompting="zero_shot",
        ),
        variante(
            f"rerank_ce_pool{pool_k}_top{best_top_k}",
            top_k=best_top_k,
            candidate_k=pool_k,
            sparse_top_k=pool_k,
            reranker="cross_encoder",
            rerank_top_n=best_top_k,
            prompting="zero_shot",
        ),
        variante(
            f"hyde_rerank_ce_pool{pool_k}_top{best_top_k}",
            top_k=best_top_k,
            candidate_k=pool_k,
            sparse_top_k=pool_k,
            reranker="cross_encoder",
            rerank_top_n=best_top_k,
            query_transform="hyde",
            prompting="zero_shot",
        ),
        variante(
            f"top_structured_hyde_pool{pool_k}_top{best_top_k}",
            top_k=best_top_k,
            candidate_k=pool_k,
            sparse_top_k=pool_k,
            reranker="cross_encoder",
            rerank_top_n=best_top_k,
            query_transform="hyde",
            prompting="structured",
        ),
        variante(
            f"top_structured_nohyde_pool{pool_k}_top{best_top_k}",
            top_k=best_top_k,
            candidate_k=pool_k,
            sparse_top_k=pool_k,
            reranker="cross_encoder",
            rerank_top_n=best_top_k,
            prompting="structured",
        ),
    ]
