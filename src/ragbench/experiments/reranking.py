"""Livello 3 — reranking.

Baseline e reranker ricevono lo stesso pool di candidati: la baseline prende i
primi ``rerank_top_n``, il reranker riordina lo stesso pool.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import ragbench.config as config
from .base import chunking_scelto, config as crea

LIVELLO = "reranking"
NOMI = {"reranking", "experiment_3", "esperimento_3"}


def configurazioni(
    prof: Dict[str, Any],
    dataset_config: Optional[str],
    nome: str,
) -> List[Any]:
    cand_k = prof["candidate_k"]
    rerank_n = prof["rerank_top_n"]
    chunker, kwargs = chunking_scelto(
        "recursive",
        {
            "chunk_size": prof["chunk_size"],
            "chunk_overlap": prof["chunk_overlap"],
        },
    )

    def variante(nome_config: str, **extra: Any):
        return crea(
            nome_config,
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval="hybrid",
            top_k=rerank_n,
            candidate_k=cand_k,
            sparse_top_k=cand_k,
            **extra,
        )

    configs = [
        variante(f"baseline_pool{cand_k}_top{rerank_n}"),
        variante(
            f"cross_encoder_pool{cand_k}_top{rerank_n}",
            reranker="cross_encoder",
            rerank_top_n=rerank_n,
        ),
        variante(
            f"llm_pool{cand_k}_top{rerank_n}",
            reranker="llm",
            rerank_top_n=rerank_n,
        ),
    ]
    if config.ENABLE_FLASHRANK:
        configs.append(
            variante(
                f"flashrank_pool{cand_k}_top{rerank_n}",
                reranker="flashrank",
                rerank_top_n=rerank_n,
            )
        )
    return configs
