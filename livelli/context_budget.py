"""Level — fixed-context-budget retrieval comparison.

All configurations use the same chunking, hybrid retriever and top-K. Only
the maximum context-token budget changes. Whole ranked chunks are retained;
the runner drops the first over-budget chunk and all lower-ranked results.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import chunking_scelto, config, valori_env

LIVELLO = "context_budget"
NOMI = {"context_budget", "fixed_context_budget", "experiment_6", "esperimento_6"}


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
    top_k = int(prof["top_k"])
    budgets = [int(value) for value in valori_env("CONTEXT_BUDGETS", "512,1024,2048")]
    if any(value < 1 for value in budgets):
        raise ValueError("CONTEXT_BUDGETS deve contenere interi positivi")
    return [
        config(
            f"hybrid_top{top_k}_budget{budget}",
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval="hybrid",
            top_k=top_k,
            context_budget_tokens=budget,
        )
        for budget in budgets
    ]
