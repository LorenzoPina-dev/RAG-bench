"""Livello 5 — prompting e generazione.

Retrieval e chunking restano fissi; cambia solo il prompt usato dal
synthesizer. Le risposte e le metriche RAGAS sono l'output del livello.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import chunking_scelto, config

LIVELLO = "prompting"
NOMI = {"prompting", "experiment_5", "esperimento_5"}

PROMPT = ("zero_shot", "few_shot", "structured", "context_formatting")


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
    return [
        config(
            prompt,
            chunker=chunker,
            chunker_kwargs=kwargs,
            retrieval="hybrid",
            top_k=top_k,
            prompting=prompt,
        )
        for prompt in PROMPT
    ]
