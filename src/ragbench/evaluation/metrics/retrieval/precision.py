"""Precision@K."""

from collections.abc import Sequence

from .core import calcola_metriche_livello


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int):
    return calcola_metriche_livello(
        retrieved_ids, relevant_ids, k, level="chunk"
    ).metrics["precision"]
