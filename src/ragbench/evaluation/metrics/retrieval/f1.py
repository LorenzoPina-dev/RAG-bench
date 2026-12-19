"""F1@K derived from the shared Precision@K and Recall@K values."""

from collections.abc import Sequence

from .core import calcola_metriche_livello


def f1_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int):
    return calcola_metriche_livello(
        retrieved_ids, relevant_ids, k, level="chunk"
    ).metrics["f1"]
