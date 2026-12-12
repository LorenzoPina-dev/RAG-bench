"""F1@K derived from the shared Precision@K and Recall@K values."""

from collections.abc import Sequence

from .core import calcola_metriche_livello


def f1_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int):
    metrics = calcola_metriche_livello(
        retrieved_ids, relevant_ids, k, level="chunk"
    ).metrics
    precision = metrics["precision"]
    recall = metrics["recall"]
    if precision is None or recall is None:
        return None
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
