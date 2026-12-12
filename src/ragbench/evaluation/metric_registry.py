"""Single registry mapping evaluation phases to their existing implementations."""

from ragbench.evaluation import metrics

METRIC_REGISTRY = {
    "chunking": metrics.calcola_metriche_chunking,
    "retrieval": metrics.calcola_metriche_retrieval,
    "reranking": metrics.calcola_metriche_reranking,
    "query_processing": metrics.calcola_metriche_query_processing,
    "prompting": metrics.calcola_metriche_generazione,
}

__all__ = ["METRIC_REGISTRY"]
