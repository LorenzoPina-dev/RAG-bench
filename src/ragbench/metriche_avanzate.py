"""Compatibility exports for the former advanced-metrics module."""
from ragbench.metrics import (
    calcola_metriche_chunking,
    calcola_metriche_embedding,
    calcola_metriche_generazione,
    calcola_metriche_query_processing,
    calcola_metriche_reranking,
    descriptive_stats,
)

__all__ = [
    "calcola_metriche_chunking", "calcola_metriche_embedding",
    "calcola_metriche_generazione", "calcola_metriche_query_processing",
    "calcola_metriche_reranking", "descriptive_stats",
]
