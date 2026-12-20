"""Chunking metric core plus focused metric-section accessors."""

from .coherence import coherence_metrics
from .core import (
    calcola_metriche_chunking,
    calcola_metriche_chunking_comune,
    calcola_metriche_chunking_gold,
)
from .coverage import coverage_metrics
from .fragmentation import fragmentation_metrics
from .overlap import overlap_metrics
from .size import size_metrics

__all__ = [
    "calcola_metriche_chunking",
    "calcola_metriche_chunking_comune",
    "calcola_metriche_chunking_gold",
    "coherence_metrics",
    "coverage_metrics",
    "fragmentation_metrics",
    "overlap_metrics",
    "size_metrics",
]
