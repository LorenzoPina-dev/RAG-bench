"""Compatibility facade for the canonical experiment library."""

from ragbench.experiments import (
    BASELINE_TOP_K,
    MODULI,
    RECOMMENDED_BENCHMARK_SUBSETS,
    SUBSET_PROFILES,
    configurazioni_esperimento,
    esegui_esperimento,
    modulo_livello,
    profilo_subset,
)

__all__ = [
    "BASELINE_TOP_K",
    "MODULI",
    "RECOMMENDED_BENCHMARK_SUBSETS",
    "SUBSET_PROFILES",
    "configurazioni_esperimento",
    "esegui_esperimento",
    "modulo_livello",
    "profilo_subset",
]
