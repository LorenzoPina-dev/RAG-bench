"""RAGBench dataset loading, normalization, splitting, and validation."""

from .huggingface import load_ragbench
from .loader import (
    assegna_chunk_ids,
    carica_campioni_normalizzati,
    costruisci_documenti,
    normalizza_campione,
)
from .normalization import canonicalize_task_records
from .schemas import DatasetSample
from .splitting import (
    select_common_cohort,
    select_individual_cohorts,
    select_indices,
)
from .validation import audit_huggingface_dataset, audit_records

carica_ragbench = load_ragbench
seleziona_indici = select_indices

__all__ = [
    "DatasetSample",
    "assegna_chunk_ids",
    "audit_huggingface_dataset",
    "audit_records",
    "canonicalize_task_records",
    "carica_campioni_normalizzati",
    "carica_ragbench",
    "costruisci_documenti",
    "normalizza_campione",
    "select_common_cohort",
    "select_individual_cohorts",
    "select_indices",
    "seleziona_indici",
    "load_ragbench",
]
