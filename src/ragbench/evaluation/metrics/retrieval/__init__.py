"""Retrieval metrics with one shared ties-aware ranking implementation."""

from .core import (
    NOMI_METRICHE,
    MetricheRetrieval,
    aggrega_metriche,
    calcola_con_ir_measures,
    calcola_metriche_livello,
    calcola_metriche_ranking_con_pareggi,
    calcola_metriche_retrieval,
    deduplica_ids,
    estrai_relevant_ids,
    estrai_retrieved_ids,
    valuta_retrieval_campione,
)
from .f1 import f1_at_k
from .hit_rate import hit_rate_at_k
from .map import map_at_k
from .mrr import mrr_at_k
from .ndcg import ndcg_at_k
from .precision import precision_at_k
from .recall import recall_at_k

__all__ = [
    "NOMI_METRICHE",
    "MetricheRetrieval",
    "aggrega_metriche",
    "calcola_con_ir_measures",
    "calcola_metriche_livello",
    "calcola_metriche_ranking_con_pareggi",
    "calcola_metriche_retrieval",
    "deduplica_ids",
    "estrai_relevant_ids",
    "estrai_retrieved_ids",
    "f1_at_k",
    "hit_rate_at_k",
    "map_at_k",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "valuta_retrieval_campione",
]
