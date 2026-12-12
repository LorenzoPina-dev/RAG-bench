"""Public metrics API, grouped by evaluation level."""
from .common import descriptive_stats, percentile
from .retrieval import (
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
from .ragas import (
    _converti_risultato_ragas,
    calcola_metriche_ragas,
    calcola_trace_sentence_proxy,
    costruisci_campioni_ragas,
    costruisci_llm_ragas,
    valuta_con_ragas,
)
from .performance import PerformanceProfiler, ProfilerPerformance, rileva_gpu
from .chunking import calcola_metriche_chunking
from .embedding import calcola_metriche_embedding
from .query_processing import calcola_metriche_query_processing
from .reranking import calcola_metriche_reranking
from .generation import calcola_metriche_generazione

__all__ = [
    "descriptive_stats", "percentile", "NOMI_METRICHE", "MetricheRetrieval",
    "aggrega_metriche", "calcola_con_ir_measures", "calcola_metriche_livello",
    "calcola_metriche_ranking_con_pareggi", "calcola_metriche_retrieval",
    "deduplica_ids", "estrai_relevant_ids", "estrai_retrieved_ids",
    "valuta_retrieval_campione", "calcola_metriche_ragas",
    "calcola_trace_sentence_proxy", "costruisci_campioni_ragas",
    "costruisci_llm_ragas", "valuta_con_ragas", "PerformanceProfiler",
    "ProfilerPerformance", "rileva_gpu", "calcola_metriche_chunking",
    "calcola_metriche_embedding", "calcola_metriche_query_processing",
    "calcola_metriche_reranking", "calcola_metriche_generazione",
]
