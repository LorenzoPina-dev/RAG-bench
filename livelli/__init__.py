"""Livelli sperimentali della pipeline RAG.

Ogni modulo espone ``LIVELLO``, ``NOMI`` e ``configurazioni(prof, subset, nome)``.
Questo package fa da registro e da esecutore unico: la CLI e gli script non
devono conoscere i dettagli dei singoli livelli.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import config
from data import costruisci_documenti
from framework_base import IndiceRAG, costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, config_dict_run, valuta_su_dataset

from . import chunking, composizione, context_budget, prompting, query_processing, reranking, retrieval
from .base import BASELINE_TOP_K, SUBSET_PROFILES, profilo_subset

MODULI = (
    chunking,
    retrieval,
    reranking,
    query_processing,
    prompting,
    context_budget,
    composizione,
)


def modulo_livello(nome: str):
    nome = (nome or "").strip().lower()
    for modulo in MODULI:
        if nome in modulo.NOMI:
            return modulo
    disponibili = sorted({n for m in MODULI for n in m.NOMI})
    raise ValueError(
        f"Esperimento sconosciuto: {nome}. Disponibili: {', '.join(disponibili)}"
    )


def configurazioni_esperimento(
    nome: str, dataset_config: Optional[str] = None
) -> List[ConfigEsperimento]:
    modulo = modulo_livello(nome)
    return modulo.configurazioni(
        profilo_subset(dataset_config), dataset_config, nome
    )


def esegui_esperimento(
    nome: str,
    samples: List[Any],
    salva: bool = True,
    esegui_ragas: Optional[bool] = None,
    resume: bool = False,
    solo_config: Optional[str] = None,
    dataset_config: Optional[str] = None,
    retrieval_only: bool = False,
    dataset_load_and_audit_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Esegue tutte le configurazioni del livello.

    L'indice (chunk + embedding) è condiviso tra configurazioni con lo stesso
    chunker. I risultati intermedi sono persistiti da ``artefatti`` e riusati
    dai livelli successivi quando gli ingredienti coincidono.
    """
    from runs import RunStore

    documents = costruisci_documenti(samples)
    store = RunStore()
    risultati: List[Dict[str, Any]] = []
    indici: Dict[Tuple[str, str], IndiceRAG] = {}

    try:
        for cfg in configurazioni_esperimento(nome, dataset_config=dataset_config):
            cfg.retrieval_mode = config.RETRIEVAL_MODE
            if solo_config and cfg.nome != solo_config:
                continue
            if retrieval_only:
                cfg.retrieval_only = True
            config_dict = config_dict_run(
                cfg,
                dataset_subset=dataset_config,
                num_samples=len(samples),
            )
            config_hash = store.hash_config(config_dict)
            if resume:
                esistente = store.cerca_completata(nome, config_hash)
                if esistente:
                    print(f"[skip] {cfg.nome}: run completata {esistente}")
                    risultati.append(store.carica_risultati(esistente) or {})
                    continue

            print(f"\n### {nome}: {cfg.nome}")
            chiave_indice = (
                cfg.chunker,
                json.dumps(cfg.chunker_kwargs, sort_keys=True, default=str),
            )
            indice = indici.get(chiave_indice)
            if indice is None:
                # Un solo indice in memoria per volta: con Qdrant :memory: le
                # collezioni restano allocate finché vive il client.
                for vecchio in indici.values():
                    vecchio.chiudi(force=True)
                indici.clear()
                if config.RETRIEVAL_MODE == "per_question":
                    from framework_base import costruisci_nodi

                    nodi, engine, alignments = costruisci_nodi(
                        documents,
                        chunker_type=cfg.chunker,
                        samples=samples,
                        **cfg.chunker_kwargs,
                    )
                    indice = IndiceRAG(
                        index=None,
                        nodes=nodi,
                        collection_name="",
                        client=None,
                        vector_store=None,
                        chunker_type=cfg.chunker,
                        chunker_kwargs=dict(cfg.chunker_kwargs),
                        persist=False,
                        alignment_engine=engine,
                        alignments=alignments,
                    )
                else:
                    indice = costruisci_indice(
                        documents,
                        chunker_type=cfg.chunker,
                        collection_prefix=f"ragbench_{nome}",
                        samples=samples,
                        dataset_config=dataset_config,
                        **cfg.chunker_kwargs,
                    )
                indici[chiave_indice] = indice

            pipeline = PipelineRAG(
                indice,
                cfg,
                samples=samples,
                dataset_config=dataset_config,
                scrivi_artefatti=salva,
                esperimento=nome,
            )
            risultati.append(
                valuta_su_dataset(
                    pipeline,
                    samples,
                    esperimento=nome,
                    salva=salva,
                    esegui_ragas=esegui_ragas,
                    dataset_config=dataset_config,
                    dataset_load_and_audit_s=dataset_load_and_audit_s,
                )
            )
    finally:
        for indice in indici.values():
            indice.chiudi()
    return risultati


__all__ = [
    "BASELINE_TOP_K",
    "MODULI",
    "SUBSET_PROFILES",
    "configurazioni_esperimento",
    "esegui_esperimento",
    "modulo_livello",
    "profilo_subset",
]
