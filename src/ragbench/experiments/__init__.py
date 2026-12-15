"""Livelli sperimentali della pipeline RAG.

Ogni modulo espone ``LIVELLO``, ``NOMI`` e ``configurazioni(prof, subset, nome)``.
Questo package fa da registro e da esecutore unico: la CLI e gli script non
devono conoscere i dettagli dei singoli livelli.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ragbench import config
from ragbench.pipeline.types import ConfigEsperimento

from . import (
    chunking,
    composizione,
    context_budget,
    prompting,
    query_processing,
    reranking,
    retrieval,
)
from .ablation import ablation_configs
from .base import BASELINE_TOP_K, SUBSET_PROFILES, profilo_subset
from .comparison import paired_differences
from .factorial import full_factorial
from .scheduler import schedule_phases

RECOMMENDED_BENCHMARK_SUBSETS = (
    "techqa",
    "cuad",
    "msmarco",
    "covidqa",
    "hotpotqa",
    "pubmedqa",
    "expertqa",
)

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
    nome: str, dataset_config: str | None = None
) -> list[ConfigEsperimento]:
    modulo = modulo_livello(nome)
    return modulo.configurazioni(profilo_subset(dataset_config), dataset_config, nome)


def esegui_esperimento(
    nome: str,
    samples: list[Any],
    salva: bool = True,
    esegui_ragas: bool | None = None,
    resume: bool = False,
    solo_config: str | None = None,
    dataset_config: str | None = None,
    retrieval_only: bool = False,
    dataset_load_and_normalize_s: float | None = None,
    configurations: Sequence[ConfigEsperimento] | None = None,
    index_observer: Callable[[ConfigEsperimento, Any], None] | None = None,
    index_factory: Callable[[ConfigEsperimento], Any] | None = None,
    stage_inputs: Mapping[int, Mapping[str, Any]] | None = None,
    on_result: Callable[[ConfigEsperimento, Mapping[str, Any]], None] | None = None,
    retrieval_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Esegue tutte le configurazioni del livello.

    L'indice (chunk + embedding) è condiviso tra configurazioni con lo stesso
    chunker. ``index_factory`` permette di riutilizzare nodi da un artifact
    persistito invece di eseguire di nuovo il chunker.
    """
    from ragbench.datasets.loader import costruisci_documenti
    from ragbench.framework import IndiceRAG, costruisci_indice
    from ragbench.pipeline.evaluation import valuta_su_dataset
    from ragbench.pipeline.executor import PipelineRAG
    from ragbench.runner import config_dict_run
    from ragbench.storage.runs import RunStore

    documents = costruisci_documenti(samples)
    store = RunStore()
    risultati: list[dict[str, Any]] = []
    # During staged runs, the same selected chunks may be indexed with both
    # cosine and dot-product distance. Keep these two variants warm instead
    # of deleting/rebuilding the first one when the second is constructed.
    # The legacy chunking path retains its one-index memory policy.
    indici: OrderedDict[tuple[str, str, str], IndiceRAG] = OrderedDict()

    try:
        configs = (
            list(configurations)
            if configurations is not None
            else configurazioni_esperimento(nome, dataset_config=dataset_config)
        )
        for cfg in configs:
            cfg.retrieval_mode = retrieval_mode or config.RETRIEVAL_MODE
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
                cfg.retrieval_similarity,
            )
            indice = indici.get(chiave_indice)
            if indice is not None:
                indici.move_to_end(chiave_indice)
            if indice is None:
                # The staged index_factory consumes already persisted chunks.
                # Keep at most two distance variants (normally cosine + dot)
                # warm; the regular chunking path keeps its previous one-index
                # policy to avoid retaining multiple large in-memory corpora.
                if index_factory is None:
                    for vecchio in indici.values():
                        vecchio.chiudi(force=True)
                    indici.clear()
                elif len(indici) >= 2:
                    _old_key, vecchio = indici.popitem(last=False)
                    vecchio.chiudi(force=True)
                if index_factory is not None:
                    indice = index_factory(cfg)
                elif cfg.retrieval_mode == "per_question":
                    from ragbench.framework import costruisci_nodi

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
                        vector_similarity=cfg.retrieval_similarity,
                        **cfg.chunker_kwargs,
                    )
                indici[chiave_indice] = indice

            # Each configuration needs its own persisted chunk rows, even when
            # the physical index is reused from a previous configuration.
            if index_observer is not None:
                index_observer(cfg, indice)

            pipeline = PipelineRAG(
                indice,
                cfg,
                samples=samples,
                stage_inputs=stage_inputs,
                dataset_config=dataset_config,
                scrivi_artefatti=salva,
                esperimento=nome,
            )
            result = valuta_su_dataset(
                pipeline,
                samples,
                esperimento=nome,
                salva=salva,
                esegui_ragas=esegui_ragas,
                dataset_config=dataset_config,
                dataset_load_and_audit_s=dataset_load_and_normalize_s,
            )
            risultati.append(result)
            if on_result is not None:
                on_result(cfg, result)
    finally:
        for indice in indici.values():
            indice.chiudi()
    return risultati


__all__ = [
    "BASELINE_TOP_K",
    "MODULI",
    "RECOMMENDED_BENCHMARK_SUBSETS",
    "SUBSET_PROFILES",
    "ablation_configs",
    "configurazioni_esperimento",
    "esegui_esperimento",
    "full_factorial",
    "modulo_livello",
    "paired_differences",
    "profilo_subset",
    "schedule_phases",
]
