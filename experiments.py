"""Factory delle configurazioni e orchestrazione degli esperimenti.

Le funzioni qui centralizzano la baseline e mantengono una sola variabile
sperimentale per esperimento. La CLI e gli script storici usano le stesse
configurazioni.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import config
from data import costruisci_documenti
from framework_base import IndiceRAG, costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, config_dict_run, valuta_su_dataset

# Subset consigliati per un benchmark completo (lunghi + medi + brevi non saturi)
RECOMMENDED_BENCHMARK_SUBSETS = (
    "techqa",
    "cuad",
    "msmarco",
    "covidqa",
    "hotpotqa",
    "pubmedqa",
    "expertqa",
)

# Profili (chunk_size, chunk_overlap, top_k, candidate_k, rerank_top_n, k_sweep)
# ricavati dall'analisi statica in results/dataset_analysis/recommendations.csv
# per evitare saturazione (Triv.@K) in modalità controlled.
SUBSET_PROFILES: Dict[str, Dict[str, Any]] = {
    "techqa": {
        "chunk_size": 128,
        "chunk_overlap": 32,
        "top_k": 5,
        "candidate_k": 15,
        "rerank_top_n": 5,
        "k_sweep": (3, 5, 10),
        "long_context": True,
    },
    "cuad": {
        "chunk_size": 256,
        "chunk_overlap": 64,
        "top_k": 5,
        "candidate_k": 15,
        "rerank_top_n": 5,
        "k_sweep": (3, 5, 10),
        "long_context": True,
    },
    "msmarco": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 5,
        "candidate_k": 10,
        "rerank_top_n": 3,
        "k_sweep": (3, 5, 10),
        "long_context": False,
    },
    "expertqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 5,
        "candidate_k": 10,
        "rerank_top_n": 3,
        "k_sweep": (3, 5, 10),
        "long_context": False,
    },
    "delucionqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 5,
        "candidate_k": 10,
        "rerank_top_n": 3,
        "k_sweep": (3, 5, 10),
        "long_context": False,
    },
    "covidqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 8,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
    "hotpotqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 8,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
    "pubmedqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 8,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
    "emanual": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 8,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
    "finqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 5,
        "candidate_k": 10,
        "rerank_top_n": 3,
        "k_sweep": (3, 5, 10),
        "long_context": False,
    },
    "hagrid": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 6,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
    "tatqa": {
        "chunk_size": 64,
        "chunk_overlap": 16,
        "top_k": 3,
        "candidate_k": 6,
        "rerank_top_n": 3,
        "k_sweep": (2, 3, 5),
        "long_context": False,
    },
}

_DEFAULT_PROFILE = {
    "chunk_size": 64,
    "chunk_overlap": 16,
    "top_k": 3,
    "candidate_k": 8,
    "rerank_top_n": 3,
    "k_sweep": (2, 3, 5),
    "long_context": False,
}

BASELINE_CHUNKER = {
    "chunker": "recursive",
    "chunker_kwargs": {"chunk_size": 64, "chunk_overlap": 16},
}
BASELINE_RETRIEVAL = "hybrid"
BASELINE_TOP_K = 5


def profilo_subset(dataset_config: Optional[str] = None) -> Dict[str, Any]:
    nome = (dataset_config or config.RAGBENCH_CONFIG or "").strip().lower()
    return dict(SUBSET_PROFILES.get(nome, _DEFAULT_PROFILE))


def baseline_config(
    nome: str = "baseline", dataset_config: Optional[str] = None
) -> ConfigEsperimento:
    prof = profilo_subset(dataset_config)
    return ConfigEsperimento(
        nome=nome,
        chunker="recursive",
        chunker_kwargs={
            "chunk_size": prof["chunk_size"],
            "chunk_overlap": prof["chunk_overlap"],
        },
        retrieval=BASELINE_RETRIEVAL,
        top_k=prof["top_k"],
        sparse_top_k=prof["top_k"],
    )


def configurazioni_esperimento(
    nome: str, dataset_config: Optional[str] = None
) -> List[ConfigEsperimento]:
    nome = nome.lower()
    prof = profilo_subset(dataset_config)
    base_kwargs = {
        "chunk_size": prof["chunk_size"],
        "chunk_overlap": prof["chunk_overlap"],
    }
    top_k_base = prof["top_k"]

    if nome in ("baseline", "experiment_0", "esperimento_0"):
        return [
            baseline_config(
                f"baseline_recursive{prof['chunk_size']}_hybrid_top{top_k_base}",
                dataset_config=dataset_config,
            )
        ]

    if nome in ("chunking", "experiment_1", "esperimento_1"):
        configs = [
            ConfigEsperimento(
                nome="fixed_64_16",
                chunker="fixed",
                chunker_kwargs={"chunk_size": 64, "chunk_overlap": 16},
                top_k=top_k_base,
                sparse_top_k=top_k_base,
            ),
            ConfigEsperimento(
                nome="recursive_64_16",
                chunker="recursive",
                chunker_kwargs={"chunk_size": 64, "chunk_overlap": 16},
                top_k=top_k_base,
                sparse_top_k=top_k_base,
            ),
            ConfigEsperimento(
                nome="recursive_128_32",
                chunker="recursive",
                chunker_kwargs={"chunk_size": 128, "chunk_overlap": 32},
                top_k=top_k_base,
                sparse_top_k=top_k_base,
            ),
            ConfigEsperimento(
                nome="sentence_window_1",
                chunker="sentence",
                chunker_kwargs={"sentence_window": 1},
                top_k=top_k_base,
                sparse_top_k=top_k_base,
            ),
            ConfigEsperimento(
                nome="semantic_buffer_1_p85",
                chunker="semantic",
                chunker_kwargs={
                    "semantic_buffer_size": 1,
                    "semantic_threshold": 85,
                    "max_chunk_size": max(256, prof["chunk_size"] * 2),
                },
                top_k=top_k_base,
                sparse_top_k=top_k_base,
            ),
        ]
        if prof["long_context"]:
            configs.extend(
                [
                    ConfigEsperimento(
                        nome="recursive_256_64",
                        chunker="recursive",
                        chunker_kwargs={"chunk_size": 256, "chunk_overlap": 64},
                        top_k=top_k_base,
                        sparse_top_k=top_k_base,
                    ),
                    ConfigEsperimento(
                        nome="recursive_512_102",
                        chunker="recursive",
                        chunker_kwargs={"chunk_size": 512, "chunk_overlap": 102},
                        top_k=top_k_base,
                        sparse_top_k=top_k_base,
                    ),
                    ConfigEsperimento(
                        nome="hierarchical_2048_512_128",
                        chunker="hierarchical",
                        chunker_kwargs={"chunk_sizes": [2048, 512, 128]},
                        top_k=top_k_base,
                        sparse_top_k=top_k_base,
                    ),
                ]
            )
        return configs

    if nome in ("retrieval", "experiment_2", "esperimento_2"):
        out = []
        for strategia in ("dense", "sparse", "hybrid"):
            for top_k in prof["k_sweep"]:
                out.append(
                    ConfigEsperimento(
                        nome=f"{strategia}_top{top_k}",
                        chunker="recursive",
                        chunker_kwargs=dict(base_kwargs),
                        retrieval=strategia,
                        top_k=top_k,
                        sparse_top_k=top_k,
                    )
                )
        return out

    if nome in ("reranking", "experiment_3", "esperimento_3"):
        cand_k = prof["candidate_k"]
        rerank_n = prof["rerank_top_n"]
        comune = {
            "chunker": "recursive",
            "chunker_kwargs": dict(base_kwargs),
            "retrieval": "hybrid",
            "top_k": rerank_n,
            "candidate_k": cand_k,
            "sparse_top_k": cand_k,
        }
        return [
            ConfigEsperimento(nome=f"baseline_pool{cand_k}_top{rerank_n}", **comune),
            ConfigEsperimento(
                nome=f"cross_encoder_pool{cand_k}_top{rerank_n}",
                reranker="cross_encoder",
                rerank_top_n=rerank_n,
                **comune,
            ),
            ConfigEsperimento(
                nome=f"flashrank_pool{cand_k}_top{rerank_n}",
                reranker="flashrank",
                rerank_top_n=rerank_n,
                **comune,
            ),
            ConfigEsperimento(
                nome=f"llm_pool{cand_k}_top{rerank_n}",
                reranker="llm",
                rerank_top_n=rerank_n,
                **comune,
            ),
        ]

    if nome in ("query_processing", "experiment_4", "esperimento_4"):
        comune = {
            "chunker": "recursive",
            "chunker_kwargs": dict(base_kwargs),
            "retrieval": BASELINE_RETRIEVAL,
            "top_k": top_k_base,
            "sparse_top_k": top_k_base,
        }
        return [
            ConfigEsperimento(nome="baseline", query_transform=None, **comune),
            ConfigEsperimento(
                nome="query_rewriting", query_transform="rewriting", **comune
            ),
            ConfigEsperimento(
                nome="query_expansion", query_transform="expansion", **comune
            ),
            ConfigEsperimento(nome="hyde", query_transform="hyde", **comune),
            ConfigEsperimento(
                nome="query_decomposition",
                query_transform="decomposition",
                **comune,
            ),
        ]

    if nome in ("prompting", "experiment_5", "esperimento_5"):
        comune = {
            "chunker": "recursive",
            "chunker_kwargs": dict(base_kwargs),
            "retrieval": BASELINE_RETRIEVAL,
            "top_k": top_k_base,
            "sparse_top_k": top_k_base,
        }
        return [
            ConfigEsperimento(nome="zero_shot", prompting="zero_shot", **comune),
            ConfigEsperimento(nome="few_shot", prompting="few_shot", **comune),
            ConfigEsperimento(
                nome="structured", prompting="structured", **comune
            ),
            ConfigEsperimento(
                nome="context_formatting",
                prompting="context_formatting",
                **comune,
            ),
        ]

    raise ValueError(
        f"Esperimento sconosciuto: {nome}. Disponibili: baseline, chunking, "
        "retrieval, reranking, query_processing, prompting"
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
    dataset_load_and_normalize_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Esegue tutte le configurazioni di un esperimento.

    ``resume=True`` salta le configurazioni già completate con la stessa
    configurazione (stesso hash), senza sovrascrivere risultati.
    Gli indici vengono riusati tra configurazioni che condividono lo stesso
    chunker e gli stessi parametri, e i risultati di retrieval vengono messi
    in cache tra configurazioni con retrieval identico (es. prompting).
    """
    from runs import RunStore

    documents = costruisci_documenti(samples)
    store = RunStore()
    risultati: List[Dict[str, Any]] = []
    indici_cache: Dict[Tuple[str, str], IndiceRAG] = {}
    retrieval_cache: Dict[Any, Any] = {}

    try:
        for cfg in configurazioni_esperimento(nome, dataset_config=dataset_config):
            if solo_config and cfg.nome != solo_config:
                continue
            if retrieval_only:
                cfg.retrieval_only = True
            config_dict = config_dict_run(cfg, dataset_subset=dataset_config)
            config_hash = store.hash_config(config_dict)
            if resume:
                esistente = store.cerca_completata(nome, config_hash)
                if esistente:
                    print(f"[skip] {cfg.nome}: run completata {esistente}")
                    risultati.append(store.carica_risultati(esistente) or {})
                    continue

            print(f"\n### {nome}: {cfg.nome}")
            chiave_idx = (
                cfg.chunker,
                json.dumps(cfg.chunker_kwargs, sort_keys=True, default=str),
            )
            indice = indici_cache.get(chiave_idx)
            if indice is None:
                indice = costruisci_indice(
                    documents,
                    chunker_type=cfg.chunker,
                    collection_prefix=f"ragbench_{nome}",
                    samples=samples,
                    dataset_config=dataset_config,
                    **cfg.chunker_kwargs,
                )
                indici_cache[chiave_idx] = indice

            pipeline = PipelineRAG(
                indice, cfg, samples=samples, retrieval_cache=retrieval_cache
            )
            risultato = valuta_su_dataset(
                pipeline,
                samples,
                esperimento=nome,
                salva=salva,
                esegui_ragas=esegui_ragas,
                dataset_config=dataset_config,
                dataset_load_and_normalize_s=dataset_load_and_normalize_s,
            )
            risultati.append(risultato)
    finally:
        for indice in indici_cache.values():
            indice.chiudi()
    return risultati
