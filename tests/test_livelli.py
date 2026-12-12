"""Test del registro dei livelli sperimentali."""

import pytest

import ragbench.config as config
from ragbench.experiments import (
    SUBSET_PROFILES,
    configurazioni_esperimento,
    modulo_livello,
    profilo_subset,
)
from ragbench.experiments.base import chunking_scelto


def _nomi(nome, subset="techqa"):
    return [c.nome for c in configurazioni_esperimento(nome, subset)]


def test_registro_alias_storici():
    assert modulo_livello("experiment_2").LIVELLO == "retrieval"
    assert modulo_livello("esperimento_4").LIVELLO == "query_processing"
    assert modulo_livello("chunk_grid").LIVELLO == "chunking"
    with pytest.raises(ValueError, match="sconosciuto"):
        modulo_livello("non_esiste")


def test_profilo_subset_default_e_override():
    assert profilo_subset("cuad")["candidate_k"] == 30
    assert profilo_subset("sconosciuto") == SUBSET_PROFILES["techqa"]
    assert profilo_subset("TECHQA")["chunk_size"] == 128


def test_grid_chunking_rispetta_ambiente(monkeypatch):
    monkeypatch.setenv("CHUNK_GRID_SIZES", "64,256")
    monkeypatch.setenv("CHUNK_GRID_METHODS", "fixed,recursive")
    nomi = _nomi("chunking_grid")
    assert nomi == [
        "fixed_64_13",
        "recursive_64_13",
        "fixed_256_51",
        "recursive_256_51",
    ]


def test_retrieval_sweep_di_k():
    nomi = _nomi("retrieval", "techqa")
    assert len(nomi) == 9
    assert "hybrid_top5" in nomi
    assert "dense_top10" in nomi
    assert "sparse_top20" in nomi


def test_reranking_pool_e_reranker():
    nomi = _nomi("reranking", "cuad")
    assert "baseline_pool30_top20" in nomi
    assert "cross_encoder_pool30_top20" in nomi
    assert "llm_pool30_top20" in nomi


def test_query_processing_e_prompting():
    assert _nomi("query_processing") == [
        "baseline",
        "query_rewriting",
        "query_expansion",
        "hyde",
        "query_decomposition",
    ]
    assert _nomi("prompting") == [
        "zero_shot",
        "few_shot",
        "structured",
        "context_formatting",
    ]


def test_composizione_best_generation():
    nomi = _nomi("best_generation", "cuad")
    assert nomi == ["best_structured"]
    cfg = configurazioni_esperimento("best_generation", "cuad")[0]
    assert cfg.top_k == 20
    assert cfg.prompting == "structured"


def test_chunking_scelto_override(monkeypatch):
    monkeypatch.setattr(config, "RAGBENCH_CHUNKER", "fixed")
    monkeypatch.setattr(config, "RAGBENCH_CHUNK_SIZE", 64)
    monkeypatch.setattr(config, "RAGBENCH_CHUNK_OVERLAP", None)
    nome, kwargs = chunking_scelto(
        "recursive", {"chunk_size": 256, "chunk_overlap": 51}
    )
    assert nome == "fixed"
    assert kwargs == {"chunk_size": 64, "chunk_overlap": 13}

    monkeypatch.setattr(config, "RAGBENCH_CHUNKER", "")
    nome, kwargs = chunking_scelto(
        "recursive", {"chunk_size": 256, "chunk_overlap": 51}
    )
    assert nome == "recursive"
    assert kwargs == {"chunk_size": 256, "chunk_overlap": 51}
