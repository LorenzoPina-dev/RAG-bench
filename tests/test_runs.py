"""Test di riproducibilità, run store e CLI."""

import json
import os

import pytest

from ragbench.storage.runs import RunStore


def _crea(store, run_id="r1", config_dict=None):
    return store.crea(
        experiment_name="chunking",
        dataset="galileo-ai/ragbench",
        dataset_subset="covidqa",
        split="validation",
        sampling_seed=42,
        num_samples=5,
        embedding_model="emb",
        llm="llm",
        chunker="recursive",
        retriever="hybrid",
        reranker=None,
        config_dict=config_dict or {"a": 1},
        run_id=run_id,
    )


def test_run_store_non_sovrascrive(tmp_path):
    store = RunStore(base_dir=str(tmp_path))
    _crea(store, "r1")
    with pytest.raises(FileExistsError):
        _crea(store, "r1")


def test_run_completata_e_recuperabile(tmp_path):
    store = RunStore(base_dir=str(tmp_path))
    _crea(store, "r1")
    store.salva_risultati(
        "r1",
        {"retrieval": {"chunk": {"metriche": {"recall": {"mean": 1.0}}}}},
        [{"sample_id": "s1"}],
    )
    assert store.completata("r1")
    assert store.carica_risultati("r1")["retrieval"]["chunk"]["metriche"]["recall"]["mean"] == 1.0
    assert store.cerca_completata("chunking", RunStore.hash_config({"a": 1})) == "r1"


def test_config_hash_invalida_su_parametri_diversi(tmp_path):
    store = RunStore(base_dir=str(tmp_path))
    _crea(store, "r1", {"chunk_size": 64})
    store.salva_risultati("r1", {"retrieval": {}}, [])
    assert store.cerca_completata("chunking", RunStore.hash_config({"chunk_size": 64})) == "r1"
    assert store.cerca_completata("chunking", RunStore.hash_config({"chunk_size": 32})) is None


def test_manifest_contiene_metadati_di_riproducibilita(tmp_path):
    store = RunStore(base_dir=str(tmp_path))
    _crea(store, "r1")
    manifest = store.carica_manifest("r1")
    for campo in (
        "run_id",
        "experiment_name",
        "dataset",
        "dataset_subset",
        "split",
        "sampling_seed",
        "timestamp",
        "python_version",
        "library_versions",
        "embedding_model",
        "llm",
        "chunker",
        "retriever",
        "config_hash",
        "git_dirty",
        "source_fingerprint",
        "status",
    ):
        assert campo in manifest
    assert isinstance(manifest["git_dirty"], bool)
    assert len(manifest["source_fingerprint"]) == 64


def test_cli_datasets_non_richiede_rete(capsys):
    from ragbench.cli import main

    assert main(["datasets"]) == 0
    out = capsys.readouterr().out
    assert "techqa" in out
    assert "cuad" in out


def test_cli_run_config_non_valida_fallisce_prima_del_download():
    from ragbench.cli import main

    assert main(["run", "--experiment", "chunking", "--config", "inesistente"]) == 2


def test_confronto_paired_stesse_query():
    from ragbench.reporting.generatoring.generator import confronto_paired

    manifest = {
        "dataset": "galileo-ai/ragbench",
        "dataset_subset": "synthetic",
        "split": "validation",
        "sampling_seed": 42,
        "num_samples": 2,
        "config": {"dataset_revision": None, "sampling_strategy": "seeded"},
    }
    run_a = {
        "manifest": manifest,
        "details": [
            {"question_id": "q1", "sample_id": "shared-doc", "retrieval": {"sentence": {"evaluable": True, "metrics": {"recall": 1.0}}}},
            {"question_id": "q2", "sample_id": "shared-doc", "retrieval": {"sentence": {"evaluable": True, "metrics": {"recall": 0.0}}}},
        ]
    }
    run_b = {
        "manifest": manifest,
        "details": [
            {"question_id": "q1", "sample_id": "shared-doc", "retrieval": {"sentence": {"evaluable": True, "metrics": {"recall": 0.0}}}},
            {"question_id": "q2", "sample_id": "shared-doc", "retrieval": {"sentence": {"evaluable": True, "metrics": {"recall": 0.0}}}},
        ]
    }
    ci = confronto_paired(run_a, run_b, "sentence", "recall")
    assert ci is not None
    assert ci["mean"] == pytest.approx(0.5)
    assert ci["n"] == 2
