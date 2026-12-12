"""Test della facade pubblica senza download, Qdrant o modelli."""

from types import SimpleNamespace

import pytest

import ragbench.datasets.loader as data
import ragbench.framework as framework
import ragbench_rag
from ragbench_rag import api
import ragbench.integrations.llamaindex.chunk_artifacts as chunk_artifacts


def test_load_samples_canonicalizes_by_default(monkeypatch):
    observed = {}
    marker = object()

    def fake_load(**kwargs):
        observed.update(kwargs)
        return [marker]

    monkeypatch.setattr(data, "carica_campioni_normalizzati", fake_load)

    assert ragbench_rag.load_samples("TechQA", split="test", num_samples=3) == [marker]
    assert observed["config"] == "techqa"
    assert observed["dedup_questions"] is True
    assert observed["split"] == "test"


def test_load_rows_can_keep_raw_variants(monkeypatch):
    observed = {}
    rows = [{"id": "variant-1"}, {"id": "variant-2"}]

    def fake_load(**kwargs):
        observed.update(kwargs)
        return rows

    monkeypatch.setattr(data, "carica_ragbench", fake_load)

    assert api.load_rows("techqa", unique=False) == rows
    assert observed["dedup_questions"] is False


def test_cuad_build_index_uses_profile_and_shared_document_cache(monkeypatch):
    sample = SimpleNamespace(sample_id="row-1", task_id="cuad-task-1")
    documents = [object()]
    captured = {}
    marker = object()

    monkeypatch.setattr(api, "build_documents", lambda samples: documents)

    def fake_build_index(docs, **kwargs):
        captured["documents"] = docs
        captured.update(kwargs)
        return marker

    monkeypatch.setattr(framework, "costruisci_indice", fake_build_index)

    assert api.build_index([sample], subset="cuad") is marker
    assert captured["documents"] is documents
    assert captured["chunker_type"] == "recursive"
    assert captured["chunk_size"] == 256
    assert captured["chunk_overlap"] == 51
    assert captured["dataset_config"] == "cuad"
    assert captured["sample_ids"] == ["cuad-task-1"]
    assert captured["use_cache"] is True


def test_build_index_from_chunks_uses_saved_chunk_configuration(monkeypatch):
    observed = {}
    marker = object()

    def fake_build(records, **kwargs):
        observed["records"] = records
        observed.update(kwargs)
        return marker

    monkeypatch.setattr(
        chunk_artifacts, "costruisci_indice_da_chunk_records", fake_build
    )
    sample = SimpleNamespace(sample_id="row-1", task_id="task-1")
    chunks = [
        {
            "chunk_id": "chunk-1",
            "text": "Persisted content",
            "metadata": {
                "chunker": "recursive",
                "chunker_params": {"chunk_size": 128, "chunk_overlap": 16},
            },
        }
    ]

    assert api.build_index_from_chunks(chunks, [sample]) is marker
    assert ragbench_rag.build_index_from_chunks is api.build_index_from_chunks
    assert observed["chunker_type"] == "recursive"
    assert observed["chunker_kwargs"] == {"chunk_size": 128, "chunk_overlap": 16}
    assert observed["samples"] == [sample]

    with pytest.raises(ValueError, match="different configuration"):
        api.build_index_from_chunks(
            chunks
            + [
                {
                    **chunks[0],
                    "metadata": {
                        "chunker": "fixed",
                        "chunker_params": {"chunk_size": 128, "chunk_overlap": 16},
                    },
                }
            ],
            [sample],
        )
