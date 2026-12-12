from types import SimpleNamespace

from llama_index.core.indices import utils as index_utils

import ragbench.storage.chunk_cache as chunk_cache
from ragbench.integrations.llamaindex import chunk_artifacts


def test_saved_chunk_records_build_an_index_without_rechunking(monkeypatch):
    observed = {}
    marker = object()
    samples = [SimpleNamespace(sample_id="row-1", task_id="task-1")]

    monkeypatch.setattr(chunk_artifacts, "Settings", SimpleNamespace(embed_model=None))
    monkeypatch.setattr(
        chunk_artifacts, "get_embed_model", lambda: "fake-embedding-model"
    )
    monkeypatch.setattr(
        chunk_artifacts,
        "_annota_provenienza",
        lambda nodes, chunker, kwargs, source_samples: (
            observed.update(
                nodes=nodes,
                chunker=chunker,
                kwargs=kwargs,
                samples=source_samples,
            )
            or "alignment-engine",
            {0: "alignment"},
        ),
    )
    monkeypatch.setattr(
        index_utils,
        "embed_nodes",
        lambda nodes, _model, show_progress: {
            node.node_id: [0.1, 0.2] for node in nodes
        },
    )

    def fake_build(nodes, **kwargs):
        observed["indexed_nodes"] = nodes
        observed["index_kwargs"] = kwargs
        return marker

    monkeypatch.setattr(chunk_artifacts, "costruisci_indice_da_nodi", fake_build)
    record = {
        "chunk_id": "chunk-1",
        "task_id": "task-1",
        "question_id": 0,
        "text": "Persisted chunk text.",
        "metadata": {"document_id": "contract-1", "doc_idx": 0},
    }

    result = chunk_artifacts.costruisci_indice_da_chunk_records(
        [record],
        samples=samples,
        chunker_type="recursive",
        chunker_kwargs={"chunk_size": 128, "chunk_overlap": 16},
    )

    node = observed["indexed_nodes"][0]
    assert result is marker
    assert node.get_content() == "Persisted chunk text."
    assert node.metadata["chunk_id"] == "chunk-1"
    assert node.metadata["task_id"] == "task-1"
    assert node.node_id == chunk_artifacts.qdrant_point_id("chunk-1")
    assert node.embedding == [0.1, 0.2]
    assert observed["kwargs"] == {"chunk_size": 128, "chunk_overlap": 16}
    assert observed["index_kwargs"]["alignments"] == {0: "alignment"}


def test_saved_chunk_records_reject_duplicates_and_missing_task_identity():
    valid = {
        "chunk_id": "chunk-1",
        "task_id": "task-1",
        "question_id": 0,
        "text": "Persisted chunk text.",
    }
    try:
        chunk_artifacts.costruisci_indice_da_chunk_records([valid, valid])
    except ValueError as exc:
        assert "Duplicate persisted chunk_id" in str(exc)
    else:
        raise AssertionError("duplicate chunk IDs must be rejected")

    missing_identity = {**valid, "task_id": ""}
    try:
        chunk_artifacts.costruisci_indice_da_chunk_records([missing_identity])
    except ValueError as exc:
        assert "requires chunk_id, task_id and question_id" in str(exc)
    else:
        raise AssertionError("missing task identity must be rejected")


def test_saved_chunk_index_reuses_cached_embeddings(monkeypatch):
    observed = {}
    cache_calls = []
    marker = object()
    samples = [
        SimpleNamespace(
            sample_id="row-1",
            task_id="task-1",
            documents=["source document"],
        ),
        SimpleNamespace(
            sample_id="row-2",
            task_id="task-2",
            documents=["source document"],
        ),
    ]
    monkeypatch.setattr(chunk_artifacts, "Settings", SimpleNamespace(embed_model=None))
    monkeypatch.setattr(
        chunk_artifacts, "get_embed_model", lambda: "fake-embedding-model"
    )
    monkeypatch.setattr(
        chunk_artifacts, "_annota_provenienza", lambda *args: (None, {})
    )
    monkeypatch.setattr(
        chunk_cache,
        "carica",
        lambda *args: (
            cache_calls.append(args)
            or {
                "texts": ["Persisted chunk text."],
                "embeddings": [[0.7, 0.8]],
            }
        ),
    )

    def fail_if_embedded_again(*_args, **_kwargs):
        raise AssertionError("cached text should not be embedded again")

    monkeypatch.setattr(
        index_utils,
        "embed_nodes",
        fail_if_embedded_again,
    )

    def fake_build(nodes, **_kwargs):
        observed["embeddings"] = [node.embedding for node in nodes]
        return marker

    monkeypatch.setattr(chunk_artifacts, "costruisci_indice_da_nodi", fake_build)
    records = [
        {
            "chunk_id": f"chunk-{index}",
            "task_id": f"task-{index}",
            "question_id": index - 1,
            "doc_idx": 0,
            "text": "Persisted chunk text.",
            "metadata": {"document_id": "contract-1", "doc_idx": 0},
        }
        for index in (1, 2)
    ]

    assert (
        chunk_artifacts.costruisci_indice_da_chunk_records(records, samples=samples)
        is marker
    )
    assert len(cache_calls) == 1
    assert observed["embeddings"] == [[0.7, 0.8], [0.7, 0.8]]
