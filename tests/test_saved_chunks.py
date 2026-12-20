from types import SimpleNamespace

import pytest
from llama_index.core.indices import utils as index_utils
from llama_index.core.schema import TextNode

import ragbench.storage.chunk_cache as chunk_cache
from ragbench.config import EMBED_MODEL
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


def _chunk_record(chunk_id="chunk-1", text="Persisted chunk text."):
    return {
        "chunk_id": chunk_id,
        "task_id": "task-1",
        "question_id": 0,
        "text": text,
    }


def test_saved_chunk_embedding_records_validate_schema_and_dimensions():
    record = _chunk_record()
    with pytest.raises(TypeError, match="must be a mapping"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=["not-a-mapping"],
            build_vector_index=False,
        )

    malformed_vectors = [
        None,
        [],
        ["not-a-number", 0.1],
        [float("nan"), 0.1],
        [float("inf"), 0.1],
    ]
    for vector in malformed_vectors:
        with pytest.raises(ValueError, match="vector"):
            chunk_artifacts.costruisci_indice_da_chunk_records(
                [record],
                embedding_records=[{"chunk_id": "chunk-1", "vector": vector}],
                build_vector_index=False,
            )

    with pytest.raises(ValueError, match="embedding_dimension"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=[
                {
                    "chunk_id": "chunk-1",
                    "vector": [0.1, 0.2],
                    "embedding_dimension": 3,
                }
            ],
            build_vector_index=False,
        )
    with pytest.raises(ValueError, match="embedding_dimension"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=[
                {
                    "chunk_id": "chunk-1",
                    "vector": [0.1, 0.2],
                    "embedding_dimension": "2",
                }
            ],
            build_vector_index=False,
        )
    with pytest.raises(ValueError, match="invalid embedding_model"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=[
                {
                    "chunk_id": "chunk-1",
                    "vector": [0.1, 0.2],
                    "embedding_model": ["bad"],
                }
            ],
            build_vector_index=False,
        )

    second = _chunk_record("chunk-2", "Another persisted chunk.")
    with pytest.raises(ValueError, match="mixes embedding models"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record, second],
            embedding_records=[
                {
                    "chunk_id": "chunk-1",
                    "embedding_model": "model-a",
                    "vector": [0.1, 0.2],
                },
                {
                    "chunk_id": "chunk-2",
                    "embedding_model": "model-b",
                    "vector": [0.3, 0.4],
                },
            ],
            build_vector_index=False,
        )
    with pytest.raises(ValueError, match="inconsistent vector dimensions"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record, second],
            embedding_records=[
                {"chunk_id": "chunk-1", "vector": [0.1, 0.2]},
                {"chunk_id": "chunk-2", "vector": [0.3, 0.4, 0.5]},
            ],
            build_vector_index=False,
        )
    with pytest.raises(ValueError, match="must match the selected chunk artifact"):
        chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=[
                {"chunk_id": "chunk-1", "vector": [0.1, 0.2]},
                {"chunk_id": "extra", "vector": [0.3, 0.4]},
            ],
            build_vector_index=False,
        )


def test_saved_chunk_embedding_records_accept_valid_or_missing_model_name():
    record = _chunk_record()
    for model_name in (EMBED_MODEL, "", None):
        embedding_record = {
            "chunk_id": "chunk-1",
            "vector": [0.1, 0.2],
            "embedding_dimension": 2,
        }
        if model_name is not None:
            embedding_record["embedding_model"] = model_name
        result = chunk_artifacts.costruisci_indice_da_chunk_records(
            [record],
            embedding_records=[embedding_record],
            build_vector_index=False,
        )
        assert result.index is None
        assert result.nodes[0].embedding == [0.1, 0.2]


def test_cached_embeddings_skips_malformed_cache_payloads(monkeypatch):
    nodes = [
        TextNode(
            text="Persisted chunk text.",
            metadata={"question_id": 0, "doc_idx": 0},
        )
    ]
    samples = [SimpleNamespace(documents=["source document"])]
    invalid_payloads = [
        None,
        "not-a-mapping",
        {"texts": "not-a-sequence", "embeddings": [[0.1, 0.2]]},
        {"texts": ["Persisted chunk text."], "embeddings": [[0.1, 0.2], [0.3, 0.4]]},
        {"texts": ["Persisted chunk text."], "embeddings": [[0.1, float("nan")]]},
        {"texts": ["Persisted chunk text."], "embeddings": [["x", 0.2]]},
        {"texts": ["Persisted chunk text."], "embeddings": [[""]]},
        {"texts": [1], "embeddings": [[0.1, 0.2]]},
        {"texts": ["Persisted chunk text."], "embeddings": None},
    ]
    for payload in invalid_payloads:
        monkeypatch.setattr(chunk_cache, "carica", lambda *args, **kwargs: payload)
        assert (
            chunk_artifacts._cached_embeddings(
                nodes, samples, "recursive", {}
            )
            == {}
        ), payload


def test_saved_chunk_index_embeds_missing_chunks_when_cache_is_invalid(monkeypatch):
    observed = {}
    marker = object()
    samples = [
        SimpleNamespace(
            sample_id="row-1",
            task_id="task-1",
            documents=["source document"],
        )
    ]
    monkeypatch.setattr(chunk_artifacts, "Settings", SimpleNamespace(embed_model=None))
    monkeypatch.setattr(
        chunk_artifacts, "get_embed_model", lambda: "fake-embedding-model"
    )
    monkeypatch.setattr(
        chunk_artifacts, "_annota_provenienza", lambda *args, **kwargs: (None, {})
    )
    monkeypatch.setattr(
        chunk_cache,
        "carica",
        lambda *args, **kwargs: {
            "texts": ["Persisted chunk text."],
            "embeddings": [[0.1, float("nan")]],
        },
    )
    embedded = []

    def fake_embed_nodes(nodes, model, show_progress=False):
        embedded.append([node.get_content() for node in nodes])
        return {node.node_id: [0.4, 0.6] for node in nodes}

    monkeypatch.setattr(index_utils, "embed_nodes", fake_embed_nodes)

    def fake_build(nodes, **kwargs):
        observed["embeddings"] = [node.embedding for node in nodes]
        return marker

    monkeypatch.setattr(chunk_artifacts, "costruisci_indice_da_nodi", fake_build)

    result = chunk_artifacts.costruisci_indice_da_chunk_records(
        [_chunk_record()], samples=samples
    )

    assert result is marker
    assert embedded == [["Persisted chunk text."]]
    assert observed["embeddings"] == [[0.4, 0.6]]
