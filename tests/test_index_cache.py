from types import SimpleNamespace

from ragbench.storage.cache import chiave_indice


def _document(text, **metadata):
    return SimpleNamespace(
        get_content=lambda: text,
        metadata=metadata,
    )


def _key(documents, sample_ids=None):
    return chiave_indice(
        documents=documents,
        chunker_type="recursive",
        chunker_params={"chunk_size": 128, "chunk_overlap": 16},
        embed_model="BAAI/bge-small-en-v1.5",
        dataset_id="dataset",
        dataset_config="subset",
        split="validation",
        sample_ids=sample_ids,
    )


def test_index_cache_key_is_deterministic_for_identical_inputs():
    documents = [
        _document(
            "same document",
            question_id=0,
            doc_idx=0,
            task_id="task-1",
            sample_id="sample-1",
            document_id="document-1",
        )
    ]
    assert _key(documents) == _key(documents)


def test_index_cache_key_includes_task_and_document_provenance():
    base = _document(
        "same document",
        question_id=0,
        doc_idx=0,
        task_id="task-1",
        sample_id="sample-1",
        document_id="document-1",
    )
    changed_task = _document(
        "same document",
        question_id=0,
        doc_idx=0,
        task_id="task-2",
        sample_id="sample-1",
        document_id="document-1",
    )
    changed_document = _document(
        "same document",
        question_id=0,
        doc_idx=0,
        task_id="task-1",
        sample_id="sample-1",
        document_id="document-2",
    )
    assert _key([base]) != _key([changed_task])
    assert _key([base]) != _key([changed_document])


def test_index_cache_key_includes_all_index_inputs():
    document = _document(
        "same document",
        question_id=0,
        doc_idx=0,
        task_id="task-1",
        sample_id="sample-1",
    )
    assert _key([document]) != _key([_document(
        "changed document",
        question_id=0,
        doc_idx=0,
        task_id="task-1",
        sample_id="sample-1",
    )])
    assert _key([document], sample_ids=["sample-1"]) != _key(
        [document], sample_ids=["sample-2"]
    )


def test_question_index_cache_scope_changes_between_runs(monkeypatch):
    import ragbench.integrations.llamaindex.indexing as indexing

    monkeypatch.setattr(indexing, "_QUESTION_INDEX_COLLECTIONS", set())
    monkeypatch.setattr(indexing, "_QUESTION_INDEX_RUN_TOKEN", "previous-run")

    first = indexing.begin_question_index_cache_scope()
    second = indexing.begin_question_index_cache_scope()

    assert first != "previous-run"
    assert second != first


def test_question_index_cleanup_retains_names_when_qdrant_delete_fails(monkeypatch, caplog):
    import ragbench.integrations.llamaindex.indexing as indexing

    class FakeClient:
        def collection_exists(self, name):
            return True

        def delete_collection(self, name):
            raise OSError("storage is read-only")

    tracked = {"rbq_failed_collection"}
    monkeypatch.setattr(indexing, "_QUESTION_INDEX_COLLECTIONS", tracked)
    monkeypatch.setattr(indexing, "_nuovo_client", lambda: FakeClient())

    indexing.clear_question_index_cache()

    assert tracked == {"rbq_failed_collection"}
    assert "Could not delete temporary Qdrant collection" in caplog.text


def test_failed_question_index_build_removes_partial_collection(monkeypatch):
    import pytest
    import ragbench.integrations.llamaindex.indexing as indexing

    class FakeClient:
        def __init__(self):
            self.collections = set()

        def collection_exists(self, name):
            return name in self.collections

        def delete_collection(self, name):
            self.collections.discard(name)

    client = FakeClient()
    tracked = set()

    def fake_create_vector_store(**kwargs):
        name = kwargs["collection_name"]
        client.collections.add(name)
        return object(), name, client

    def fail_index_build(*args, **kwargs):
        raise RuntimeError("simulated RocksDB append failure")

    monkeypatch.setattr(indexing, "_QUESTION_INDEX_COLLECTIONS", tracked)
    monkeypatch.setattr(indexing, "_nuovo_client", lambda: client)
    monkeypatch.setattr(indexing, "crea_vector_store", fake_create_vector_store)
    monkeypatch.setattr(indexing, "Settings", SimpleNamespace(embed_model=None))
    monkeypatch.setattr(
        indexing,
        "StorageContext",
        SimpleNamespace(from_defaults=lambda **kwargs: object()),
    )
    monkeypatch.setattr(indexing, "VectorStoreIndex", fail_index_build)

    with pytest.raises(RuntimeError, match="simulated RocksDB append failure"):
        indexing.costruisci_indice_da_nodi(
            [SimpleNamespace(embedding=[0.1, 0.2])],
            embedding_model=object(),
            cache_key="test-cache-key",
        )

    assert not client.collections
    assert not tracked

