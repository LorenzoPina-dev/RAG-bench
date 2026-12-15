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
