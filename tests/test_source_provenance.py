from ragbench.datasets.loadersets.loader import assegna_chunk_ids, costruisci_documenti, normalizza_campione
from ragbench.chunking import crea_splitter
from ragbench.framework import _annota_provenienza


def test_chunk_metadata_preserves_source_document_offsets_and_sentence_ids():
    sample = normalizza_campione(
        {
            "id": "source-1",
            "question": "What color is the sky?",
            "documents": ["The sky is blue."],
            "documents_sentences": [[["0a", "The sky is blue."]]],
            "all_relevant_sentence_keys": ["0a"],
            "all_utilized_sentence_keys": ["0a"],
        },
        dataset="techqa",
        split="validation",
    )
    docs = costruisci_documenti([sample])
    splitter = crea_splitter("recursive", chunk_size=64, chunk_overlap=0)
    nodes = assegna_chunk_ids(splitter.get_nodes_from_documents(docs))
    _annota_provenienza(nodes, "recursive", {"chunk_size": 64, "chunk_overlap": 0}, [sample])

    assert len(nodes) == 1
    metadata = nodes[0].metadata
    assert metadata["task_id"] == sample.task_id
    assert metadata["document_id"].startswith(sample.task_id)
    assert metadata["chunker_type"] == "recursive"
    assert metadata["chunk_size"] == 64
    assert metadata["chunk_overlap"] == 0
    assert metadata["sentence_ids"] == ["0a"]
    assert metadata["source_sentence_ids"] == ["0a"]
    assert metadata["start_offset"] == 0
    assert metadata["end_offset"] == len("The sky is blue.")
