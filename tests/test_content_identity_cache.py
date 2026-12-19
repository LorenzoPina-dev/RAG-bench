from types import SimpleNamespace

from ragbench.datasets.content_identity import build_content_catalog, content_hash
from ragbench.storage import content_cache


def _sample(sample_id, task_id, query, docs, response_variants=None):
    task = {"response_variants": response_variants or []}
    return SimpleNamespace(
        sample_id=sample_id,
        task_id=task_id,
        question=query,
        documents=docs,
        original_generated_response="canonical answer",
        relevant_sentence_ids=["0a"],
        utilized_sentence_ids=["0a"],
        gold_variants=[],
        metadata={"task": task},
        original_data={},
    )


def test_catalog_deduplicates_documents_and_queries_independently():
    samples = [
        _sample("s1", "t1", "Same question?", ["Shared contract.", "Unique clause."]),
        _sample("s2", "t2", "Same question?", ["Shared contract.", "Other clause."]),
        _sample("s3", "t3", "Different question?", ["Shared contract."]),
    ]

    catalog = build_content_catalog(samples)

    assert catalog["summary"]["unique_documents"] == 3
    assert catalog["summary"]["unique_queries"] == 2
    assert catalog["summary"]["duplicate_document_occurrences"] == 1
    assert catalog["summary"]["duplicate_query_occurrences"] == 1
    assert len(catalog["task_mappings"]) == 3
    shared_hash = content_hash("Shared contract.")
    shared = next(row for row in catalog["unique_documents"] if row["document_hash"] == shared_hash)
    assert shared["occurrence_count"] == 3
    assert {row["task_id"] for row in shared["occurrences"]} == {"t1", "t2", "t3"}


def test_task_identity_keeps_same_query_against_different_corpora_separate():
    samples = [
        _sample("s1", "contract-a", "What is the date?", ["Contract A"]),
        _sample("s2", "contract-b", "What is the date?", ["Contract B"]),
    ]

    catalog = build_content_catalog(samples)

    assert catalog["summary"]["unique_queries"] == 1
    assert catalog["summary"]["unique_corpora"] == 2
    assert catalog["task_mappings"][0]["query_hash"] == catalog["task_mappings"][1]["query_hash"]
    assert catalog["task_mappings"][0]["task_content_hash"] != catalog["task_mappings"][1]["task_content_hash"]


def test_catalog_preserves_original_response_and_annotation_fields():
    responses = [
        {
            "source_record_id": "r1",
            "generation_model_name": "gpt",
            "response": "Answer one",
            "annotation_payload": {
                "annotating_model_name": "annotator-a",
                "documents_sentences": [[["0a", "Sentence."]]],
                "all_relevant_sentence_keys": ["0a"],
                "all_utilized_sentence_keys": [],
            },
        },
        {
            "source_record_id": "r2",
            "generation_model_name": "claude",
            "response": "Answer two",
            "annotation_payload": {
                "annotating_model_name": "annotator-b",
                "documents_sentences": [[["0a", "Sentence."]]],
                "all_relevant_sentence_keys": ["0a"],
                "all_utilized_sentence_keys": ["0a"],
            },
        },
    ]
    catalog = build_content_catalog([
        _sample("s1", "t1", "Q?", ["Doc"], response_variants=responses)
    ])

    records = catalog["task_mappings"][0]["source_records"]
    assert [row["response"] for row in records] == ["Answer one", "Answer two"]
    assert [row["generation_model_name"] for row in records] == ["gpt", "claude"]
    assert [row["annotating_model_name"] for row in records] == ["annotator-a", "annotator-b"]
    assert records[1]["all_utilized_sentence_keys"] == ["0a"]


def test_document_chunk_cache_is_content_and_configuration_addressed(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path))
    relative = content_cache.save_document_chunks(
        "Source text.", "recursive", {"chunk_size": 128, "chunk_overlap": 26},
        "embedding-model", ["Source text."],
        [{"_source_start_char_idx": 0, "_source_end_char_idx": 12}],
    )

    cached = content_cache.load_document_chunks(
        "Source text.", "recursive", {"chunk_size": 128, "chunk_overlap": 26},
        "embedding-model",
    )
    assert relative.startswith("documents/")
    assert cached["texts"] == ["Source text."]
    assert cached["metadatas"][0]["_source_start_char_idx"] == 0
    assert content_cache.load_document_chunks(
        "Source text.", "recursive", {"chunk_size": 64, "chunk_overlap": 13},
        "embedding-model",
    ) is None


def test_query_processing_and_query_embedding_caches_are_separate(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path))
    content_cache.save_query_transform(
        "Question?", "rewriting", {"num_rewrites": 1}, "qwen3.5:9b",
        transformed_query="Rewritten question", subquestions=[], success=True,
        error=None, elapsed_s=0.5,
    )
    content_cache.save_query_embedding(
        "Question?", "BAAI/bge-small-en-v1.5", [0.1, 0.2], "get_query_embedding"
    )

    transformed = content_cache.load_query_transform(
        "Question?", "rewriting", {"num_rewrites": 1}, "qwen3.5:9b"
    )
    vector = content_cache.load_query_embedding("Question?", "BAAI/bge-small-en-v1.5")

    assert transformed["transformed_query"] == "Rewritten question"
    assert transformed["elapsed_s"] == 0.5
    assert vector["vector"] == [0.1, 0.2]
    assert vector["method"] == "get_query_embedding"
    assert content_cache.load_query_transform(
        "Question?", "rewriting", {"num_rewrites": 2}, "qwen3.5:9b"
    ) is None
