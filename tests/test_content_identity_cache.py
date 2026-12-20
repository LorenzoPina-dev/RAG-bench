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
    assert catalog["summary"]["duplicate_document_occurrences"] == 2
    assert catalog["summary"]["duplicate_query_occurrences"] == 1
    assert len(catalog["task_mappings"]) == 3
    shared_hash = content_hash("Shared contract.")
    shared = catalog["unique_documents"][shared_hash]
    assert shared["occurrence_count"] == 3
    assert {row["task_id"] for row in shared["occurrences"]} == {"t1", "t2", "t3"}
    same_query_hash = content_hash("Same question?")
    assert catalog["unique_queries"][same_query_hash]["occurrence_count"] == 2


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
        transformed_query="Rewritten question", subquestions=["Rewritten question"], success=True,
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



def test_phase_chunk_cache_chunks_unique_document_once_and_restores_occurrences(
    monkeypatch, tmp_path
):
    from llama_index.core import Document
    from llama_index.core.schema import TextNode

    from ragbench.datasets.content_identity import content_hash
    from ragbench.experiments.phase_engines import _chunk_documents_cached

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))

    class CountingSplitter:
        def __init__(self):
            self.calls = 0

        def get_nodes_from_documents(self, documents, show_progress=False):
            self.calls += 1
            document = documents[0]
            text = document.get_content()
            return [TextNode(
                text=text,
                metadata=dict(document.metadata or {}),
                start_char_idx=0,
                end_char_idx=len(text),
            )]

    source = "A repeated source document."
    docs = [
        Document(text=source, metadata={"question_id": 0, "doc_idx": 0, "task_id": "t1"}),
        Document(text=source, metadata={"question_id": 1, "doc_idx": 0, "task_id": "t2"}),
    ]
    splitter = CountingSplitter()
    nodes, stats = _chunk_documents_cached(
        docs, splitter, strategy="recursive",
        params={"chunk_size": 128, "chunk_overlap": 26},
        cache_model_key="embedding-model",
    )

    assert splitter.calls == 1
    assert len(nodes) == 2
    assert {node.metadata["question_id"] for node in nodes} == {0, 1}
    assert {node.metadata["document_hash"] for node in nodes} == {content_hash(source)}
    assert stats["unique_source_documents"] == 1
    assert stats["unique_source_documents_chunked"] == 1

    def fail_if_factory_called():
        raise AssertionError("cached documents must not initialize a splitter")

    cached_nodes, cached_stats = _chunk_documents_cached(
        docs, fail_if_factory_called, strategy="recursive",
        params={"chunk_size": 128, "chunk_overlap": 26},
        cache_model_key="embedding-model",
    )
    assert len(cached_nodes) == 2
    assert cached_stats["unique_source_documents_cache_hits"] == 1


def test_gold_overlap_threshold_is_measured_against_gold_span(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from ragbench.datasets.loader import normalizza_campione
    from ragbench.experiments.phase_engines import _annotate_gold_overlap

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    gold_sentence = "A" * 100 + "."
    source = gold_sentence + " Additional non-gold context. " * 20
    sample = normalizza_campione({
        "id": "gold-overlap",
        "question": "Which span matters?",
        "documents": [source],
        "documents_sentences": [[["0a", gold_sentence]]],
        "all_relevant_sentence_keys": ["0a"],
    }, dataset="techqa", split="validation")

    below = SimpleNamespace(metadata={
        "question_id": 0, "doc_idx": 0, "start_offset": 0, "end_offset": 5,
    })
    above = SimpleNamespace(metadata={
        "question_id": 0, "doc_idx": 0, "start_offset": 0, "end_offset": 6,
    })
    stats = _annotate_gold_overlap([below, above], [sample], threshold=0.05)

    assert below.metadata["isGold"] is False
    assert above.metadata["isGold"] is True
    assert above.metadata["isGoldByVariant"]
    assert max(above.metadata["goldOverlapByVariant"].values()) >= 0.05
    assert stats == {"chunks_labeled": 2, "gold_chunks_any_variant": 1}



def test_failed_query_transform_is_not_reused_as_a_persistent_result(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path))
    content_cache.save_query_transform(
        "Retry me?", "rewriting", {"rewrite": True}, "qwen3.5:9b",
        transformed_query="Retry me?", subquestions=[], success=False,
        error="temporary model error", elapsed_s=0.1,
    )
    assert content_cache.load_query_transform(
        "Retry me?", "rewriting", {"rewrite": True}, "qwen3.5:9b"
    ) is None



def test_analysis_artifact_cache_normalizes_json_keys_and_invalidates_by_category(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path))
    key = {"revision": "pinned", "sizes": (64, 128)}
    content_cache.save_analysis_artifact("dataset_report", key, {"questions": 10})
    assert content_cache.load_analysis_artifact(
        "dataset_report", {"revision": "pinned", "sizes": [64, 128]}
    ) == {"questions": 10}
    assert content_cache.load_analysis_artifact(
        "another_report", {"revision": "pinned", "sizes": [64, 128]}
    ) is None



def test_query_transform_cache_is_invalidated_when_llm_runtime_changes(
    monkeypatch, tmp_path
):
    from ragbench import config as runtime_config

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(runtime_config, "LLM_TEMPERATURE", 0.0)
    content_cache.save_query_transform(
        "Question?", "rewriting", {"num_rewrites": 1}, "qwen3.5:9b",
        transformed_query="Rewritten question",
        subquestions=["Rewritten question"],
        success=True,
        error=None,
        elapsed_s=0.5,
    )

    assert content_cache.load_query_transform(
        "Question?", "rewriting", {"num_rewrites": 1}, "qwen3.5:9b"
    ) is not None

    monkeypatch.setattr(runtime_config, "LLM_TEMPERATURE", 0.4)
    assert content_cache.load_query_transform(
        "Question?", "rewriting", {"num_rewrites": 1}, "qwen3.5:9b"
    ) is None
