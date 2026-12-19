"""Test delle statistiche usate per scegliere i test sul dataset."""

import pytest

from ragbench.experiments.dataset_analysis import (
    PartitionAccumulator,
    profilo_domanda,
    raccomanda,
    stima_num_chunk,
)


def _record(**overrides):
    record = {
        "id": "42",
        "question": "What is X?",
        "documents": [
            "Doc zero has two sentences. The second one is gold.",
            "Doc one has one gold sentence.",
        ],
        "response": "X is Y.",
        "documents_sentences": [
            [
                ["0a", "Doc zero has two sentences."],
                ["0b", "The second one is gold."],
            ],
            [["1a", "Doc one has one gold sentence."]],
        ],
        "all_relevant_sentence_keys": ["0b", "1a"],
        "all_utilized_sentence_keys": ["1a"],
        "dataset_name": "synthetic",
    }
    record.update(overrides)
    return record


def test_stima_num_chunk_copre_casi_limite():
    assert stima_num_chunk(0, 64, 16) == 0
    assert stima_num_chunk(10, 64, 16) == 1
    assert stima_num_chunk(64, 64, 16) == 1
    assert stima_num_chunk(100, 64, 16) == 2
    assert stima_num_chunk(113, 64, 16) == 3


def test_profilo_domanda_gold_e_chunk():
    profilo = profilo_domanda(
        _record(),
        sample_id="42",
        chunk_sizes=[64, 512],
        overlap_ratio=0.25,
        top_ks=[5],
        token_estimator="approx",
    )
    assert profilo["n_documents"] == 2
    assert profilo["n_sentences"] == 3
    assert profilo["n_relevant_keys"] == 2
    assert profilo["n_missing_relevant"] == 0
    assert profilo["n_gold_sentences"] == 2
    assert profilo["n_gold_documents"] == 2
    assert profilo["n_utilized_gold"] == 1
    assert profilo["gold_sentence_ratio"] == pytest.approx(2 / 3)
    assert profilo["chunks_64"] == profilo["chunks_512"] == 2
    assert profilo["gold_chunks_est_64"] >= profilo["n_gold_documents"]
    assert profilo["gold_chunks_est_512"] >= profilo["n_gold_documents"]


def test_profilo_domanda_senza_gold_non_inventa_frasi():
    profilo = profilo_domanda(
        _record(
            all_relevant_sentence_keys=None,
            all_utilized_sentence_keys=None,
        ),
        sample_id="43",
        chunk_sizes=[64],
        top_ks=[5],
    )
    assert profilo["n_relevant_keys"] == 0
    assert profilo["n_gold_sentences"] == 0
    assert profilo["gold_sentence_ratio"] == 0.0
    assert profilo["gold_chunks_est_64"] == 0


def test_accumulatore_aggrega_e_non_confonde_gold_con_tutte_le_domande():
    accumulator = PartitionAccumulator(
        config="synthetic",
        split="test",
        chunk_sizes=[64, 512],
        top_ks=[5],
        reference_chunk_size=512,
    )
    for sample_id, record in (
        ("42", _record()),
        (
            "43",
            _record(
                documents=["word " * 1000],
                documents_sentences=[[["0a", "word " * 1000]]],
                all_relevant_sentence_keys=None,
                all_utilized_sentence_keys=None,
            ),
        ),
    ):
        profilo = profilo_domanda(record, sample_id, chunk_sizes=[64, 512], top_ks=[5])
        profilo["config"] = "synthetic"
        profilo["split"] = "test"
        accumulator.add(profilo)

    summary = accumulator.summary()
    assert summary["n_questions"] == 2
    assert summary["n_gold_questions"] == 1
    assert summary["gold_question_ratio"] == pytest.approx(0.5)
    assert summary["n_gold_sentences"] == 2
    assert summary["avg_gold_sentences_per_gold_question"] == pytest.approx(2.0)
    assert summary["relevant_key_mapping_ratio"] == pytest.approx(1.0)
    assert summary["trivial_rate_512_k5"] == pytest.approx(1.0)
    assert summary["trivial_rate_64_k5"] == pytest.approx(0.5)


def test_raccomandazione_trova_un_chunk_size_utile():
    summary = {
        "config": "synthetic",
        "split": "test",
        "n_questions": 10,
        "n_gold_questions": 10,
        "median_documents_per_question": 4,
        "median_corpus_sentences": 20,
        "avg_gold_sentences_per_gold_question": 3.0,
        "avg_corpus_tokens": 1200,
        "median_chunks_512": 100,
        "median_chunks_64": 400,
        "median_chunks_128": 250,
        "median_chunks_256": 180,
        "median_chunks_1024": 50,
        "reference_chunk_size": 512,
    }
    rec = raccomanda(
        summary,
        chunk_sizes=[64, 128, 256, 512, 1024],
        top_ks=[5, 10, 20],
        reference_chunk_size=512,
        overlap_ratio=0.25,
    )
    assert rec["quality"] == "good"
    assert rec["recommended_chunk_size"] == 1024
    assert rec["recommended_top_k"] == 20
    assert rec["recommended_overlap"] == 256


def test_raccomandazione_segnala_corpus_triviale():
    summary = {
        "config": "synthetic",
        "split": "test",
        "n_questions": 10,
        "n_gold_questions": 10,
        "median_documents_per_question": 4,
        "median_corpus_sentences": 18,
        "avg_gold_sentences_per_gold_question": 4.0,
        "avg_corpus_tokens": 600,
        "median_chunks_512": 4,
        "median_chunks_64": 4,
        "median_chunks_128": 4,
        "median_chunks_256": 4,
        "median_chunks_1024": 4,
        "reference_chunk_size": 512,
    }
    rec = raccomanda(summary, chunk_sizes=[64, 128, 256, 512, 1024], top_ks=[5, 10, 20])
    assert rec["quality"] == "trivial"
    assert "retrieval_trivial" in rec["flags"]


def test_raccomandazione_senza_gold():
    summary = {
        "config": "synthetic",
        "split": "test",
        "n_questions": 10,
        "n_gold_questions": 0,
        "median_documents_per_question": 4,
        "median_corpus_sentences": 18,
        "avg_corpus_tokens": 600,
        "median_chunks_512": 40,
        "median_chunks_64": 100,
        "reference_chunk_size": 512,
    }
    rec = raccomanda(summary, chunk_sizes=[64, 512], top_ks=[5])
    assert rec["quality"] == "no_gold"
    assert "no_gold" in rec["flags"]



def test_partition_report_and_per_task_metrics_are_reused_independently(
    monkeypatch, tmp_path
):
    import ragbench.experiments.dataset_analysis as dataset_analysis

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    rows = [_record()]
    dataset_loads = []
    profile_calls = []
    real_profile = dataset_analysis.profilo_domanda

    def fake_load_dataset(dataset_id, config, *, split, revision=None):
        dataset_loads.append((dataset_id, config, split, revision))
        return list(rows)

    def counting_profile(*args, **kwargs):
        profile_calls.append(kwargs.get("sample_id"))
        return real_profile(*args, **kwargs)

    monkeypatch.setattr(dataset_analysis, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(dataset_analysis, "profilo_domanda", counting_profile)
    cache_dir = tmp_path / "partition_reports"

    first, _ = dataset_analysis.analizza_partizione(
        config="techqa", split="validation", dataset_id="dataset/repo",
        max_questions=None, seed=42, strategy="seeded",
        chunk_sizes=[64, 128], top_ks=[5], overlap_ratio=0.25,
        token_estimator="approx", reference_chunk_size=64,
        cache_dir=cache_dir, save_details=False, refresh=False, quiet=True,
        dataset_revision="pinned-rev",
    )
    # A report-level setting changes the aggregate but not the per-task profile.
    second, _ = dataset_analysis.analizza_partizione(
        config="techqa", split="validation", dataset_id="dataset/repo",
        max_questions=None, seed=42, strategy="seeded",
        chunk_sizes=[64, 128], top_ks=[5], overlap_ratio=0.25,
        token_estimator="approx", reference_chunk_size=128,
        cache_dir=cache_dir, save_details=False, refresh=False, quiet=True,
        dataset_revision="pinned-rev",
    )
    assert first["n_questions"] == second["n_questions"] == 1
    assert len(dataset_loads) == 2  # signature changed, so the source split was checked again
    assert profile_calls == ["42"]  # its content-derived metrics were reused

    def fail_load(*_args, **_kwargs):
        raise AssertionError("an exact partition cache hit must not load Hugging Face")

    monkeypatch.setattr(dataset_analysis, "load_dataset", fail_load)
    third, _ = dataset_analysis.analizza_partizione(
        config="techqa", split="validation", dataset_id="dataset/repo",
        max_questions=None, seed=42, strategy="seeded",
        chunk_sizes=[64, 128], top_ks=[5], overlap_ratio=0.25,
        token_estimator="approx", reference_chunk_size=128,
        cache_dir=cache_dir, save_details=False, refresh=False, quiet=True,
        dataset_revision="pinned-rev",
    )
    assert third == second


def test_partition_cache_signature_includes_dataset_revision():
    from ragbench.experiments.dataset_analysis import _cache_signature

    common = dict(
        dataset_id="dataset/repo", config="techqa", split="validation",
        max_questions=None, seed=42, strategy="seeded",
        chunk_sizes=[64, 128], top_ks=[5], overlap_ratio=0.25,
        token_estimator="approx", reference_chunk_size=128,
    )
    first = _cache_signature(**common, dataset_revision="commit-a")
    second = _cache_signature(**common, dataset_revision="commit-b")
    assert first != second



def test_tiktoken_text_metric_cache_is_shared_by_dataset_analysis_calls(
    monkeypatch, tmp_path
):
    import ragbench.chunking as chunking
    import ragbench.experiments.dataset_analysis as dataset_analysis

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    dataset_analysis._TEXT_METRIC_MEMORY.clear()
    calls = []

    def fake_count(text):
        calls.append(text)
        return len(str(text).split()) * 3

    monkeypatch.setattr(chunking, "conta_token", fake_count)
    first = dataset_analysis.conta_token_stimati(
        "Repeated sentence for the report.", "tiktoken"
    )
    dataset_analysis._TEXT_METRIC_MEMORY.clear()
    second = dataset_analysis.conta_token_stimati(
        "Repeated sentence for the report.", "tiktoken"
    )

    assert first == second == 15
    assert calls == ["Repeated sentence for the report."]



def test_recursive_chunk_count_cache_deduplicates_documents_and_reuses_cohort(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import ragbench.experiments.dataset_analysis as dataset_analysis

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    samples = [
        SimpleNamespace(task_id="task-1", documents=["Shared contract.", "Unique clause A."]),
        SimpleNamespace(task_id="task-2", documents=["Shared contract.", "Unique clause B."]),
    ]
    calls = []

    class FakeNode:
        pass

    class FakeSplitter:
        def __init__(self, size, overlap):
            self.size = size
            self.overlap = overlap

        def get_nodes_from_documents(self, documents):
            text = documents[0].text
            calls.append((text, self.size, self.overlap))
            if not text.strip():
                return []
            stride = max(1, self.size - self.overlap)
            n_chunks = 1 if len(text) <= self.size else 1 + (
                (len(text) - self.size + stride - 1) // stride
            )
            return [FakeNode() for _ in range(n_chunks)]

    monkeypatch.setattr(
        "ragbench.chunking.crea_splitter",
        lambda strategy, chunk_size, chunk_overlap: FakeSplitter(
            chunk_size, chunk_overlap
        ),
    )
    first, first_stats = dataset_analysis.cached_recursive_chunk_counts(
        samples, [8], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )
    assert len(calls) == 3  # three unique source documents, not four task occurrences
    assert first_stats["cohort_cache_hit"] is False
    assert first_stats["by_chunk_size"]["8"]["document_cache_misses"] == 3
    assert set(first["8"]) == {"task-1", "task-2"}

    def fail_splitter(*_args, **_kwargs):
        raise AssertionError("an exact cached cohort must not create a splitter")

    monkeypatch.setattr("ragbench.chunking.crea_splitter", fail_splitter)
    second, second_stats = dataset_analysis.cached_recursive_chunk_counts(
        samples, [8], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )
    assert second == first
    assert second_stats["cohort_cache_hit"] is True
    assert second_stats["documents_chunked_this_call"] == 0


def test_recursive_chunk_count_reuses_document_cache_for_a_changed_cohort(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import ragbench.experiments.dataset_analysis as dataset_analysis

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    calls = []

    class FakeSplitter:
        def get_nodes_from_documents(self, documents):
            calls.append(documents[0].text)
            return [object()]

    monkeypatch.setattr(
        "ragbench.chunking.crea_splitter",
        lambda *_args, **_kwargs: FakeSplitter(),
    )
    first_samples = [
        SimpleNamespace(task_id="task-1", documents=["Shared source."])
    ]
    dataset_analysis.cached_recursive_chunk_counts(
        first_samples, [64], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )
    assert calls == ["Shared source."]

    # Cohort identity changes, but source-document chunk counts remain reusable.
    second_samples = [
        SimpleNamespace(task_id="task-1", documents=["Shared source."]),
        SimpleNamespace(task_id="task-2", documents=["Shared source."]),
    ]

    def fail_splitter(*_args, **_kwargs):
        raise AssertionError("shared source document should come from document cache")

    monkeypatch.setattr("ragbench.chunking.crea_splitter", fail_splitter)
    counts, stats = dataset_analysis.cached_recursive_chunk_counts(
        second_samples, [64], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )
    assert counts["64"] == {"task-1": 1, "task-2": 1}
    assert stats["cohort_cache_hit"] is False
    assert stats["by_chunk_size"]["64"]["document_cache_hits"] == 1
    assert stats["documents_chunked_this_call"] == 0



def test_recursive_chunk_count_warm_cohort_hit_does_not_read_document_text(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    import ragbench.experiments.dataset_analysis as dataset_analysis

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    samples = [
        SimpleNamespace(task_id="task-1", documents=["Shared contract."]),
    ]
    real_splitter = dataset_analysis.cached_recursive_chunk_counts
    first, _ = real_splitter(
        samples, [64], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )

    class TaskWithoutDocuments:
        task_id = "task-1"

        @property
        def documents(self):
            raise AssertionError("warm cohort cache must not touch document payloads")

    second, stats = real_splitter(
        [TaskWithoutDocuments()], [64], overlap_ratio=0.20,
        dataset_id="dataset/repo", dataset="cuad",
        split="validation", revision="pinned-rev",
    )
    assert second == first
    assert stats["cohort_cache_hit"] is True
