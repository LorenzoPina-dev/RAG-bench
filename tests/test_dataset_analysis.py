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
