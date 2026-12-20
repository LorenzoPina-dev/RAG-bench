from ragbench.experiments.live_analytics import (
    _annotator_primary_metrics,
    _phase_metric_summary,
)


def _retrieval(ndcg, recall):
    return {
        "sentence_strict": {
            "evaluable": True,
            "metrics": {"ndcg": ndcg, "recall": recall},
        }
    }


def test_dual_gold_metrics_are_separate_and_single_gold_stays_common():
    records = [
        {
            "example_id": "dual-task",
            "metrics": {
                "annotation_variant_count": 2,
                "retrieval": {
                    "sentence_strict": {"evaluable": False, "metrics": {}},
                },
                "by_annotator": {
                    "GPT": {"retrieval": _retrieval(0.8, 0.75)},
                    "Claude": {"retrieval": _retrieval(0.4, 0.5)},
                },
            },
        },
        {
            "example_id": "single-task",
            "metrics": {
                "annotation_variant_count": 1,
                "retrieval": _retrieval(0.6, 0.5),
            },
        },
    ]

    summary = _phase_metric_summary("retrieval", records)

    assert summary["sentence_ndcg"]["values"] == [0.6]
    assert summary["sentence_ndcg"]["mean"] == 0.6
    assert summary["sentence_ndcg"]["count"] == 1
    assert summary["sentence_ndcg"]["total"] == 1
    # The full gold metric family for a single-annotation task remains
    # available without an annotator suffix.
    assert summary["retrieval_sentence_strict_recall"]["values"] == [0.5]
    assert summary["retrieval_sentence_strict_recall"]["count"] == 1

    assert summary["sentence_ndcg__annotator__GPT"]["values"] == [0.8]
    assert summary["retrieval_sentence_strict_recall__annotator__GPT"]["values"] == [0.75]
    assert summary["sentence_ndcg__annotator__GPT"]["count"] == 1
    assert summary["sentence_ndcg__annotator__Claude"]["values"] == [0.4]
    assert summary["sentence_ndcg__annotator__Claude"]["count"] == 1
    assert summary["retrieval_sentence_strict_recall__annotator__Claude"]["values"] == [0.5]

    primary = _annotator_primary_metrics("retrieval", summary)
    assert primary["GPT"]["value"] == 0.8
    assert primary["Claude"]["value"] == 0.4
    assert primary["GPT"]["count"] == primary["Claude"]["count"] == 1


def test_reranking_metrics_keep_before_and_after_rankings_per_annotator():
    records = [{
        "example_id": "task-1",
        "metrics": {
            "annotation_variant_count": 2,
            "by_annotator": {
                "GPT": {
                    "retrieval": _retrieval(0.9, 1.0),
                    "retrieval_before_reranking": _retrieval(0.5, 0.5),
                    "retrieval_deltas": {
                        "sentence_strict": {"ndcg": 0.4, "recall": 0.5},
                    },
                },
                "Claude": {
                    "retrieval": _retrieval(0.6, 0.75),
                    "retrieval_before_reranking": _retrieval(0.4, 0.5),
                    "retrieval_deltas": {
                        "sentence_strict": {"ndcg": 0.2, "recall": 0.25},
                    },
                },
            },
        },
    }]

    summary = _phase_metric_summary("reranking", records)

    assert summary["sentence_ndcg__annotator__GPT"]["mean"] == 0.9
    assert summary["sentence_ndcg__annotator__Claude"]["mean"] == 0.6
    assert summary["retrieval_before_reranking_sentence_strict_ndcg__annotator__GPT"]["mean"] == 0.5
    assert summary["retrieval_before_reranking_sentence_strict_ndcg__annotator__Claude"]["mean"] == 0.4
    assert summary["reranking_delta_sentence_strict_ndcg__annotator__GPT"]["mean"] == 0.4
    assert summary["reranking_delta_sentence_strict_ndcg__annotator__Claude"]["mean"] == 0.2


def test_chunking_and_embedding_gold_diagnostics_remain_per_annotator():
    chunking_records = [{
        "example_id": "task-1",
        "metrics": {
            "chunking": {
                "gold": {"gold_span_integrity_single_chunk": None},
            },
            "by_annotator": {
                "GPT": {"gold": {"gold_span_integrity_single_chunk": 0.8}},
                "Claude": {"gold": {"gold_span_integrity_single_chunk": 0.6}},
            },
        },
    }]
    chunking = _phase_metric_summary("chunking", chunking_records)
    assert "gold_span_integrity_single_chunk" not in chunking
    assert chunking["gold_span_integrity_single_chunk__annotator__GPT"]["mean"] == 0.8
    assert chunking["gold_span_integrity_single_chunk__annotator__Claude"]["mean"] == 0.6

    embedding_records = [{
        "example_id": "task-1",
        "metrics": {
            "embedding": {
                "invalid_vector_rate": 0.0,
                "by_annotator": {
                    "GPT": {
                        "positive_non_gold_similarity_gap": 0.35,
                        "query_gold_similarity": {"mean_gold_chunk_cosine_similarity": 0.7},
                    },
                    "Claude": {
                        "positive_non_gold_similarity_gap": 0.1,
                        "query_gold_similarity": {"mean_gold_chunk_cosine_similarity": 0.5},
                    },
                },
            },
            "embedding_metrics": {"invalid_vector_rate": 0.0},
        },
    }]
    embedding = _phase_metric_summary("embedding", embedding_records)
    assert embedding["invalid_vector_rate"]["mean"] == 0.0
    assert embedding["positive_non_gold_similarity_gap__annotator__GPT"]["mean"] == 0.35
    assert embedding["positive_non_gold_similarity_gap__annotator__Claude"]["mean"] == 0.1
    assert embedding["query_gold_similarity__annotator__GPT"]["mean"] == 0.7
    assert embedding["query_gold_similarity__annotator__Claude"]["mean"] == 0.5


def test_query_processing_and_generation_metrics_are_not_duplicated_by_gold():
    record = {
        "example_id": "task-1",
        "metrics": {
            "query_processing_metrics": {"transform_success": 1.0},
            "generation": {"token_f1": 0.75},
            "by_annotator": {
                "GPT": {"retrieval": _retrieval(0.8, 0.8)},
                "Claude": {"retrieval": _retrieval(0.7, 0.7)},
            },
        },
    }
    query = _phase_metric_summary("query_processing", [record])
    prompting = _phase_metric_summary("prompting", [record])

    assert query["transform_success"]["mean"] == 1.0
    assert not any("annotator" in key for key in query)
    assert prompting["token_f1"]["mean"] == 0.75
    assert not any("annotator" in key for key in prompting)
