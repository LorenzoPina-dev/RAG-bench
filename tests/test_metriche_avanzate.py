from types import SimpleNamespace

import pytest

from ragbench.evaluation.metrics import (
    calcola_metriche_chunking,
    calcola_metriche_embedding,
    calcola_metriche_generazione,
    calcola_metriche_query_processing,
    calcola_metriche_reranking,
    descriptive_stats,
    percentile,
)


def test_legacy_module_reexports_canonical_metric_functions():
    from ragbench.evaluation.metrics import (
        calcola_metriche_chunking as legacy_chunking_metrics,
    )

    assert legacy_chunking_metrics is calcola_metriche_chunking


def _chunk(chunk_id, text, start, end):
    return SimpleNamespace(
        chunk_id=chunk_id,
        text=text,
        metadata={"doc_idx": 0, "start_offset": start, "end_offset": end},
    )


def test_descriptive_stats_interpolates_and_filters_nonfinite():
    stats = descriptive_stats([1, 2, 3, 4, None, float("nan"), float("inf")])
    assert stats["n"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["p25"] == pytest.approx(1.75)
    assert stats["p95"] == pytest.approx(3.85)
    assert stats["p95"] == pytest.approx(percentile([1, 2, 3, 4], 95))
    assert descriptive_stats([])["p95"] is None


def test_chunking_gold_union_is_distinct_from_single_chunk_preservation():
    source = "alpha beta gamma delta"
    alignment = SimpleNamespace(
        gold_sentence_ids=["g1"],
        sentence_records=[SimpleNamespace(sentence_id="g1", sentence_text=source)],
        chunks=[
            SimpleNamespace(
                chunk_id="c1",
                sentence_matches={"g1": {"status": "partial", "matched_intervals": [(0, 2)]}},
            ),
            SimpleNamespace(
                chunk_id="c2",
                sentence_matches={"g1": {"status": "partial", "matched_intervals": [(2, 4)]}},
            ),
        ],
        sentence_to_chunks={"g1": ["c1", "c2"]},
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        unmapped_gold_sentence_ids=[],
    )
    chunks = [
        _chunk("c1", "alpha beta", 0, 10),
        _chunk("c2", "gamma delta", 11, len(source)),
    ]
    metrics = calcola_metriche_chunking(
        [source], chunks, target_chunk_size=3, alignment=alignment
    )
    assert metrics["gold"]["gold_span_coverage"] == 1.0
    assert metrics["gold"]["gold_span_integrity"] == 1.0
    assert metrics["gold"]["complete_gold_sentence_preservation"] == 0.0
    assert metrics["overlap_redundancy"]["offset_aligned_chunk_fraction"] == 1.0
    assert metrics["overlap_redundancy"]["token_duplication_rate"] == 0.0


def test_chunking_does_not_claim_source_coverage_with_missing_offsets():
    metrics = calcola_metriche_chunking(
        ["a b c"], [_chunk("c", "a b", None, None)]
    )
    assert metrics["overlap_redundancy"]["source_token_coverage"] is None
    assert metrics["overlap_redundancy"]["offset_aligned_chunk_fraction"] == 0.0
    assert metrics["overlap_redundancy"]["token_duplication_rate"] is None


def test_empty_chunk_cohort_does_not_get_fake_zero_or_one_rates():
    metrics = calcola_metriche_chunking(["a b c"], [], target_chunk_size=3)
    assert metrics["dimensional"]["oversize_chunk_rate"] is None
    assert metrics["dimensional"]["within_target_size_rate"] is None
    assert metrics["dimensional"]["empty_chunk_rate"] is None


def test_embedding_invalid_zero_and_gold_pair_margin():
    nodes = [
        {"metadata": {"chunk_id": "a"}},
        {"metadata": {"chunk_id": "b"}},
        {"metadata": {"chunk_id": "c"}},
        {"metadata": {"chunk_id": "z"}},
    ]
    alignment = SimpleNamespace(
        gold_sentence_ids=["g"],
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        chunks=[
            SimpleNamespace(chunk_id="a", sentence_matches={"g": {"status": "full"}}),
            SimpleNamespace(chunk_id="b", sentence_matches={"g": {"status": "full"}}),
            SimpleNamespace(chunk_id="c", sentence_matches={}),
            SimpleNamespace(chunk_id="z", sentence_matches={}),
        ],
    )
    vectors = [[1, 0], [0.9, 0.1], [0, 1], [0, 0]]
    metrics = calcola_metriche_embedding(
        vectors, n_input_texts=4, nodes=nodes, alignment=alignment
    )
    assert metrics["embedding_dimension"] == 2
    assert metrics["n_zero_vectors"] == 1
    assert metrics["positive_negative_margin"] is not None
    assert metrics["n_positive_pairs"] == 1
    assert metrics["n_negative_pairs"] == 2
    assert metrics["n_total_candidate_pairs"] == 6
    assert metrics["n_sampled_candidate_pairs"] == 6


def test_embedding_pair_sampling_is_uniform_reproducible_and_bounded():
    nodes = [{"metadata": {"chunk_id": f"c{i}"}} for i in range(500)]
    vectors = [[float(i % 7 + 1), float(i % 11 + 1)] for i in range(500)]
    alignment = SimpleNamespace(
        gold_sentence_ids=["g"],
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        chunks=[
            SimpleNamespace(
                chunk_id=f"c{i}",
                sentence_matches=(
                    {"g": {"status": "full"}} if i < 250 else {}
                ),
            )
            for i in range(500)
        ],
    )
    a = calcola_metriche_embedding(
        vectors, n_input_texts=500, nodes=nodes, alignment=alignment
    )
    b = calcola_metriche_embedding(
        vectors, n_input_texts=500, nodes=nodes, alignment=alignment
    )
    assert a["n_total_candidate_pairs"] == 124750
    assert a["n_sampled_candidate_pairs"] == 100000
    assert a["n_valid_cosine_pairs"] == 100000
    assert a["pair_sampling_strategy"] == "uniform_without_replacement"
    assert a["n_positive_pairs"] == b["n_positive_pairs"]
    assert a["n_negative_pairs"] == b["n_negative_pairs"]


def test_query_processing_duplicate_results_are_counted_across_subqueries():
    metrics = calcola_metriche_query_processing(
        "find alpha",
        "find alpha beta",
        ["find alpha", "find beta"],
        [["a", "a", "b"], ["b", "c"]],
    )
    assert metrics["query_expansion_ratio"] == pytest.approx(1.5)
    assert metrics["number_generated_subqueries"] == 2
    assert metrics["number_generated_subqueries_raw"] == 2
    assert metrics["duplicate_subquery_count"] == 0
    assert metrics["duplicate_results_across_subqueries"] == 1
    assert metrics["duplicate_result_rate_across_subqueries"] == pytest.approx(0.25)
    assert metrics["pairwise_subquery_result_jaccard_mean"] == pytest.approx(1 / 3)
    assert metrics["pairwise_subquery_result_overlap_mean"] == pytest.approx(0.5)
    assert metrics["subquery_details"][1]["marginal_unique_result_count"] == 1
    assert metrics["subquery_details"][1]["overlap_with_previous_subqueries"] == 1


def test_reranking_correlations_and_candidate_pool_integrity():
    unchanged = calcola_metriche_reranking(["a", "b", "c"], ["a", "b"], k=2)
    assert unchanged["reranker_pool_integrity"] is True
    assert unchanged["kendall_tau_b_retained_candidates"] == pytest.approx(1.0)
    assert unchanged["spearman_rank_correlation_retained_candidates"] == pytest.approx(1.0)
    changed = calcola_metriche_reranking(["a", "b", "c"], ["c", "a"], k=2)
    assert changed["top_k_jaccard"] == pytest.approx(1.0 / 3.0)
    assert changed["top_k_retention_precision"] == pytest.approx(0.5)
    assert changed["top_k_retention_recall"] == pytest.approx(0.5)
    assert changed["kendall_tau_b_retained_candidates"] == pytest.approx(-1.0)
    assert changed["spearman_rank_correlation_retained_candidates"] == pytest.approx(-1.0)
    bad = calcola_metriche_reranking(["a"], ["outside"], k=1)
    assert bad["reranker_pool_integrity"] is False
    assert bad["top_k_jaccard"] is None


def test_generation_metrics_require_verified_reference_and_use_multiset_f1():
    missing = calcola_metriche_generazione("answer", None)
    assert missing["token_f1"] is None
    assert missing["generation_metrics_reason"] == "verified_reference_answer_unavailable"
    valid = calcola_metriche_generazione("red red blue", "red blue green")
    assert valid["token_precision"] == pytest.approx(2 / 3)
    assert valid["token_recall"] == pytest.approx(2 / 3)
    assert valid["token_f1"] == pytest.approx(2 / 3)
    assert valid["exact_match"] == 0.0


def test_structured_output_json_validation():
    valid = calcola_metriche_generazione(
        '{"ok": true}', "ok", structured_output=True
    )
    invalid = calcola_metriche_generazione(
        "not-json", "ok", structured_output=True
    )
    assert valid["structured_output_valid_json"] is True
    assert invalid["structured_output_valid_json"] is False



def test_empty_chunk_set_means_zero_source_coverage():
    metrics = calcola_metriche_chunking(
        ["alpha beta gamma"], [], target_chunk_size=3
    )
    assert metrics["overlap_redundancy"]["source_token_coverage"] == 0.0



def test_generation_rejects_tokenless_reference_as_not_evaluable():
    metrics = calcola_metriche_generazione(
        "I am an answer.", "— ... !!!"
    )
    assert metrics["reference_available"] is True
    assert metrics["reference_has_word_tokens"] is False
    assert metrics["token_f1"] is None
    assert metrics["exact_match"] is None
    assert metrics["generation_metrics_reason"] == "verified_reference_has_no_word_tokens"



def test_embedding_margin_is_not_computed_without_evaluable_gold():
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    nodes = [{"metadata": {"chunk_id": "a"}}, {"metadata": {"chunk_id": "b"}}]
    metrics = calcola_metriche_embedding(vectors, n_input_texts=2, nodes=nodes)
    assert metrics["positive_negative_margin"] is None
    assert metrics["n_positive_pairs"] is None
    assert metrics["n_negative_pairs"] is None
    assert metrics["positive_negative_margin_reason"] == "ground_truth_alignment_not_available"


def test_embedding_margin_rejects_ambiguous_gold_alignment():
    vectors = [[1.0, 0.0], [0.9, 0.1]]
    nodes = [{"metadata": {"chunk_id": "a"}}, {"metadata": {"chunk_id": "b"}}]
    alignment = SimpleNamespace(
        gold_sentence_ids=["g"],
        evaluable=False,
        ambiguous_gold_sentence_ids=["g"],
        chunks=[
            SimpleNamespace(chunk_id="a", sentence_matches={"g": {"status": "full"}}),
            SimpleNamespace(chunk_id="b", sentence_matches={"g": {"status": "full"}}),
        ],
    )
    metrics = calcola_metriche_embedding(
        vectors, n_input_texts=2, nodes=nodes, alignment=alignment
    )
    assert metrics["positive_negative_margin"] is None
    assert metrics["n_total_candidate_pairs"] is None
    assert metrics["positive_negative_margin_reason"] == "ambiguous_gold_sentence_alignment"



def test_gold_alignment_success_is_zero_when_no_chunk_preserves_gold():
    source = "alpha beta gamma"
    alignment = SimpleNamespace(
        gold_sentence_ids=["g1"],
        sentence_records=[SimpleNamespace(sentence_id="g1", sentence_text=source)],
        chunks=[
            SimpleNamespace(chunk_id="c1", sentence_matches={}),
        ],
        sentence_to_chunks={},
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        unmapped_gold_sentence_ids=["g1"],
    )
    metrics = calcola_metriche_chunking(
        [source], [_chunk("c1", "unrelated text", 0, len(source))],
        alignment=alignment,
    )
    assert metrics["gold"]["evaluable"] is True
    assert metrics["gold"]["gold_alignment_success_rate"] == 0.0
    assert metrics["gold"]["gold_span_coverage"] == 0.0
    assert metrics["gold"]["complete_gold_sentence_preservation"] == 0.0



def test_boundary_break_and_fragmentation_are_distinct_exact_metrics():
    source = "alpha beta gamma delta"
    alignment = SimpleNamespace(
        gold_sentence_ids=["g1"],
        sentence_records=[SimpleNamespace(
            sentence_id="g1",
            sentence_text=source,
            doc_idx=0,
            source_start=0,
            source_end=len(source),
        )],
        chunks=[
            SimpleNamespace(
                chunk_id="c1",
                sentence_matches={"g1": {"status": "partial", "matched_intervals": [(0, 2)]}},
            ),
            SimpleNamespace(
                chunk_id="c2",
                sentence_matches={"g1": {"status": "partial", "matched_intervals": [(2, 4)]}},
            ),
        ],
        sentence_to_chunks={"g1": ["c1", "c2"]},
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        unmapped_gold_sentence_ids=[],
    )
    chunks = [
        _chunk("c1", "alpha beta", 0, len("alpha beta")),
        _chunk("c2", "gamma delta", source.index("gamma"), len(source)),
    ]

    metrics = calcola_metriche_chunking([source], chunks, alignment=alignment)
    gold = metrics["gold"]
    assert gold["gold_span_integrity"] == pytest.approx(1.0)
    assert gold["complete_gold_sentence_preservation"] == pytest.approx(0.0)
    assert gold["gold_sentence_fragmentation_rate"] == pytest.approx(1.0)
    assert gold["gold_boundary_break_rate"] == pytest.approx(1.0)
    assert gold["gold_boundary_cut_count"] == 1
    assert gold["gold_boundary_offset_coverage"] == pytest.approx(1.0)


def test_boundary_break_is_zero_when_chunk_keeps_gold_sentence_intact():
    source = "alpha beta gamma delta"
    alignment = SimpleNamespace(
        gold_sentence_ids=["g1"],
        sentence_records=[SimpleNamespace(
            sentence_id="g1",
            sentence_text=source,
            doc_idx=0,
            source_start=0,
            source_end=len(source),
        )],
        chunks=[
            SimpleNamespace(
                chunk_id="c1",
                sentence_matches={"g1": {"status": "full", "matched_intervals": [(0, 4)]}},
            ),
        ],
        sentence_to_chunks={"g1": ["c1"]},
        evaluable=True,
        ambiguous_gold_sentence_ids=[],
        unmapped_gold_sentence_ids=[],
    )
    metrics = calcola_metriche_chunking(
        [source], [_chunk("c1", source, 0, len(source))], alignment=alignment
    )
    assert metrics["gold"]["gold_sentence_fragmentation_rate"] == 0.0
    assert metrics["gold"]["gold_boundary_break_rate"] == 0.0
    assert metrics["gold"]["gold_boundary_cut_count"] == 0


def test_reranking_rank_displacement_uses_original_absolute_candidate_ranks():
    metrics = calcola_metriche_reranking(
        ["a", "b", "c", "d"],
        ["d", "a"],
        k=2,
    )
    # Original ranks are d=4, a=1; reranked positions are d=1, a=2.
    assert metrics["mean_absolute_rank_displacement_retained"] == pytest.approx(2.0)


def test_generation_disabled_returns_not_applicable_instead_of_zero_scores():
    metrics = calcola_metriche_generazione(
        "",
        "verified answer",
        generation_enabled=False,
    )
    assert metrics["generation_executed"] is False
    assert metrics["reference_available"] is True
    assert metrics["answer_empty"] is None
    assert metrics["answer_token_count"] is None
    assert metrics["exact_match"] is None
    assert metrics["token_precision"] is None
    assert metrics["token_recall"] is None
    assert metrics["token_f1"] is None
    assert metrics["generation_metrics_reason"] == "generation_disabled"


def test_embedding_metrics_reject_non_aligned_nodes_and_vectors():
    with pytest.raises(ValueError, match="allineati uno-a-uno"):
        calcola_metriche_embedding(
            [[1.0, 0.0]],
            n_input_texts=2,
            nodes=[
                {"metadata": {"chunk_id": "c1"}},
                {"metadata": {"chunk_id": "c2"}},
            ],
        )
