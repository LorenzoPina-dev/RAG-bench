"""Test delle metriche retrieval con risultati attesi noti."""

import math

import pytest

from ragbench.datasets.loader import normalizza_campione
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from ragbench.evaluation.metrics import (
    aggrega_metriche,
    calcola_metriche_livello,
    calcola_metriche_ranking_con_pareggi,
    deduplica_ids,
    valuta_retrieval_campione,
)


def test_deduplica_preserva_ordine():
    assert deduplica_ids(["a", "b", "a", "", "c", "b"]) == ["a", "b", "c"]


def test_precision_recall_mrr_ndcg_map_hit():
    r = calcola_metriche_livello(["a", "b", "c", "d"], ["a", "c"], 3, "chunk")
    assert r.evaluable
    assert r.metrics["precision"] == pytest.approx(2 / 3)
    assert r.metrics["recall"] == pytest.approx(1.0)
    assert r.metrics["f1"] == pytest.approx(0.8)
    assert r.metrics["mrr"] == pytest.approx(1.0)
    idcg = 1 + 1 / math.log2(3)
    assert r.metrics["ndcg"] == pytest.approx((1 + 1 / math.log2(4)) / idcg)
    assert r.metrics["map"] == pytest.approx((1 + 2 / 3) / 2)
    assert r.metrics["hit_rate"] == 1.0


def test_ranking_with_irrelevant_first():
    r = calcola_metriche_livello(["x", "a", "c"], ["a", "c"], 3, "chunk")
    assert r.metrics["precision"] == pytest.approx(2 / 3)
    assert r.metrics["recall"] == pytest.approx(1.0)
    assert r.metrics["f1"] == pytest.approx(0.8)
    assert r.metrics["mrr"] == pytest.approx(0.5)
    idcg = 1 + 1 / math.log2(3)
    assert r.metrics["ndcg"] == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / idcg
    )
    assert r.metrics["map"] == pytest.approx((1 / 2 + 2 / 3) / 2)


def test_f1_at_k_edge_cases_and_aggregation():
    from ragbench.evaluation.metrics.retrieval import f1_at_k

    zero = calcola_metriche_livello(["x"], ["a"], 3, "chunk")
    assert zero.metrics["f1"] == 0.0
    not_evaluable = calcola_metriche_livello(["a"], [], 3, "chunk")
    assert not_evaluable.metrics["f1"] is None
    tied = calcola_metriche_ranking_con_pareggi(
        [["relevant", "irrelevant"]], ["relevant"], 1, level="sentence"
    )
    assert tied.metrics["f1"] == pytest.approx(0.5)
    assert f1_at_k(["a", "x"], ["a"], 2) == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    agg = aggrega_metriche(
        [{"chunk": {"evaluable": True, "metrics": {"f1": 0.8}}}], "chunk"
    )
    assert agg["metriche"]["f1"]["mean"] == pytest.approx(0.8)


def test_duplicates_do_not_count_twice():
    r = calcola_metriche_livello(["a", "a", "b"], ["a", "b"], 2, "chunk")
    assert r.retrieved_ids == ["a", "b"]
    assert r.metrics["precision"] == pytest.approx(1.0)
    assert r.metrics["recall"] == pytest.approx(1.0)


def test_no_relevant_annotations_are_not_zero():
    r = calcola_metriche_livello(["a"], [], 3, "chunk")
    assert r.evaluable is False
    assert r.reason == "no_relevant_annotations"
    assert all(v is None for k, v in r.metrics.items() if not k.startswith("_"))


def test_k_larger_than_retrieved_uses_fixed_denominator():
    r = calcola_metriche_livello(["a"], ["a"], 5, "chunk")
    assert r.metrics["precision"] == pytest.approx(1 / 5)
    assert r.metrics["recall"] == pytest.approx(1.0)


def _campione():
    return normalizza_campione(
        {
            "id": "s1",
            "question": "Q?",
            "documents": ["Alpha beta. Gamma delta. Epsilon zeta."],
            "response": "A",
            "documents_sentences": [
                [
                    ["0a", "Alpha beta."],
                    ["0b", "Gamma delta."],
                    ["0c", "Epsilon zeta."],
                ]
            ],
            "all_relevant_sentence_keys": ["0b", "0c"],
        }
    )


def test_sentence_level_independent_of_chunking():
    engine = GroundTruthAlignmentEngine([_campione()])
    fine = engine.align(
        "s1",
        [
            {"chunk_id": "c1", "question_id": "s1", "doc_idx": 0, "text": "Alpha beta."},
            {"chunk_id": "c2", "question_id": "s1", "doc_idx": 0, "text": "Gamma delta."},
            {"chunk_id": "c3", "question_id": "s1", "doc_idx": 0, "text": "Epsilon zeta."},
        ],
    )
    coarse = engine.align(
        "s1",
        [
            {
                "chunk_id": "big1",
                "question_id": "s1",
                "doc_idx": 0,
                "text": "Alpha beta. Gamma delta.",
            },
            {
                "chunk_id": "big2",
                "question_id": "s1",
                "doc_idx": 0,
                "text": "Epsilon zeta.",
            },
        ],
    )
    v_fine = valuta_retrieval_campione(["c1", "c2", "c3"], fine, k=3)
    v_coarse = valuta_retrieval_campione(["big1", "big2"], coarse, k=3)
    # The sentence recall remains comparable; sentence ranking preserves
    # ties when multiple sentences come from the same retrieved chunk.
    assert v_fine["sentence"]["metrics"]["recall"] == 1.0
    assert v_coarse["sentence"]["metrics"]["recall"] == 1.0
    assert v_fine["sentence"]["rank_ties"] == [["0a"], ["0b"], ["0c"]]
    assert v_coarse["sentence"]["rank_ties"] == [["0a", "0b"], ["0c"]]
    assert v_coarse["sentence"]["tie_policy"].startswith("expected_uniform")



def test_chunk_and_sentence_metrics_are_separate():
    engine = GroundTruthAlignmentEngine([_campione()])
    alignment = engine.align(
        "s1",
        [
            {"chunk_id": "c1", "question_id": "s1", "doc_idx": 0, "text": "Alpha beta."},
            {"chunk_id": "c2", "question_id": "s1", "doc_idx": 0, "text": "Gamma delta."},
            {"chunk_id": "c3", "question_id": "s1", "doc_idx": 0, "text": "Epsilon zeta."},
        ],
    )
    risultato = valuta_retrieval_campione(["c2"], alignment, k=1)
    assert risultato["chunk"]["level"] == "chunk"
    assert risultato["sentence"]["level"] == "sentence"
    assert risultato["chunk"]["evaluable"]
    assert risultato["sentence"]["evaluable"]


def test_aggregazione_esclude_non_valutabili():
    risultati = [
        {"chunk": {"evaluable": True, "metrics": {"recall": 1.0}}},
        {"chunk": {"evaluable": False, "reason": "no_gold_chunk_mapped", "metrics": {}}},
    ]
    agg = aggrega_metriche(risultati, "chunk")
    assert agg["n_valutabili"] == 1
    assert agg["n_non_valutabili"] == 1
    assert agg["motivi_esclusione"]["no_gold_chunk_mapped"] == 1
    assert agg["metriche"]["recall"]["mean"] == 1.0



def test_tie_aware_ranking_uses_expected_values_not_arbitrary_order():
    result = calcola_metriche_ranking_con_pareggi(
        [["relevant", "irrelevant"]],
        ["relevant"],
        1,
        level="sentence",
        n_available=2,
    )
    assert result.metrics["precision"] == pytest.approx(0.5)
    assert result.metrics["recall"] == pytest.approx(0.5)
    assert result.metrics["mrr"] == pytest.approx(0.5)
    assert result.metrics["map"] == pytest.approx(0.5)
    assert result.metrics["ndcg"] == pytest.approx(0.5)
    assert result.metrics["hit_rate"] == pytest.approx(0.5)
    assert result.metrics["first_relevant_rank"] == pytest.approx(1.5)
    assert result.metrics["first_relevant_rank_min"] == 1.0
    assert result.metrics["first_relevant_rank_max"] == 2.0
    # K cuts the tie group: conditional on the relevant item being in top-1,
    # its rank must be 1 even though its unconditional expected rank is 1.5.
    assert result.metrics["first_relevant_rank_at_k"] == pytest.approx(1.0)
    assert result.metrics["retrieved_count_at_k"] == 2


def test_tie_aware_full_group_average_precision_and_mrr():
    result = calcola_metriche_ranking_con_pareggi(
        [["r1", "r2"]],
        ["r1", "r2"],
        2,
        level="sentence",
        n_available=2,
    )
    assert result.metrics["precision"] == pytest.approx(1.0)
    assert result.metrics["recall"] == pytest.approx(1.0)
    assert result.metrics["mrr"] == pytest.approx(1.0)
    assert result.metrics["map"] == pytest.approx(1.0)
    assert result.metrics["ndcg"] == pytest.approx(1.0)
    assert result.metrics["hit_rate"] == pytest.approx(1.0)



def test_first_relevant_rank_at_k_is_conditional_on_a_top_k_hit():
    result = calcola_metriche_ranking_con_pareggi(
        [["irrelevant"], ["relevant", "also-irrelevant"]],
        ["relevant"],
        1,
        level="sentence",
    )
    assert result.metrics["first_relevant_rank"] == pytest.approx(2.5)
    assert result.metrics["first_relevant_rank_at_k"] is None
    assert result.metrics["hit_rate"] == 0.0


def test_metric_aggregation_includes_rank_bounds_and_retrieved_count():
    result = calcola_metriche_ranking_con_pareggi(
        [["relevant", "irrelevant"]],
        ["relevant"],
        1,
        level="sentence",
    )
    aggregate = aggrega_metriche(
        [{"sentence": result.as_dict()}],
        "sentence",
    )
    metrics = aggregate["metriche"]
    assert metrics["first_relevant_rank_min"]["mean"] == pytest.approx(1.0)
    assert metrics["first_relevant_rank_max"]["mean"] == pytest.approx(2.0)
    assert metrics["first_relevant_rank_at_k"]["mean"] == pytest.approx(1.0)
    assert metrics["retrieved_count_at_k"]["mean"] == pytest.approx(2.0)
