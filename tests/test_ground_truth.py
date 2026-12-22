"""Test del GroundTruthAlignmentEngine."""

from ragbench.evaluation.validation.ground_truth import (
    GroundTruthAlignmentEngine,
    abbina_frase_a_chunk,
    ranking_frasi_da_chunk,
)
from ragbench.datasets.loader import normalizza_campione
from ragbench.evaluation.metrics import valuta_retrieval_campione


def _campione():
    return normalizza_campione(
        {
            "id": "s1",
            "question": "Q?",
            "documents": [
                "Alpha beta gamma. Delta epsilon zeta. Eta theta iota.",
            ],
            "response": "A",
            "documents_sentences": [
                [
                    ["0a", "Alpha beta gamma."],
                    ["0b", "Delta epsilon zeta."],
                    ["0c", "Eta theta iota."],
                ]
            ],
            "all_relevant_sentence_keys": ["0b", "0c"],
            "all_utilized_sentence_keys": ["0b"],
        }
    )


def test_match_full_and_partial():
    full = abbina_frase_a_chunk("xx Alpha beta gamma. yy", "Alpha beta gamma.")
    assert full["status"] == "full"
    assert full["coverage"] == 1.0

    partial = abbina_frase_a_chunk("Delta epsilon", "Delta epsilon zeta.")
    assert partial["status"] == "partial"
    assert 0.5 <= partial["coverage"] < 1.0

    none = abbina_frase_a_chunk("Completely unrelated words.", "Alpha beta gamma.")
    assert none["status"] == "none"


def test_align_maps_chunks_to_sentences_and_gold():
    samples = [_campione()]
    engine = GroundTruthAlignmentEngine(samples)
    chunks = [
        {"chunk_id": "c1", "question_id": "s1", "doc_idx": 0, "text": "Alpha beta gamma."},
        {
            "chunk_id": "c2",
            "question_id": "s1",
            "doc_idx": 0,
            "text": "Delta epsilon zeta. Eta theta iota.",
        },
    ]
    result = engine.align("s1", chunks)
    per_chunk = {c.chunk_id: c.sentence_ids for c in result.chunks}
    assert per_chunk["c1"] == ["0a"]
    assert per_chunk["c2"] == ["0b", "0c"]
    assert result.gold_sentence_ids == ["0b", "0c"]
    assert result.unmapped_gold_sentence_ids == []
    assert result.gold_sentence_coverage == 1.0
    assert result.evaluable is True


def test_align_without_annotations_is_not_evaluable_and_no_gold():
    samples = [
        normalizza_campione(
            {
                "id": "s2",
                "question": "Q?",
                "documents": ["One sentence."],
                "response": "",
                "documents_sentences": [[["0a", "One sentence."]]],
                "all_relevant_sentence_keys": [],
            }
        )
    ]
    engine = GroundTruthAlignmentEngine(samples)
    result = engine.align(
        "s2",
        [{"chunk_id": "c1", "question_id": "s2", "doc_idx": 0, "text": "One sentence."}],
    )
    assert result.gold_sentence_ids == []
    assert result.evaluable is False
    assert result.reason == "no_relevant_sentence_annotations"


def test_split_sentence_is_flagged_but_not_full_gold():
    samples = [_campione()]
    engine = GroundTruthAlignmentEngine(samples)
    chunks = [
        {"chunk_id": "c1", "question_id": "s1", "doc_idx": 0, "text": "Delta epsilon"},
        {"chunk_id": "c2", "question_id": "s1", "doc_idx": 0, "text": "zeta. Eta theta iota."},
    ]
    result = engine.align("s1", chunks)
    per_chunk = {c.chunk_id: c for c in result.chunks}
    assert per_chunk["c1"].sentence_ids == []
    assert per_chunk["c1"].sentence_matches["0b"]["status"] == "partial"
    assert "0b" in result.sentence_to_chunks
    # La frase spezzata non è un match pieno: non gonfia il gold chunk-level.
    assert "0b" not in per_chunk["c1"].sentence_ids


def test_align_merges_partial_and_full_matches_for_same_sentence():
    sample = normalizza_campione(
        {
            "id": "s3",
            "question": "Q?",
            "documents": ["Alpha beta gamma delta."],
            "documents_sentences": [[["0a", "Alpha beta gamma delta."]]],
            "all_relevant_sentence_keys": ["0a"],
        }
    )
    result = GroundTruthAlignmentEngine([sample]).align(
        "s3",
        [
            {"chunk_id": "partial", "question_id": "s3", "doc_idx": 0, "text": "Alpha beta gamma."},
            {"chunk_id": "full", "question_id": "s3", "doc_idx": 0, "text": "Alpha beta gamma delta."},
        ],
    )
    assert result.gold_sentence_coverage == 1.0


def test_duplicate_sentence_not_counted_twice_in_ranking():
    chunk_sentences = {
        "c1": ["0a", "0b"],
        "c2": ["0b", "0c"],
    }
    ranking = ranking_frasi_da_chunk(["c1", "c2"], chunk_sentences)
    assert ranking == ["0a", "0b", "0c"]


def test_two_chunkers_same_information_same_sentence_ranking():
    samples = [_campione()]
    engine = GroundTruthAlignmentEngine(samples)
    chunky = [
        {
            "chunk_id": "big",
            "question_id": "s1",
            "doc_idx": 0,
            "text": "Alpha beta gamma. Delta epsilon zeta. Eta theta iota.",
        }
    ]
    fine = [
        {"chunk_id": "a", "question_id": "s1", "doc_idx": 0, "text": "Alpha beta gamma."},
        {"chunk_id": "b", "question_id": "s1", "doc_idx": 0, "text": "Delta epsilon zeta."},
        {"chunk_id": "c", "question_id": "s1", "doc_idx": 0, "text": "Eta theta iota."},
    ]
    r1 = engine.align("s1", chunky)
    r2 = engine.align("s1", fine)
    # Entrambi recuperano tutte le frasi: ranking sentence-level equivalente.
    assert r1.sentence_ranking(["big"]) == ["0a", "0b", "0c"]
    assert r2.sentence_ranking(["a", "b", "c"]) == ["0a", "0b", "0c"]
    assert r1.sentence_ranking(["big"]) == r2.sentence_ranking(["a", "b", "c"])


def test_unmapped_gold_sentence_is_reported():
    samples = [_campione()]
    engine = GroundTruthAlignmentEngine(samples)
    chunks = [
        {"chunk_id": "c1", "question_id": "s1", "doc_idx": 0, "text": "Alpha beta gamma."},
    ]
    result = engine.align("s1", chunks)
    assert result.unmapped_gold_sentence_ids == ["0b", "0c"]
    assert result.gold_sentence_coverage == 0.0



def test_missing_source_gold_id_is_not_scored_as_retrieval_failure():
    sample = normalizza_campione(
        {
            "id": "missing-gold",
            "question": "Q?",
            "documents": ["Alpha beta gamma."],
            "documents_sentences": [[["0a", "Alpha beta gamma."]]],
            "all_relevant_sentence_keys": ["missing"],
        }
    )
    alignment = GroundTruthAlignmentEngine([sample]).align(
        "missing-gold",
        [{"chunk_id": "c1", "doc_idx": 0, "text": "Alpha beta gamma."}],
    )

    assert alignment.evaluable is False
    assert alignment.reason == "gold_sentence_ids_not_present_in_source_annotations"

    metrics = valuta_retrieval_campione(["c1"], alignment, k=5)
    for level in ("chunk_strict", "chunk_inclusive", "sentence_strict", "sentence_inclusive"):
        assert metrics[level]["evaluable"] is False
        assert metrics[level]["metrics"]["recall"] is None


def test_duplicate_source_gold_id_is_not_scored_as_retrieval_failure():
    repeated = "Alpha beta gamma. Alpha beta gamma."
    sample = normalizza_campione(
        {
            "id": "ambiguous-gold",
            "question": "Q?",
            "documents": [repeated],
            "documents_sentences": [[
                ["0a", "Alpha beta gamma."],
                ["0a", "Alpha beta gamma."],
            ]],
            "all_relevant_sentence_keys": ["0a"],
        }
    )
    alignment = GroundTruthAlignmentEngine([sample]).align(
        "ambiguous-gold",
        [{"chunk_id": "c1", "doc_idx": 0, "text": "Alpha beta gamma."}],
    )

    assert alignment.evaluable is False
    assert alignment.ambiguous_gold_sentence_ids == ["0a"]
    assert alignment.reason == "ambiguous_duplicate_gold_sentence_ids"

    metrics = valuta_retrieval_campione(["c1"], alignment, k=5)
    for level in ("chunk_strict", "chunk_inclusive", "sentence_strict", "sentence_inclusive"):
        assert metrics[level]["evaluable"] is False
        assert metrics[level]["metrics"]["recall"] is None
