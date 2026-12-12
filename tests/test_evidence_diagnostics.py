from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from ragbench.retrieval import RetrievedChunk
from ragbench.datasets.loadersets.loader import normalizza_campione
from ragbench.pipeline.evidence import diagnostiche_evidenza


def test_partial_gold_sentence_reconstructs_across_two_retrieved_chunks():
    source = "The alpha beta gamma delta epsilon zeta."
    sample = normalizza_campione(
        {
            "id": "sample-1",
            "question": "Find the evidence",
            "documents": [source],
            "documents_sentences": [[["0a", source]]],
            "all_relevant_sentence_keys": ["0a"],
            "all_utilized_sentence_keys": ["0a"],
        },
        dataset="techqa",
        split="validation",
    )
    alignment = GroundTruthAlignmentEngine([sample]).align(
        sample.sample_id,
        [
            {"chunk_id": "c1", "question_id": sample.sample_id,
             "doc_idx": 0, "text": "The alpha beta gamma delta"},
            {"chunk_id": "c2", "question_id": sample.sample_id,
             "doc_idx": 0, "text": "delta epsilon zeta."},
        ],
    )
    retrieved = [
        RetrievedChunk(
            document_id="source", chunk_id="c1", score=1.0, rank=1,
            metadata={"doc_idx": 0, "start_offset": 0, "end_offset": len("The alpha beta gamma delta")},
            text="The alpha beta gamma delta",
        ),
        RetrievedChunk(
            document_id="source", chunk_id="c2", score=0.9, rank=2,
            metadata={"doc_idx": 0, "start_offset": source.index("delta"), "end_offset": len(source)},
            text="delta epsilon zeta.",
        ),
    ]

    metrics = diagnostiche_evidenza(alignment, retrieved, [source], requested_k=5)
    assert metrics["evidence_coverage_at_k"] == 1.0
    assert metrics["evidence_complete_recall_at_k"] == 1.0
    assert metrics["gold_sentence_recovery_rate_at_k"] == 1.0
    assert metrics["gold_evidence_strict"]["evidence_complete_recall_at_k"] == 0.0
    assert metrics["gold_evidence_inclusive"]["evidence_complete_recall_at_k"] == 1.0
    assert metrics["duplicate_evidence_rate"] > 0.0
    assert metrics["chunk_coverage_at_k"] == 1.0
    assert metrics["requested_k"] == 5
    assert metrics["retrieved_chunk_count"] == 2
    assert metrics["source_chunk_count"] == 2
    assert metrics["token_coverage_at_k"] == 1.0
    assert metrics["offset_aligned_chunk_fraction"] == 1.0



def test_gold_token_gain_sums_independent_sentence_coordinate_spaces():
    source = "alpha beta. gamma delta epsilon."
    sample = normalizza_campione(
        {
            "id": "sample-two-gold",
            "question": "Find both statements",
            "documents": [source],
            "documents_sentences": [[
                ["0a", "alpha beta."],
                ["0b", "gamma delta epsilon."],
            ]],
            "all_relevant_sentence_keys": ["0a", "0b"],
            "all_utilized_sentence_keys": ["0a", "0b"],
        },
        dataset="techqa",
        split="validation",
    )
    alignment = GroundTruthAlignmentEngine([sample]).align(
        sample.sample_id,
        [{
            "chunk_id": "c1",
            "question_id": sample.sample_id,
            "doc_idx": 0,
            "text": source,
        }],
    )
    retrieved = [
        RetrievedChunk(
            document_id="source",
            chunk_id="c1",
            score=1.0,
            rank=1,
            metadata={
                "doc_idx": 0,
                "start_offset": 0,
                "end_offset": len(source),
            },
            text=source,
        )
    ]

    metrics = diagnostiche_evidenza(alignment, retrieved, [source])
    assert metrics["gold_token_gain_dcg"] == 5.0
    assert metrics["gold_token_gain_ndcg"] == 1.0
