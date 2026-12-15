from ragbench.datasets.loader import normalizza_campione
from ragbench.datasets.normalization import canonicalize_task_records
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine


def _record(record_id, annotator, gold):
    return {
        "id": record_id,
        "question": "Which component failed?",
        "documents": ["The pump failed. The valve remained operational."],
        "documents_sentences": [[
            ["0a", "The pump failed."],
            ["0b", "The valve remained operational."],
        ]],
        "all_relevant_sentence_keys": [gold],
        "all_utilized_sentence_keys": [],
        "annotating_model_name": annotator,
        "generation_model_name": annotator,
        "response": "A generated answer.",
    }


def test_conflicting_annotators_keep_one_task_and_two_independent_gold_sets():
    rows = [
        _record("task-gpt", "GPT", "0a"),
        _record("task-claude", "Claude", "0b"),
    ]
    canonical, audit = canonicalize_task_records(
        rows, dataset="techqa", split="validation"
    )

    assert len(canonical) == 1
    assert audit["conflicting_annotation_tasks"] == 1
    task = canonical[0]["_ragbench_task"]
    assert [v["payload"]["all_relevant_sentence_keys"] for v in task["annotation_variants"]] == [
        ["0a"], ["0b"]
    ]
    assert canonical[0]["all_relevant_sentence_keys"] == ["0a"]
    assert len(canonical[0]["documents_sentences"][0]) == 2

    sample = normalizza_campione(canonical[0], dataset="techqa", split="validation")
    assert len(sample.gold_variants) == 2

    chunks = [
        {"chunk_id": "c1", "question_id": "0", "doc_idx": 0, "text": "The pump failed."},
        {"chunk_id": "c2", "question_id": "0", "doc_idx": 0, "text": "The valve remained operational."},
    ]
    engine = GroundTruthAlignmentEngine([sample])
    gpt = engine.align_index(0, chunks, gold_variant=sample.gold_variants[0])
    claude = engine.align_index(0, chunks, gold_variant=sample.gold_variants[1])

    assert gpt.evaluable is True
    assert claude.evaluable is True
    assert gpt.gold_sentence_ids == ["0a"]
    assert claude.gold_sentence_ids == ["0b"]
    assert gpt.gold_chunk_ids == ["c1"]
    assert claude.gold_chunk_ids == ["c2"]


def test_only_tasks_with_no_gold_in_any_variant_are_missing_gold():
    rows = [
        _record("task-gpt", "GPT", "0a"),
        _record("task-claude", "Claude", "0b"),
    ]
    rows[0]["all_relevant_sentence_keys"] = []
    rows[1]["all_relevant_sentence_keys"] = []
    canonical, _ = canonicalize_task_records(
        rows, dataset="techqa", split="validation"
    )
    sample = normalizza_campione(canonical[0], dataset="techqa", split="validation")
    assert all(not variant["relevant_sentence_ids"] for variant in sample.gold_variants)
