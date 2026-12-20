from ragbench.datasets.loader import normalizza_campione
from ragbench.datasets.normalization import canonicalize_task_records
from ragbench.datasets.profile import build_dataset_task_detail
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from ragbench.evaluation.metrics.retrieval.core import valuta_retrieval_campione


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
    # Conflicting gold is not represented by an arbitrary canonical first-row label.
    assert canonical[0]["all_relevant_sentence_keys"] == []
    assert len(canonical[0]["documents_sentences"][0]) == 2

    sample = normalizza_campione(canonical[0], dataset="techqa", split="validation")
    assert len(sample.gold_variants) == 2
    assert {v["annotating_model_name"] for v in sample.gold_variants} == {"GPT", "Claude"}
    assert all(v["all_relevant_sentence_keys"] for v in sample.gold_variants)
    response_variants = canonical[0]["_ragbench_task"]["response_variants"]
    assert {v["generation_model_name"] for v in response_variants} == {"GPT", "Claude"}

    detail = build_dataset_task_detail(sample)
    generators_by_annotator = {
        variant["annotating_model_name"]: sorted(
            item["generation_model_name"]
            for item in variant["source_generators"]
        )
        for variant in detail["gold_variants"]
    }
    assert generators_by_annotator == {"GPT": ["GPT"], "Claude": ["Claude"]}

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


def test_gold_present_but_not_mapped_to_any_chunk_is_scored_as_zero_not_excluded():
    sample = normalizza_campione({
        "id": "unmapped",
        "question": "Which component failed?",
        "documents": ["The pump failed."],
        "documents_sentences": [[["0a", "The pump failed."]]],
        "all_relevant_sentence_keys": ["0a"],
    })
    engine = GroundTruthAlignmentEngine([sample])
    alignment = engine.align_index(0, [
        {"chunk_id": "c1", "doc_idx": 0, "text": "Completely unrelated content."}
    ])
    result = valuta_retrieval_campione(["c1"], alignment, k=5)

    assert alignment.evaluable is True
    assert result["chunk_strict"]["evaluable"] is True
    assert result["chunk_strict"]["reason"] == "no_gold_chunk_mapped"
    assert result["chunk_strict"]["metrics"]["recall"] == 0.0
    assert result["sentence_strict"]["evaluable"] is True
    assert result["sentence_strict"]["metrics"]["recall"] == 0.0


def test_identical_gold_repeated_for_two_generators_stays_two_generator_variants_even_with_duplicate_ids():
    first = _record("duplicate-source-id", "gpt-4-turbo-2024-04-09", "0a")
    second = _record("duplicate-source-id", "gpt-4-turbo-2024-04-09", "0a")
    first["generation_model_name"] = "gpt-4"
    second["generation_model_name"] = "claude-3-haiku"
    first["response"] = "GPT generated answer."
    second["response"] = "Claude generated answer."

    canonical, _ = canonicalize_task_records(
        [first, second], dataset="techqa", split="validation"
    )
    sample = normalizza_campione(canonical[0], dataset="techqa", split="validation")
    task = canonical[0]["_ragbench_task"]

    assert len(sample.gold_variants) == 2
    variants_by_generator = {
        variant["generation_model_name"]: variant
        for variant in sample.gold_variants
    }
    assert set(variants_by_generator) == {"GPT", "Claude"}
    for variant in sample.gold_variants:
        assert variant["annotating_model_name"] == "gpt-4-turbo-2024-04-09"
        assert len(variant["source_generators"]) == 1
        assert variant["source_generators"][0]["generation_model_name"] in {
            "gpt-4", "claude-3-haiku"
        }
        assert variant["all_relevant_sentence_keys"] == ["0a"]
    detail = build_dataset_task_detail(sample)
    assert {variant["generation_model_name"] for variant in detail["gold_variants"]} == {
        "GPT", "Claude"
    }
    assert task["gold_variant_count"] == 2
    assert len(task["response_variants"]) == 2
    assert {v["generation_model_name"] for v in task["response_variants"]} == {
        "gpt-4", "claude-3-haiku"
    }
