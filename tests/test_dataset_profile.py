from types import SimpleNamespace

from ragbench.datasets import profile as dataset_profile
from ragbench.datasets.profile import build_dataset_task_detail, summarize_dataset_samples


def test_dataset_profile_reports_structure_and_annotation_coverage(monkeypatch):
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return str(text).split()

    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda _model: FakeTokenizer())
    samples = [
        SimpleNamespace(
            sample_id="source-1", task_id="task-1",
            question="What caused the system failure?",
            documents=["A short document with useful evidence.", "Another source document."],
            metadata={"sentences": [
                {"sentence_id": "0a", "sentence_text": "A short document."},
                {"sentence_id": "0b", "sentence_text": "Useful evidence."},
            ]},
            relevant_sentence_ids=["0a"], utilized_sentence_ids=["0b"],
            verified_reference_answer="A verified answer.",
            gold_variants=[
                {"annotating_model_name": "GPT", "generation_model_name": "gpt-generation", "relevant_sentence_ids": ["0a"], "utilized_sentence_ids": ["0b"]},
                {"annotating_model_name": "Claude", "generation_model_name": "claude-generation", "relevant_sentence_ids": ["0b"]},
            ],
        ),
        SimpleNamespace(
            sample_id="source-2", task_id="task-2", question="", documents=[""],
            metadata={"sentences": []}, relevant_sentence_ids=[], utilized_sentence_ids=[],
            verified_reference_answer=None, gold_variants=[],
        ),
    ]

    profile = summarize_dataset_samples(
        samples, subset="techqa", split="validation",
        dataset_id="galileo-ai/ragbench", revision="pinned",
    )
    assert profile["summary"]["tasks"] == 2
    assert profile["summary"]["unique_tasks"] == 2
    assert profile["summary"]["documents"] == 2
    assert profile["summary"]["sentences"] == 2
    assert profile["summary"]["tasks_with_relevant_annotations"] == 1
    assert profile["summary"]["tasks_with_utilized_annotations"] == 1
    assert profile["summary"]["tasks_with_verified_reference"] == 1
    assert profile["summary"]["annotators"] == {"Claude": 1, "GPT": 1, "unknown": 1}
    assert profile["summary"]["generators"] == {
        "claude-generation": 1, "gpt-generation": 1
    }
    assert profile["distributions"]["documents_per_task"] == [2, 0]
    assert profile["distributions"]["document_tokens_embedding"] == [6, 3]
    assert profile["distributions"]["question_tokens_embedding"] == [5, 0]


def test_task_detail_maps_gold_keys_to_documents_sentences_without_text_guessing():
    sample = SimpleNamespace(
        sample_id="canonical-1", task_id="task-1",
        question="Which sentence is evidence?",
        original_data={"_ragbench_task": {
            "annotation_conflict": True,
            "annotation_conflict_fields": ["all_relevant_sentence_keys"],
            "response_variants": [
                {"source_record_id": "gpt-row", "generation_model_name": "GPT"},
                {"source_record_id": "claude-row", "generation_model_name": "Claude"},
            ],
        }},
        gold_variants=[
            {
                "sample_id": "gpt-row", "annotating_model_name": "gpt-4-turbo",
                "documents_sentences": [[["0a", "First sentence."], ["0b", "Gold sentence."]]],
                "all_relevant_sentence_keys": ["0b"],
            },
            {
                "sample_id": "claude-row", "annotating_model_name": "gpt-4-turbo",
                "documents_sentences": [[["0a", "First sentence."], ["0b", "Gold sentence."]]],
                "all_relevant_sentence_keys": ["0a", "0z"],
            },
        ],
    )
    detail = build_dataset_task_detail(sample)
    assert detail["question"] == "Which sentence is evidence?"
    assert detail["annotation_conflict"] is True
    assert detail["gold_variants"][0]["generation_model_name"] == "GPT"
    assert detail["gold_variants"][0]["matched_gold_keys"] == ["0b"]
    assert detail["gold_variants"][0]["documents"][0]["sentences"][1]["is_gold"] is True
    assert detail["gold_variants"][1]["matched_gold_keys"] == ["0a"]
    assert detail["gold_variants"][1]["missing_gold_keys"] == ["0z"]


def test_gold_coverage_uses_all_variants_even_when_canonical_fields_are_empty(monkeypatch):
    class FakeTokenizer:
        def encode(self, text, add_special_tokens=False):
            return str(text).split()

    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda _model: FakeTokenizer())
    sample = SimpleNamespace(
        sample_id="source", task_id="canonical",
        question="Which clauses matter?", documents=["Clause A. Clause B."],
        metadata={"sentences": []},
        # Canonical top-level values are intentionally empty for a conflict.
        relevant_sentence_ids=[], utilized_sentence_ids=[],
        gold_variants=[
            {
                "annotating_model_name": "same-annotator",
                "all_relevant_sentence_keys": ["0a"],
                "utilized_sentence_ids": ["0a"],
            },
            {
                "annotating_model_name": "same-annotator",
                "all_relevant_sentence_keys": ["0b"],
                "utilized_sentence_ids": [],
            },
        ],
    )
    profile = summarize_dataset_samples([sample], subset="techqa", split="validation")
    assert profile["summary"]["tasks_with_relevant_annotations"] == 1
    assert profile["summary"]["tasks_with_utilized_annotations"] == 1
    assert profile["tasks"][0]["relevant_annotations"] == 2
    assert profile["tasks"][0]["utilized_annotations"] == 1
