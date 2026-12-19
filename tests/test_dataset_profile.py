from types import SimpleNamespace

from ragbench.datasets.profile import summarize_dataset_samples


def test_dataset_profile_reports_structure_and_annotation_coverage():
    samples = [
        SimpleNamespace(
            sample_id="source-1",
            task_id="task-1",
            question="What caused the system failure?",
            documents=["A short document with useful evidence.", "Another source document."],
            metadata={
                "sentences": [
                    {"sentence_id": "0a", "sentence_text": "A short document."},
                    {"sentence_id": "0b", "sentence_text": "Useful evidence."},
                ]
            },
            relevant_sentence_ids=["0a"],
            utilized_sentence_ids=["0b"],
            verified_reference_answer="A verified answer.",
            gold_variants=[
                {"annotating_model_name": "GPT", "relevant_sentence_ids": ["0a"]},
                {"annotating_model_name": "Claude", "relevant_sentence_ids": ["0b"]},
            ],
        ),
        SimpleNamespace(
            sample_id="source-2",
            task_id="task-2",
            question="",
            documents=[""],
            metadata={"sentences": []},
            relevant_sentence_ids=[],
            utilized_sentence_ids=[],
            verified_reference_answer=None,
            gold_variants=[],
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
    assert len(profile["tasks"]) == 2
    assert profile["distributions"]["documents_per_task"] == [2, 0]
