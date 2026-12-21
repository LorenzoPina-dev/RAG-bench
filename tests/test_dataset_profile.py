from types import SimpleNamespace

from ragbench.datasets import profile as dataset_profile
from ragbench.datasets.profile import build_dataset_task_detail, summarize_dataset_samples


class FakeTokenizer:
    def __init__(self):
        self.calls = []
        self.init_kwargs = {"_commit_hash": "fake-tokenizer-revision"}

    def encode(self, text, add_special_tokens=False):
        self.calls.append(text)
        return str(text).split()


def _samples():
    first = SimpleNamespace(
        sample_id="source-1",
        task_id="task-1",
        question="What caused the system failure?",
        documents=[
            "A short document with useful evidence.",
            "Another source document.",
        ],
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
            {
                "annotating_model_name": "GPT annotator",
                "all_relevant_sentence_keys": ["0a"],
                "relevant_sentence_ids": ["0a"],
                "utilized_sentence_ids": ["0b"],
            },
            {
                "annotating_model_name": "Claude annotator",
                "all_relevant_sentence_keys": ["0b"],
                "relevant_sentence_ids": ["0b"],
                "utilized_sentence_ids": [],
            },
        ],
        original_data={
            "_ragbench_task": {
                "response_variants": [
                    {
                        "source_record_id": "row-gpt",
                        "generation_model_name": "gpt-generator",
                        "response": "generated " * 70,
                    },
                    {
                        "source_record_id": "row-claude",
                        "generation_model_name": "claude-generator",
                        "response": "Claude generated answer.",
                    },
                ]
            }
        },
    )
    second = SimpleNamespace(
        sample_id="source-2",
        task_id="task-2",
        question="",
        # The first document is deliberately repeated in another task.
        documents=["A short document with useful evidence."],
        metadata={"sentences": []},
        relevant_sentence_ids=[],
        utilized_sentence_ids=[],
        verified_reference_answer=None,
        gold_variants=[],
        original_data={},
    )
    return [first, second]


def test_profile_uses_embedding_tokens_for_unique_docs_and_generator_tokens_for_responses(
    monkeypatch, tmp_path
):
    embedding = FakeTokenizer()
    generation = FakeTokenizer()
    models = {
        dataset_profile.EMBEDDING_TOKENIZER_ID: embedding,
        dataset_profile.GENERATION_TOKENIZER_ID: generation,
    }
    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda model: models[model])

    profile = summarize_dataset_samples(
        _samples(),
        subset="techqa",
        split="validation",
        dataset_id="galileo-ai/ragbench",
        revision="pinned",
        token_cache_dir=tmp_path,
    )

    summary = profile["summary"]
    distributions = profile["distributions"]
    assert summary["tasks"] == 2
    assert summary["unique_tasks"] == 2
    assert summary["documents"] == 3
    assert summary["unique_documents"] == 2
    assert summary["corpus_tokens_embedding"] == 9
    assert summary["document_occurrence_tokens_embedding"] == 15
    assert summary["tasks_with_relevant_annotations"] == 1
    assert summary["tasks_with_utilized_annotations"] == 1
    assert summary["tasks_with_verified_reference"] == 1
    assert summary["annotators"] == {
        "Claude annotator": 1,
        "GPT annotator": 1,
    }
    assert summary["generators"] == {
        "claude-generator": 1,
        "gpt-generator": 1,
    }
    assert summary["response_variants"] == 2
    assert summary["response_stats_by_generator"]["gpt-generator"]["responses"] == 1
    assert summary["response_stats_by_generator"]["claude-generator"]["responses"] == 1
    assert distributions["document_tokens_embedding"] == [6, 3]
    assert distributions["question_tokens_embedding"] == [5, 0]
    assert distributions["document_tokens_embedding_per_task"] == [9, 6]
    assert [row["document_tokens_embedding"] for row in profile["tasks"]] == [9, 6]
    assert [row["question_tokens_embedding"] for row in profile["tasks"]] == [5, 0]
    assert "document_tokens_generation" not in distributions
    assert len(distributions["response_tokens_generation"]) == 2
    assert distributions["response_chunks"]["64_overlap_20"][0] == 2
    assert distributions["response_chunks"]["128_overlap_20"][0] == 1
    assert len(embedding.calls) == 3  # two unique documents + one non-empty question
    assert len(generation.calls) == 2  # generated answers only


def test_persistent_token_cache_avoids_retokenizing_documents_and_responses(monkeypatch, tmp_path):
    embedding = FakeTokenizer()
    generation = FakeTokenizer()
    models = {
        dataset_profile.EMBEDDING_TOKENIZER_ID: embedding,
        dataset_profile.GENERATION_TOKENIZER_ID: generation,
    }
    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda model: models[model])

    first = summarize_dataset_samples(
        _samples(), subset="techqa", split="validation", token_cache_dir=tmp_path
    )
    embedding_calls = len(embedding.calls)
    generation_calls = len(generation.calls)
    assert first["token_cache"]["embedding"]["newly_tokenized"] == 3
    assert first["token_cache"]["generation"]["newly_tokenized"] == 2
    assert list(tmp_path.glob("embedding_*.json"))
    assert list(tmp_path.glob("generation_*.json"))

    second = summarize_dataset_samples(
        _samples(), subset="techqa", split="validation", token_cache_dir=tmp_path
    )
    assert len(embedding.calls) == embedding_calls
    assert len(generation.calls) == generation_calls
    assert second["token_cache"]["embedding"]["newly_tokenized"] == 0
    assert second["token_cache"]["embedding"]["cache_hits"] == 3
    assert second["token_cache"]["generation"]["newly_tokenized"] == 0
    assert second["token_cache"]["generation"]["cache_hits"] == 2
    assert second["summary"]["corpus_tokens_embedding"] == 9


def test_task_detail_maps_gold_keys_to_documents_sentences_without_text_guessing():
    sample = SimpleNamespace(
        sample_id="canonical-1",
        task_id="task-1",
        question="Which sentence is evidence?",
        original_data={
            "_ragbench_task": {
                "annotation_conflict": True,
                "annotation_conflict_fields": ["all_relevant_sentence_keys"],
            }
        },
        gold_variants=[
            {
                "sample_id": "gpt-row",
                "source_record_ids": ["gpt-row"],
                "annotating_model_name": "gpt-4-turbo",
                "documents_sentences": [[
                    ["0a", "First sentence."],
                    ["0b", "Gold sentence."],
                ]],
                "all_relevant_sentence_keys": ["0b"],
            },
            {
                "sample_id": "claude-row",
                "source_record_ids": ["claude-row"],
                "annotating_model_name": "claude-annotator",
                "documents_sentences": [[
                    ["0a", "First sentence."],
                    ["0b", "Gold sentence."],
                ]],
                "all_relevant_sentence_keys": ["0a", "0z"],
            },
        ],
    )
    detail = build_dataset_task_detail(sample)
    assert detail["question"] == "Which sentence is evidence?"
    assert detail["annotation_conflict"] is True
    assert len(detail["gold_variants"]) == 2
    assert detail["gold_variants"][0]["matched_gold_keys"] == ["0b"]
    assert detail["gold_variants"][0]["documents"][0]["sentences"][1]["is_gold"] is True
    assert detail["gold_variants"][1]["matched_gold_keys"] == ["0a"]
    assert detail["gold_variants"][1]["missing_gold_keys"] == ["0z"]


def test_techqa_duplicate_response_rows_report_152_gold_and_152_responses_per_generator(
    monkeypatch, tmp_path
):
    fake = FakeTokenizer()
    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda _model: fake)
    samples = []
    for index in range(152):
        samples.append(SimpleNamespace(
            sample_id=f"source-{index}",
            task_id=f"task-{index}",
            question="Which sentence is evidence?",
            documents=["A single repeated source document."],
            metadata={"sentences": []},
            relevant_sentence_ids=["0a"],
            utilized_sentence_ids=[],
            verified_reference_answer=None,
            gold_variants=[{
                "annotating_model_name": "gpt-4-turbo-2024-04-09",
                "all_relevant_sentence_keys": ["0a"],
                "relevant_sentence_ids": ["0a"],
                "utilized_sentence_ids": [],
            }],
            original_data={"_ragbench_task": {"response_variants": [
                {
                    "source_record_id": f"row-gpt-{index}",
                    "generation_model_name": "gpt-4",
                    "response": "A generated answer from GPT.",
                },
                {
                    "source_record_id": f"row-claude-{index}",
                    "generation_model_name": "claude-3-haiku-20240307",
                    "response": "A generated answer from Claude.",
                },
            ]}},
        ))

    profile = summarize_dataset_samples(
        samples, subset="techqa", split="validation", token_cache_dir=tmp_path
    )
    summary = profile["summary"]
    assert summary["gold_variants"] == 152
    assert summary["annotators"] == {"gpt-4-turbo-2024-04-09": 152}
    assert summary["response_variants"] == 304
    assert summary["generators"] == {
        "claude-3-haiku-20240307": 152,
        "gpt-4": 152,
    }
    assert summary["unique_documents"] == 1
    assert summary["corpus_tokens_embedding"] == 5



def test_load_dataset_profile_persistent_cache_skips_dataset_load_after_restart(
    monkeypatch, tmp_path
):
    from ragbench.datasets.schemas import DatasetSample

    sample = DatasetSample(
        sample_id="persistent-profile-1",
        task_id="persistent-profile-1",
        question="What happened?",
        documents=["One source document."],
        original_generated_response="Generated answer.",
        verified_reference_answer=None,
        relevant_sentence_ids=["0a"],
        utilized_sentence_ids=[],
        metadata={
            "dataset_name": "techqa",
            "sentences": [{"sentence_id": "0a", "sentence_text": "One source document.", "doc_idx": 0}],
            "gold_variants": [{
                "annotating_model_name": "annotator",
                "all_relevant_sentence_keys": ["0a"],
                "documents_sentences": [[["0a", "One source document."]]],
                "utilized_sentence_ids": [],
            }],
            "task": {"response_variants": []},
        },
        original_data={},
    )
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    monkeypatch.setattr(dataset_profile, "_default_token_cache_dir", lambda: tmp_path / "tokens")
    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda _model: FakeTokenizer())
    load_calls = []

    def fake_load_samples(*args, **kwargs):
        load_calls.append((args, kwargs))
        return [sample]

    monkeypatch.setattr("ragbench.api.load_samples", fake_load_samples)

    first = dataset_profile.load_dataset_profile(
        "techqa", "validation", sample_limit=1, seed=42,
        dataset_id="dataset/repo", revision="pinned-rev",
    )
    assert first["analysis_cache"]["hit"] is False
    assert first["summary"]["tasks"] == 1
    assert len(load_calls) == 1

    def fail_load(*_args, **_kwargs):
        raise AssertionError("persistent profile hit must not reload the dataset")

    monkeypatch.setattr("ragbench.api.load_samples", fail_load)
    # Clear token-count memory as if a separate server process started.
    dataset_profile._TOKEN_CACHE_MEMORY.clear()
    second = dataset_profile.load_dataset_profile(
        "techqa", "validation", sample_limit=1, seed=42,
        dataset_id="dataset/repo", revision="pinned-rev",
    )
    assert second["analysis_cache"]["hit"] is True
    assert second["summary"] == first["summary"]
    assert second["distributions"] == first["distributions"]


def test_profile_uses_samples_already_loaded_by_the_run(monkeypatch, tmp_path):
    from ragbench.datasets.schemas import DatasetSample

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    monkeypatch.setattr(dataset_profile, "_default_token_cache_dir", lambda: tmp_path / "tokens")
    monkeypatch.setattr(dataset_profile, "_load_tokenizer", lambda _model: FakeTokenizer())
    monkeypatch.setattr(
        "ragbench.api.load_samples",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("A run-provided sample cohort must not be loaded again.")
        ),
    )
    sample = DatasetSample(
        sample_id="run-sample-1",
        task_id="run-sample-1",
        question="What happened?",
        documents=["One source document."],
        original_generated_response="Generated answer.",
        verified_reference_answer=None,
        relevant_sentence_ids=["0a"],
        utilized_sentence_ids=[],
        metadata={
            "dataset_name": "techqa",
            "sentences": [{
                "sentence_id": "0a",
                "sentence_text": "One source document.",
                "doc_idx": 0,
            }],
            "gold_variants": [{
                "annotating_model_name": "annotator",
                "all_relevant_sentence_keys": ["0a"],
                "documents_sentences": [[["0a", "One source document."]]],
                "utilized_sentence_ids": [],
            }],
            "task": {"response_variants": []},
        },
        original_data={},
    )

    result = dataset_profile.load_dataset_profile(
        "techqa",
        "validation",
        sample_limit=1,
        seed=42,
        dataset_id="dataset/repo",
        revision="pinned-rev",
        samples=[sample],
    )
    assert result["analysis_cache"]["hit"] is False
    assert result["summary"]["tasks"] == 1


def test_dataset_task_detail_is_persistently_cached(monkeypatch, tmp_path):
    from ragbench.storage import content_cache

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content"))
    sample = SimpleNamespace(
        sample_id="detail-1",
        task_id="detail-1",
        question="Which sentence?",
        original_data={"_ragbench_task": {"annotation_conflict": False}},
        gold_variants=[{
            "source_record_ids": ["source-1"],
            "annotating_model_name": "annotator",
            "documents_sentences": [[["0a", "Gold evidence."], ["0b", "Other evidence."]]],
            "all_relevant_sentence_keys": ["0a"],
        }],
        relevant_sentence_ids=["0a"],
    )
    first = build_dataset_task_detail(sample)
    second = build_dataset_task_detail(sample)
    assert first == second
    key = {
        "task_id": "detail-1",
        "question": "Which sentence?",
        "annotation_conflict": False,
        "annotation_conflict_fields": [],
        "variants": sample.gold_variants,
    }
    assert content_cache.load_analysis_artifact("dataset_task_detail", key) == first



def test_tokenizer_revision_lookup_reads_only_the_small_sidecar(monkeypatch, tmp_path):
    from pathlib import Path

    model_id = "test/tokenizer"
    counts_path = dataset_profile._token_cache_file(tmp_path, "embedding", model_id)
    dataset_profile._write_token_cache(
        counts_path, model_id, "pinned-tokenizer-revision",
        {"a" * 64: 12345}, role="embedding",
    )
    metadata_path = dataset_profile._token_cache_meta_file(
        tmp_path, "embedding", model_id
    )
    assert metadata_path.is_file()

    original_read_text = Path.read_text

    def guarded_read_text(path, *args, **kwargs):
        if path == counts_path:
            raise AssertionError("tokenizer cache hit must not scan the full token-count file")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    assert dataset_profile._known_tokenizer_revision(
        tmp_path, "embedding", model_id
    ) == "pinned-tokenizer-revision"
