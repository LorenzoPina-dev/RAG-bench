from ragbench.datasets.normalization import canonicalize_task_records, task_identity


def techqa_record(record_id, response, gold=("0a",), question="Q?", docs=None):
    return {
        "id": record_id,
        "question": question,
        "documents": docs or ["Contract text."],
        "response": response,
        "generation_model_name": "GPT" if record_id == "1" else "Claude",
        "documents_sentences": [[["0a", "Sentence A."], ["0b", "Sentence B."]]],
        "all_relevant_sentence_keys": list(gold),
        "all_utilized_sentence_keys": list(gold),
    }


def cuad_record(record_id, question, docs):
    return {
        "id": record_id, "question": question, "documents": [docs],
        "response": "Generated",
        "documents_sentences": [[["0a", "Clause text."]]],
        "all_relevant_sentence_keys": ["0a"], "all_utilized_sentence_keys": ["0a"],
    }


def test_techqa_duplicate_variants_collapse_but_responses_are_retained():
    rows = [techqa_record("1", "GPT answer"), techqa_record("2", "Claude answer")]
    canonical, summary = canonicalize_task_records(rows, dataset="techqa", split="validation")
    assert len(canonical) == 1
    assert summary["raw_rows"] == 2 and summary["unique_tasks"] == 1
    variants = canonical[0]["_ragbench_task"]["response_variants"]
    assert {x["response"] for x in variants} == {"GPT answer", "Claude answer"}
    assert canonical[0]["_ragbench_task"]["annotation_conflict"] is False
    assert len(canonical[0]["all_relevant_sentence_keys"]) == 1
    # Even with identical annotator/gold, the generated responses are two
    # independent evaluation cohorts: one GPT and one Claude.
    annotation_variants = canonical[0]["_ragbench_task"]["annotation_variants"]
    assert len(annotation_variants) == 2
    assert {
        variant["generation_model_name"] for variant in annotation_variants
    } == {"GPT", "Claude"}
    assert all(len(variant["source_record_ids"]) == 1 for variant in annotation_variants)
    assert canonical[0]["_ragbench_task"]["response_variants"][0]["annotation_payload"]["all_utilized_sentence_keys"] == ["0a"]


def test_techqa_conflicting_gold_is_preserved_and_not_selected():
    rows = [techqa_record("1", "GPT answer", gold=("0a",)), techqa_record("2", "Claude answer", gold=("0b",))]
    canonical, summary = canonicalize_task_records(rows, dataset="techqa", split="validation")
    assert len(canonical) == 1 and summary["conflicting_annotation_tasks"] == 1
    task = canonical[0]["_ragbench_task"]
    assert task["annotation_conflict"] is True
    assert "all_relevant_sentence_keys" in task["annotation_conflict_fields"]
    assert canonical[0]["all_relevant_sentence_keys"] == []
    assert len(task["annotation_variants"]) == 2


def test_different_techqa_corpus_is_not_deduplicated():
    rows = [techqa_record("1", "A"), techqa_record("2", "B", docs=["Other corpus."])]
    canonical, _ = canonicalize_task_records(rows, dataset="techqa", split="validation")
    assert len(canonical) == 2


def test_cuad_same_question_different_contracts_are_distinct():
    rows = [cuad_record("1", "What is the governing law?", "Contract A"), cuad_record("2", "What is the governing law?", "Contract B")]
    canonical, _ = canonicalize_task_records(rows, dataset="cuad", split="validation")
    assert len(canonical) == 2
    assert canonical[0]["contract_id"] != canonical[1]["contract_id"]


def test_cuad_different_questions_same_contract_are_distinct_and_share_contract():
    rows = [cuad_record("1", "What is the governing law?", "Contract A"), cuad_record("2", "What is the effective date?", "Contract A")]
    canonical, _ = canonicalize_task_records(rows, dataset="cuad", split="validation")
    assert len(canonical) == 2
    assert canonical[0]["contract_id"] == canonical[1]["contract_id"]
    assert canonical[0]["task_id"] != canonical[1]["task_id"]


def test_cuad_template_identity_uses_exact_question_not_semantic_similarity():
    a = task_identity({"question": "What is the effective date?", "documents": ["A"]}, dataset="cuad", split="validation")
    b = task_identity({"question": "When does this agreement become effective?", "documents": ["A"]}, dataset="cuad", split="validation")
    assert a["question_template_id"] != b["question_template_id"]


def test_cuad_task_and_contract_hashes_are_stable():
    row = cuad_record("1", "What is the governing law?", "Contract A")
    a = task_identity(row, dataset="cuad", split="validation")
    b = task_identity(dict(reversed(list(row.items()))), dataset="cuad", split="validation")
    assert a == b



def test_metadata_variation_does_not_invalidate_identical_gold():
    first = techqa_record("1", "GPT answer", gold=("0a",))
    second = techqa_record("2", "Claude answer", gold=("0a",))
    first["annotating_model_name"] = "annotator-a"
    second["annotating_model_name"] = "annotator-b"
    first["relevance_explanation"] = "Explanation A"
    second["relevance_explanation"] = "Explanation B"

    canonical, summary = canonicalize_task_records(
        [first, second], dataset="techqa", split="validation"
    )
    task = canonical[0]["_ragbench_task"]
    assert summary["conflicting_annotation_tasks"] == 0
    assert task["annotation_conflict"] is False
    assert task["annotation_conflict_fields"] == []
    assert set(task["annotation_metadata_variation_fields"]) == {
        "annotating_model_name", "relevance_explanation"
    }
    assert canonical[0]["all_relevant_sentence_keys"] == ["0a"]
    assert len(task["annotation_variants"]) == 2  # different annotators remain separately inspectable



def test_original_response_utilization_variation_does_not_invalidate_retrieval_gold():
    first = techqa_record("1", "GPT answer", gold=("0a",))
    second = techqa_record("2", "Claude answer", gold=("0a",))
    first["all_utilized_sentence_keys"] = ["0a"]
    second["all_utilized_sentence_keys"] = ["0b"]

    canonical, summary = canonicalize_task_records(
        [first, second], dataset="techqa", split="validation"
    )
    task = canonical[0]["_ragbench_task"]
    assert summary["conflicting_annotation_tasks"] == 0
    assert task["annotation_conflict"] is False
    assert "all_utilized_sentence_keys" in task["annotation_metadata_variation_fields"]
    assert canonical[0]["all_relevant_sentence_keys"] == ["0a"]
    assert canonical[0]["all_utilized_sentence_keys"] == []
    assert [v["annotation_payload"]["all_utilized_sentence_keys"] for v in task["response_variants"]] == [["0a"], ["0b"]]



def test_reordered_source_documents_are_distinct_tasks():
    first = techqa_record(
        "1",
        "Answer",
        question="What is relevant?",
        docs=["Document A.", "Document B."],
    )
    second = techqa_record(
        "2",
        "Answer",
        question="What is relevant?",
        docs=["Document B.", "Document A."],
    )
    canonical, _ = canonicalize_task_records(
        [first, second], dataset="techqa", split="validation"
    )
    assert len(canonical) == 2
    assert canonical[0]["task_id"] != canonical[1]["task_id"]


def test_repeated_same_generator_and_same_gold_still_deduplicate():
    first = techqa_record("1", "GPT answer")
    second = techqa_record("3", "Another GPT answer")
    second["generation_model_name"] = "gpt-4o"
    first["generation_model_name"] = "gpt-4.1"

    canonical, _ = canonicalize_task_records(
        [first, second], dataset="techqa", split="validation"
    )
    task = canonical[0]["_ragbench_task"]

    assert len(canonical) == 1
    assert len(task["annotation_variants"]) == 1
    variant = task["annotation_variants"][0]
    assert variant["generation_model_name"] == "GPT"
    assert variant["source_record_ids"] == ["1", "3"]
    assert len(task["response_variants"]) == 2
