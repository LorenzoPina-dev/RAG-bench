from types import SimpleNamespace

import pytest

from llama_index.core import QueryBundle

from ragbench.query_processing.base import completion_text, require_response_items, response_lines
from ragbench.query_processing.expansion import LLMQueryExpansion
from ragbench.query_processing.hyde import LLMHyDEQueryTransform
from ragbench.query_processing.rewriting import LLMQueryRewrite


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def complete(self, prompt):
        self.calls.append(prompt)
        return self.response


def test_completion_text_reads_ollama_raw_response_when_text_is_empty():
    response = SimpleNamespace(
        text="",
        raw={"response": "A useful generated query.", "thinking": "not query output"},
    )

    assert completion_text(response) == "A useful generated query."
    assert response_lines(response) == ["A useful generated query."]


def test_completion_text_uses_raw_answer_when_text_contains_only_thinking():
    response = SimpleNamespace(
        text="<think>internal reasoning only</think>",
        raw={"message": {"content": "The actual generated query."}},
    )

    assert completion_text(response) == "The actual generated query."


def test_response_lines_supports_bullets_numbering_labels_and_json():
    assert response_lines(
        "Here are the rewrites:\n1. Rewritten query: first version\n- second version"
    ) == ["first version", "second version"]
    assert response_lines('["first query", "second query"]') == [
        "first query",
        "second query",
    ]
    assert response_lines(
        "Sub-questions:\n1. First sub-question\n2. Second sub-question"
    ) == ["First sub-question", "Second sub-question"]


def test_response_lines_never_uses_thinking_as_query_text():
    response = SimpleNamespace(
        text="<think>internal reasoning that must not be used</think>",
        raw={"thinking": "more reasoning"},
    )

    # A completion with no user-facing answer is rejected, never used as a query.
    with pytest.raises(ValueError, match="no answer text"):
        response_lines(response)


def test_require_response_items_rejects_empty_or_duplicate_generation():
    with pytest.raises(ValueError, match="expected 2"):
        require_response_items(
            "same query\nSAME QUERY",
            expected_count=2,
            output_name="search queries",
        )

    with pytest.raises(ValueError, match="no answer text"):
        require_response_items(
            SimpleNamespace(text="", raw={}),
            expected_count=1,
            output_name="hypothetical document",
        )


def test_rewriting_returns_generated_query_bundle():
    llm = FakeLLM(SimpleNamespace(text="Revised wording of the question."))
    transform = LLMQueryRewrite(llm, num_rewrites=1)

    result = transform.run(QueryBundle(query_str="Original question?"))

    assert result.query_str == "Revised wording of the question."
    assert result.embedding_strs == ["Revised wording of the question."]
    assert transform.last_subquestions == ["Revised wording of the question."]
    assert len(llm.calls) == 1


def test_expansion_preserves_original_query_and_uses_all_generated_embeddings():
    expansions = [
        "first retrieval formulation",
        "second retrieval formulation",
        "third retrieval formulation",
    ]
    llm = FakeLLM(SimpleNamespace(text="\n".join(f"{i}. {value}" for i, value in enumerate(expansions, 1))))
    transform = LLMQueryExpansion(llm, num_expansions=3, method="llm_expansion")

    result = transform.run(QueryBundle(query_str="Original question?"))

    assert result.query_str == "Original question?"
    assert result.embedding_strs == expansions
    assert transform.last_subquestions == expansions


def test_hyde_returns_hypothetical_document_as_embedding_input():
    document = "A concise hypothetical evidence passage about the answer."
    llm = FakeLLM(SimpleNamespace(text=f"Hypothetical passage: {document}"))
    transform = LLMHyDEQueryTransform(llm, document_count=1)

    result = transform.run(QueryBundle(query_str="Original question?"))

    assert result.query_str == "Original question?"
    assert result.embedding_strs == [document]
    assert transform.last_subquestions == [document]


def test_transforms_fail_when_model_returns_no_valid_answer():
    llm = FakeLLM(SimpleNamespace(text="", raw={"thinking": "not answer text"}))
    transform = LLMQueryRewrite(llm, num_rewrites=1)

    with pytest.raises(ValueError, match="no answer text"):
        transform.run(QueryBundle(query_str="Original question?"))



def test_query_changed_metric_includes_generated_embedding_queries():
    from ragbench.evaluation.metrics.query_processing import (
        calcola_metriche_query_processing,
    )

    expansion_metrics = calcola_metriche_query_processing(
        "Original question?",
        "Original question?",
        ["expanded retrieval formulation", "another retrieval formulation"],
        [],
    )
    baseline_metrics = calcola_metriche_query_processing(
        "Original question?",
        "Original question?",
        [],
        [],
    )

    assert expansion_metrics["query_transform_changed"] is True
    assert expansion_metrics["subquery_expansion_ratio"] > 1.0
    assert baseline_metrics["query_transform_changed"] is False



def test_single_item_hyde_preserves_multiline_passage():
    passage = "A hypothetical evidence passage about the answer.\nIt continues with a second sentence."

    result = require_response_items(
        passage,
        expected_count=1,
        output_name="HyDE document",
    )

    assert result == [
        "A hypothetical evidence passage about the answer. "
        "It continues with a second sentence."
    ]



def test_decomposition_accepts_one_atomic_question_below_maximum():
    from llama_index.core import QueryBundle

    from ragbench.query_processing.decomposition import LLMQueryDecomposition

    llm = FakeLLM(SimpleNamespace(text="The original question is already atomic."))
    transform = LLMQueryDecomposition(llm, max_subquestions=3)

    result = transform.run(QueryBundle(query_str="The original question is already atomic."))

    assert result.query_str == "The original question is already atomic."
    assert result.embedding_strs == ["The original question is already atomic."]
    assert transform.last_subquestions == ["The original question is already atomic."]
