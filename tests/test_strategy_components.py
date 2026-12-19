import pytest
from llama_index.core import Document, QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode

from ragbench.chunking import assign_chunk_ids, conta_token, crea_splitter
from ragbench.integrations.llamaindex.prompts import (
    costruisci_prompt,
    costruisci_query_transform,
)
from ragbench.integrations.llamaindex.retrieval import WeightedHybridRetriever
from ragbench.query_processing import validate_query


def test_fixed_and_recursive_chunkers_respect_content_token_budget():
    text = " ".join(
        f"Sentence number {index} has enough words to fill a chunk."
        for index in range(12)
    )
    for strategy in ("fixed", "recursive"):
        nodes = crea_splitter(
            strategy, chunk_size=16, chunk_overlap=2
        ).get_nodes_from_documents([Document(text=text)])

        assert nodes
        assert all(conta_token(node.get_content()) <= 16 for node in nodes)


def test_recursive_chunker_honors_configured_separators():
    text = "alpha beta gamma delta||epsilon zeta eta theta"
    splitter = crea_splitter(
        "recursive", chunk_size=6, chunk_overlap=0, separators=["||"]
    )
    nodes = splitter.get_nodes_from_documents([Document(text=text)])
    assert [node.get_content() for node in nodes] == [
        "alpha beta gamma delta",
        "||epsilon zeta eta",
        "theta",
    ]
    assert all(conta_token(node.get_content()) <= 6 for node in nodes)


def test_chunk_ids_are_stable_within_each_question():
    nodes = [
        TextNode(text="first", metadata={"question_id": 1, "task_id": "task-a"}),
        TextNode(text="second", metadata={"question_id": 1, "task_id": "task-a"}),
        TextNode(text="third", metadata={"question_id": 2}),
    ]

    assign_chunk_ids(nodes)

    assert [node.metadata["chunk_id"] for node in nodes] == [
        "task_task-a_c0",
        "task_task-a_c1",
        "q2_c0",
    ]
    assert [node.metadata["corpus_id"] for node in nodes] == ["q1", "q1", "q2"]


def test_query_validation_rejects_blank_input_without_normalizing_valid_text():
    assert validate_query("  query  ") == "  query  "
    for query in ("", " \t\n "):
        with pytest.raises(ValueError, match="non-empty"):
            validate_query(query)


def test_semantic_chunker_splits_on_cosine_threshold():
    class FakeEmbeddings:
        def get_text_embedding_batch(self, texts):
            vectors = {
                "Cats purr.": [1.0, 0.0],
                "Cats meow.": [0.99, 0.01],
                "Contract expires.": [0.0, 1.0],
            }
            return [vectors[text] for text in texts]

    splitter = crea_splitter(
        "semantic",
        embed_model=FakeEmbeddings(),
        similarity_threshold=0.8,
        buffer_size=0,
    )
    nodes = splitter.get_nodes_from_documents(
        [Document(text="Cats purr. Cats meow. Contract expires.")]
    )

    assert [node.get_content() for node in nodes] == [
        "Cats purr. Cats meow.",
        "Contract expires.",
    ]


def test_sentence_chunker_uses_sentence_overlap():
    splitter = crea_splitter("sentence", sentences_per_chunk=2, overlap_sentences=1)
    nodes = splitter.get_nodes_from_documents([Document(text="One. Two. Three. Four.")])

    assert [node.get_content() for node in nodes] == [
        "One. Two.",
        "Two. Three.",
        "Three. Four.",
    ]


def test_sentence_chunker_with_token_budget_splits_only_sentences():
    splitter = crea_splitter("sentence", chunk_size=6, chunk_overlap=2)
    nodes = splitter.get_nodes_from_documents(
        [Document(text="Alpha beta. Gamma delta. Epsilon zeta.")]
    )

    assert nodes
    assert all(conta_token(node.get_content()) <= 6 for node in nodes)
    assert all(node.get_content().strip().endswith(".") for node in nodes)


def test_weighted_hybrid_falls_back_to_rank_when_scores_are_missing():
    class Retriever:
        def __init__(self, nodes):
            self.nodes = nodes

        def retrieve(self, query):
            return self.nodes

    first = TextNode(text="first", metadata={"chunk_id": "first"})
    second = TextNode(text="second", metadata={"chunk_id": "second"})
    hybrid = WeightedHybridRetriever(
        Retriever(
            [
                NodeWithScore(node=first, score=None),
                NodeWithScore(node=second, score=None),
            ]
        ),
        Retriever(
            [
                NodeWithScore(node=second, score=None),
                NodeWithScore(node=first, score=None),
            ]
        ),
        top_k=2,
        dense_weight=0.75,
        method="normalized_scores",
    )

    assert [item.node.metadata["chunk_id"] for item in hybrid.retrieve("query")] == [
        "first",
        "second",
    ]


def test_prompt_and_query_transform_respect_grid_parameters():
    prompt = costruisci_prompt("few_shot", examples_count=3)
    assert "Example 3" in prompt.template
    assert "Example 4" not in prompt.template

    class FakeLLM:
        def complete(self, prompt):
            return type("Response", (), {"text": "1. first query\n2. second query"})()

    transform = costruisci_query_transform(
        "expansion", lambda: FakeLLM(), num_expansions=2, method="synonyms"
    )
    result = transform.run(QueryBundle(query_str="original question"))
    assert result.custom_embedding_strs == ["first query", "second query"]

    legacy_transform = costruisci_query_transform(
        "expansion", lambda: FakeLLM(), num_expansions=1, methods="related_terms"
    )
    assert legacy_transform.method == "related_terms"

    list_transform = costruisci_query_transform(
        "expansion", lambda: FakeLLM(), num_expansions=1, methods=["synonyms", "related_terms"]
    )
    assert list_transform.method == "synonyms"
