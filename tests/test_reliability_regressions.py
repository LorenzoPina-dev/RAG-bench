"""Regression tests for prompt context numbering and public retrieval adapters."""

from types import SimpleNamespace

import pytest
from llama_index.core import QueryBundle
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from ragbench.integrations.llamaindex import retrieval as public_retrieval
from ragbench.integrations.llamaindex.prompts import costruisci_prompt
from ragbench.pipeline.executor import PipelineRAG
from ragbench.pipeline.types import ConfigEsperimento
from ragbench.retrieval import WeightedHybridRetriever
from ragbench.retrieval.filters import question_filter
from ragbench.storage.artifacts import Artefatti, StageArtifactAdapter


class _FakeRetriever:
    def __init__(self, nodes):
        self.nodes = nodes

    def retrieve(self, _query_bundle):
        return list(self.nodes)


class _RecordingSynthesizer:
    def __init__(self):
        self.query = None
        self.nodes = None

    def synthesize(self, query_bundle, nodes=None):
        self.query = query_bundle
        self.nodes = nodes
        return "answer"


def _nodes():
    nodes = []
    for index in range(3):
        metadata = {
            "chunk_id": f"c{index}",
            "question_id": 0,
            "doc_idx": 0,
            "sentence_ids": [],
        }
        node = TextNode(text=f"chunk {index}", metadata=metadata)
        node.excluded_embed_metadata_keys = list(metadata)
        node.excluded_llm_metadata_keys = list(metadata)
        nodes.append(NodeWithScore(node=node, score=float(3 - index)))
    return nodes


def _pipeline(tmp_path, prompt, synthesizer):
    cfg = ConfigEsperimento(nome="base", top_k=2, candidate_k=3)
    store = Artefatti(tmp_path, scrivi=True)
    keys = {
        "query_processing": "qp",
        "retrieval": "r",
        "reranking": f"k-{cfg.reranker}-{cfg.top_k}",
        "generazione": f"g-{cfg.reranker}-{cfg.prompting}",
    }
    nodes = _nodes()
    pipeline = object.__new__(PipelineRAG)
    pipeline.cfg = cfg
    pipeline.prompt = prompt
    pipeline.query_transform = None
    pipeline.postprocessors = []
    pipeline.synthesizer = synthesizer
    pipeline._retriever = lambda _question_id: _FakeRetriever(nodes)
    pipeline._sample_ids = {0: "s0"}
    pipeline._artifact_ids = {0: "s0"}
    pipeline._nodi_per_chunk = {
        item.node.metadata["chunk_id"]: item.node for item in nodes
    }
    pipeline._chiavi = keys
    pipeline._artefatti = store
    pipeline._artifact_adapter = StageArtifactAdapter(store)
    pipeline._righe = {
        level: store.carica(level, value) for level, value in keys.items()
    }
    return pipeline, nodes


def test_numbered_prompt_uses_numbered_copies_and_preserves_selected_nodes(tmp_path):
    synthesizer = _RecordingSynthesizer()
    pipeline, raw_nodes = _pipeline(
        tmp_path, costruisci_prompt("context_formatting"), synthesizer
    )

    result = pipeline.esegui("domanda", 0)

    assert synthesizer.query.query_str == "domanda"
    assert [item.node.get_content() for item in synthesizer.nodes] == [
        "[1] chunk 0",
        "[2] chunk 1",
    ]
    assert [item.node.text for item in raw_nodes[:2]] == ["chunk 0", "chunk 1"]
    assert [chunk.chunk_id for chunk in result.retrieved] == ["c0", "c1"]
    for item in synthesizer.nodes:
        # Copies must not share the stored node objects.
        assert all(item.node is not raw.node for raw in raw_nodes)


def test_non_numbered_prompt_receives_original_selected_nodes(tmp_path):
    synthesizer = _RecordingSynthesizer()
    pipeline, raw_nodes = _pipeline(
        tmp_path, costruisci_prompt("zero_shot"), synthesizer
    )

    pipeline.esegui("domanda", 0)

    assert synthesizer.nodes[0] is raw_nodes[0]
    assert synthesizer.nodes[1] is raw_nodes[1]
    assert synthesizer.nodes[0].node.text == "chunk 0"


def _retrieval_nodes():
    return [
        TextNode(
            text="payment terms contract invoice",
            metadata={"question_id": 0, "chunk_id": "c0"},
        ),
        TextNode(
            text="payment terms contract invoice",
            metadata={"question_id": 1, "chunk_id": "c1"},
        ),
        TextNode(
            text="payment terms contract invoice",
            metadata={"question_id": 0, "chunk_id": "c2"},
        ),
    ]


def test_public_sparse_retriever_uses_filtered_bm25_without_vector_index():
    nodes = _retrieval_nodes()
    indice = SimpleNamespace(index=None, nodes=nodes)
    filters = question_filter(0)

    retriever = public_retrieval.costruisci_retriever(
        indice,
        strategy="sparse",
        top_k=5,
        filters=filters,
    )

    assert isinstance(retriever, BM25Retriever)
    results = retriever.retrieve("payment contract")
    chunk_ids = {
        getattr(item, "node", item).metadata["chunk_id"] for item in results
    }
    assert "c0" in chunk_ids
    assert "c1" not in chunk_ids


def test_public_retriever_requires_vector_index_for_dense_and_hybrid():
    indice = SimpleNamespace(index=None, nodes=_retrieval_nodes())
    for strategy in ("dense", "hybrid"):
        with pytest.raises(ValueError, match="vector index"):
            public_retrieval.costruisci_retriever(indice, strategy=strategy, top_k=3)


def test_public_hybrid_retriever_uses_bm25_leg_and_weighted_rrf(monkeypatch):
    import ragbench.retrieval.hybrid as hybrid_module

    nodes = _retrieval_nodes()
    index_marker = object()
    indice = SimpleNamespace(index=index_marker, nodes=nodes)
    filters = question_filter(0)
    dense_calls = []
    dense_node = nodes[0]

    def fake_dense(index, top_k, filters=None):
        dense_calls.append((index, top_k, filters))
        return SimpleNamespace(
            retrieve=lambda _query: [
                NodeWithScore(node=dense_node, score=0.9)
            ]
        )

    monkeypatch.setattr(hybrid_module, "build_dense_retriever", fake_dense)

    retriever = public_retrieval.costruisci_retriever(
        indice,
        strategy="hybrid",
        top_k=3,
        sparse_top_k=2,
        filters=filters,
        fusion="RRF",
    )

    assert isinstance(retriever, WeightedHybridRetriever)
    assert dense_calls == [(index_marker, 3, filters)]
    assert retriever.dense_weight == 0.5
    assert retriever.method == "weighted_rrf"
    assert retriever.sparse_retriever.similarity_top_k == 2
    sparse_results = retriever.sparse_retriever.retrieve("payment")
    sparse_ids = {
        getattr(item, "node", item).metadata["chunk_id"]
        for item in sparse_results
    }
    assert "c1" not in sparse_ids
    assert "c0" in sparse_ids

    fused = retriever.retrieve(QueryBundle(query_str="payment"))
    assert [item.node.metadata["chunk_id"] for item in fused] == ["c0", "c2"]


def test_public_hybrid_weighted_fusion_preserves_configured_parameters(monkeypatch):
    import ragbench.retrieval.hybrid as hybrid_module

    nodes = _retrieval_nodes()
    indice = SimpleNamespace(index=object(), nodes=nodes)

    monkeypatch.setattr(
        hybrid_module,
        "build_dense_retriever",
        lambda index, top_k, filters=None: SimpleNamespace(
            retrieve=lambda _query: [NodeWithScore(node=nodes[0], score=1.0)]
        ),
    )

    retriever = public_retrieval.costruisci_retriever(
        indice,
        strategy="hybrid",
        top_k=2,
        fusion="weighted",
        dense_weight=0.75,
        weighted_fusion_method="normalized_scores",
    )

    assert isinstance(retriever, WeightedHybridRetriever)
    assert retriever.dense_weight == 0.75
    assert retriever.method == "normalized_scores"
    with pytest.raises(ValueError, match="fusion"):
        public_retrieval.costruisci_retriever(
            indice, strategy="hybrid", top_k=2, fusion="bad"
        )


def test_bm25_persist_dir_keys_on_node_text_not_only_chunk_ids(
    monkeypatch, tmp_path
):
    import ragbench.config as config
    from ragbench.pipeline.retrieval_runtime import RetrievalRuntime

    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))
    runtime = RetrievalRuntime(
        SimpleNamespace(index=None, nodes=[]),
        SimpleNamespace(
            retrieval="sparse",
            pool_size=5,
            sparse_top_k=5,
            hybrid_fusion="RRF",
            dense_weight=0.5,
            weighted_fusion_method="normalized_scores",
        ),
        nodes_by_question={},
        task_ids={},
        alignments={},
    )
    alpha = [
        TextNode(
            text="alpha contract payment",
            metadata={"chunk_id": "c1", "question_id": 0},
        )
    ]
    beta = [
        TextNode(
            text="beta invoice shipment",
            metadata={"chunk_id": "c1", "question_id": 0},
        )
    ]
    alpha_copy = [
        TextNode(
            text="alpha contract payment",
            metadata={"chunk_id": "c1", "question_id": 0},
        )
    ]
    path_alpha = runtime._bm25_persist_dir(alpha)
    path_beta = runtime._bm25_persist_dir(beta)
    assert path_alpha is not None
    assert path_alpha.parts[-2] == ".bm25-cache"
    assert path_alpha != path_beta
    assert path_alpha == runtime._bm25_persist_dir(alpha_copy)
