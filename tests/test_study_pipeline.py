from llama_index.core import Document
from llama_index.core.schema import TextNode

from ragbench.chunking.factory import create_chunker
from ragbench.experiments.study_pipeline import run_study_pipeline
from ragbench.retrieval.bm25 import build_bm25_retriever
from ragbench.storage.artifacts import Artefatti


def test_sentence_chunker_target_size_with_sentence_overlap():
    chunker = create_chunker("sentence", chunk_size=10, overlap_sentences=1)
    doc = Document(
        text=(
            "First short sentence here. "
            "Second short sentence here. "
            "Third short sentence here. "
            "Fourth short sentence here."
        )
    )
    nodes = chunker.get_nodes_from_documents([doc])
    assert len(nodes) >= 2
    assert any("Second short sentence here." in n.get_content() for n in nodes)


def test_bm25_retriever_persists_and_reloads(tmp_path):
    nodes = [
        TextNode(text="Contract termination requires thirty days notice.", id_="c1"),
        TextNode(text="Payment is due within fifteen business days.", id_="c2"),
    ]
    persist_dir = tmp_path / "bm25_idx"
    r1 = build_bm25_retriever(nodes, top_k=1, persist_dir=persist_dir)
    assert persist_dir.is_dir() and any(persist_dir.iterdir())
    r2 = build_bm25_retriever(nodes, top_k=2, persist_dir=persist_dir)
    assert r2.similarity_top_k == 2
    hits = r2.retrieve("termination notice")
    assert hits and hits[0].node.id_ == "c1"


def test_artefatti_supports_query_processing_level(tmp_path):
    store = Artefatti(base=tmp_path)
    store.aggiungi(
        "query_processing",
        "qp_key",
        {"task_id": "t1", "sample_id": "s1", "query_str": "rewritten query"},
    )
    loaded = store.carica("query_processing", "qp_key")
    assert loaded["t1"]["query_str"] == "rewritten query"


def test_study_pipeline_dry_run_reports_26_isolated_configs():
    result = run_study_pipeline(subset="techqa", dry_run=True)
    assert result["dry_run"] is True
    phases = result["preflight"]["phases"]
    isolated_count = (
        phases["chunking"]["runnable"]
        + phases["retrieval"]["runnable"]
        + phases["reranking"]["runnable"]
        + phases["query_processing"]["runnable"]
        + phases["prompting"]["runnable"]
    )
    assert isolated_count == 26
    assert set(result["baseline_ids"]) == {
        "chunking",
        "retrieval",
        "reranking",
        "query_processing",
        "prompting",
    }
