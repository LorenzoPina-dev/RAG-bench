"""Test della cache persistente di chunk ed embedding."""

import ragbench.storage.chunk_cache as chunk_cache
import ragbench.integrations.llamaindex.indexing as indexing
from ragbench.storage.chunk_cache import (
    carica,
    carica_embedding,
    chiave,
    chiave_embedding,
    salva,
    salva_embedding,
)


def test_chiave_dipende_da_testo_chunker_parametri_e_modello():
    base = chiave("contratto", "fixed", {"chunk_size": 64}, "emb")
    assert base != chiave("altro contratto", "fixed", {"chunk_size": 64}, "emb")
    assert base != chiave("contratto", "recursive", {"chunk_size": 64}, "emb")
    assert base != chiave("contratto", "fixed", {"chunk_size": 128}, "emb")
    assert base != chiave("contratto", "fixed", {"chunk_size": 64}, "emb2")
    assert base == chiave("contratto", "fixed", {"chunk_size": 64}, "emb")


def test_salva_e_carica_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path))
    salva(
        "testo",
        "fixed",
        {"chunk_size": 64},
        "emb",
        ["a", "b"],
        metadatas=[{"fonte": "x"}, {"fonte": "y"}],
        embeddings=[[1.0, 2.0], [3.0, 4.0]],
    )

    dato = carica("testo", "fixed", {"chunk_size": 64}, "emb")

    assert dato["texts"] == ["a", "b"]
    assert dato["metadatas"] == [{"fonte": "x"}, {"fonte": "y"}]
    assert dato["embeddings"] == [[1.0, 2.0], [3.0, 4.0]]
    assert carica("testo", "fixed", {"chunk_size": 128}, "emb") is None


def test_default_cache_root_stays_under_results_dir(monkeypatch, tmp_path):
    import ragbench.config as config

    monkeypatch.delenv("RAGBENCH_CHUNK_CACHE_DIR", raising=False)
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path))

    assert chunk_cache.cache_root() == tmp_path / ".chunk-cache"


def test_costruisci_nodi_chunk_a_una_sola_volta(monkeypatch, tmp_path):
    """Lo stesso contratto usato da due domande viene chunkato ed embeddato una volta."""
    from llama_index.core import Document

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path))

    embeddati = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        result = {}
        for node in nodes:
            testo = node.get_content()
            embeddati.append(testo)
            result[node.node_id] = [float(len(testo)), 0.0]
        return result

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    monkeypatch.setattr(
        indexing, "get_embed_model", lambda: MockEmbedding(embed_dim=2)
    )

    contratto = (
        "Il presente contratto regola la fornitura di servizi. "
        "Il fornitore si impegna a consegnare entro trenta giorni. "
        "Il cliente paga il corrispettivo entro sessanta giorni."
    )
    altro = "Documento diverso, senza clausole di pagamento."

    documents = [
        Document(
            text=contratto,
            metadata={"question_id": 0, "doc_idx": 0, "sample_id": "q0"},
        ),
        Document(
            text=contratto,
            metadata={"question_id": 1, "doc_idx": 0, "sample_id": "q1"},
        ),
        Document(
            text=altro,
            metadata={"question_id": 1, "doc_idx": 1, "sample_id": "q1"},
        ),
    ]

    nodi, engine, alignments = indexing.costruisci_nodi(
        documents, chunker_type="fixed", chunk_size=256, chunk_overlap=51
    )

    assert engine is None and alignments == {}
    assert len(embeddati) == len(set(embeddati)), "testi embeddati duplicati"

    nodi_q0 = [n for n in nodi if n.metadata["question_id"] == 0]
    nodi_q1 = [n for n in nodi if n.metadata["question_id"] == 1]
    assert [n.get_content() for n in nodi_q0] == [
        n.get_content() for n in nodi_q1 if n.get_content() != altro
    ]
    assert nodi_q0[0].embedding == nodi_q1[0].embedding

    # Seconda passata sugli stessi documenti: tutto arriva dalla cache.
    embeddati.clear()
    nodi_bis, _, _ = indexing.costruisci_nodi(
        documents, chunker_type="fixed", chunk_size=256, chunk_overlap=51
    )
    assert embeddati == []
    assert [n.get_content() for n in nodi_bis] == [n.get_content() for n in nodi]
    assert len({n.metadata["question_id"] for n in nodi_bis}) == 2



def test_embedding_cache_key_depends_only_on_exact_text_and_model(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "embeddings"))

    key = chiave_embedding("same chunk", "model-a")
    assert key == chiave_embedding("same chunk", "model-a")
    assert key != chiave_embedding("different chunk", "model-a")
    assert key != chiave_embedding("same chunk", "model-b")

    assert carica_embedding("same chunk", "model-a") is None
    salva_embedding("same chunk", "model-a", [0.1, 0.2, 0.3])
    assert carica_embedding("same chunk", "model-a") == [0.1, 0.2, 0.3]
    assert carica_embedding("same chunk", "model-b") is None


def test_identical_chunk_text_reuses_embedding_across_chunkers(
    monkeypatch, tmp_path
):
    """Same text+model vector is shared; chunk provenance remains per config."""
    from llama_index.core import Document
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "embeddings"))

    embedded_batches = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        embedded_batches.append([node.get_content() for node in nodes])
        return {
            node.node_id: [float(len(node.get_content())), 1.0]
            for node in nodes
        }

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    monkeypatch.setattr(
        indexing, "get_embed_model", lambda: MockEmbedding(embed_dim=2)
    )

    source = "A sufficiently short document shared by both chunkers."
    document = Document(
        text=source,
        metadata={"question_id": 0, "doc_idx": 0, "sample_id": "q0"},
    )

    fixed_nodes, _, _ = indexing.costruisci_nodi(
        [document], chunker_type="fixed", chunk_size=256, chunk_overlap=0
    )
    recursive_nodes, _, _ = indexing.costruisci_nodi(
        [document], chunker_type="recursive", chunk_size=256, chunk_overlap=0
    )

    assert [node.get_content() for node in fixed_nodes] == [
        node.get_content() for node in recursive_nodes
    ]
    assert len(embedded_batches) == 1
    assert fixed_nodes[0].embedding == recursive_nodes[0].embedding
    assert fixed_nodes[0].metadata["chunker"] == "fixed"
    assert recursive_nodes[0].metadata["chunker"] == "recursive"
