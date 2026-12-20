"""Test della cache persistente di chunk ed embedding."""

import pickle

import pytest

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


def test_content_addressed_chunk_cache_reports_splitter_work_and_warm_hits(
    monkeypatch, tmp_path
):
    """Lazy splitter stats come from the helper; a warm hit must not build it."""
    from llama_index.core import Document
    from llama_index.core.schema import TextNode

    from ragbench.experiments.phase_engines import _chunk_documents_cached

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content-cache"))
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "legacy-cache"))

    source_text = "A stable document whose chunks can be cached."
    document = Document(
        text=source_text,
        metadata={"task_id": "task-1", "question_id": 0, "doc_idx": 0},
    )
    factory_calls = []

    class CountingSplitter:
        embedding_inference_time_s = 1.25
        embedding_batch_calls = 2
        embeddings_created = 3

        def get_nodes_from_documents(self, documents, show_progress=False):
            text = documents[0].get_content()
            return [
                TextNode(
                    text=text,
                    metadata={},
                    start_char_idx=0,
                    end_char_idx=len(text),
                )
            ]

    def build_splitter():
        factory_calls.append(True)
        return CountingSplitter()

    first_nodes, first_stats = _chunk_documents_cached(
        [document],
        build_splitter,
        strategy="semantic",
        params={"similarity_threshold": 0.5},
        cache_model_key="test-embedding-model",
    )
    assert first_nodes
    assert factory_calls == [True]
    assert first_stats["unique_source_documents_chunked"] == 1
    assert first_stats["semantic_internal_embedding_s"] == 1.25
    assert first_stats["semantic_internal_embedding_batch_calls"] == 2
    assert first_stats["semantic_internal_embeddings_created"] == 3

    def unexpected_factory_call():
        raise AssertionError("A warm content-cache hit must not instantiate a splitter.")

    cached_nodes, cached_stats = _chunk_documents_cached(
        [document],
        unexpected_factory_call,
        strategy="semantic",
        params={"similarity_threshold": 0.5},
        cache_model_key="test-embedding-model",
    )
    assert [node.get_content() for node in cached_nodes] == [
        node.get_content() for node in first_nodes
    ]
    assert cached_stats["unique_source_documents_chunked"] == 0
    assert cached_stats["unique_source_documents_cache_hits"] == 1
    assert cached_stats["semantic_internal_embedding_s"] == 0.0
    assert cached_stats["semantic_internal_embedding_batch_calls"] == 0
    assert cached_stats["semantic_internal_embeddings_created"] == 0


def test_document_chunk_cache_never_persists_task_or_gold_labels(
    monkeypatch, tmp_path
):
    """Gold labels are recalculated per occurrence, not stored by document hash."""
    from llama_index.core import Document
    from llama_index.core.schema import TextNode

    from ragbench.experiments.phase_engines import _chunk_documents_cached
    from ragbench.storage import content_cache

    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "content-cache"))
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "legacy-cache"))

    text = "The shared source document."
    document = Document(
        text=text,
        metadata={
            "task_id": "task-from-first-occurrence",
            "question_id": 0,
            "doc_idx": 0,
            "isGold": True,
            "isGoldByVariant": {"annotator-a": True},
            "goldOverlapByVariant": {"annotator-a": 0.9},
            "gold_overlap_threshold": 0.05,
            "sentence_ids": ["0a"],
        },
    )

    class EchoSplitter:
        def get_nodes_from_documents(self, documents, show_progress=False):
            source = documents[0]
            return [
                TextNode(
                    text=source.get_content(),
                    metadata=dict(source.metadata),
                    start_char_idx=0,
                    end_char_idx=len(source.get_content()),
                )
            ]

    nodes, _stats = _chunk_documents_cached(
        [document],
        EchoSplitter(),
        strategy="fixed",
        params={"chunk_size": 128, "chunk_overlap": 0},
        cache_model_key="test-model",
    )
    cached = content_cache.load_document_chunks(
        text, "fixed", {"chunk_size": 128, "chunk_overlap": 0}, "none"
    )

    assert cached is not None
    cached_metadata = cached["metadatas"][0]
    # Task identity belongs to the restored occurrence, not the shared cache.
    for key in ("task_id", "question_id", "doc_idx"):
        assert key not in cached_metadata
    assert nodes[0].metadata["task_id"] == "task-from-first-occurrence"
    assert nodes[0].metadata["question_id"] == 0
    assert nodes[0].metadata["doc_idx"] == 0
    for key in (
        "isGold", "isGoldByVariant", "goldOverlapByVariant",
        "gold_overlap_threshold", "sentence_ids",
    ):
        assert key not in cached_metadata
        assert key not in nodes[0].metadata
    assert nodes[0].metadata["task_id"] == "task-from-first-occurrence"


def test_chiave_documento_preserva_hash_legacy_e_separa_metadati_segmentazione():
    import hashlib
    import json

    params = {"chunk_size": 64}
    legacy_payload = json.dumps(
        {
            "text": hashlib.sha256("documento".encode("utf-8")).hexdigest(),
            "chunker": "sentence",
            "params": params,
            "embed_model": "emb",
        },
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )
    legacy_key = hashlib.sha256(legacy_payload.encode("utf-8")).hexdigest()[:40]
    assert chiave("documento", "sentence", params, "emb") == legacy_key
    assert chiave("documento", "sentence", params, "emb", {}) == legacy_key

    oracle_a = {"source_sentences": ["Uno.", "Due."]}
    oracle_b = {"source_sentences": ["Uno. Due."]}
    key_a = chiave("documento", "sentence", params, "emb", oracle_a)
    key_b = chiave("documento", "sentence", params, "emb", oracle_b)
    assert key_a != legacy_key
    assert key_b != legacy_key
    assert key_a != key_b

    salva(
        "documento",
        "sentence",
        params,
        "emb",
        ["Uno.", "Due."],
        metadatas=[{}, {}],
        embeddings=[[1.0], [2.0]],
        document_metadata=oracle_a,
    )
    assert carica(
        "documento", "sentence", params, "emb", document_metadata=oracle_a
    )["texts"] == ["Uno.", "Due."]
    assert carica(
        "documento", "sentence", params, "emb", document_metadata=oracle_b
    ) is None
    assert carica("documento", "sentence", params, "emb") is None


def test_carica_rifiuta_voci_corrotte_o_incomplete(monkeypatch, tmp_path):
    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path))
    params = {"chunk_size": 64}
    path = chunk_cache.cache_root() / f"{chiave('doc', 'fixed', params, 'emb')}.pkl"

    def write_pickle(value):
        with path.open("wb") as fh:
            pickle.dump(value, fh)

    # Legacy entries without validation metadata/embeddings remain readable.
    write_pickle({"texts": ["a"], "metadatas": None, "embeddings": None})
    legacy = carica("doc", "fixed", params, "emb")
    assert legacy["texts"] == ["a"]
    assert legacy["metadatas"] is None
    assert legacy["embeddings"] is None

    path.write_bytes(b"not a pickle")
    assert carica("doc", "fixed", params, "emb") is None

    invalid_entries = [
        ["not", "a", "mapping"],
        {"texts": []},
        {"texts": [1]},
        {"texts": ["a", ""]},
        {"texts": ["a"], "metadatas": [{"x": 1}, {"y": 2}]},
        {"texts": ["a"], "metadatas": ["bad"]},
        {"texts": ["a", "b"], "embeddings": [[1.0, 2.0]]},
        {"texts": ["a", "b"], "embeddings": [[1.0, 2.0], [3.0, 4.0, 5.0]]},
        {"texts": ["a"], "embeddings": [[1.0, float("nan")]]},
        {"texts": ["a"], "embeddings": [[float("inf"), 1.0]]},
        {"texts": ["a"], "embeddings": [["x", 1.0]]},
        {"texts": ["a"], "embeddings": [[True, 1.0]]},
        {"texts": ["a"], "embeddings": [[]]},
    ]
    for entry in invalid_entries:
        write_pickle(entry)
        assert carica("doc", "fixed", params, "emb") is None, entry


def test_salva_embedding_sostituisce_voci_corrotte_o_di_dimensione_errata(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path))
    salva_embedding("same", "model", [1.0, 2.0, 3.0])
    salva_embedding("same", "model", [0.1, 0.2])
    assert carica_embedding("same", "model") == [0.1, 0.2]

    path = (
        chunk_cache.embedding_cache_root()
        / f"{chiave_embedding('same', 'model')}.json"
    )
    path.write_text("{broken", encoding="utf-8")
    assert carica_embedding("same", "model") is None

    salva_embedding("same", "model", [3.0, 4.0])
    assert carica_embedding("same", "model") == [3.0, 4.0]
    # A valid same-dimension entry is immutable, even against another vector.
    salva_embedding("same", "model", [9.0, 9.0])
    assert carica_embedding("same", "model") == [3.0, 4.0]
    salva_embedding("same", "model", [float("nan"), 1.0])
    assert carica_embedding("same", "model") == [3.0, 4.0]


def test_costruisci_nodi_ripara_cache_corrotte_e_riusa_voci_validate(
    monkeypatch, tmp_path
):
    from llama_index.core import Document
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "emb"))

    source = "A short document for cache validation."
    params = {"chunk_size": 256, "chunk_overlap": 0}
    corrupt_doc = (
        chunk_cache.cache_root()
        / f"{chiave(source, 'fixed', params, indexing.EMBED_MODEL)}.pkl"
    )
    corrupt_doc.write_bytes(b"corrupt")

    # Wrong-dimension shared embedding cache entry must be replaced.
    chunk_cache.salva_embedding(source, indexing.EMBED_MODEL, [9.0, 8.0, 7.0])
    calls = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        calls.append([node.get_content() for node in nodes])
        return {node.node_id: [0.25, 0.75] for node in nodes}

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    monkeypatch.setattr(
        indexing, "get_embed_model", lambda: MockEmbedding(embed_dim=2)
    )
    doc = Document(
        text=source, metadata={"question_id": 0, "doc_idx": 0, "sample_id": "q0"}
    )

    nodes, _, _ = indexing.costruisci_nodi(
        [doc], chunker_type="fixed", **params
    )

    assert calls == [[source]]
    assert nodes[0].get_content() == source
    assert nodes[0].embedding == [0.25, 0.75]
    assert chunk_cache.carica_embedding(
        source, indexing.EMBED_MODEL
    ) == [0.25, 0.75]
    cached = chunk_cache.carica(
        source, "fixed", params, indexing.EMBED_MODEL
    )
    assert cached is not None
    assert cached["embeddings"] == [[0.25, 0.75]]

    calls.clear()
    warm_nodes, _, _ = indexing.costruisci_nodi(
        [doc], chunker_type="fixed", **params
    )
    assert calls == []
    assert warm_nodes[0].embedding == [0.25, 0.75]


def test_costruisci_nodi_ricalcola_embedding_con_dimensioni_miste(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from llama_index.core import Document

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "emb"))
    monkeypatch.setattr(indexing, "Settings", SimpleNamespace(embed_model=None))
    params = {"chunk_size": 256, "chunk_overlap": 0}
    alpha = "Alpha document content."
    beta = "Beta document content."
    chunk_cache.salva(
        alpha,
        "fixed",
        params,
        indexing.EMBED_MODEL,
        [alpha],
        metadatas=[{}],
        embeddings=[[1.0, 2.0]],
    )
    chunk_cache.salva(
        beta,
        "fixed",
        params,
        indexing.EMBED_MODEL,
        [beta],
        metadatas=[{}],
        embeddings=[[1.0, 2.0, 3.0]],
    )
    calls = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        calls.append([node.get_content() for node in nodes])
        return {node.node_id: [0.5, 0.5] for node in nodes}

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    # No declared dimension: mixed cached dimensions must trigger recomputation.
    monkeypatch.setattr(indexing, "get_embed_model", lambda: object())
    documents = [
        Document(text=alpha, metadata={"question_id": 0, "doc_idx": 0}),
        Document(text=beta, metadata={"question_id": 1, "doc_idx": 0}),
    ]

    nodes, _, _ = indexing.costruisci_nodi(
        documents, chunker_type="fixed", **params
    )

    assert calls == [[alpha, beta]]
    assert [node.embedding for node in nodes] == [[0.5, 0.5], [0.5, 0.5]]
    repaired_alpha = chunk_cache.carica(
        alpha, "fixed", params, indexing.EMBED_MODEL
    )
    repaired_beta = chunk_cache.carica(
        beta, "fixed", params, indexing.EMBED_MODEL
    )
    assert repaired_alpha["embeddings"] == [[0.5, 0.5]]
    assert repaired_beta["embeddings"] == [[0.5, 0.5]]


def test_costruisci_nodi_condivide_testo_ma_separa_metadati_oracle(
    monkeypatch, tmp_path
):
    from llama_index.core import Document
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "emb"))
    calls = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        calls.append([node.get_content() for node in nodes])
        return {node.node_id: [0.1, 0.2] for node in nodes}

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    monkeypatch.setattr(
        indexing, "get_embed_model", lambda: MockEmbedding(embed_dim=2)
    )
    source = "Alpha one. Beta two."
    documents = [
        Document(
            text=source,
            metadata={
                "question_id": 0,
                "doc_idx": 0,
                "sample_id": "q0",
                "source_sentences": ["Alpha one.", "Beta two."],
            },
        ),
        Document(
            text=source,
            metadata={
                "question_id": 1,
                "doc_idx": 0,
                "sample_id": "q1",
                "source_sentences": ["Alpha one. Beta two."],
            },
        ),
    ]
    params = {"sentences_per_chunk": 1}

    nodes, _, _ = indexing.costruisci_nodi(
        documents, chunker_type="sentence", **params
    )

    assert [node.get_content() for node in nodes] == [
        "Alpha one.",
        "Beta two.",
        "Alpha one. Beta two.",
    ]
    assert calls == [["Alpha one.", "Alpha one. Beta two.", "Beta two."]]

    calls.clear()
    warm_nodes, _, _ = indexing.costruisci_nodi(
        documents, chunker_type="sentence", **params
    )
    assert calls == []
    assert [node.get_content() for node in warm_nodes] == [
        "Alpha one.",
        "Beta two.",
        "Alpha one. Beta two.",
    ]


def test_costruisci_nodi_metrics_report_repaired_and_cached_vectors(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from llama_index.core import Document
    from llama_index.core.embeddings.mock_embed_model import MockEmbedding

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "emb"))
    source = "Metrics document content."
    params = {"chunk_size": 256, "chunk_overlap": 0}
    chunk_cache.salva_embedding(source, indexing.EMBED_MODEL, [1.0, 2.0, 3.0])

    calls = []

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        calls.append([node.get_content() for node in nodes])
        return {node.node_id: [0.3, 0.7] for node in nodes}

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    monkeypatch.setattr(
        indexing, "get_embed_model", lambda: MockEmbedding(embed_dim=2)
    )
    doc = Document(
        text=source, metadata={"question_id": 0, "doc_idx": 0, "sample_id": "q0"}
    )
    first_engine = SimpleNamespace()
    monkeypatch.setattr(
        indexing,
        "_annota_provenienza",
        lambda *args, **kwargs: (first_engine, {0: "alignment"}),
    )

    indexing.costruisci_nodi([doc], chunker_type="fixed", **params)
    first = first_engine.embedding_build_metrics
    assert calls == [[source]]
    assert first["n_vectors_computed"] == 1
    assert first["n_vectors_reused_from_cache"] == 0
    assert first["n_vectors_reused_from_shared_embedding_cache"] == 0
    assert first["n_vectors_reused_from_document_chunk_cache"] == 0
    assert first["embedding_cache_hit_rate"] == 0.0

    calls.clear()
    second_engine = SimpleNamespace()
    monkeypatch.setattr(
        indexing,
        "_annota_provenienza",
        lambda *args, **kwargs: (second_engine, {0: "alignment"}),
    )
    indexing.costruisci_nodi([doc], chunker_type="fixed", **params)
    second = second_engine.embedding_build_metrics
    assert calls == []
    assert second["n_vectors_computed"] == 0
    assert second["n_vectors_reused_from_cache"] == 1
    assert second["n_vectors_reused_from_shared_embedding_cache"] == 0
    assert second["n_vectors_reused_from_document_chunk_cache"] == 1
    assert second["embedding_cache_hit_rate"] == 1.0


def test_costruisci_nodi_rifiuta_embedding_non_validi(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from llama_index.core import Document

    monkeypatch.setenv("RAGBENCH_CHUNK_CACHE_DIR", str(tmp_path / "chunks"))
    monkeypatch.setenv("RAGBENCH_EMBEDDING_CACHE_DIR", str(tmp_path / "emb"))
    monkeypatch.setattr(indexing, "Settings", SimpleNamespace(embed_model=None))

    def fake_embed_nodes(nodes, embed_model, show_progress=False):
        return {node.node_id: [float("nan"), 1.0] for node in nodes}

    monkeypatch.setattr(
        "llama_index.core.indices.utils.embed_nodes", fake_embed_nodes
    )
    monkeypatch.setattr(indexing, "get_embed_model", lambda: object())
    doc = Document(text="Short document.", metadata={"question_id": 0, "doc_idx": 0})

    with pytest.raises(ValueError, match="non-finite|invalid"):
        indexing.costruisci_nodi(
            [doc], chunker_type="fixed", chunk_size=256, chunk_overlap=0
        )


