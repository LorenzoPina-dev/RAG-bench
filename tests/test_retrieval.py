"""Test dello schema retrieval e delle cache."""

from llama_index.core.schema import NodeWithScore, TextNode

from ragbench.storage.cache import BM25Cache, chiave_indice
from ragbench.retrieval import normalizza_risultati


def _nodo(chunk_id="c1", question_id=0, doc_idx=0, sentence_ids=None, score=0.5):
    node = TextNode(
        text="testo del chunk",
        metadata={
            "chunk_id": chunk_id,
            "question_id": question_id,
            "doc_idx": doc_idx,
            "document_id": f"q{question_id}_d{doc_idx}",
            "sentence_ids": sentence_ids or [],
        },
    )
    return NodeWithScore(node=node, score=score)


def test_schema_comune_retrieval():
    risultati = normalizza_risultati([_nodo("c1", sentence_ids=["0a"]), _nodo("c2")])
    assert len(risultati) == 2
    primo = risultati[0]
    assert primo.document_id == "q0_d0"
    assert primo.chunk_id == "c1"
    assert primo.rank == 1
    assert primo.score == 0.5
    assert primo.sentence_ids == ["0a"]
    assert primo.metadata["question_id"] == 0
    assert risultati[1].rank == 2


def test_bm25_cache_riusa_stesso_retriever():
    cache = BM25Cache()
    nodi = [_nodo("c1"), _nodo("c2")]
    oggetto = object()
    assert cache.get(0, nodi) is None
    cache.put(0, nodi, oggetto)
    assert cache.get(0, nodi) is oggetto
    assert len(cache) == 1


def test_bm25_cache_invalidata_da_nodi_diversi():
    cache = BM25Cache()
    nodi1 = [_nodo("c1")]
    nodi2 = [_nodo("c1"), _nodo("c2")]
    cache.put(0, nodi1, "primo")
    assert cache.get(0, nodi2) is None


def test_chiave_indice_deterministica_e_sensibile_ai_parametri():
    from llama_index.core import Document

    docs = [Document(text="alpha beta", metadata={"question_id": 0, "doc_idx": 0})]
    a = chiave_indice(docs, "recursive", {"chunk_size": 64}, "emb", "ds", "cfg", "test")
    b = chiave_indice(docs, "recursive", {"chunk_size": 64}, "emb", "ds", "cfg", "test")
    c = chiave_indice(docs, "recursive", {"chunk_size": 32}, "emb", "ds", "cfg", "test")
    d = chiave_indice(docs, "recursive", {"chunk_size": 64}, "emb", "ds", "cfg", "validation")
    assert a == b
    assert a != c
    assert a != d


def test_chiave_indice_sensibile_al_contenuto():
    from llama_index.core import Document

    a = chiave_indice(
        [Document(text="alpha", metadata={"question_id": 0, "doc_idx": 0})],
        "recursive",
        {},
        "emb",
        "ds",
        "cfg",
        "test",
    )
    b = chiave_indice(
        [Document(text="beta", metadata={"question_id": 0, "doc_idx": 0})],
        "recursive",
        {},
        "emb",
        "ds",
        "cfg",
        "test",
    )
    assert a != b

def test_qdrant_point_id_e_uuid_deterministico():
    import uuid

    from ragbench.framework import qdrant_point_id

    a = qdrant_point_id("q0_c0")
    b = qdrant_point_id("q0_c0")
    c = qdrant_point_id("q0_c1")
    assert a == b
    assert a != c
    # Qdrant accetta UUID: il valore deve essere parseabile.
    assert uuid.UUID(a).version == 5
    assert a != "q0_c0"



def test_rrf_reuses_precomputed_query_embeddings():
    from ragbench.pipeline.executor import _retrieve_rrf

    class CapturingRetriever:
        def __init__(self):
            self.embeddings = []

        def retrieve(self, query_bundle):
            self.embeddings.append(
                (query_bundle.query_str, query_bundle.embedding)
            )
            return [_nodo(f"chunk-{len(self.embeddings)}")]

    retriever = CapturingRetriever()
    vectors = {
        "subquestion one": [0.1, 0.2],
        "subquestion two": [0.3, 0.4],
    }

    _retrieve_rrf(
        retriever,
        list(vectors),
        2,
        return_diagnostics=True,
        query_embeddings=vectors,
    )

    assert retriever.embeddings == [
        ("subquestion one", [0.1, 0.2]),
        ("subquestion two", [0.3, 0.4]),
    ]
