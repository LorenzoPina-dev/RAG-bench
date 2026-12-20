"""Test dello store degli artefatti intermedi e del riuso tra livelli."""

from llama_index.core.schema import NodeWithScore, TextNode

from ragbench.storage.artifacts import VERSIONI, Artefatti, StageArtifactAdapter, chiave, firma_corpus
from ragbench.pipeline.types import ConfigEsperimento
from ragbench.pipeline.executor import PipelineRAG


def _firma(**extra):
    base = dict(
        dataset="ds",
        revision="r1",
        subset="techqa",
        split="test",
        sample_ids=["a", "b"],
        chunker="recursive",
        chunker_kwargs={"chunk_size": 64, "chunk_overlap": 0},
        embed_model="emb",
    )
    base.update(extra)
    return firma_corpus(**base)


def test_chiave_stabile_e_sensibile():
    payload = {"corpus": "c", "retrieval": "hybrid", "pool": 10}
    assert chiave("retrieval", payload) == chiave("retrieval", payload)
    assert chiave("retrieval", payload) != chiave(
        "retrieval", {**payload, "pool": 20}
    )
    assert chiave("retrieval", payload) != chiave("reranking", payload)


def test_versione_invalida_la_chiave(monkeypatch):
    payload = {"x": 1}
    prima = chiave("retrieval", payload)
    monkeypatch.setitem(VERSIONI, "retrieval", VERSIONI["retrieval"] + 1)
    assert chiave("retrieval", payload) != prima


def test_firma_corpus_cambia_con_gli_ingredienti():
    assert _firma() == _firma()
    assert _firma() != _firma(chunker="fixed")
    assert _firma() != _firma(
        chunker_kwargs={"chunk_size": 128, "chunk_overlap": 0}
    )
    assert _firma() != _firma(sample_ids=["a"])


def test_roundtrip_jsonl_ultima_riga_vince(tmp_path):
    store = Artefatti(tmp_path, scrivi=True)
    store.scrivi_meta("retrieval", "k1", config="base", subset="techqa")
    store.aggiungi("retrieval", "k1", {"sample_id": "s0", "value": 1})
    store.aggiungi("retrieval", "k1", {"sample_id": "s0", "value": 2})
    store.aggiungi("retrieval", "k1", {"sample_id": "s1", "value": 3})

    righe = Artefatti(tmp_path, scrivi=False).carica("retrieval", "k1")
    assert righe["s0"]["value"] == 2
    assert righe["s1"]["value"] == 3

    meta = Artefatti(tmp_path, scrivi=False).meta("retrieval", "k1")
    assert meta and meta["config"] == "base"

    stat = Artefatti(tmp_path, scrivi=False).statistiche()
    assert [s["livello"] for s in stat] == ["retrieval"]
    assert stat[0]["righe"] == 3


def test_scrittura_disattivata_non_crea_file(tmp_path):
    store = Artefatti(tmp_path, scrivi=False)
    store.aggiungi("retrieval", "k1", {"sample_id": "s0"})
    store.scrivi_meta("retrieval", "k1", config="x")
    assert not store.esiste("retrieval", "k1")
    assert store.meta("retrieval", "k1") is None


class FakeRetriever:
    def __init__(self, nodi):
        self.nodi = nodi
        self.chiamate = 0

    def retrieve(self, query_bundle):
        self.chiamate += 1
        return list(self.nodi)


class FakeSynthesizer:
    def __init__(self):
        self.chiamate = 0

    def synthesize(self, query_bundle, nodes=None):
        self.chiamate += 1

        class Response:
            def __str__(self):
                return "risposta"

        return Response()


def _nodi(n=3):
    return [
        NodeWithScore(
            node=TextNode(
                text=f"chunk {i}",
                metadata={
                    "chunk_id": f"c{i}",
                    "question_id": 0,
                    "doc_idx": 0,
                    "sentence_ids": [],
                },
            ),
            score=float(n - i),
        )
        for i in range(n)
    ]


def _pipeline(tmp_path, cfg, retriever, synthesizer):
    chiavi = {
        "query_processing": "qp",
        "retrieval": "r",
        "reranking": f"k-{cfg.reranker}-{cfg.top_k}",
        "generazione": f"g-{cfg.reranker}-{cfg.prompting}",
    }
    store = Artefatti(tmp_path, scrivi=True)
    pipeline = object.__new__(PipelineRAG)
    pipeline.cfg = cfg
    pipeline.query_transform = None
    pipeline.postprocessors = []
    pipeline.synthesizer = synthesizer
    pipeline._retriever = lambda question_id: retriever
    pipeline._sample_ids = {0: "s0"}
    pipeline._artifact_ids = {0: "s0"}
    pipeline._nodi_per_chunk = {
        nodo.node.metadata["chunk_id"]: nodo.node for nodo in _nodi()
    }
    pipeline._chiavi = chiavi
    pipeline._artefatti = store
    pipeline._artifact_adapter = StageArtifactAdapter(store)
    pipeline._righe = {
        livello: store.carica(livello, valore)
        for livello, valore in chiavi.items()
    }
    return pipeline


def test_riuso_artefatti_salta_retrieval_e_generazione(tmp_path):
    cfg = ConfigEsperimento(nome="base", top_k=2, candidate_k=3)

    retriever = FakeRetriever(_nodi())
    synth = FakeSynthesizer()
    prima = _pipeline(tmp_path, cfg, retriever, synth).esegui("domanda", 0)
    assert retriever.chiamate == 1
    assert synth.chiamate == 1
    assert [r.chunk_id for r in prima.retrieved] == ["c0", "c1"]

    retriever2 = FakeRetriever(_nodi())
    synth2 = FakeSynthesizer()
    seconda = _pipeline(tmp_path, cfg, retriever2, synth2).esegui("domanda", 0)
    assert retriever2.chiamate == 0
    assert synth2.chiamate == 0
    assert seconda.cache_hit is True
    assert seconda.answer == "risposta"
    assert [r.chunk_id for r in seconda.retrieved] == ["c0", "c1"]


def test_cambio_reranker_riusa_retrieval_ma_ricalcola_selezione(tmp_path):
    base = ConfigEsperimento(nome="base", top_k=2, candidate_k=3)
    rerank = ConfigEsperimento(
        nome="rerank",
        top_k=2,
        candidate_k=3,
        reranker="cross_encoder",
        rerank_top_n=2,
    )
    retriever = FakeRetriever(_nodi())
    _pipeline(tmp_path, base, retriever, FakeSynthesizer()).esegui("domanda", 0)
    assert retriever.chiamate == 1

    retriever2 = FakeRetriever(_nodi())
    esito = _pipeline(
        tmp_path, rerank, retriever2, FakeSynthesizer()
    ).esegui("domanda", 0)
    assert retriever2.chiamate == 0
    assert esito.cache_hit is True


def test_chunk_mancante_forza_ricalcolo(tmp_path):
    cfg = ConfigEsperimento(nome="base", top_k=2, candidate_k=3)
    _pipeline(tmp_path, cfg, FakeRetriever(_nodi()), FakeSynthesizer()).esegui(
        "domanda", 0
    )

    retriever = FakeRetriever(_nodi())
    pipeline = _pipeline(tmp_path, cfg, retriever, FakeSynthesizer())
    pipeline._nodi_per_chunk = {}
    esito = pipeline.esegui("domanda", 0)
    assert retriever.chiamate == 1
    assert esito.cache_hit is False
