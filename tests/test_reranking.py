"""Test dell'isolamento del reranking: stesso candidate pool, solo ranking."""

from llama_index.core.schema import NodeWithScore, TextNode

from runner import ConfigEsperimento, PipelineRAG


class FakeRetriever:
    def __init__(self, n=10):
        self.n = n

    def retrieve(self, query_bundle):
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
                score=float(self.n - i),
            )
            for i in range(self.n)
        ]


class FakePostprocessor:
    def __init__(self):
        self.ricevuti = None

    def postprocess_nodes(self, nodes, query_bundle=None):
        self.ricevuti = [n.node.metadata["chunk_id"] for n in nodes]
        return list(reversed(nodes))


class FakeSynthesizer:
    def synthesize(self, query_bundle, nodes=None):
        class Response:
            def __init__(self, nodes):
                self.source_nodes = nodes

            def __str__(self):
                return "risposta"

        return Response(nodes)


def _pipeline(cfg, postprocessors):
    pipeline = object.__new__(PipelineRAG)
    pipeline.cfg = cfg
    pipeline.query_transform = None
    pipeline.postprocessors = postprocessors
    pipeline.synthesizer = FakeSynthesizer()
    pipeline._retriever = lambda question_id: FakeRetriever(10)
    return pipeline


def test_baseline_usa_lo_stesso_pool_ma_taglia_a_top_k():
    cfg = ConfigEsperimento(nome="base", top_k=3, candidate_k=10)
    pipeline = _pipeline(cfg, [])
    esito = pipeline.esegui("domanda", question_id=0)
    assert [r.chunk_id for r in esito.retrieved] == ["c0", "c1", "c2"]


def test_reranker_riceve_lo_stesso_pool_e_cambia_solo_il_ranking():
    cfg = ConfigEsperimento(
        nome="rerank",
        top_k=3,
        candidate_k=10,
        reranker="cross_encoder",
        rerank_top_n=3,
    )
    post = FakePostprocessor()
    pipeline = _pipeline(cfg, [post])
    esito = pipeline.esegui("domanda", question_id=0)
    assert post.ricevuti == [f"c{i}" for i in range(10)]
    assert [r.chunk_id for r in esito.retrieved] == ["c9", "c8", "c7"]
    assert len(esito.retrieved) == 3


def test_latenze_separate():
    cfg = ConfigEsperimento(nome="base", top_k=3, candidate_k=10)
    pipeline = _pipeline(cfg, [])
    esito = pipeline.esegui("domanda", question_id=0)
    assert "retrieval_s" in esito.timings
    assert "rerank_s" in esito.timings
    assert "generation_s" in esito.timings
    assert "query_processing_s" in esito.timings
