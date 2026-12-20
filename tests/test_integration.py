"""Test end-to-end senza modelli né Qdrant.

Copre la catena completa: campioni normalizzati -> documenti -> chunking reale
-> allineamento frase/chunk -> valutazione -> salvataggio run -> report.
"""

import json
import os
from types import SimpleNamespace

from llama_index.core.schema import NodeWithScore

import ragbench.config as config
from ragbench.datasets.loader import (
    assegna_chunk_ids,
    costruisci_documenti,
    normalizza_campione,
)
from ragbench.datasets.normalization import canonicalize_task_records
from ragbench.chunking import crea_splitter
from ragbench.framework import _annota_provenienza
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from ragbench.retrieval import normalizza_risultati
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline
from ragbench.pipeline.evaluation import valuta_su_dataset
from ragbench.storage.runs import RunStore


def _samples():
    return [
        normalizza_campione(
            {
                "id": "q1",
                "question": "What color is the sky?",
                "documents": ["The sky is blue. Grass is green."],
                "response": "Blue.",
                "documents_sentences": [
                    [["0a", "The sky is blue."], ["0b", "Grass is green."]]
                ],
                "all_relevant_sentence_keys": ["0a"],
                "all_utilized_sentence_keys": ["0a"],
            }
        ),
        normalizza_campione(
            {
                "id": "q2",
                "question": "What color is grass?",
                "documents": ["Fire is hot. Grass is green."],
                "response": "Green.",
                "documents_sentences": [
                    [["0a", "Fire is hot."], ["0b", "Grass is green."]]
                ],
                "all_relevant_sentence_keys": ["0b"],
                "all_utilized_sentence_keys": ["0b"],
            }
        ),
    ]


def _chunk(samples):
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=64, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    _annota_provenienza(nodes, "recursive", {"chunk_size": 64}, samples)
    return nodes


class FakePipeline:
    """Sostituisce retrieval e LLM, mantenendo la stessa interfaccia."""

    def __init__(self, nodes, samples, cfg):
        self.indice = SimpleNamespace(nodes=nodes)
        self.samples = samples
        self.cfg = cfg
        self._engine = GroundTruthAlignmentEngine(samples)

    def alignment_for(self, idx):
        nodi = [
            n
            for n in self.indice.nodes
            if int(n.metadata.get("question_id", -1)) == idx
        ]
        return self._engine.align_index(idx, nodi)

    def esegui(self, question, question_id=None):
        nodi = [
            n
            for n in self.indice.nodes
            if int(n.metadata.get("question_id", -1)) == question_id
            and n.metadata.get("sentence_ids")
        ]
        nodi = nodi or [
            n
            for n in self.indice.nodes
            if int(n.metadata.get("question_id", -1)) == question_id
        ]
        scelti = nodi[:3]
        return EsitoPipeline(
            retrieved=normalizza_risultati(
                [NodeWithScore(node=n, score=1.0) for n in scelti]
            ),
            answer="risposta sintetica",
            transformed_query=question,
            timings={
                "query_processing_s": 0.0,
                "retrieval_s": 0.0,
                "rerank_s": 0.0,
                "generation_s": 0.0,
            },
        )


def test_end_to_end_run_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))

    samples = _samples()
    nodes = _chunk(samples)
    assert nodes
    for node in nodes:
        assert node.metadata["sentence_ids"]
        assert node.metadata["chunker"] == "recursive"

    cfg = ConfigEsperimento(nome="integration", top_k=3, candidate_k=3)
    pipeline = FakePipeline(nodes, samples, cfg)

    risultato = valuta_su_dataset(
        pipeline,
        samples,
        esperimento="integration",
        salva=True,
        esegui_ragas=False,
    )

    # Metriche chunk e sentence presenti e valutabili sui campioni con gold.
    assert risultato["retrieval"]["chunk"]["n_valutabili"] >= 1
    assert risultato["retrieval"]["sentence"]["n_valutabili"] >= 1
    assert risultato["run_id"]
    assert risultato["ragas_reason"] == "ragas_disabled"

    run_id = risultato["run_id"]
    store = RunStore()
    directory = store.percorso(run_id)
    for nome in ("manifest.json", "results.json", "details.jsonl", "metrics.csv"):
        assert os.path.exists(os.path.join(directory, nome))

    with open(os.path.join(directory, "metrics.csv"), encoding="utf-8") as fh:
        colonne = fh.readline().strip().split(",")
    assert "chunk_strict_recall_mean" in colonne
    assert "chunk_inclusive_recall_mean" in colonne
    assert "sentence_strict_recall_mean" in colonne
    assert "sentence_inclusive_recall_mean" in colonne

    manifest = store.carica_manifest(run_id)
    assert manifest["status"] == "completed"
    assert manifest["config_hash"]

    with open(os.path.join(directory, "details.jsonl"), encoding="utf-8") as fh:
        righe = [json.loads(r) for r in fh if r.strip()]
    assert len(righe) == len(samples)
    assert all("retrieval" in r for r in righe)

    # Report di una run reale.
    from ragbench.reporting import genera_report_run, riepilogo_run

    riepilogo = riepilogo_run(run_id)
    assert riepilogo["run_id"] == run_id
    outdir = str(tmp_path / "report")
    genera_report_run(run_id, outdir=outdir)
    assert os.path.exists(os.path.join(outdir, "riepilogo.json"))
    assert os.path.exists(os.path.join(outdir, "riepilogo.csv"))


def test_resume_trova_la_run_completata(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(config, "RESULTS_DIR", str(tmp_path / "results"))

    samples = _samples()
    nodes = _chunk(samples)
    from ragbench.runner import config_dict_run

    cfg = ConfigEsperimento(nome="integration_resume", top_k=3, candidate_k=3)
    config_dict = config_dict_run(cfg, num_samples=len(samples))

    primo = valuta_su_dataset(
        FakePipeline(nodes, samples, cfg),
        samples,
        esperimento="integration_resume",
        salva=True,
        esegui_ragas=False,
    )

    store = RunStore()
    assert (
        store.cerca_completata("integration_resume", store.hash_config(config_dict))
        == primo["run_id"]
    )



def test_retrieval_only_does_not_score_a_non_generated_answer(monkeypatch):
    samples = _samples()
    nodes = _chunk(samples)
    cfg = ConfigEsperimento(
        nome="retrieval_only_generation_metrics",
        top_k=3,
        candidate_k=3,
        retrieval_only=True,
    )
    result = valuta_su_dataset(
        FakePipeline(nodes, samples, cfg),
        samples,
        esperimento="retrieval_only_generation_metrics",
        salva=False,
        esegui_ragas=False,
    )
    for detail in result["dettagli"]:
        generation = detail["generation_metrics"]
        assert generation["generation_executed"] is False
        assert generation["exact_match"] is None
        assert generation["token_f1"] is None
        assert generation["generation_metrics_reason"] == "generation_disabled"


def test_dual_gold_metrics_are_scored_per_annotator_after_one_shared_retrieval(monkeypatch):
    sentence_gpt = "The pump failed after overheating during normal operation."
    sentence_claude = "The valve remained operational during the full inspection."
    common = {
        "question": "Which component failed?",
        "documents": [sentence_gpt, sentence_claude],
        "documents_sentences": [
            [["0a", sentence_gpt]],
            [["1a", sentence_claude]],
        ],
        "all_utilized_sentence_keys": [],
        "response": "A generated answer.",
    }
    source_rows = [
        {
            **common,
            "id": "dual-gpt",
            "all_relevant_sentence_keys": ["0a"],
            "annotating_model_name": "GPT",
            "generation_model_name": "GPT",
        },
        {
            **common,
            "id": "dual-claude",
            "all_relevant_sentence_keys": ["1a"],
            "annotating_model_name": "Claude",
            "generation_model_name": "Claude",
        },
    ]
    canonical, audit = canonicalize_task_records(
        source_rows, dataset="techqa", split="validation"
    )
    assert audit["conflicting_annotation_tasks"] == 1
    samples = [normalizza_campione(
        canonical[0], dataset="techqa", split="validation"
    )]
    nodes = _chunk(samples)

    class CountingFirstChunkPipeline(FakePipeline):
        def __init__(self, chunks, selected_samples, cfg):
            super().__init__(chunks, selected_samples, cfg)
            self.execution_count = 0

        def esegui(self, question, question_id=None):
            self.execution_count += 1
            candidates = [
                node for node in self.indice.nodes
                if int(node.metadata.get("question_id", -1)) == question_id
                and node.metadata.get("sentence_ids")
            ]
            return EsitoPipeline(
                retrieved=normalizza_risultati([
                    NodeWithScore(node=candidates[0], score=1.0)
                ]),
                answer="A generated answer.",
                transformed_query=question,
                timings={
                    "query_processing_s": 0.0,
                    "retrieval_s": 0.0,
                    "rerank_s": 0.0,
                    "generation_s": 0.0,
                },
            )

    cfg = ConfigEsperimento(
        nome="dual_gold_shared_execution",
        top_k=1,
        candidate_k=2,
        retrieval_mode="controlled",
        retrieval_only=True,
    )
    pipeline = CountingFirstChunkPipeline(nodes, samples, cfg)

    class CountingAlignmentEngine:
        def __init__(self, delegate):
            self.delegate = delegate
            self.calls = 0

        def align_index(self, *args, **kwargs):
            self.calls += 1
            return self.delegate.align_index(*args, **kwargs)

    pipeline._engine = CountingAlignmentEngine(pipeline._engine)

    import ragbench.pipeline.evaluation.run as evaluation_run

    metric_counts = {
        "valuta_chunking_comune": 0,
        "valuta_chunking_gold": 0,
        "valuta_embedding_comune": 0,
        "valuta_embedding_gold": 0,
    }
    for function_name in metric_counts:
        original = getattr(evaluation_run, function_name)

        def counted(*args, _original=original, _name=function_name, **kwargs):
            metric_counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(evaluation_run, function_name, counted)

    result = valuta_su_dataset(
        pipeline,
        samples,
        esperimento="dual_gold_shared_execution",
        salva=False,
        esegui_ragas=False,
    )

    assert pipeline.execution_count == 1
    assert pipeline._engine.calls == 2  # one alignment per annotator, no canonical third pass
    assert metric_counts == {
        "valuta_chunking_comune": 1,
        "valuta_chunking_gold": 2,
        "valuta_embedding_comune": 1,
        "valuta_embedding_gold": 2,
    }
    detail = result["dettagli"][0]
    by_annotator = {
        variant["annotator"]: variant
        for variant in detail["gold_variants"]
    }
    assert set(by_annotator) == {"GPT", "Claude"}
    assert by_annotator["GPT"]["retrieval"]["sentence_strict"]["evaluable"] is True
    assert by_annotator["Claude"]["retrieval"]["sentence_strict"]["evaluable"] is True
    assert by_annotator["GPT"]["retrieval"]["sentence_strict"]["metrics"]["recall"] == 1.0
    assert by_annotator["Claude"]["retrieval"]["sentence_strict"]["metrics"]["recall"] == 0.0
    assert by_annotator["GPT"]["chunking"]["gold"]["evaluable"] is True
    assert by_annotator["Claude"]["chunking"]["gold"]["evaluable"] is True
    assert "positive_non_gold_similarity_gap" in by_annotator["GPT"]["embedding"]
    assert detail["retrieval"]["sentence_strict"]["evaluable"] is False
    assert (
        detail["retrieval"]["sentence_strict"]["reason"]
        == "multiple_gold_variants_require_annotator_specific_metrics"
    )
