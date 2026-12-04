import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from llama_index.core import QueryBundle, get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

import config
from framework_base import (
    IndiceRAG,
    Settings,
    costruisci_postprocessors,
    costruisci_prompt,
    costruisci_query_transform,
    costruisci_retriever,
)
from metrics import (
    ProfilerPerformance,
    calcola_metriche_ragas,
    calcola_metriche_retrieval,
    estrai_relevant_ids,
    estrai_retrieved_ids,
)


@dataclass
class ConfigEsperimento:
    nome: str
    chunker: str = "recursive"
    chunker_kwargs: Dict[str, Any] = field(default_factory=dict)
    retrieval: str = "hybrid"
    top_k: int = 5
    sparse_top_k: Optional[int] = None
    reranker: Optional[str] = None
    rerank_top_n: int = 3
    query_transform: Optional[str] = None
    prompting: str = "zero_shot"

    @property
    def k_effettivo(self) -> int:
        if self.reranker not in (None, "none", "baseline"):
            return self.rerank_top_n
        return self.top_k


class PipelineRAG:
    def __init__(self, indice: IndiceRAG, cfg: ConfigEsperimento):
        self.indice = indice
        self.cfg = cfg
        self.retriever = costruisci_retriever(
            indice,
            strategy=cfg.retrieval,
            top_k=cfg.top_k,
            sparse_top_k=cfg.sparse_top_k,
        )
        self.postprocessors = costruisci_postprocessors(
            cfg.reranker, top_n=cfg.rerank_top_n
        )
        self.query_transform = costruisci_query_transform(cfg.query_transform)
        self.prompt = costruisci_prompt(cfg.prompting)
        self.synthesizer = get_response_synthesizer(
            llm=Settings.llm,
            text_qa_template=self.prompt,
            response_mode=ResponseMode.COMPACT,
        )

    def _filtri(self, question_id: int):
        return MetadataFilters(
            filters=[ExactMatchFilter(key="question_id", value=question_id)]
        )

    def _retriever_per_domanda(self, question_id: int):
        if self.cfg.retrieval != "sparse":
            return costruisci_retriever(
                self.indice,
                strategy=self.cfg.retrieval,
                top_k=self.cfg.top_k,
                sparse_top_k=self.cfg.sparse_top_k,
                filters=self._filtri(question_id),
            )
        nodi_domanda = [
            n
            for n in self.indice.nodes
            if int(n.metadata.get("question_id", -1)) == question_id
        ]
        return BM25Retriever.from_defaults(
            nodes=nodi_domanda,
            similarity_top_k=self.cfg.top_k,
        )

    def esegui(self, question: str, question_id: Optional[int] = None):
        if self.cfg.prompting == "decomposition":
            from framework_base import costruisci_subquestion_engine

            engine = costruisci_subquestion_engine(
                self.indice,
                retrieval=self.cfg.retrieval,
                top_k=self.cfg.top_k,
                sparse_top_k=self.cfg.sparse_top_k,
                postprocessors=self.postprocessors,
                question_id=question_id,
            )
            response = engine.query(question)
            nodes = list(response.source_nodes)
            if question_id is not None:
                nodes = [
                    n
                    for n in nodes
                    if int(n.node.metadata.get("question_id", -1)) == question_id
                ]
            return nodes, str(response)

        query_bundle = QueryBundle(query_str=question)
        if self.query_transform is not None:
            query_bundle = self.query_transform.run(query_bundle)
        retriever = (
            self._retriever_per_domanda(question_id)
            if question_id is not None
            else self.retriever
        )
        nodes = retriever.retrieve(query_bundle)
        for postprocessor in self.postprocessors:
            nodes = postprocessor.postprocess_nodes(
                nodes, query_bundle=query_bundle
            )
        response = self.synthesizer.synthesize(query_bundle, nodes=nodes)
        return nodes, str(response)


def _slug(cfg: ConfigEsperimento) -> str:
    raw = f"{cfg.nome}"
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", raw).strip("_")


def _media(valori: List[float]) -> float:
    return sum(valori) / len(valori) if valori else float("nan")


def valuta_su_dataset(
    pipeline: PipelineRAG,
    samples,
    esperimento: str,
    salva: bool = True,
    esegui_ragas: Optional[bool] = None,
) -> Dict[str, Any]:
    cfg = pipeline.cfg
    k = cfg.k_effettivo
    profiler = ProfilerPerformance()

    retrieval_metrics = {
        "precision": [],
        "recall": [],
        "mrr": [],
        "ndcg": [],
    }
    dettagli = []
    domande, risposte, contesti, riferimenti = [], [], [], []

    for idx, sample in enumerate(samples):
        question = sample["question"]
        reference = sample.get("response", "")
        relevant_ids = estrai_relevant_ids(sample, idx, nodes=pipeline.indice.nodes)
        n_chunk_domanda = sum(
            1
            for n in pipeline.indice.nodes
            if int(n.metadata.get("question_id", -1)) == idx
        )
        k_domanda = min(k, n_chunk_domanda) if n_chunk_domanda else k

        profiler.inizia()
        nodes, answer = pipeline.esegui(question, question_id=idx)
        profiler.termina()

        retrieved_ids = estrai_retrieved_ids(nodes)
        metriche = calcola_metriche_retrieval(
            retrieved_ids, relevant_ids, k_domanda
        )
        for nome, valore in metriche.items():
            retrieval_metrics[nome].append(valore)

        context_texts = [node.node.get_content() for node in nodes]
        domande.append(question)
        risposte.append(answer)
        contesti.append(context_texts)
        riferimenti.append(reference)
        dettagli.append(
            {
                "question_id": idx,
                "question": question,
                "reference": reference,
                "answer": answer,
                "retrieved_ids": retrieved_ids,
                "relevant_ids": relevant_ids,
                "k_domanda": k_domanda,
                "retrieval": metriche,
                "n_contexts": len(context_texts),
            }
        )
        print(f"  [{idx + 1}/{len(samples)}] {cfg.nome}")

    retrieval_aggregato = {
        nome: _media(valori) for nome, valori in retrieval_metrics.items()
    }

    ragas_enabled = config.RAGAS_ENABLED if esegui_ragas is None else esegui_ragas
    ragas_metrics = {}
    if ragas_enabled:
        print(f"  RAGAS su {len(domande)} campioni...")
        ragas_metrics = calcola_metriche_ragas(
            domande,
            risposte,
            contesti,
            riferimenti,
            batch_size=config.RAGAS_BATCH_SIZE,
        )

    risultato = {
        "esperimento": esperimento,
        "config": asdict(cfg),
        "k_effettivo": k,
        "num_campioni": len(samples),
        "retrieval": retrieval_aggregato,
        "ragas": ragas_metrics,
        "performance": profiler.riepilogo(),
        "dettagli": dettagli,
    }

    _stampa_riepilogo(risultato)
    if salva:
        salva_risultati(esperimento, risultato)
    return risultato


def _stampa_riepilogo(risultato: Dict[str, Any]) -> None:
    print(f"\n== {risultato['config']['nome']} (K={risultato['k_effettivo']}) ==")
    for nome, valore in risultato["retrieval"].items():
        print(f"  {nome.upper()}: {valore:.4f}")
    for nome, valore in risultato["ragas"].items():
        print(f"  {nome}: {valore:.4f}")
    perf = risultato["performance"]
    print(f"  latenza media: {perf['latenza_media_s']:.2f} s")
    print(f"  cpu medio: {perf['cpu_medio_pct']:.1f}%")
    print(f"  gpu ({perf['gpu_tipo']}) media: {perf['gpu_memoria_media_mb']:.0f} MB")


def salva_risultati(esperimento: str, risultato: Dict[str, Any]) -> None:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    slug = _slug(ConfigEsperimento(**risultato["config"]))
    json_path = os.path.join(
        config.RESULTS_DIR, f"{esperimento}__{slug}.json"
    )
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(risultato, handle, ensure_ascii=False, indent=2, default=str)

    row = {
        "esperimento": esperimento,
        "config": risultato["config"]["nome"],
        "chunker": risultato["config"]["chunker"],
        "retrieval": risultato["config"]["retrieval"],
        "top_k": risultato["config"]["top_k"],
        "reranker": risultato["config"]["reranker"],
        "query_transform": risultato["config"]["query_transform"],
        "prompting": risultato["config"]["prompting"],
        "num_campioni": risultato["num_campioni"],
    }
    row.update({f"retrieval_{k}": v for k, v in risultato["retrieval"].items()})
    row.update({f"ragas_{k}": v for k, v in risultato["ragas"].items()})
    row.update({f"perf_{k}": v for k, v in risultato["performance"].items()})

    import pandas as pd

    csv_path = os.path.join(config.RESULTS_DIR, f"{esperimento}.csv")
    df = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df = pd.concat([pd.read_csv(csv_path), df], ignore_index=True)
    df.to_csv(csv_path, index=False)
