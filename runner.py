"""Runner delle pipeline RAG e valutazione di un esperimento."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from llama_index.core import QueryBundle, get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

import config
from cache import BM25Cache
from framework_base import (
    IndiceRAG,
    Settings,
    costruisci_postprocessors,
    costruisci_prompt,
    costruisci_query_transform,
    costruisci_retriever,
    get_llm,
)
from ground_truth import GroundTruthAlignmentEngine
from metrics import (
    PerformanceProfiler,
    aggrega_metriche,
    calcola_metriche_ragas,
    valuta_retrieval_campione,
)
from retrieval import RetrievedChunk, normalizza_risultati
from runs import RunStore


@dataclass
class ConfigEsperimento:
    nome: str
    chunker: str = "recursive"
    chunker_kwargs: Dict[str, Any] = field(default_factory=dict)
    retrieval: str = "hybrid"
    top_k: int = 5
    candidate_k: Optional[int] = None
    sparse_top_k: Optional[int] = None
    reranker: Optional[str] = None
    rerank_top_n: int = 3
    query_transform: Optional[str] = None
    prompting: str = "zero_shot"
    retrieval_mode: str = "controlled"
    retrieval_only: bool = False

    @property
    def k_effettivo(self) -> int:
        if self.reranker not in (None, "none", "baseline"):
            return self.rerank_top_n
        return self.top_k

    @property
    def pool_size(self) -> int:
        """Dimensione del candidate pool prima del reranking."""
        return self.candidate_k or max(self.top_k, self.rerank_top_n)


@dataclass
class EsitoPipeline:
    retrieved: List[RetrievedChunk]
    answer: str
    transformed_query: str
    timings: Dict[str, Optional[float]] = field(default_factory=dict)
    subquestions: Optional[List[str]] = None


class PipelineRAG:
    def __init__(
        self,
        indice: IndiceRAG,
        cfg: ConfigEsperimento,
        samples: Optional[List[Any]] = None,
        retrieval_cache: Optional[Dict[Any, Any]] = None,
    ):
        self.indice = indice
        self.cfg = cfg
        self.samples = samples or []
        self._bm25 = BM25Cache()
        self._retrievers: Dict[Any, Any] = {}
        self._retrieval_cache = retrieval_cache
        self._nodi_per_domanda: Dict[int, List[Any]] = {}
        for node in self.indice.nodes:
            qid = int(node.metadata.get("question_id", -1))
            self._nodi_per_domanda.setdefault(qid, []).append(node)
        self._alignments: Dict[int, Any] = dict(
            getattr(indice, "alignments", None) or {}
        )
        self._engine = getattr(indice, "alignment_engine", None) or (
            GroundTruthAlignmentEngine(self.samples) if self.samples else None
        )
        self.postprocessors = costruisci_postprocessors(
            cfg.reranker, top_n=cfg.rerank_top_n
        )
        self.query_transform = costruisci_query_transform(cfg.query_transform)
        self.prompt = costruisci_prompt(cfg.prompting)
        if cfg.retrieval_only:
            self.synthesizer = None
        else:
            Settings.llm = get_llm()
            self.synthesizer = get_response_synthesizer(
                llm=Settings.llm,
                text_qa_template=self.prompt,
                response_mode=ResponseMode.COMPACT,
            )

    # ---------- retrieval ----------

    def _filtri(self, question_id: int):
        return MetadataFilters(
            filters=[ExactMatchFilter(key="question_id", value=question_id)]
        )

    def _nodi_domanda(self, question_id: int) -> List[Any]:
        return self._nodi_per_domanda.get(int(question_id), [])

    def _retriever_per_domanda(self, question_id: int):
        chiave = (self.cfg.retrieval, int(question_id), self.cfg.pool_size)
        if chiave in self._retrievers:
            return self._retrievers[chiave]

        if self.cfg.retrieval == "sparse":
            nodi = self._nodi_domanda(question_id)
            chiave_bm25 = (int(question_id), self.cfg.pool_size)
            retriever = self._bm25.get(chiave_bm25, nodi)
            if retriever is None:
                retriever = BM25Retriever.from_defaults(
                    nodes=nodi,
                    similarity_top_k=self.cfg.pool_size,
                )
                self._bm25.put(chiave_bm25, nodi, retriever)
        else:
            retriever = costruisci_retriever(
                self.indice,
                strategy=self.cfg.retrieval,
                top_k=self.cfg.pool_size,
                sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
                filters=self._filtri(question_id),
            )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever_globale(self):
        chiave = ("global", self.cfg.retrieval, self.cfg.pool_size)
        if chiave in self._retrievers:
            return self._retrievers[chiave]
        if self.cfg.retrieval == "sparse":
            chiave_bm25 = ("global", self.cfg.pool_size)
            retriever = self._bm25.get(chiave_bm25, self.indice.nodes)
            if retriever is None:
                retriever = BM25Retriever.from_defaults(
                    nodes=self.indice.nodes,
                    similarity_top_k=self.cfg.pool_size,
                )
                self._bm25.put(chiave_bm25, self.indice.nodes, retriever)
        else:
            retriever = costruisci_retriever(
                self.indice,
                strategy=self.cfg.retrieval,
                top_k=self.cfg.pool_size,
                sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
                filters=None,
            )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever(self, question_id: Optional[int]):
        if question_id is None:
            return self._retriever_globale()
        if self.cfg.retrieval_mode == "controlled":
            return self._retriever_per_domanda(question_id)
        if self.cfg.retrieval_mode == "global":
            return self._retriever_globale()
        raise ValueError(f"retrieval_mode sconosciuto: {self.cfg.retrieval_mode}")

    # ---------- alignment ----------

    def alignment_for(self, question_id: int):
        if self._engine is None:
            raise ValueError("PipelineRAG richiede samples per l'allineamento")
        if question_id not in self._alignments:
            self._alignments[question_id] = self._engine.align_index(
                question_id, self._nodi_domanda(question_id)
            )
        return self._alignments[question_id]

    # ---------- esecuzione ----------

    def esegui(self, question: str, question_id: Optional[int] = None) -> EsitoPipeline:
        timings: Dict[str, Optional[float]] = {}
        subquestions = None
        query_bundle = QueryBundle(query_str=question)

        cache_key = None
        if self._retrieval_cache is not None and question_id is not None:
            import json

            cache_key = (
                int(question_id),
                question,
                self.cfg.chunker,
                json.dumps(self.cfg.chunker_kwargs or {}, sort_keys=True, default=str),
                self.cfg.retrieval,
                self.cfg.top_k,
                self.cfg.pool_size,
                self.cfg.sparse_top_k,
                self.cfg.reranker,
                self.cfg.rerank_top_n,
                self.cfg.query_transform,
                self.cfg.retrieval_mode,
            )

        cached = self._retrieval_cache.get(cache_key) if cache_key is not None else None
        if cached is not None:
            selezionati, transformed_query, subquestions, cached_timings = cached
            timings.update(cached_timings)
            query_bundle = QueryBundle(query_str=transformed_query)
        else:
            t0 = time.perf_counter()
            if self.query_transform is not None:
                query_bundle = self.query_transform.run(query_bundle)
                subquestions = getattr(self.query_transform, "last_subquestions", None)
            timings["query_processing_s"] = time.perf_counter() - t0
            transformed_query = query_bundle.query_str

            retriever = self._retriever(question_id)
            t0 = time.perf_counter()
            if subquestions and len(subquestions) > 1:
                candidati = _retrieve_rrf(retriever, subquestions, self.cfg.pool_size)
            else:
                candidati = retriever.retrieve(query_bundle)
            timings["retrieval_s"] = time.perf_counter() - t0
            # Pool identico per baseline e reranker.
            candidati = list(candidati)[: self.cfg.pool_size]

            t0 = time.perf_counter()
            if self.postprocessors:
                selezionati = list(candidati)
                for postprocessor in self.postprocessors:
                    selezionati = postprocessor.postprocess_nodes(
                        selezionati, query_bundle=query_bundle
                    )
                selezionati = list(selezionati)[: self.cfg.rerank_top_n]
            else:
                # Baseline: primi top_k dello stesso pool, senza reranking.
                selezionati = list(candidati)[: self.cfg.top_k]
            timings["rerank_s"] = (
                time.perf_counter() - t0 if self.postprocessors else 0.0
            )
            if cache_key is not None and self._retrieval_cache is not None:
                self._retrieval_cache[cache_key] = (
                    selezionati,
                    transformed_query,
                    subquestions,
                    dict(timings),
                )

        if self.cfg.retrieval_only or self.synthesizer is None:
            answer = ""
            timings["generation_s"] = 0.0
        else:
            t0 = time.perf_counter()
            response = self.synthesizer.synthesize(query_bundle, nodes=selezionati)
            timings["generation_s"] = time.perf_counter() - t0
            answer = str(response)
        return EsitoPipeline(
            retrieved=normalizza_risultati(selezionati),
            answer=answer,
            transformed_query=transformed_query,
            timings=timings,
            subquestions=subquestions,
        )


def _retrieve_rrf(retriever, subquestions: List[str], limit: int, k_rrf: int = 60) -> List[Any]:
    """Esegue retrieval per ogni sotto-domanda e fonde i ranking con RRF."""
    scores: Dict[str, float] = {}
    nodi_by_id: Dict[str, Any] = {}
    for sq in subquestions:
        risultati = retriever.retrieve(QueryBundle(query_str=sq))
        for rank, node_with_score in enumerate(risultati, 1):
            nodo = getattr(node_with_score, "node", node_with_score)
            meta = getattr(nodo, "metadata", {}) or {}
            key = str(meta.get("chunk_id") or getattr(nodo, "node_id", id(nodo)))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
            if key not in nodi_by_id:
                nodi_by_id[key] = node_with_score
    ordinati = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    out = []
    for key, rrf_score in ordinati[:limit]:
        nws = nodi_by_id[key]
        if hasattr(nws, "score"):
            nws.score = rrf_score
        out.append(nws)
    return out


def config_dict_run(
    cfg: ConfigEsperimento,
    dataset: Optional[str] = None,
    dataset_subset: Optional[str] = None,
    split: Optional[str] = None,
    num_samples: Optional[int] = None,
    sampling_seed: Optional[int] = None,
    embedding_model: Optional[str] = None,
    llm: Optional[str] = None,
) -> Dict[str, Any]:
    """Dizionario canonico per l'hashing e il manifest della run."""
    return {
        "esperimento": asdict(cfg),
        "k_effettivo": cfg.k_effettivo,
        "dataset": dataset if dataset is not None else config.RAGBENCH_DATASET_ID,
        "dataset_subset": (
            dataset_subset if dataset_subset is not None else config.RAGBENCH_CONFIG
        ),
        "split": split if split is not None else config.RAGBENCH_SPLIT,
        "num_samples": num_samples if num_samples is not None else config.NUM_SAMPLES,
        "sampling_seed": (
            sampling_seed if sampling_seed is not None else config.RANDOM_SEED
        ),
        "embedding_model": (
            embedding_model if embedding_model is not None else config.EMBED_MODEL
        ),
        "llm": llm if llm is not None else config.LLM_MODEL,
    }


def _stampa_riepilogo(risultato: Dict[str, Any]) -> None:
    print(f"\n== {risultato['config']['nome']} (K={risultato['k_effettivo']}) ==")
    for livello in ("chunk", "sentence"):
        blocco = risultato["retrieval"][livello]
        print(
            f"  {livello}: valutabili={blocco['n_valutabili']} "
            f"non_valutabili={blocco['n_non_valutabili']}"
        )
        for nome, stat in blocco["metriche"].items():
            media = stat.get("mean")
            print(f"    {nome}: {'n/a' if media is None else f'{media:.4f}'}")
    for nome, valore in risultato.get("ragas", {}).items():
        print(f"  ragas {nome}: {'n/a' if valore is None else f'{valore:.4f}'}")


def valuta_su_dataset(
    pipeline: PipelineRAG,
    samples: List[Any],
    esperimento: str,
    salva: bool = True,
    esegui_ragas: Optional[bool] = None,
    run_id: Optional[str] = None,
    dataset_config: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = pipeline.cfg
    k = cfg.k_effettivo
    profiler = PerformanceProfiler()
    profiler.imposta("n_chunks", len(pipeline.indice.nodes))
    profiler.imposta("n_documents", len(samples))
    profiler.imposta(
        "index_size",
        len(pipeline.indice.nodes),
    )
    profiler.imposta("num_query_valutate", len(samples))

    dettagli: List[Dict[str, Any]] = []
    valutazioni: List[Dict[str, Any]] = []
    domande, risposte, contesti, riferimenti = [], [], [], []
    latenze: List[float] = []
    token_retrieved: List[int] = []

    for idx, sample in enumerate(samples):
        question = sample.question
        reference = sample.reference_answer
        alignment = pipeline.alignment_for(idx)

        t0 = time.perf_counter()
        esito = pipeline.esegui(question, question_id=idx)
        totale = time.perf_counter() - t0
        latenze.append(totale)
        profiler.registra("total", totale)
        for fase, secondi in esito.timings.items():
            if secondi is not None:
                profiler.registra(fase.removesuffix("_s"), secondi)

        retrieved_ids = [r.chunk_id for r in esito.retrieved]
        valutazione = valuta_retrieval_campione(retrieved_ids, alignment, k=k)
        valutazioni.append(valutazione)

        context_texts = [r.text for r in esito.retrieved]
        domande.append(question)
        risposte.append(esito.answer)
        contesti.append(context_texts)
        riferimenti.append(reference)
        try:
            from chunking import conta_token

            token_retrieved.append(sum(conta_token(t) for t in context_texts))
        except Exception:
            token_retrieved.append(0)

        dettagli.append(
            {
                "question_id": idx,
                "sample_id": getattr(sample, "sample_id", str(idx)),
                "question": question,
                "reference": reference,
                "answer": esito.answer,
                "transformed_query": esito.transformed_query,
                "subquestions": esito.subquestions,
                "retrieved_ids": retrieved_ids,
                "retrieved": [r.as_dict() for r in esito.retrieved],
                "gold_chunk_ids": alignment.gold_chunk_ids,
                "gold_sentence_ids": alignment.gold_sentence_ids,
                "gold_sentence_coverage": alignment.gold_sentence_coverage,
                "retrieval": valutazione,
                "timings": esito.timings,
                "total_latency_s": totale,
            }
        )
        print(f"  [{idx + 1}/{len(samples)}] {cfg.nome}")

    profiler.imposta(
        "retrieved_tokens_mean",
        (sum(token_retrieved) / len(token_retrieved)) if token_retrieved else None,
    )
    profiler.imposta("generated_tokens_mean", None)
    profiler.imposta("generated_tokens_reason", "ollama_usage_not_exposed")

    retrieval_aggregato = {
        "chunk": aggrega_metriche(valutazioni, "chunk"),
        "sentence": aggrega_metriche(valutazioni, "sentence"),
    }

    ragas_enabled = (
        False
        if cfg.retrieval_only
        else (config.RAGAS_ENABLED if esegui_ragas is None else esegui_ragas)
    )
    ragas_metrics: Dict[str, Optional[float]] = {}
    ragas_reason = None
    if ragas_enabled:
        print(f"  RAGAS su {len(domande)} campioni...")
        try:
            ragas_metrics = calcola_metriche_ragas(
                domande,
                risposte,
                contesti,
                riferimenti,
                batch_size=config.RAGAS_BATCH_SIZE,
            )
        except Exception as exc:  # RAGAS non deve far fallire il benchmark
            ragas_metrics = {}
            ragas_reason = f"ragas_error: {type(exc).__name__}: {exc}"
            print(f"  RAGAS non disponibile: {ragas_reason}")
    else:
        ragas_reason = "retrieval_only" if cfg.retrieval_only else "ragas_disabled"

    risultato = {
        "esperimento": esperimento,
        "config": asdict(cfg),
        "k_effettivo": k,
        "candidate_pool": cfg.pool_size,
        "retrieval_mode": cfg.retrieval_mode,
        "num_campioni": len(samples),
        "retrieval": retrieval_aggregato,
        "ragas": ragas_metrics,
        "ragas_reason": ragas_reason,
        "performance": profiler.riepilogo(),
        "dettagli": dettagli,
    }

    _stampa_riepilogo(risultato)

    if salva:
        store = RunStore()
        run_id = run_id or store.nuovo_run_id(esperimento)
        subset = dataset_config or config.RAGBENCH_CONFIG
        manifest = store.crea(
            experiment_name=esperimento,
            dataset=config.RAGBENCH_DATASET_ID,
            dataset_subset=subset,
            split=config.RAGBENCH_SPLIT,
            sampling_seed=config.RANDOM_SEED,
            num_samples=config.NUM_SAMPLES,
            embedding_model=config.EMBED_MODEL,
            llm=config.LLM_MODEL,
            chunker=cfg.chunker,
            retriever=cfg.retrieval,
            reranker=cfg.reranker,
            config_dict=config_dict_run(cfg, dataset_subset=subset),
            run_id=run_id,
        )
        risultato["run_id"] = run_id
        risultato["manifest"] = manifest.to_dict()
        store.salva_risultati(run_id, risultato, dettagli)
        store.salva_legacy(esperimento, risultato, run_id)
        print(f"  run salvata: {store.percorso(run_id)}")

    return risultato
