"""Per-task RAG execution: query processing, retrieval, reranking and generation."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Mapping, Optional

from llama_index.core import QueryBundle, get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

import ragbench.config as config
from ragbench.storage.artifacts import Artefatti, chiave, firma_corpus
from ragbench.storage.cache import BM25Cache
from ragbench.framework import (
    IndiceRAG,
    Settings,
    costruisci_postprocessors,
    costruisci_prompt,
    costruisci_query_transform,
    costruisci_retriever,
    get_llm,
)
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from ragbench.evaluation.metrics import (
    calcola_metriche_query_processing,
    calcola_metriche_reranking,
)
from ragbench.pipeline.context import seleziona_con_budget_contesto
from ragbench.pipeline.evidence import diagnostiche_evidenza
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline
from ragbench.retrieval import RetrievedChunk, normalizza_risultati


class PipelineRAG:
    def __init__(
        self,
        indice: IndiceRAG,
        cfg: ConfigEsperimento,
        samples: Optional[List[Any]] = None,
        stage_inputs: Optional[Mapping[int, Mapping[str, Any]]] = None,
        dataset_config: Optional[str] = None,
        scrivi_artefatti: bool = True,
        esperimento: str = "",
    ):
        self.indice = indice
        self.cfg = cfg
        self.samples = samples or []
        self._stage_inputs = {}
        for question_id, values in (stage_inputs or {}).items():
            index = int(question_id)
            if not 0 <= index < len(self.samples):
                raise ValueError(
                    f"Stage input question_id {index} is outside the sample list."
                )
            if not isinstance(values, Mapping):
                raise TypeError(
                    f"Stage input for question_id {index} must be a mapping."
                )
            self._stage_inputs[index] = dict(values)
        self.dataset_config = dataset_config or config.RAGBENCH_CONFIG
        self.esperimento = esperimento
        self._bm25 = BM25Cache()
        self._retrievers: Dict[Any, Any] = {}
        self._nodi_per_domanda: Dict[int, List[Any]] = {}
        for node in self.indice.nodes:
            qid = int(node.metadata.get("question_id", -1))
            self._nodi_per_domanda.setdefault(qid, []).append(node)
        # Mappa chunk_id -> nodo, per ricostruire i risultati intermedi salvati.
        self._nodi_per_chunk: Dict[str, Any] = {}
        for node in self.indice.nodes:
            chunk_id = str((node.metadata or {}).get("chunk_id") or "")
            if chunk_id:
                self._nodi_per_chunk[chunk_id] = node
        self._sample_ids = {
            idx: str(sample.sample_id) for idx, sample in enumerate(self.samples)
        }
        self._task_ids = {
            idx: str(getattr(sample, "task_id", "") or "")
            for idx, sample in enumerate(self.samples)
        }
        self._artifact_ids = {
            idx: self._task_ids[idx] or self._sample_ids[idx]
            for idx in self._sample_ids
        }
        self._alignments: Dict[int, Any] = dict(
            getattr(indice, "alignments", None) or {}
        )
        self._indici_temporanei: Dict[int, Any] = {}
        self._engine = getattr(indice, "alignment_engine", None) or (
            GroundTruthAlignmentEngine(self.samples) if self.samples else None
        )
        self.postprocessors = costruisci_postprocessors(
            cfg.reranker,
            top_n=cfg.rerank_top_n,
            get_llm=get_llm if cfg.reranker == "llm" else None,
            model=cfg.reranker_model,
        )
        self.query_transform = costruisci_query_transform(
            cfg.query_transform, get_llm, **cfg.query_processing_kwargs
        )
        self.prompt = costruisci_prompt(cfg.prompting, **cfg.prompting_kwargs)
        if cfg.retrieval_only:
            self.synthesizer = None
        else:
            Settings.llm = get_llm()
            self.synthesizer = get_response_synthesizer(
                llm=Settings.llm,
                text_qa_template=self.prompt,
                response_mode=ResponseMode.COMPACT,
            )

        self._artefatti = Artefatti(scrivi=scrivi_artefatti)
        self._chiavi = self._chiavi_livelli()
        self._righe = {
            livello: self._artefatti.carica(livello, chiave)
            for livello, chiave in self._chiavi.items()
        }

    # ---------- artefatti ----------

    def _chiavi_livelli(self) -> Dict[str, str]:
        """Chiavi stabili dei tre livelli, sensibili solo agli ingredienti."""
        corpus = firma_corpus(
            dataset=config.RAGBENCH_DATASET_ID,
            revision=config.RAGBENCH_REVISION,
            subset=self.dataset_config,
            split=config.RAGBENCH_SPLIT,
            sample_ids=[self._artifact_ids[idx] for idx in sorted(self._artifact_ids)],
            chunker=self.cfg.chunker,
            chunker_kwargs=self.cfg.chunker_kwargs,
            embed_model=config.EMBED_MODEL,
        )
        retrieval = chiave(
            "retrieval",
            {
                "corpus": corpus,
                "retrieval": self.cfg.retrieval,
                "similarity": self.cfg.retrieval_similarity,
                "fusion": self.cfg.hybrid_fusion,
                "dense_weight": self.cfg.dense_weight,
                "weighted_fusion_method": self.cfg.weighted_fusion_method,
                "pool": self.cfg.pool_size,
                "sparse_top_k": self.cfg.sparse_top_k,
                "mode": self.cfg.retrieval_mode,
                "query_transform": self.cfg.query_transform,
                "llm": config.LLM_MODEL,
                "embed_model": config.EMBED_MODEL,
                "stage_inputs": self._stage_inputs,
            },
        )
        reranking = chiave(
            "reranking",
            {
                "retrieval": retrieval,
                "reranker": self.cfg.reranker,
                "reranker_model": self.cfg.reranker_model,
                "reranker_scoring_method": self.cfg.reranker_scoring_method,
                "rerank_top_n": self.cfg.rerank_top_n,
                "top_k": self.cfg.top_k,
            },
        )
        generazione = chiave(
            "generazione",
            {
                "reranking": reranking,
                "prompting": self.cfg.prompting,
                "retrieval_only": self.cfg.retrieval_only,
                "llm": config.LLM_MODEL,
                "context_window": config.LLM_CONTEXT_WINDOW,
                "context_budget_tokens": self.cfg.context_budget_tokens,
            },
        )
        result = {
            "retrieval": retrieval,
            "reranking": reranking,
            "generazione": generazione,
        }
        info = {
            "subset": self.dataset_config,
            "split": config.RAGBENCH_SPLIT,
            "esperimento": self.esperimento,
            "config": self.cfg.nome,
            "samples": len(self.samples),
            "retrieval": self.cfg.retrieval,
            "pool": self.cfg.pool_size,
            "reranker": self.cfg.reranker,
            "query_transform": self.cfg.query_transform,
            "query_processing_kwargs": self.cfg.query_processing_kwargs,
            "prompting": self.cfg.prompting,
            "prompting_kwargs": self.cfg.prompting_kwargs,
        }
        for livello, valore in result.items():
            self._artefatti.scrivi_meta(livello, valore, **info)
        return result

    def _riga(self, livello: str, sample_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """Riga salvata del livello per un campione, se disponibile."""
        if not sample_id:
            return None
        righe = getattr(self, "_righe", None) or {}
        return (righe.get(livello) or {}).get(sample_id)

    def _salva(self, livello: str, riga: Dict[str, Any]) -> None:
        self._artefatti.aggiungi(livello, self._chiavi[livello], riga)

    def _registra(
        self,
        livello: str,
        sample_id: Optional[str],
        question_id: Optional[int],
        contenuto: Dict[str, Any],
    ) -> None:
        """Salva la riga del livello e la tiene in memoria per i riusi successivi."""
        righe = getattr(self, "_righe", None)
        if not sample_id or righe is None:
            return
        riga = {
            "sample_id": getattr(self, "_sample_ids", {}).get(question_id, sample_id),
            "task_id": getattr(self, "_task_ids", {}).get(question_id) or sample_id,
            "question_id": question_id,
            **contenuto,
        }
        self._salva(livello, riga)
        righe[livello][sample_id] = riga

    @staticmethod
    def _righe_da_nodi(nodi: List[Any]) -> List[Dict[str, Any]]:
        """Forma serializzabile di un elenco di ``NodeWithScore``."""
        righe: List[Dict[str, Any]] = []
        for nodo in nodi:
            node = getattr(nodo, "node", nodo)
            metadata = getattr(node, "metadata", None) or {}
            chunk_id = str(metadata.get("chunk_id") or getattr(node, "node_id", ""))
            righe.append({"chunk_id": chunk_id, "score": getattr(nodo, "score", None)})
        return righe

    def _nodi_da_righe(self, righe: List[Dict[str, Any]]) -> Optional[List[Any]]:
        """Ricostruisce i nodi salvati; None se un chunk non esiste più."""
        if not righe:
            return []
        nodi = []
        for voce in righe:
            nodo = self._nodi_per_chunk.get(str(voce.get("chunk_id")))
            if nodo is None:
                return None
            nodi.append(NodeWithScore(node=nodo, score=voce.get("score")))
        return nodi

    def _nodi_da_stage_records(self, records: List[Dict[str, Any]]) -> List[Any]:
        """Resolve persisted chunk IDs against the current saved-chunk index."""
        nodes = []
        for record in records:
            chunk_id = str(record.get("chunk_id") or "")
            node = self._nodi_per_chunk.get(chunk_id)
            if node is None:
                raise ValueError(
                    f"Stage artifact references unknown chunk_id {chunk_id!r}."
                )
            nodes.append(NodeWithScore(node=node, score=record.get("score")))
        return nodes

    # ---------- retrieval ----------

    def _filtri(self, question_id: int):
        return MetadataFilters(
            filters=[ExactMatchFilter(key="question_id", value=question_id)]
        )

    def _nodi_domanda(self, question_id: int) -> List[Any]:
        return self._nodi_per_domanda.get(question_id, [])

    def _verifica_isolamento_task(self, nodes: List[Any], question_id: int) -> None:
        """Fail closed if any candidate/result belongs to another task."""
        expected_task = getattr(self, "_task_ids", {}).get(question_id)
        for node_with_score in nodes:
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            actual_question = metadata.get("question_id")
            if actual_question is None or int(actual_question) != question_id:
                raise RuntimeError(
                    "Retrieval contamination: candidate has question_id="
                    f"{actual_question}, expected={question_id}"
                )
            actual_task = metadata.get("task_id")
            if expected_task and str(actual_task or "") != expected_task:
                raise RuntimeError(
                    "Retrieval contamination: candidate task_id does not match "
                    f"the active task ({expected_task}); got {actual_task!r}."
                )

    def _retriever_per_domanda(self, question_id: int):
        chiave = (
            self.cfg.retrieval,
            question_id,
            self.cfg.pool_size,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if chiave in self._retrievers:
            return self._retrievers[chiave]

        retriever = costruisci_retriever(
            self.indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=self._filtri(question_id),
            fusion=self.cfg.hybrid_fusion,
            dense_weight=self.cfg.dense_weight,
            weighted_fusion_method=self.cfg.weighted_fusion_method,
        )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever_per_question(self, question_id: int):
        """Indice temporaneo con solo i nodi della domanda.

        La collezione viene creata, interrogata e cancellata per ogni domanda:
        nessun punto di altre domande esiste nel corpus al momento della query.
        """
        from ragbench.framework import costruisci_indice_da_nodi

        nodi = self._nodi_domanda(question_id)
        if not nodi:
            raise ValueError(f"Nessun nodo per la domanda {question_id}")
        indice = costruisci_indice_da_nodi(
            nodi,
            alignment_engine=self._engine,
            alignments={question_id: self._alignments.get(question_id)},
            vector_similarity=self.cfg.retrieval_similarity,
        )
        self._indici_temporanei[question_id] = indice
        return costruisci_retriever(
            indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=None,
            fusion=self.cfg.hybrid_fusion,
            dense_weight=self.cfg.dense_weight,
            weighted_fusion_method=self.cfg.weighted_fusion_method,
        )

    def _chiudi_indice_temporaneo(self, question_id: int) -> None:
        indice = self._indici_temporanei.pop(question_id, None)
        if indice is not None:
            indice.chiudi()

    def _retriever_globale(self):
        chiave = (
            "global",
            self.cfg.retrieval,
            self.cfg.pool_size,
            self.cfg.hybrid_fusion,
            self.cfg.dense_weight,
            self.cfg.weighted_fusion_method,
        )
        if chiave in self._retrievers:
            return self._retrievers[chiave]

        retriever = costruisci_retriever(
            self.indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=None,
            fusion=self.cfg.hybrid_fusion,
            dense_weight=self.cfg.dense_weight,
            weighted_fusion_method=self.cfg.weighted_fusion_method,
        )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever(self, question_id: Optional[int]):
        if question_id is None:
            return self._retriever_globale()
        if self.cfg.retrieval_mode == "controlled":
            return self._retriever_per_domanda(question_id)
        if self.cfg.retrieval_mode == "per_question":
            return self._retriever_per_question(question_id)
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
        original_bundle = QueryBundle(query_str=question)
        qid = int(question_id) if question_id is not None else None
        stage_inputs = getattr(self, "_stage_inputs", {})
        stage_input = stage_inputs.get(qid, {}) if qid is not None else {}
        # Decomposition changes retrieval, so it cannot reuse a saved candidate pool.
        if self.cfg.query_transform == "decomposition" and "candidate_ids" in stage_input:
            stage_input = {}
        stage_query = stage_input.get("transformed_query")
        sid = getattr(self, "_artifact_ids", {}).get(qid) if qid is not None else None
        timings: Dict[str, Optional[float]] = {}
        retrieval_cache_hit = False
        reranking_cache_hit = False
        generation_cache_hit: Optional[bool] = None

        # Livello generazione: risposta già calcolata per questa configurazione.
        riga_gen = self._riga("generazione", sid)
        if riga_gen is not None and not stage_input:
            nodi = self._nodi_da_righe(riga_gen.get("selected") or [])
            if nodi is not None:
                if qid is not None and self.cfg.retrieval_mode in (
                    "controlled",
                    "per_question",
                ):
                    self._verifica_isolamento_task(nodi, qid)
                riga_retr_cached = self._riga("retrieval", sid)
                candidati_cached = (
                    self._nodi_da_righe(riga_retr_cached.get("candidates") or [])
                    if riga_retr_cached is not None
                    else None
                )
                candidate_ids_cached = (
                    [
                        str(
                            (getattr(x, "node", x).metadata or {}).get("chunk_id") or ""
                        )
                        for x in candidati_cached
                    ]
                    if candidati_cached is not None
                    else None
                )
                retrieval_cache_hit = candidati_cached is not None
                reranking_cache_hit = True
                generation_cache_hit = None if self.cfg.retrieval_only else True
                rerank_cached = (
                    calcola_metriche_reranking(
                        candidate_ids_cached,
                        [
                            str(
                                (getattr(x, "node", x).metadata or {}).get("chunk_id")
                                or ""
                            )
                            for x in self._nodi_da_righe(
                                riga_gen.get("pre_budget_selected")
                                or riga_gen.get("selected")
                                or []
                            )
                            or []
                        ],
                        k=self.cfg.k_effettivo,
                    )
                    if candidate_ids_cached is not None
                    else None
                )
                pre_budget_nodes = self._nodi_da_righe(
                    riga_gen.get("pre_budget_selected")
                    or riga_gen.get("selected")
                    or []
                )
                query_cached = (
                    calcola_metriche_query_processing(
                        question,
                        riga_retr_cached.get("query_str") or question,
                        riga_retr_cached.get("subquestions") or [],
                        riga_retr_cached.get("subquery_result_ids") or [],
                    )
                    if riga_retr_cached is not None
                    else None
                )
                timings.update(
                    {
                        "query_processing_s": None,
                        "retrieval_s": None,
                        "rerank_s": None,
                        "generation_s": None,
                    }
                )
                return EsitoPipeline(
                    retrieved=normalizza_risultati(nodi),
                    answer=riga_gen.get("answer", ""),
                    transformed_query=riga_gen.get("transformed_query", question),
                    timings=timings,
                    subquestions=riga_gen.get("subquestions"),
                    cache_hit=True,
                    context_budget=riga_gen.get("context_budget"),
                    candidate_ids=candidate_ids_cached,
                    query_processing_metrics=query_cached,
                    reranking_metrics=rerank_cached,
                    pre_budget_retrieved=(
                        normalizza_risultati(pre_budget_nodes)
                        if pre_budget_nodes is not None
                        else None
                    ),
                    retrieval_cache_hit=retrieval_cache_hit,
                    reranking_cache_hit=reranking_cache_hit,
                    generation_cache_hit=generation_cache_hit,
                )

        # Livello retrieval: pool di candidati già calcolato per la stessa query.
        riga_retr = self._riga("retrieval", sid)
        candidati = None
        transformed_query = str(stage_query or question)
        subquestions = stage_input.get("subquestions")
        subquery_result_ids: List[List[str]] = []
        riuso = False
        if "candidate_ids" in stage_input:
            candidati = self._nodi_da_stage_records(stage_input["candidate_ids"])
            timings.update({"query_processing_s": None, "retrieval_s": None})
            retrieval_cache_hit = True
            riuso = True
        elif riga_retr is not None and not stage_input:
            candidati = self._nodi_da_righe(riga_retr.get("candidates") or [])
            if candidati is not None:
                transformed_query = riga_retr.get("query_str") or question
                subquestions = riga_retr.get("subquestions")
                subquery_result_ids = riga_retr.get("subquery_result_ids") or []
                timings.update({"query_processing_s": None, "retrieval_s": None})
                riuso = True
                retrieval_cache_hit = True
            else:
                riga_retr = None

        if candidati is None:
            if stage_query is not None:
                retrieval_bundle = QueryBundle(query_str=str(stage_query))
                timings["query_processing_s"] = None
            else:
                retrieval_bundle = original_bundle
                t0 = time.perf_counter()
                if self.query_transform is not None:
                    retrieval_bundle = self.query_transform.run(original_bundle)
                    subquestions = getattr(
                        self.query_transform, "last_subquestions", None
                    )
                timings["query_processing_s"] = time.perf_counter() - t0
            transformed_query = retrieval_bundle.query_str

            retriever = self._retriever(question_id)
            t0 = time.perf_counter()
            try:
                if subquestions and len(subquestions) > 1:
                    candidati, subquery_result_ids = _retrieve_rrf(
                        retriever,
                        subquestions,
                        self.cfg.pool_size,
                        return_diagnostics=True,
                    )
                else:
                    candidati = retriever.retrieve(retrieval_bundle)
            finally:
                if self.cfg.retrieval_mode == "per_question":
                    self._chiudi_indice_temporaneo(question_id)
            timings["retrieval_s"] = time.perf_counter() - t0
            # Pool identico per baseline e reranker.
            candidati = list(candidati)[: self.cfg.pool_size]
        if qid is not None and self.cfg.retrieval_mode in (
            "controlled",
            "per_question",
        ):
            self._verifica_isolamento_task(candidati, qid)
        self._registra(
            "retrieval",
            sid,
            qid,
            {
                "query_str": transformed_query,
                "subquestions": subquestions,
                "subquery_result_ids": subquery_result_ids,
                "candidates": self._righe_da_nodi(candidati),
            },
        )

        # Livello reranking: selezione già calcolata per questo pool/reranker.
        riga_rer = self._riga("reranking", sid)
        if "selected_ids" in stage_input:
            selezionati = self._nodi_da_stage_records(stage_input["selected_ids"])
        elif riga_rer is not None and not stage_input:
            selezionati = self._nodi_da_righe(riga_rer.get("selected") or [])
        else:
            selezionati = None
        if selezionati is None:
            t0 = time.perf_counter()
            if self.postprocessors:
                selezionati = list(candidati)
                for postprocessor in self.postprocessors:
                    selezionati = postprocessor.postprocess_nodes(
                        selezionati, query_bundle=original_bundle
                    )
                selezionati = list(selezionati)[: self.cfg.rerank_top_n]
            else:
                # Baseline: primi top_k dello stesso pool, senza reranking.
                selezionati = list(candidati)[: self.cfg.top_k]
            timings["rerank_s"] = (
                time.perf_counter() - t0 if self.postprocessors else 0.0
            )
            self._registra(
                "reranking",
                sid,
                qid,
                {
                    "selected": self._righe_da_nodi(selezionati),
                    "candidate_ids": [
                        str(
                            (getattr(item, "node", item).metadata or {}).get("chunk_id")
                            or ""
                        )
                        for item in candidati
                    ],
                },
            )
        else:
            timings["rerank_s"] = None
            riuso = True
            reranking_cache_hit = True

        if qid is not None and self.cfg.retrieval_mode in (
            "controlled",
            "per_question",
        ):
            self._verifica_isolamento_task(selezionati, qid)

        candidate_ids = [
            str((getattr(item, "node", item).metadata or {}).get("chunk_id") or "")
            for item in candidati
        ]
        reranked_ids = [
            str((getattr(item, "node", item).metadata or {}).get("chunk_id") or "")
            for item in selezionati
        ]
        if len(set(reranked_ids) - set(candidate_ids)):
            raise RuntimeError("Reranker ha introdotto chunk fuori dal candidate pool.")
        reranking_metrics = calcola_metriche_reranking(
            candidate_ids, reranked_ids, k=self.cfg.k_effettivo
        )
        query_processing_metrics = calcola_metriche_query_processing(
            question, transformed_query, subquestions, subquery_result_ids
        )
        pre_budget_nodi = list(selezionati)
        selezionati, context_budget_report = seleziona_con_budget_contesto(
            selezionati, self.cfg.context_budget_tokens
        )
        if qid is not None and self.cfg.retrieval_mode in (
            "controlled",
            "per_question",
        ):
            self._verifica_isolamento_task(selezionati, qid)

        if self.cfg.retrieval_only or self.synthesizer is None:
            answer = ""
            timings["generation_s"] = 0.0
            generation_cache_hit = None
        else:
            t0 = time.perf_counter()
            response = self.synthesizer.synthesize(original_bundle, nodes=selezionati)
            timings["generation_s"] = time.perf_counter() - t0
            answer = str(response)
            generation_cache_hit = False
        self._registra(
            "generazione",
            sid,
            qid,
            {
                "answer": answer,
                "transformed_query": transformed_query,
                "subquestions": subquestions,
                "selected": self._righe_da_nodi(selezionati),
                "pre_budget_selected": self._righe_da_nodi(pre_budget_nodi),
                "context_budget": context_budget_report,
            },
        )
        return EsitoPipeline(
            retrieved=normalizza_risultati(selezionati),
            answer=answer,
            transformed_query=transformed_query,
            timings=timings,
            subquestions=subquestions,
            cache_hit=riuso,
            context_budget=context_budget_report,
            candidate_ids=candidate_ids,
            query_processing_metrics=query_processing_metrics,
            reranking_metrics=reranking_metrics,
            pre_budget_retrieved=normalizza_risultati(pre_budget_nodi),
            retrieval_cache_hit=retrieval_cache_hit,
            reranking_cache_hit=reranking_cache_hit,
            generation_cache_hit=generation_cache_hit,
        )


def _retrieve_rrf(
    retriever,
    subquestions: List[str],
    limit: int,
    k_rrf: int = 60,
    *,
    return_diagnostics: bool = False,
):
    """Retrieve for each subquery and fuse with RRF, preserving provenance."""
    scores: Dict[str, float] = {}
    nodes_by_id: Dict[str, Any] = {}
    per_subquery_ids: List[List[str]] = []
    for subquery_index, subquery in enumerate(subquestions):
        results = retriever.retrieve(QueryBundle(query_str=subquery))
        ids = []
        for rank, node_with_score in enumerate(results, 1):
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            key = str(metadata.get("chunk_id") or getattr(node, "node_id", id(node)))
            ids.append(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
            if key not in nodes_by_id:
                nodes_by_id[key] = node_with_score
        per_subquery_ids.append(list(dict.fromkeys(ids)))

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    output = []
    for key, rrf_score in ordered[:limit]:
        node_with_score = nodes_by_id[key]
        if hasattr(node_with_score, "score"):
            node_with_score.score = rrf_score
        output.append(node_with_score)
    if return_diagnostics:
        diagnostics = {
            "subquery_result_ids": per_subquery_ids,
            "unique_candidate_count": len(scores),
            "duplicate_result_occurrences": sum(map(len, per_subquery_ids))
            - len(scores),
            "fusion": "reciprocal_rank_fusion",
            "rrf_constant": k_rrf,
        }
        return output, per_subquery_ids
    return output
