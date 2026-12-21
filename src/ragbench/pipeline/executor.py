"""Per-task RAG execution: query processing, retrieval, reranking and generation."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Mapping, Optional

from llama_index.core import QueryBundle, get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.schema import MetadataMode, NodeWithScore, TextNode
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever

import ragbench.config as config
from ragbench.storage.artifacts import Artefatti, StageArtifactAdapter, chiave, firma_corpus
from ragbench.pipeline.retrieval_runtime import RetrievalRuntime
from ragbench.framework import (
    IndiceRAG,
    Settings,
    costruisci_postprocessors,
    costruisci_prompt,
    costruisci_query_transform,
    costruisci_retriever,
    get_llm,
)
from ragbench.evaluation.validation import GroundTruthAlignmentEngine
from ragbench.evaluation.metrics import (
    calcola_metriche_query_processing,
    calcola_metriche_reranking,
)
from ragbench.pipeline.context import seleziona_con_budget_contesto
from ragbench.pipeline.evidence import diagnostiche_evidenza
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline
from ragbench.pipeline.prompt_capture import PromptCaptureHandler
from ragbench.retrieval import RetrievedChunk, normalizza_risultati


def _prompt_requires_numbered_context(prompt: Any) -> bool:
    template = getattr(prompt, "template", None)
    if not isinstance(template, str):
        getter = getattr(prompt, "get_template", None)
        if callable(getter):
            try:
                template = getter()
            except Exception:
                template = None
    return (
        isinstance(template, str)
        and "numbered context passages" in template.lower()
    )


def _numbered_context_nodes(nodes: List[Any]) -> List[Any]:
    """Number LLM-visible passage copies while leaving stored nodes untouched."""
    numbered: List[Any] = []
    for rank, item in enumerate(nodes, start=1):
        node = getattr(item, "node", item)
        content: Any = None
        if hasattr(node, "get_content"):
            try:
                content = node.get_content(metadata_mode=MetadataMode.LLM)
            except TypeError:
                try:
                    content = node.get_content()
                except Exception:
                    content = None
        if content is None:
            content = getattr(node, "text", str(node))
        text = f"[{rank}] {content}"
        try:
            numbered_node = node.model_copy(deep=True)
        except AttributeError:
            numbered_node = copy.deepcopy(node)
        if hasattr(numbered_node, "text"):
            numbered_node.text = text
        elif hasattr(numbered_node, "set_content"):
            numbered_node.set_content(text)
        else:
            metadata = dict(getattr(node, "metadata", {}) or {})
            numbered_node = TextNode(text=text, metadata=metadata)
            numbered_node.excluded_embed_metadata_keys = list(metadata)
            numbered_node.excluded_llm_metadata_keys = list(metadata)
        if hasattr(numbered_node, "excluded_llm_metadata_keys"):
            numbered_node.excluded_llm_metadata_keys = list(
                (getattr(numbered_node, "metadata", None) or {}).keys()
            )
        numbered.append(
            NodeWithScore(
                node=numbered_node,
                score=getattr(item, "score", None),
            )
        )
    return numbered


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
        shared_components: Optional[Mapping[str, Any]] = None,
        shared_retriever_cache: Optional[Dict[str, Any]] = None,
        disable_artifact_cache: bool = False,
    ):
        self.indice = indice
        self._disable_artifact_cache = bool(disable_artifact_cache)
        self._shared_retriever_cache = (
            shared_retriever_cache if shared_retriever_cache is not None else {}
        )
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
        self._engine = getattr(indice, "alignment_engine", None) or (
            GroundTruthAlignmentEngine(self.samples) if self.samples else None
        )

        self._retrieval_runtime = RetrievalRuntime(
            self.indice,
            self.cfg,
            nodes_by_question=self._nodi_per_domanda,
            task_ids=self._task_ids,
            alignments=self._alignments,
            alignment_engine=self._engine,
            shared_retriever_cache=self._shared_retriever_cache,
        )
        # Backward-compat aliases (internal state owned by runtime).
        self._retrievers = self._retrieval_runtime._retrievers
        self._indici_temporanei = self._retrieval_runtime._temp_indices
        components = (
            dict(shared_components)
            if shared_components is not None
            else self.build_shared_components(cfg)
        )
        self.postprocessors = components["postprocessors"]
        self.query_transform = components["query_transform"]
        self.prompt = components["prompt"]
        self.synthesizer = components["synthesizer"]
        self._prompt_capture_handler = components.get("prompt_capture_handler")


        self._artefatti = Artefatti(scrivi=(scrivi_artefatti and not self._disable_artifact_cache))
        self._artifact_adapter = StageArtifactAdapter(self._artefatti)
        if self._disable_artifact_cache:
            # Staged runs consume their explicit immutable stage inputs. Do not
            # reopen legacy per-question artifacts for every technique/task.
            self._chiavi = {}
            self._righe = {}
        else:
            self._chiavi = self._chiavi_livelli()
            self._righe = {
                livello: self._artifact_adapter.load_rows(livello, chiave)
                for livello, chiave in self._chiavi.items()
            }

    @staticmethod
    def build_shared_components(cfg: ConfigEsperimento) -> Dict[str, Any]:
        """Build model-backed technique components once for reuse across tasks."""
        postprocessors = costruisci_postprocessors(
            cfg.reranker,
            top_n=cfg.rerank_top_n,
            get_llm=get_llm if cfg.reranker == "llm" else None,
            model=cfg.reranker_model,
        )
        query_transform = costruisci_query_transform(
            cfg.query_transform, get_llm, **cfg.query_processing_kwargs
        )
        prompt = costruisci_prompt(cfg.prompting, **cfg.prompting_kwargs)
        prompt_capture_handler = None
        if cfg.retrieval_only:
            synthesizer = None
        else:
            Settings.llm = get_llm()
            prompt_capture_handler = PromptCaptureHandler()
            synthesizer = get_response_synthesizer(
                llm=Settings.llm,
                text_qa_template=prompt,
                response_mode=ResponseMode.COMPACT,
            )
        return {
            "postprocessors": postprocessors,
            "query_transform": query_transform,
            "prompt": prompt,
            "synthesizer": synthesizer,
            "prompt_capture_handler": prompt_capture_handler,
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
        query_processing = chiave(
            "query_processing",
            {
                "dataset": config.RAGBENCH_DATASET_ID,
                "revision": config.RAGBENCH_REVISION,
                "subset": self.dataset_config,
                "split": config.RAGBENCH_SPLIT,
                "samples": [self._artifact_ids[idx] for idx in sorted(self._artifact_ids)],
                "query_transform": self.cfg.query_transform,
                "query_processing_kwargs": self.cfg.query_processing_kwargs,
                "llm": (
                    config.LLM_MODEL
                    if self.cfg.query_transform not in (None, "none", "baseline")
                    else None
                ),
            },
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
            "query_processing": query_processing,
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
            self._artifact_adapter.write_meta(livello, valore, **info)
        return result

    def _riga(self, livello: str, sample_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """Riga salvata del livello per un campione, se disponibile."""
        if getattr(self, "_disable_artifact_cache", False) or not sample_id:
            return None
        righe = getattr(self, "_righe", None) or {}
        return (righe.get(livello) or {}).get(sample_id)

    def _cached_rows(self, level: str, sample_id: Optional[str], field: str) -> Optional[List[Any]]:
        """Decode a cached row field into nodes.

        Returns None when there is no row for the sample.
        Returns [] when the field is present but empty.
        Returns None when any referenced chunk cannot be resolved.
        """
        row = self._riga(level, sample_id)
        if row is None:
            return None
        return self._nodi_da_righe(row.get(field) or [])

    def _adapter(self) -> StageArtifactAdapter:
        adapter = getattr(self, "_artifact_adapter", None)
        if adapter is None:
            adapter = StageArtifactAdapter(self._artefatti)
            self._artifact_adapter = adapter
        return adapter

    def _salva(self, livello: str, riga: Dict[str, Any]) -> None:
        self._adapter().append(livello, self._chiavi[livello], riga)

    def _registra(
        self,
        livello: str,
        sample_id: Optional[str],
        question_id: Optional[int],
        contenuto: Dict[str, Any],
    ) -> None:
        """Salva la riga del livello e la tiene in memoria per i riusi successivi."""
        if getattr(self, "_disable_artifact_cache", False):
            return
        righe = getattr(self, "_righe", None)
        if not sample_id or righe is None:
            return
        riga = self._adapter().make_row(
            sample_id=getattr(self, "_sample_ids", {}).get(question_id, sample_id),
            task_id=getattr(self, "_task_ids", {}).get(question_id) or sample_id,
            question_id=question_id,
            content=contenuto,
        )
        self._salva(livello, riga)
        righe[livello][sample_id] = riga

    @staticmethod
    def _righe_da_nodi(nodi: List[Any]) -> List[Dict[str, Any]]:
        """Forma serializzabile di un elenco di ``NodeWithScore``."""
        return StageArtifactAdapter.nodes_to_rows(nodi)

    def _nodi_da_righe(self, righe: List[Dict[str, Any]]) -> Optional[List[Any]]:
        """Ricostruisce i nodi salvati; None se un chunk non esiste piu."""
        return StageArtifactAdapter.rows_to_nodes(righe, self._nodi_per_chunk)

    def _nodi_da_stage_records(self, records: List[Dict[str, Any]]) -> List[Any]:
        """Resolve persisted chunk IDs against the current saved-chunk index."""
        return StageArtifactAdapter.rows_to_nodes_required(records, self._nodi_per_chunk)

    # ---------- retrieval ----------

    def _get_retrieval_runtime(self) -> RetrievalRuntime:
        rt = getattr(self, "_retrieval_runtime", None)
        if rt is None:
            rt = RetrievalRuntime(
                getattr(self, "indice", None),
                getattr(self, "cfg", None),
                nodes_by_question=getattr(self, "_nodi_per_domanda", {}),
                task_ids=getattr(self, "_task_ids", {}),
                alignments=getattr(self, "_alignments", {}),
                alignment_engine=getattr(self, "_engine", None),
                shared_retriever_cache=getattr(self, "_shared_retriever_cache", {}),
            )
            self._retrieval_runtime = rt
            self._retrievers = rt._retrievers
            self._indici_temporanei = rt._temp_indices
        return rt

    def _filtri(self, question_id: int):
        return self._get_retrieval_runtime().filters(question_id)

    def _nodi_domanda(self, question_id: int) -> List[Any]:
        return self._get_retrieval_runtime().nodes_for_question(question_id)

    def _verifica_isolamento_task(self, nodes: List[Any], question_id: int) -> None:
        self._get_retrieval_runtime().verify_task_isolation(nodes, question_id)

    def _retriever_per_domanda(self, question_id: int):
        return self._get_retrieval_runtime().retriever_for_question_controlled(question_id)

    def _retriever_per_question(self, question_id: int):
        return self._get_retrieval_runtime().retriever_for_question_isolated(question_id)

    def _chiudi_indice_temporaneo(self, question_id: int) -> None:
        self._get_retrieval_runtime().close_temp_index(question_id)

    def _retriever_globale(self):
        return self._get_retrieval_runtime().global_retriever()

    def _retriever(self, question_id: Optional[int]):
        return self._get_retrieval_runtime().retriever_for(question_id)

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
        qid = int(question_id) if question_id is not None else None
        stage_inputs = getattr(self, "_stage_inputs", {})
        stage_input = stage_inputs.get(qid, {}) if qid is not None else {}
        # Decomposition changes retrieval, so it cannot reuse a saved candidate pool.
        if self.cfg.query_transform == "decomposition" and "candidate_ids" in stage_input:
            stage_input = {}
        precomputed_query_embeddings = (
            stage_input.get("precomputed_query_embeddings") or {}
        )

        def _query_bundle(query_text: str) -> QueryBundle:
            vector = precomputed_query_embeddings.get(query_text)
            return QueryBundle(
                query_str=query_text,
                embedding=list(vector) if vector else None,
            )

        original_bundle = _query_bundle(question)
        stage_query = stage_input.get("transformed_query")
        sid = getattr(self, "_artifact_ids", {}).get(qid) if qid is not None else None
        timings: Dict[str, Optional[float]] = {}
        retrieval_cache_hit = False
        reranking_cache_hit = False
        generation_cache_hit: Optional[bool] = None

        # Livello generazione: risposta giÃ  calcolata per questa configurazione.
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
                candidati_cached = self._cached_rows("retrieval", sid, "candidates")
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
                generation_prompts = list(riga_gen.get("generation_prompts") or [])
                prompt_capture_status = str(
                    riga_gen.get("prompt_capture_status")
                    or ("captured" if generation_prompts else "not_recorded_in_cached_run")
                )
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
                    generation_prompts=generation_prompts,
                    prompt_capture_status=prompt_capture_status,
                )

        # Livello retrieval: pool di candidati giÃ  calcolato per la stessa query.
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
            candidati = self._cached_rows("retrieval", sid, "candidates")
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
                retrieval_bundle = _query_bundle(str(stage_query))
                timings["query_processing_s"] = None
            else:
                riga_qp = self._riga("query_processing", sid)
                if riga_qp is not None:
                    retrieval_bundle = _query_bundle(
                        str(riga_qp.get("query_str") or question)
                    )
                    subquestions = riga_qp.get("subquestions")
                    timings["query_processing_s"] = 0.0
                else:
                    retrieval_bundle = original_bundle
                    t0 = time.perf_counter()
                    if self.query_transform is not None:
                        retrieval_bundle = self.query_transform.run(original_bundle)
                        subquestions = getattr(
                            self.query_transform, "last_subquestions", None
                        )
                    timings["query_processing_s"] = time.perf_counter() - t0
                    if isinstance(subquestions, str):
                        subquestions = [subquestions]
                    elif subquestions is not None:
                        subquestions = list(subquestions)
                    self._registra(
                        "query_processing",
                        sid,
                        qid,
                        {
                            "query_str": retrieval_bundle.query_str,
                            "subquestions": subquestions,
                        },
                    )
            transformed_query = retrieval_bundle.query_str
            if isinstance(subquestions, str):
                subquestions = [subquestions]
            elif subquestions is not None:
                subquestions = list(subquestions)

            retriever = self._retriever(question_id)
            t0 = time.perf_counter()
            try:
                if subquestions and len(subquestions) > 1:
                    candidati, subquery_result_ids = _retrieve_rrf(
                        retriever,
                        subquestions,
                        self.cfg.pool_size,
                        return_diagnostics=True,
                        query_embeddings=precomputed_query_embeddings,
                    )
                else:
                    search_bundle = retrieval_bundle
                    if (
                        subquestions
                        and len(subquestions) == 1
                        and str(subquestions[0]).strip()
                    ):
                        search_bundle = _query_bundle(str(subquestions[0]))
                    candidati = retriever.retrieve(search_bundle)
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

        # Livello reranking: selezione giÃ  calcolata per questo pool/reranker.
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

        generation_prompts: list[dict[str, Any]] = []
        if self.cfg.retrieval_only or self.synthesizer is None:
            answer = ""
            timings["generation_s"] = 0.0
            generation_cache_hit = None
            prompt_capture_status = "generation_disabled"
        else:
            handler = getattr(self, "_prompt_capture_handler", None)
            managers = []
            for owner in (
                self.synthesizer,
                getattr(self.synthesizer, "_llm", None),
                getattr(Settings, "_llm", None),
            ):
                manager = getattr(owner, "callback_manager", None)
                if manager is not None and callable(getattr(manager, "add_handler", None)):
                    if all(id(manager) != id(existing) for existing in managers):
                        managers.append(manager)
            attached = []
            if handler is not None:
                handler.start_capture()
                for manager in managers:
                    try:
                        manager.add_handler(handler)
                        attached.append(manager)
                    except (AttributeError, TypeError, ValueError):
                        continue
            t0 = time.perf_counter()
            synthesis_nodes = (
                _numbered_context_nodes(selezionati)
                if _prompt_requires_numbered_context(getattr(self, "prompt", None))
                else selezionati
            )
            try:
                response = self.synthesizer.synthesize(
                    original_bundle, nodes=synthesis_nodes
                )
            finally:
                timings["generation_s"] = time.perf_counter() - t0
                if handler is not None:
                    generation_prompts = handler.stop_capture()
                for manager in reversed(attached):
                    try:
                        manager.remove_handler(handler)
                    except (AttributeError, ValueError):
                        pass
            answer = str(response)
            generation_cache_hit = False
            prompt_capture_status = (
                "captured" if generation_prompts
                else "callback_events_not_observed"
                if attached
                else "callback_manager_unavailable"
            )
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
                "generation_prompts": generation_prompts,
                "prompt_capture_status": prompt_capture_status,
                "llm_model": config.LLM_MODEL,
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
            candidate_pool=normalizza_risultati(candidati),
            query_processing_metrics=query_processing_metrics,
            reranking_metrics=reranking_metrics,
            pre_budget_retrieved=normalizza_risultati(pre_budget_nodi),
            retrieval_cache_hit=retrieval_cache_hit,
            reranking_cache_hit=reranking_cache_hit,
            generation_cache_hit=generation_cache_hit,
            generation_prompts=generation_prompts,
            prompt_capture_status=prompt_capture_status,
        )


def _retrieve_rrf(
    retriever,
    subquestions: List[str],
    limit: int,
    k_rrf: int = 60,
    *,
    return_diagnostics: bool = False,
    query_embeddings: Optional[Mapping[str, List[float]]] = None,
):
    """Retrieve for each subquery and fuse with RRF, preserving provenance."""
    scores: Dict[str, float] = {}
    nodes_by_id: Dict[str, Any] = {}
    per_subquery_ids: List[List[str]] = []
    query_embeddings = query_embeddings or {}
    for subquery_index, subquery in enumerate(subquestions):
        vector = query_embeddings.get(subquery)
        results = retriever.retrieve(
            QueryBundle(
                query_str=subquery,
                embedding=list(vector) if vector else None,
            )
        )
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


