"""Dataset-level evaluation, metric aggregation and run persistence."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional

import ragbench.config as config
from ragbench.evaluation.metrics import (
    PerformanceProfiler,
    aggrega_metriche,
    calcola_metriche_ragas,
    descriptive_stats,
    percentile,
)
from ragbench.pipeline.evaluation.levels import (
    valuta_evidenza,
    valuta_chunking_comune,
    valuta_chunking_gold,
    valuta_embedding_comune,
    valuta_embedding_gold,
    valuta_generazione,
    valuta_query_processing,
    valuta_reranking,
    valuta_retrieval,
    valuta_retrieval_intermedio,
)
from ragbench.pipeline.executor import PipelineRAG
from ragbench.pipeline.types import ConfigEsperimento, EsitoPipeline
from ragbench.storage.runs import RunStore
from ragbench.datasets.normalization import generation_model_family
from ragbench.utils.hashing import stable_hash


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
    """Build the canonical configuration stored in a run manifest."""
    return {
        "esperimento": asdict(cfg),
        "k_effettivo": cfg.k_effettivo,
        "dataset": dataset if dataset is not None else config.RAGBENCH_DATASET_ID,
        "dataset_revision": config.RAGBENCH_REVISION,
        "sampling_strategy": config.SAMPLING_STRATEGY,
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
        "llm_context_window": config.LLM_CONTEXT_WINDOW,
        "ragas_llm": config.RAGAS_LLM_MODEL,
        "ragas_enabled": config.RAGAS_ENABLED,
    }


def _stampa_riepilogo(risultato: Dict[str, Any]) -> None:
    print(f"\n== {risultato['config']['nome']} (K={risultato['k_effettivo']}) ==")
    for livello in ("chunk_strict", "chunk_inclusive", "sentence_strict", "sentence_inclusive"):
        blocco = (risultato.get("retrieval") or {}).get(livello) or {}
        if not blocco:
            continue
        print(
            f"  {livello}: valutabili={blocco.get('n_valutabili', 0)} "
            f"non_valutabili={blocco.get('n_non_valutabili', 0)}"
        )
        metriche = blocco.get("metriche") or {}
        for nome in ("precision", "recall", "f1", "mrr", "ndcg", "map", "hit_rate"):
            media = (metriche.get(nome) or {}).get("mean")
            if media is not None:
                print(f"    {nome}: {media:.4f}")
    for annotator, results in ((risultato.get("retrieval") or {}).get("by_annotator") or {}).items():
        print(f"  Modello risposta: {annotator} (n={results.get('n_gold_evaluations', 0)})")
        for livello in ("chunk_strict", "chunk_inclusive", "sentence_strict", "sentence_inclusive"):
            blocco = results.get(livello) or {}
            metriche = blocco.get("metriche") or {}
            print(
                f"    {livello}: valutabili={blocco.get('n_valutabili', 0)} "
                f"non_valutabili={blocco.get('n_non_valutabili', 0)}"
            )
            for nome in ("precision", "recall", "f1", "mrr", "ndcg", "map", "hit_rate"):
                media = (metriche.get(nome) or {}).get("mean")
                if media is not None:
                    print(f"      {nome}: {media:.4f}")
    for nome, valore in risultato.get("ragas", {}).items():
        print(f"  ragas {nome}: {'n/a' if valore is None else f'{valore:.4f}'}")


def _aggrega_strutture_metriche(righe: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate task metrics without treating booleans/metadata as numbers.

    Numeric leaves expose applicable/missing counts. Boolean leaves become
    explicit true rates. String leaves are categorical metadata distributions.
    Lists and other structured values are deliberately not averaged.
    """
    def walk(values: List[Any]) -> Any:
        dictionaries = [value for value in values if isinstance(value, dict)]
        if dictionaries:
            keys = sorted({key for value in dictionaries for key in value})
            return {
                key: walk([
                    value.get(key) if isinstance(value, dict) else None
                    for value in values
                ])
                for key in keys
            }

        present = [value for value in values if value is not None]
        if present and all(isinstance(value, bool) for value in present):
            true_count = sum(present)
            return {
                "n": len(present),
                "n_total": len(values),
                "n_missing": len(values) - len(present),
                "true_count": true_count,
                "true_rate": true_count / len(present) if present else None,
            }

        numerics = [
            float(value) for value in present
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not isinstance(value, complex)
            and math.isfinite(float(value))
        ]
        if numerics:
            return {
                **descriptive_stats(numerics),
                "n_total": len(values),
                "n_missing": len(values) - len(numerics),
            }

        strings = [str(value) for value in present if isinstance(value, str)]
        if strings:
            counts = dict(sorted(Counter(strings).items()))
            return {
                "n": len(strings),
                "n_total": len(values),
                "n_missing": len(values) - len(strings),
                "n_unique": len(counts),
                "value_counts": counts,
            }

        return {
            "n": 0,
            "n_total": len(values),
            "n_missing": len(values),
        }

    return walk(righe)


def _latency_scope(cfg: ConfigEsperimento, esito: EsitoPipeline) -> str:
    """Classify comparable latency scopes without collapsing stage cache hits."""
    if cfg.retrieval_only:
        return (
            "retrieval_only_partial_artifact_reuse"
            if esito.retrieval_cache_hit or esito.reranking_cache_hit
            else "retrieval_only"
        )
    if (
        esito.retrieval_cache_hit
        and esito.reranking_cache_hit
        and esito.generation_cache_hit is True
    ):
        return "cached_pipeline_output"
    if (
        esito.retrieval_cache_hit
        or esito.reranking_cache_hit
        or esito.generation_cache_hit is True
    ):
        return "partial_artifact_reuse"
    return "full_pipeline"


def _gold_variants_for_sample(sample: Any) -> list[dict[str, Any]]:
    """Return independent annotator golds, with the same canonical fallback as evaluation."""
    variants = list(
        getattr(sample, "gold_variants", None)
        or (sample.metadata or {}).get("gold_variants")
        or []
    )
    if variants:
        return variants
    return [{
        "sample_id": sample.sample_id,
        "generation_model_name": (
            (sample.metadata or {}).get("generation_model_name")
            or (sample.original_data or {}).get("generation_model_name")
        ),
        "annotating_model_name": (sample.metadata or {}).get("annotating_model_name"),
        "relevant_sentence_ids": list(sample.relevant_sentence_ids or []),
        "utilized_sentence_ids": list(sample.utilized_sentence_ids or []),
    }]


def _gold_alignment_cache_key(
    sample: Any, nodes: list[Any], variant: Mapping[str, Any]
) -> str:
    """Identify an alignment by task, exact chunk cohort and independent gold."""
    chunk_identity = []
    for node in nodes:
        metadata = dict(getattr(node, "metadata", {}) or {})
        chunk_identity.append({
            "chunk_id": str(metadata.get("chunk_id") or getattr(node, "node_id", "")),
            "start_offset": metadata.get("start_offset"),
            "end_offset": metadata.get("end_offset"),
        })
    return stable_hash({
        "task_id": str(
            getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
        ),
        "chunks": chunk_identity,
        "gold_variant": dict(variant),
    }, 64)


def cache_task_gold_alignments(
    engine: Any,
    sample: Any,
    question_id: int,
    nodes: list[Any],
    cache: dict[str, Any],
) -> None:
    """Compute each task/gold-to-chunk alignment once for all technique configs."""
    for variant in _gold_variants_for_sample(sample):
        key = _gold_alignment_cache_key(sample, nodes, variant)
        if key not in cache:
            cache[key] = engine.align_index(
                question_id, nodes, gold_variant=variant
            )


def valuta_su_dataset(
    pipeline: PipelineRAG,
    samples: List[Any],
    esperimento: str,
    salva: bool = True,
    esegui_ragas: Optional[bool] = None,
    run_id: Optional[str] = None,
    dataset_config: Optional[str] = None,
    dataset_load_and_audit_s: Optional[float] = None,
    dataset_load_and_normalize_s: Optional[float] = None,
    alignment_cache: Optional[Dict[str, Any]] = None,
    task_metric_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = pipeline.cfg
    k = cfg.k_effettivo
    profiler = PerformanceProfiler()
    profiler.imposta("n_samples", len(samples))
    profiler.imposta("dataset_load_and_audit_s", dataset_load_and_audit_s)
    profiler.imposta(
        "dataset_load_and_audit_scope",
        "HuggingFace load_dataset plus canonicalization and dataset audit",
    )
    profiler.imposta("dataset_load_and_normalize_s", dataset_load_and_normalize_s)
    profiler.imposta(
        "dataset_load_and_normalize_scope",
        "dataset load plus in-memory normalization and sampling",
    )
    profiler.imposta("n_index_nodes", len(pipeline.indice.nodes))
    profiler.imposta(
        "n_source_documents",
        sum(len(sample.documents) for sample in samples),
    )
    profiler.imposta("num_query_valutate", len(samples))

    dettagli: List[Dict[str, Any]] = []
    valutazioni: List[Dict[str, Any]] = []
    annotator_evaluations: Dict[str, Dict[str, Any]] = {}
    evidence_diagnostics_all: List[Dict[str, Any]] = []
    chunking_diagnostics_all: List[Dict[str, Any]] = []
    embedding_diagnostics_all: List[Dict[str, Any]] = []
    query_processing_diagnostics_all: List[Dict[str, Any]] = []
    reranking_diagnostics_all: List[Dict[str, Any]] = []
    generation_diagnostics_all: List[Dict[str, Any]] = []
    candidate_pool_evaluations: List[Dict[str, Any]] = []
    before_budget_evaluations: List[Dict[str, Any]] = []
    before_reranking_evaluations: List[Dict[str, Any]] = []
    before_budget_evidence_all: List[Dict[str, Any]] = []
    reranking_deltas_all: List[Dict[str, Any]] = []
    embedding_build_metrics = getattr(
        getattr(pipeline, "_engine", None), "embedding_build_metrics", None
    ) or {}
    domande, risposte, contesti, riferimenti = [], [], [], []
    latenze: List[float] = []
    token_retrieved: List[int] = []
    chunk_per_domanda: Dict[int, int] = {}
    for node in pipeline.indice.nodes:
        qid = int(node.metadata.get("question_id", -1))
        chunk_per_domanda[qid] = chunk_per_domanda.get(qid, 0) + 1
    profiler.inizia()
    for idx, sample in enumerate(samples):
        question = sample.question
        reference = sample.verified_reference_answer

        t0 = time.perf_counter()
        esito = pipeline.esegui(question, question_id=idx)
        execution_elapsed = time.perf_counter() - t0
        # Question-major staged runs construct the isolated index before the
        # technique executes. Keep that cost visible and include it in the
        # per-configuration end-to-end latency.
        index_build_elapsed = esito.timings.get("index_build_s") or 0.0
        totale = execution_elapsed + float(index_build_elapsed)
        latency_scope = _latency_scope(cfg, esito)
        latenze.append(totale)
        profiler.registra("total_observed", totale)
        profiler.registra(f"total_{latency_scope}", totale)
        if latency_scope == "full_pipeline":
            profiler.registra("total", totale)
        for fase, secondi in esito.timings.items():
            if secondi is not None:
                profiler.registra(fase.removesuffix("_s"), secondi)

        retrieved_ids = [r.chunk_id for r in esito.retrieved]
        # Retrieval, chunks and vectors are computed once. Only the
        # gold-dependent metric pass below is repeated for independent annotators.
        nodes_by_question = getattr(pipeline, "_nodi_per_domanda", None)
        task_nodes = (
            nodes_by_question.get(idx, [])
            if isinstance(nodes_by_question, dict)
            else [
                node for node in pipeline.indice.nodes
                if int((node.metadata or {}).get("question_id", -1)) == idx
            ]
        )
        task_cache_prefix = stable_hash({
            "task_id": str(
                getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
            ),
            "chunk_ids": [
                str((getattr(node, "metadata", {}) or {}).get("chunk_id") or "")
                for node in task_nodes
            ],
        }, 64)
        embedding_common_key = f"{task_cache_prefix}:embedding-common"
        common_embedding_state = (
            task_metric_cache.get(embedding_common_key)
            if task_metric_cache is not None else None
        )
        if common_embedding_state is None:
            common_embedding_state = valuta_embedding_comune(task_nodes)
            if task_metric_cache is not None:
                task_metric_cache[embedding_common_key] = common_embedding_state

        # The retrieval run is shared: each annotator evaluates the exact same
        # ranked chunks against an independent gold set. Never union qrels.
        gold_variants = _gold_variants_for_sample(sample)
        annotator_details = []
        alignment = None
        alignment_nodes = task_nodes
        common_chunking_state = None
        for variant_index, variant in enumerate(gold_variants):
            generation_model = generation_model_family(
                variant.get("generation_model_name")
                or variant.get("annotating_model_name")
                or variant.get("sample_id")
                or f"variant_{variant_index + 1}"
            )
            annotator = generation_model
            alignment_key = _gold_alignment_cache_key(
                sample, alignment_nodes, variant
            )
            if alignment_cache is not None and alignment_key in alignment_cache:
                variant_alignment = alignment_cache[alignment_key]
            else:
                variant_alignment = pipeline._engine.align_index(
                    idx, alignment_nodes, gold_variant=variant
                )
                if alignment_cache is not None:
                    alignment_cache[alignment_key] = variant_alignment
            if alignment is None:
                # The first annotator's alignment is reused only for fields
                # that need a representative structure; it is not a pooled
                # or canonical metric pass.
                alignment = variant_alignment
            alignment_key = _gold_alignment_cache_key(
                sample, alignment_nodes, variant
            )
            if common_chunking_state is None:
                chunking_common_key = stable_hash({
                    "task_cache_prefix": task_cache_prefix,
                    "chunker": cfg.chunker,
                    "chunker_kwargs": cfg.chunker_kwargs,
                    "reference_gold_alignment": alignment_key,
                    "kind": "chunking-common",
                }, 64)
                common_chunking_state = (
                    task_metric_cache.get(chunking_common_key)
                    if task_metric_cache is not None else None
                )
                if common_chunking_state is None:
                    common_chunking_state = valuta_chunking_comune(
                        sample.documents,
                        task_nodes,
                        cfg,
                        alignment=variant_alignment,
                        task_id=str(getattr(sample, "task_id", "") or ""),
                    )
                    if task_metric_cache is not None:
                        task_metric_cache[chunking_common_key] = common_chunking_state
            variant_retrieval = valuta_retrieval(
                retrieved_ids, variant_alignment, k, cfg.retrieval_mode
            )
            chunking_gold_key = f"{alignment_key}:chunking-gold"
            variant_chunking_gold = (
                task_metric_cache.get(chunking_gold_key)
                if task_metric_cache is not None else None
            )
            if variant_chunking_gold is None:
                variant_chunking_gold = valuta_chunking_gold(
                    sample.documents, task_nodes, variant_alignment, common_chunking_state
                )
                if task_metric_cache is not None:
                    task_metric_cache[chunking_gold_key] = variant_chunking_gold
            variant_chunking = {
                **common_chunking_state["metrics"],
                "gold": variant_chunking_gold,
            }
            embedding_gold_key = f"{alignment_key}:embedding-gold"
            variant_embedding_gold = (
                task_metric_cache.get(embedding_gold_key)
                if task_metric_cache is not None else None
            )
            if variant_embedding_gold is None:
                variant_embedding_gold = valuta_embedding_gold(
                    task_nodes, variant_alignment, common_embedding_state
                )
                if task_metric_cache is not None:
                    task_metric_cache[embedding_gold_key] = variant_embedding_gold
            variant_embedding = {
                **common_embedding_state["metrics"],
                **variant_embedding_gold,
            }
            variant_evidence = valuta_evidenza(
                variant_alignment,
                esito.retrieved,
                source_documents=sample.documents,
                requested_k=k,
            )
            bucket = annotator_evaluations.setdefault(
                annotator, {
                    "retrieval": [], "evidence": [], "candidate_pool": [],
                    "before_reranking": [], "before_budget": [],
                    "before_budget_evidence": [], "reranking_deltas": [],
                }
            )
            bucket["retrieval"].append(variant_retrieval)
            bucket["evidence"].append(variant_evidence)
            variant_intermediate = valuta_retrieval_intermedio(
                esito, variant_alignment, cfg, sample.documents, k
            )
            for source_key, target_key in (
                ("candidate_pool", "candidate_pool"),
                ("before_reranking", "before_reranking"),
                ("before_budget", "before_budget"),
                ("before_budget_evidence", "before_budget_evidence"),
                ("reranking_delta", "reranking_deltas"),
            ):
                value = variant_intermediate.get(source_key)
                if value is not None:
                    bucket[target_key].append(value)
            annotator_details.append({
                "annotator": annotator,
                "generation_model_name": generation_model,
                "source_sample_id": variant.get("sample_id"),
                "gold_sentence_ids": list(variant_alignment.gold_sentence_ids),
                "gold_chunk_ids": list(variant_alignment.gold_chunk_ids),
                "evaluable": variant_alignment.evaluable,
                "reason": variant_alignment.reason,
                "unmapped_gold_sentence_ids": list(
                    variant_alignment.unmapped_gold_sentence_ids
                ),
                "retrieval": variant_retrieval,
                "chunking": variant_chunking,
                "embedding": variant_embedding,
                "evidence": variant_evidence,
                # Keep every gold-dependent retrieval checkpoint attached to
                # the exact annotation used to score it. These rankings are
                # shared; only their relevance labels differ by annotator.
                "candidate_pool_retrieval": variant_intermediate.get("candidate_pool"),
                "retrieval_before_reranking": variant_intermediate.get("before_reranking"),
                "retrieval_before_context_budget": variant_intermediate.get("before_budget"),
                "evidence_before_context_budget": variant_intermediate.get("before_budget_evidence"),
                "retrieval_deltas": variant_intermediate.get("reranking_delta"),
            })

        # Reuse the already-computed annotator metric pass. Do not execute
        # a third, arbitrary "canonical" pass for tasks with multiple gold sets.
        if len(annotator_details) == 1:
            selected_gold = annotator_details[0]
            valutazione = selected_gold["retrieval"]
            evidence_diagnostics = selected_gold["evidence"]
            chunking_diagnostics = selected_gold["chunking"]
            embedding_diagnostics = selected_gold["embedding"]
        else:
            reason = "multiple_gold_variants_require_annotator_specific_metrics"
            valutazione = {
                level: {
                    "level": level,
                    "evaluable": False,
                    "reason": reason,
                    "metrics": {},
                }
                for level in (
                    "chunk", "sentence", "chunk_strict", "chunk_inclusive",
                    "sentence_strict", "sentence_inclusive",
                )
            }
            # The retrieved ranking and source offsets are shared. Preserve
            # their gold-independent evidence diagnostics once, while keeping
            # all sentence/gold coverage scores in the annotator payloads.
            common_evidence_keys = (
                "chunk_coverage_at_k",
                "requested_k",
                "retrieved_chunk_count",
                "source_chunk_count",
                "token_coverage_at_k",
                "source_tokens_total",
                "source_tokens_covered",
                "retrieved_unique_source_token_count",
                "retrieved_source_token_duplicate_rate",
                "retrieved_token_count",
                "retrieved_tokenizer",
                "offset_aligned_chunk_fraction",
            )
            first_variant_evidence = annotator_details[0]["evidence"]
            evidence_diagnostics = {
                key: first_variant_evidence.get(key)
                for key in common_evidence_keys
            }
            evidence_diagnostics.update({
                "evaluable": False,
                "reason": reason,
                "gold_evidence_strict": {"evaluable": False, "reason": reason},
                "gold_evidence_inclusive": {"evaluable": False, "reason": reason},
            })
            # Non-gold chunk/vector diagnostics are common across annotators;
            # keep one copy in the shared section and retain gold metrics only
            # in each annotator's independent payload.
            chunking_diagnostics = dict(common_chunking_state["metrics"])
            chunking_diagnostics["gold"] = {"evaluable": False, "reason": reason}
            embedding_diagnostics = dict(common_embedding_state["metrics"])

        valutazioni.append(valutazione)
        evidence_diagnostics_all.append(evidence_diagnostics)
        chunking_diagnostics_all.append(chunking_diagnostics)
        embedding_diagnostics_all.append(embedding_diagnostics)

        query_processing_diagnostics = valuta_query_processing(question, esito)
        query_processing_diagnostics_all.append(query_processing_diagnostics)

        reranking_diagnostics = valuta_reranking(esito)
        reranking_diagnostics_all.append(reranking_diagnostics)

        generation_diagnostics = valuta_generazione(esito.answer, reference, cfg)
        generation_diagnostics_all.append(generation_diagnostics)

        retrieval_intermediate = (
            {
                "candidate_pool": annotator_details[0]["candidate_pool_retrieval"],
                "before_reranking": annotator_details[0]["retrieval_before_reranking"],
                "before_budget": annotator_details[0]["retrieval_before_context_budget"],
                "before_budget_evidence": annotator_details[0]["evidence_before_context_budget"],
                "reranking_delta": annotator_details[0]["retrieval_deltas"],
            }
            if len(annotator_details) == 1 else {
                "candidate_pool": None,
                "before_reranking": None,
                "before_budget": None,
                "before_budget_evidence": None,
                "reranking_delta": None,
            }
        )
        candidate_pool_evaluation = retrieval_intermediate["candidate_pool"]
        before_reranking_evaluation = retrieval_intermediate["before_reranking"]
        before_budget_evaluation = retrieval_intermediate["before_budget"]
        before_budget_evidence = retrieval_intermediate["before_budget_evidence"]
        reranking_delta = retrieval_intermediate["reranking_delta"]
        if reranking_delta is not None:
            reranking_deltas_all.append(reranking_delta)
        candidate_pool_evaluations.append(candidate_pool_evaluation or {})
        before_reranking_evaluations.append(before_reranking_evaluation or {})
        before_budget_evaluations.append(before_budget_evaluation or {})
        before_budget_evidence_all.append(before_budget_evidence or {})

        context_texts = [r.text for r in esito.retrieved]
        domande.append(question)
        risposte.append(esito.answer)
        contesti.append(context_texts)
        riferimenti.append(reference)
        try:
            from ragbench.chunking import conta_token

            token_retrieved.append(sum(conta_token(t) for t in context_texts))
        except Exception:
            # Fallback coerente e dichiarato: non sostituire la mancata
            # disponibilità del tokenizer con un conteggio pari a zero.
            token_retrieved.append(sum(
                len(re.findall(r"\w+", text, re.UNICODE))
                for text in context_texts
            ))

        task_metadata = sample.metadata.get("task", {}) if sample.metadata else {}
        dettagli.append({
            "question_id": idx,
            "sample_id": sample.sample_id,
            "task_id": str(getattr(sample, "task_id", "") or ""),
            "contract_id": getattr(sample, "contract_id", None),
            "question_template_id": getattr(sample, "question_template_id", None),
            "source_record_ids": task_metadata.get("source_record_ids", [sample.sample_id]),
            "response_variants": task_metadata.get("response_variants", []),
            "annotation_conflict": bool(task_metadata.get("annotation_conflict", False)),
            "gold_variants": annotator_details,
            "n_chunks_question": chunk_per_domanda.get(idx, 0),
            "context_budget": esito.context_budget,
            "context_budget_tokens": cfg.context_budget_tokens,
            "question": question,
            "original_generated_response":
                sample.original_generated_response,
            "verified_reference_answer": reference,
            "answer": esito.answer,
            "generation_prompts": list(esito.generation_prompts or []),
            "prompt_capture_status": esito.prompt_capture_status,
            "llm_model": config.LLM_MODEL,
            # Mantiene il campo legacy, ma ora contiene solo il gold verificato.
            "reference": reference,
            "transformed_query": esito.transformed_query,
            "subquestions": esito.subquestions,
            "retrieved_ids": retrieved_ids,
            "retrieved": [r.as_dict() for r in esito.retrieved],
            "candidate_pool": (
                [r.as_dict() for r in esito.candidate_pool]
                if esito.candidate_pool is not None
                else None
            ),
            "pre_budget_retrieved": (
                [r.as_dict() for r in esito.pre_budget_retrieved]
                if esito.pre_budget_retrieved is not None
                else None
            ),
            "gold_chunk_ids": alignment.gold_chunk_ids,
            "gold_sentence_ids": alignment.gold_sentence_ids,
            "gold_sentence_coverage": alignment.gold_sentence_coverage,
            "chunking_metrics": chunking_diagnostics,
            "embedding_metrics": embedding_diagnostics,
            "query_processing_metrics": query_processing_diagnostics,
            "reranking_metrics": reranking_diagnostics,
            "generation_metrics": generation_diagnostics,
            "candidate_pool_retrieval": candidate_pool_evaluation,
            "retrieval_before_reranking": before_reranking_evaluation,
            "retrieval_before_context_budget": before_budget_evaluation,
            "evidence_before_context_budget": before_budget_evidence,
            "retrieval_deltas": reranking_delta,
            "candidate_ids": esito.candidate_ids,
            "evidence_diagnostics": evidence_diagnostics,
            "retrieval": valutazione,
            "timings": esito.timings,
            "total_latency_s": totale,
            "artifact_cache_hit": esito.cache_hit,
            "retrieval_cache_hit": esito.retrieval_cache_hit,
            "reranking_cache_hit": esito.reranking_cache_hit,
            "generation_cache_hit": esito.generation_cache_hit,
            "latency_scope": latency_scope,
            "trace_original": sample.metadata.get("trace_original", {}),
            "original_utilized_sentence_ids": sample.utilized_sentence_ids,
            "original_relevant_sentence_ids": sample.relevant_sentence_ids,
        })
        print(f"  [{idx + 1}/{len(samples)}] {cfg.nome}")
    profiler.termina()
    profiler.imposta(
        "retrieved_tokens_mean",
        (sum(token_retrieved) / len(token_retrieved)) if token_retrieved else None,
    )
    profiler.imposta("retrieved_tokens_estimated", True)
    profiler.imposta("retrieved_tokens_estimation_scope", "retrieved_context_text_only")
    profiler.imposta("generated_tokens_mean", None)
    profiler.imposta("generated_tokens_reason", "model_usage_not_exposed_by_llamaindex_ollama")

    # Token estimates are deliberately separate from model-reported usage:
    # these exclude system prompt/template overhead and may differ from the
    # tokenizer actually used internally by the served LLM.
    try:
        from ragbench.chunking import conta_token
        token_counter = conta_token
        estimation_tokenizer = "tiktoken_cl100k_base"
    except Exception:
        token_counter = lambda value: len(re.findall(r"\w+", str(value or ""), re.UNICODE))
        estimation_tokenizer = "unicode_word_fallback"
    question_token_counts = [int(token_counter(question)) for question in domande]
    # The execution mode is controlled by the experiment config. Some test
    # pipelines intentionally expose only the EsitoPipeline interface and do
    # not own a synthesizer attribute.
    generation_enabled = not cfg.retrieval_only
    answer_token_counts = (
        [int(token_counter(answer)) for answer in risposte]
        if generation_enabled else []
    )
    context_token_total = sum(token_retrieved)
    question_token_total = sum(question_token_counts)
    answer_token_total = sum(answer_token_counts) if generation_enabled else None
    profiler.imposta("token_estimation_tokenizer", estimation_tokenizer)
    profiler.imposta("estimated_question_tokens_total", question_token_total)
    profiler.imposta(
        "estimated_question_tokens_mean",
        question_token_total / len(question_token_counts) if question_token_counts else None,
    )
    profiler.imposta("estimated_retrieved_context_tokens_total", context_token_total)
    profiler.imposta(
        "estimated_question_plus_context_tokens_total",
        question_token_total + context_token_total,
    )
    profiler.imposta("estimated_answer_tokens_total", answer_token_total)
    profiler.imposta(
        "estimated_answer_tokens_mean",
        answer_token_total / len(answer_token_counts) if answer_token_counts else None,
    )
    profiler.imposta("estimated_token_counts_are_model_usage", False)

    def latency_sum(scope: str) -> tuple[int, float]:
        selected = [
            detail for detail in dettagli
            if detail.get("latency_scope") == scope
            and isinstance(detail.get("total_latency_s"), (int, float))
            and math.isfinite(float(detail["total_latency_s"]))
        ]
        return len(selected), sum(float(detail["total_latency_s"]) for detail in selected)

    for scope in (
        "full_pipeline", "cached_pipeline_output", "partial_artifact_reuse",
        "retrieval_only", "retrieval_only_partial_artifact_reuse",
    ):
        count, elapsed = latency_sum(scope)
        safe_scope = scope.replace("-", "_")
        profiler.imposta(f"{safe_scope}_queries_per_second", count / elapsed if elapsed > 0 else None)
        profiler.imposta(f"{safe_scope}_query_count", count)
        profiler.imposta(f"{safe_scope}_latency_sum_s", elapsed)

    full_count, full_elapsed = latency_sum("full_pipeline")
    full_retrieved_chunks = sum(
        len(detail.get("retrieved_ids") or [])
        for detail in dettagli if detail.get("latency_scope") == "full_pipeline"
    )
    profiler.imposta(
        "full_pipeline_retrieved_chunks_per_second",
        full_retrieved_chunks / full_elapsed if full_elapsed > 0 else None,
    )
    generation_elapsed = sum(
        float((detail.get("timings") or {}).get("generation_s") or 0.0)
        for detail in dettagli if detail.get("generation_cache_hit") is False
    )
    generated_in_this_run = sum(
        count for count, detail in zip(answer_token_counts, dettagli)
        if detail.get("generation_cache_hit") is False
    )
    profiler.imposta(
        "estimated_generated_tokens_per_second",
        generated_in_this_run / generation_elapsed
        if generation_enabled and generation_elapsed > 0 else None,
    )
    profiler.imposta(
        "estimated_generated_tokens_in_uncached_answers",
        generated_in_this_run if generation_enabled else None,
    )
    for stage_name in ("retrieval", "reranking", "generation"):
        stage_hits = [
            detail.get(f"{stage_name}_cache_hit")
            for detail in dettagli
            if isinstance(detail.get(f"{stage_name}_cache_hit"), bool)
        ]
        profiler.imposta(
            f"{stage_name}_cache_hit_rate",
            sum(stage_hits) / len(stage_hits) if stage_hits else None,
        )
        profiler.imposta(f"{stage_name}_cache_hit_observations", len(stage_hits))

    evidence_metric_names = (
        "evidence_coverage_at_k",
        "evidence_complete_recall_at_k",
        "gold_sentence_recovery_rate_at_k",
        "evidence_mrr",
        "first_relevant_evidence_rank",
        "first_complete_evidence_rank",
        "evidence_fragmentation_mean_chunks",
        "evidence_fragmentation_mean_chunks_to_complete",
        "duplicate_evidence_rate",
        "unique_gold_sentences_at_k",
        "n_gold_evidences",
        "chunk_coverage_at_k",
        "requested_k",
        "retrieved_chunk_count",
        "source_chunk_count",
        "token_coverage_at_k",
        "offset_aligned_chunk_fraction",
        "retrieved_token_count",
        "gold_token_gain_dcg",
        "gold_token_gain_ndcg",
        "source_tokens_total",
        "source_tokens_covered",
        "retrieved_unique_source_token_count",
        "retrieved_source_token_duplicate_rate",
        "gold_token_precision_at_k",
        "gold_token_recall_at_k",
        "gold_source_offsets_coverage",
    )
    evidence_aggregate = {}
    for metric_name in evidence_metric_names:
        values = [
            float(item[metric_name])
            for item in evidence_diagnostics_all
            if isinstance(item.get(metric_name), (int, float))
        ]
        evidence_aggregate[metric_name] = {
            "n": len(values),
            "mean": sum(values) / len(values) if values else None,
        }

    # Micro aggregation pools evidence tokens/sentences before division;
    # it is intentionally distinct from the macro mean across tasks above.
    for policy in ("strict", "inclusive"):
        evidence_rows = [
            detail
            for item in evidence_diagnostics_all
            for detail in (
                (item.get(f"gold_evidence_{policy}") or {}).get("gold_evidence_details") or []
            )
            if isinstance(detail.get("gold_tokens"), (int, float))
        ]
        gold_tokens_total = sum(int(row["gold_tokens"]) for row in evidence_rows)
        covered_tokens_total = sum(int(row.get("retrieved_gold_tokens") or 0) for row in evidence_rows)
        valid_evidence_count = len(evidence_rows)
        complete_count = sum(bool(row.get("complete")) for row in evidence_rows)
        recovered_count = sum(int(row.get("retrieved_gold_tokens") or 0) > 0 for row in evidence_rows)
        evidence_aggregate[f"micro_{policy}_gold_token_coverage"] = {
            "n": valid_evidence_count,
            "mean": covered_tokens_total / gold_tokens_total if gold_tokens_total else None,
        }
        evidence_aggregate[f"micro_{policy}_complete_recall"] = {
            "n": valid_evidence_count,
            "mean": complete_count / valid_evidence_count if valid_evidence_count else None,
        }
        evidence_aggregate[f"micro_{policy}_sentence_recovery_rate"] = {
            "n": valid_evidence_count,
            "mean": recovered_count / valid_evidence_count if valid_evidence_count else None,
        }
    # Publish strict and inclusive evidence scores as separate task-macro
    # summaries. The legacy top-level evidence fields retain inclusive policy.
    for policy in ("strict", "inclusive"):
        blocks = [
            item.get(f"gold_evidence_{policy}") or {}
            for item in evidence_diagnostics_all
        ]
        eligible = [block for block in blocks if block.get("evaluable")]
        summary = _aggrega_strutture_metriche(eligible)
        summary["n_evaluable_tasks"] = len(eligible)
        summary["n_non_evaluable_tasks"] = len(blocks) - len(eligible)
        retrieval_key = f"macro_{policy}"
        evidence_aggregate[retrieval_key] = summary

    by_annotator = {}
    for annotator, values in sorted(annotator_evaluations.items()):
        by_annotator[annotator] = {
            "n_gold_evaluations": sum(
                bool(item.get("mapping_evaluable")) for item in values["retrieval"]
            ),
            "chunk": aggrega_metriche(values["retrieval"], "chunk"),
            "sentence": aggrega_metriche(values["retrieval"], "sentence"),
            "chunk_strict": aggrega_metriche(values["retrieval"], "chunk_strict"),
            "chunk_inclusive": aggrega_metriche(values["retrieval"], "chunk_inclusive"),
            "sentence_strict": aggrega_metriche(values["retrieval"], "sentence_strict"),
            "sentence_inclusive": aggrega_metriche(values["retrieval"], "sentence_inclusive"),
            "evidence": {
                policy: _aggrega_strutture_metriche([
                    (item.get(f"gold_evidence_{policy}") or {})
                    for item in values["evidence"]
                    if (item.get(f"gold_evidence_{policy}") or {}).get("evaluable")
                ])
                for policy in ("strict", "inclusive")
            },
            "candidate_pool": {
                level: aggrega_metriche(values["candidate_pool"], level)
                for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                              "sentence_strict", "sentence_inclusive")
            },
            "before_reranking_top_k": {
                level: aggrega_metriche(values["before_reranking"], level)
                for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                              "sentence_strict", "sentence_inclusive")
            },
            "before_context_budget": {
                level: aggrega_metriche(values["before_budget"], level)
                for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                              "sentence_strict", "sentence_inclusive")
            },
            "before_context_budget_evidence": _aggrega_strutture_metriche(
                values["before_budget_evidence"]
            ),
            "reranking_deltas": _aggrega_strutture_metriche(values["reranking_deltas"]),
        }

    retrieval_aggregato = {
        "by_annotator": by_annotator,
        "evidence": evidence_aggregate,
        "chunk": aggrega_metriche(valutazioni, "chunk"),
        "sentence": aggrega_metriche(valutazioni, "sentence"),
        "chunk_strict": aggrega_metriche(valutazioni, "chunk_strict"),
        "chunk_inclusive": aggrega_metriche(valutazioni, "chunk_inclusive"),
        "sentence_strict": aggrega_metriche(valutazioni, "sentence_strict"),
        "sentence_inclusive": aggrega_metriche(valutazioni, "sentence_inclusive"),
        "candidate_pool": {
            level: aggrega_metriche(candidate_pool_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
        "before_reranking_top_k": {
            level: aggrega_metriche(before_reranking_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
        "before_context_budget": {
            level: aggrega_metriche(before_budget_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
    }
    reranking_delta_aggregate = _aggrega_strutture_metriche(reranking_deltas_all)
    chunking_aggregate = _aggrega_strutture_metriche(chunking_diagnostics_all)
    embedding_aggregate = _aggrega_strutture_metriche(embedding_diagnostics_all)
    query_processing_aggregate = _aggrega_strutture_metriche(query_processing_diagnostics_all)
    reranking_aggregate = _aggrega_strutture_metriche(reranking_diagnostics_all)
    generation_aggregate = _aggrega_strutture_metriche(generation_diagnostics_all)
    before_budget_evidence_aggregate = _aggrega_strutture_metriche(
        [item for item in before_budget_evidence_all if item]
    )
    retrieval_aggregato["evidence"]["before_context_budget"] = before_budget_evidence_aggregate
    retrieval_aggregato["reranking_deltas"] = reranking_delta_aggregate

    ragas_enabled = (
        False
        if cfg.retrieval_only
        else (config.RAGAS_ENABLED if esegui_ragas is None else esegui_ragas)
    )
    ragas_metrics: Dict[str, Optional[float]] = {}
    ragas_reason = None
    if ragas_enabled:
        print(f"  RAGAS su {len(domande)} campioni...")
        ragas_started = time.perf_counter()
        try:
            ragas_metrics, ragas_per_sample = calcola_metriche_ragas(
                domande,
                risposte,
                contesti,
                riferimenti,
                batch_size=config.RAGAS_BATCH_SIZE,
            )
            if len(ragas_per_sample) != len(dettagli):
                raise ValueError(
                    "Numero di risultati RAGAS diverso "
                    "dal numero di campioni."
                )
            for dettaglio, scores in zip(
                dettagli, ragas_per_sample
            ):
                dettaglio["ragas"] = scores
        except Exception as exc:  # RAGAS non deve far fallire il benchmark
            ragas_metrics = {}
            ragas_per_sample = []
            ragas_reason = f"ragas_error: {type(exc).__name__}: {exc}"
            print(f"  RAGAS non disponibile: {ragas_reason}")
        finally:
            profiler.imposta(
                "evaluation_judge_duration_s", time.perf_counter() - ragas_started
            )
    else:
        ragas_reason = "retrieval_only" if cfg.retrieval_only else "ragas_disabled"
        profiler.imposta("evaluation_judge_duration_s", None)

    per_question_index_builds = (
        getattr(pipeline._engine, "per_question_index_build_observations", []) or []
    )
    if per_question_index_builds:
        embedding_build_metrics = dict(embedding_build_metrics)
        build_times = [
            float(item["index_construction_s"])
            for item in per_question_index_builds
            if isinstance(item.get("index_construction_s"), (int, float))
            and math.isfinite(float(item["index_construction_s"]))
        ]
        embedding_build_metrics.update({
            "per_question_index_build_observations": len(per_question_index_builds),
            "per_question_index_construction_s_total": sum(build_times),
            "per_question_index_construction_s_mean": (
                sum(build_times) / len(build_times) if build_times else None
            ),
            "per_question_index_construction_s_p90": percentile(build_times, 90),
            "per_question_indexed_chunks_total": sum(
                int(item.get("n_indexed_chunks") or 0)
                for item in per_question_index_builds
            ),
            "per_question_estimated_vector_bytes_total": sum(
                int(item.get("estimated_embedding_vector_bytes_float32") or 0)
                for item in per_question_index_builds
            ),
            "per_question_estimated_text_bytes_total": sum(
                int(item.get("estimated_chunk_text_bytes_utf8") or 0)
                for item in per_question_index_builds
            ),
            "per_question_index_build_scope": (
                "isolated_index_prebuilt_per_task_and_similarity; "
                "shared_by_compatible_dense_hybrid_configs; separately_reported "
                "and included in per-configuration total latency"
            ),
        })

    risultato = {
        "esperimento": esperimento,
        "config": asdict(cfg),
        "k_effettivo": k,
        "candidate_pool": cfg.pool_size,
        "retrieval_mode": cfg.retrieval_mode,
        "num_campioni": len(samples),
        "task_ids": [str(getattr(sample, "task_id", "") or "") for sample in samples],
        "cohort_hash": __import__("hashlib").sha256(
            "\n".join(sorted(str(getattr(sample, "task_id", "") or "") for sample in samples)).encode("utf-8")
        ).hexdigest(),
        "retrieval": retrieval_aggregato,
        "chunking": chunking_aggregate,
        "embedding": embedding_aggregate,
        "embedding_build_metrics": embedding_build_metrics,
        "query_processing": query_processing_aggregate,
        "reranking": reranking_aggregate,
        "generation_metrics": generation_aggregate,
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
            num_samples=len(samples),
            embedding_model=config.EMBED_MODEL,
            llm=config.LLM_MODEL,
            chunker=cfg.chunker,
            retriever=cfg.retrieval,
            reranker=cfg.reranker,
            config_dict=config_dict_run(cfg, dataset_subset=subset,num_samples=len(samples)),
            run_id=run_id,
            dataset_revision=config.RAGBENCH_REVISION,
            task_ids=[str(getattr(sample, "task_id", "") or "") for sample in samples],
            cohort_hash=risultato["cohort_hash"],
            contract_ids=sorted({str(sample.contract_id) for sample in samples if getattr(sample, "contract_id", None)}),
            template_ids=sorted({str(sample.question_template_id) for sample in samples if getattr(sample, "question_template_id", None)}),
        )
        risultato["run_id"] = run_id
        risultato["manifest"] = manifest.to_dict()
        store.salva_risultati(run_id, risultato, dettagli)
        store.salva_legacy(esperimento, risultato, run_id)
        print(f"  run salvata: {store.percorso(run_id)}")

    return risultato
