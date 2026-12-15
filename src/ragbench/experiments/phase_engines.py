"""Independent, artifact-first engines for the RAG benchmark phases.

Chunking, corpus embedding and query processing deliberately do not execute
retrieval, reranking or generation. Downstream phases consume the persisted
outputs produced here.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from statistics import mean
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import generate_phase_configs
from ragbench.datasets import assegna_chunk_ids, costruisci_documenti
from ragbench.evaluation.metrics.chunking import calcola_metriche_chunking
from ragbench.evaluation.metrics.embedding import calcola_metriche_embedding
from ragbench.evaluation.metrics.query_processing import calcola_metriche_query_processing
from ragbench.storage.manager import ExperimentStore, make_result_record
from ragbench.utils.hashing import stable_hash


def _task_id(sample: Any) -> str:
    return str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))


def _dataset_input_id(
    samples: Sequence[Any],
    *,
    dataset_id: str | None = None,
    revision: str | None = None,
    phase: str = "chunking",
    model_name: str | None = None,
) -> str:
    """Fingerprint source content, not only task IDs, for safe artifact reuse."""
    payload = []
    for sample in samples:
        row = {
            "task_id": _task_id(sample),
            "sample_id": str(getattr(sample, "sample_id", "") or ""),
            "question": str(getattr(sample, "question", "") or ""),
        }
        if phase != "query_processing":
            # Chunk boundaries and alignment metrics depend on these source
            # documents and all independently stored annotation variants.
            row.update({
                "documents": [str(value or "") for value in (getattr(sample, "documents", None) or [])],
                "gold_variants": list(getattr(sample, "gold_variants", None) or []),
                "relevant_sentence_ids": list(getattr(sample, "relevant_sentence_ids", None) or []),
                "utilized_sentence_ids": list(getattr(sample, "utilized_sentence_ids", None) or []),
                "verified_reference_answer": getattr(sample, "verified_reference_answer", None),
                "original_generated_response": getattr(sample, "original_generated_response", None),
                "metadata": dict(getattr(sample, "metadata", {}) or {}),
            })
        payload.append(row)
    fingerprint = {
        "schema": "ragbench-source-input-v2",
        "dataset_id": dataset_id,
        "revision": revision,
        "phase": phase,
        "model_name": model_name,
        "samples": payload,
    }
    return "sha256:" + stable_hash(fingerprint, 64)


def _phase_rows(benchmark_config: Any, phase: str,
                configuration_ids: Sequence[str] | None) -> list[dict[str, Any]]:
    all_rows = generate_phase_configs(benchmark_config, phase)
    selected = set(configuration_ids or [])
    known = {str(row["configuration_id"]) for row in all_rows}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown {phase} configuration IDs: {sorted(unknown)}")
    rows = [
        row for row in all_rows
        if row.get("runnable") and (not selected or row["configuration_id"] in selected)
    ]
    if not rows:
        raise ValueError(f"No runnable configurations selected for {phase}.")
    return rows


def _artifact_fingerprint(rows: Sequence[Mapping[str, Any]]) -> str:
    return stable_hash([row["configuration_id"] for row in rows], 64)


def _reusable(store: ExperimentStore, phase: str, names: Sequence[str],
              config_id: str, inputs: Sequence[str]) -> str | None:
    artifacts = [
        store.reusable_artifact(
            phase, name, configuration_id=config_id, input_artifact_ids=inputs
        )
        for name in names
    ]
    return artifacts[names.index("metrics")] if all(artifacts) else None


def _node_record(node: Any, configuration_id: str) -> dict[str, Any]:
    from ragbench.chunking.tokenizer import count_tokens

    metadata = dict(getattr(node, "metadata", {}) or {})
    text = node.get_content() if hasattr(node, "get_content") else str(node)
    return {
        "configuration_id": configuration_id,
        "chunk_id": str(metadata.get("chunk_id") or getattr(node, "node_id", "")),
        "task_id": str(metadata.get("task_id") or ""),
        "question_id": metadata.get("question_id"),
        "document_id": metadata.get("document_id"),
        "doc_idx": metadata.get("doc_idx"),
        "text": text,
        "start_offset": metadata.get("start_offset"),
        "end_offset": metadata.get("end_offset"),
        "token_count": count_tokens(text),
        "sentence_ids": list(metadata.get("sentence_ids") or []),
        "metadata": metadata,
    }


def _chunk_documents_cached(
    documents: Sequence[Any],
    splitter: Any,
    *,
    strategy: str,
    params: Mapping[str, Any],
    cache_model_key: str,
) -> tuple[list[Any], dict[str, int]]:
    """Chunk each unique source document once, restoring per-task provenance.

    Only chunk texts and source offsets are cached here. No corpus vectors are
    generated; semantic chunkers may still use their own internal sentence
    embeddings through the supplied splitter.
    """
    import ragbench.storage.chunk_cache as chunk_cache
    from llama_index.core.schema import TextNode

    excluded_occurrence_keys = {
        "question_id", "doc_idx", "sample_id", "corpus_id", "num_source_docs",
        "document_id", "task_id", "contract_id", "question_template_id",
    }
    groups: dict[str, dict[str, Any]] = {}
    for document in documents:
        source_text = document.get_content()
        group = groups.setdefault(
            source_text,
            {"document": document, "occurrences": []},
        )
        group["occurrences"].append(dict(document.metadata or {}))

    nodes: list[Any] = []
    cache_hits = 0
    unique_documents_chunked = 0
    for source_text, group in groups.items():
        cached = chunk_cache.carica(
            source_text, strategy, dict(params), cache_model_key
        )
        cached_texts = list((cached or {}).get("texts") or [])
        cached_metadata = (cached or {}).get("metadatas")
        cache_is_valid = (
            bool(cached_texts)
            and isinstance(cached_metadata, list)
            and len(cached_metadata) == len(cached_texts)
        )
        if cache_is_valid:
            chunk_texts = [str(value) for value in cached_texts]
            chunk_metadata = [dict(value or {}) for value in cached_metadata]
            cache_hits += 1
        else:
            split_nodes = list(
                splitter.get_nodes_from_documents(
                    [group["document"]], show_progress=False
                )
            )
            chunk_texts = [node.get_content() for node in split_nodes]
            chunk_metadata = [
                {
                    **dict(node.metadata or {}),
                    "_source_start_char_idx": getattr(node, "start_char_idx", None),
                    "_source_end_char_idx": getattr(node, "end_char_idx", None),
                }
                for node in split_nodes
            ]
            if not chunk_texts:
                raise ValueError("A source document produced no chunks.")
            cached_embeddings = (cached or {}).get("embeddings")
            reusable_embeddings = (
                cached_embeddings
                if list((cached or {}).get("texts") or []) == chunk_texts
                and isinstance(cached_embeddings, list)
                and len(cached_embeddings) == len(chunk_texts)
                else None
            )
            chunk_cache.salva(
                source_text,
                strategy,
                dict(params),
                cache_model_key,
                chunk_texts,
                metadatas=chunk_metadata,
                embeddings=reusable_embeddings,
            )
            unique_documents_chunked += 1

        for occurrence in group["occurrences"]:
            for chunk_text, base_metadata in zip(chunk_texts, chunk_metadata):
                clean_metadata = {
                    key: value
                    for key, value in base_metadata.items()
                    if key not in excluded_occurrence_keys
                }
                nodes.append(
                    TextNode(
                        text=chunk_text,
                        metadata={**clean_metadata, **occurrence},
                    )
                )

    return nodes, {
        "unique_source_documents": len(groups),
        "unique_source_documents_chunked": unique_documents_chunked,
        "unique_source_documents_cache_hits": cache_hits,
    }


def _numeric_mean(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = {
        key for row in rows for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    return {
        key: mean(float(row[key]) for row in rows if isinstance(row.get(key), (int, float))
                  and not isinstance(row.get(key), bool)
                  and math.isfinite(float(row[key])))
        for key in sorted(keys)
        if any(isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
               and math.isfinite(float(row[key])) for row in rows)
    }


def _write_phase(store: ExperimentStore, phase: str,
                 rows: Sequence[Mapping[str, Any]],
                 input_artifact_ids: Sequence[str],
                 artifacts: Mapping[str, Sequence[Mapping[str, Any]]],
                 metrics: Sequence[Mapping[str, Any]],
                 summary: Mapping[str, Any]) -> str:
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_ids = {}
    for name, records in artifacts.items():
        artifact_ids[name] = store.write_parquet(
            phase, name, records,
            configuration_id=config_fingerprint,
            input_artifact_ids=input_artifact_ids,
        )
    metrics_id = store.write_parquet(
        phase, "metrics", metrics,
        configuration_id=config_fingerprint,
        input_artifact_ids=input_artifact_ids,
    )
    from .lineage import record_phase_configuration_nodes
    record_phase_configuration_nodes(
        store, phase=phase, rows=rows,
        input_artifact_ids=input_artifact_ids,
        artifact_records=artifacts, metrics_records=metrics,
    )
    store.write_summary(
        phase,
        {
            **dict(summary),
            "phase": phase,
            "configuration_ids": [str(row["configuration_id"]) for row in rows],
            "input_artifact_ids": list(input_artifact_ids),
            "artifact_ids": artifact_ids,
            "metrics_artifact_id": metrics_id,
        },
    )
    store.update_phase_progress(
        phase, status="completed", total_configurations=len(rows),
        completed_configuration_ids=[str(row["configuration_id"]) for row in rows],
    )
    store.clear_checkpoints(phase)
    return metrics_id


def run_chunking_phase(
    samples: Sequence[Any], *, benchmark_config: Any,
    configuration_ids: Sequence[str] | None = None,
    store: ExperimentStore, input_artifact_id: str | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Chunk source documents and evaluate chunk-native metrics only."""
    from ragbench.chunking import crea_splitter
    from ragbench.evaluation.validation import GroundTruthAlignmentEngine
    from ragbench.integrations.llamaindex.indexing import _annota_provenienza
    import ragbench.config as runtime
    from ragbench.integrations.llamaindex.models import get_embed_model

    samples = list(samples)
    rows = _phase_rows(benchmark_config, "chunking", configuration_ids)
    store.update_phase_progress("chunking", status="running", total_configurations=len(rows), completed_configuration_ids=[])
    input_id = input_artifact_id or _dataset_input_id(
        samples,
        dataset_id=benchmark_config.settings.dataset_id,
        revision=benchmark_config.settings.revision,
        phase="chunking",
        model_name=benchmark_config.settings.embedding_model,
    )
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_names = ("eligibility", "chunks", "configuration_summary", "metrics")
    if resume:
        reusable = _reusable(store, "chunking", artifact_names, config_fingerprint, [input_id])
        if reusable:
            store.update_phase_progress(
                "chunking", status="completed", total_configurations=len(rows),
                completed_configuration_ids=[str(item["configuration_id"]) for item in rows],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "chunking",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    documents = costruisci_documenti(samples)
    if not documents:
        raise ValueError("The selected cohort contains no source documents.")
    engine = GroundTruthAlignmentEngine(samples)
    semantic_model = None
    if any(row["strategy"] == "semantic" for row in rows):
        model_name = str(benchmark_config.settings.embedding_model)
        if model_name == runtime.EMBED_MODEL:
            semantic_model = get_embed_model()
        else:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            semantic_model = HuggingFaceEmbedding(model_name=model_name)

    all_chunks: list[dict[str, Any]] = []
    all_metrics: list[dict[str, Any]] = []
    eligibility: list[dict[str, Any]] = []
    configuration_summaries: list[dict[str, Any]] = []
    min_chunks = int(benchmark_config.settings.minimum_chunks_per_question)

    for row in rows:
        configuration_id = str(row["configuration_id"])
        per_config_names = {
            "eligibility": f"eligibility_{configuration_id}",
            "chunks": f"chunks_{configuration_id}",
            "configuration_summary": f"summary_{configuration_id}",
            "metrics": f"metrics_{configuration_id}",
        }
        if resume:
            cached_ids = {
                name: store.reusable_artifact(
                    "chunking",
                    artifact_name,
                    configuration_id=configuration_id,
                    input_artifact_ids=[input_id],
                )
                for name, artifact_name in per_config_names.items()
            }
            if all(cached_ids.values()):
                eligibility.extend(store.read_parquet("chunking", per_config_names["eligibility"]))
                all_chunks.extend(store.read_parquet("chunking", per_config_names["chunks"]))
                configuration_summaries.extend(
                    store.read_parquet("chunking", per_config_names["configuration_summary"])
                )
                all_metrics.extend(store.read_parquet("chunking", per_config_names["metrics"]))
                store.update_phase_progress(
                    "chunking", status="running", total_configurations=len(rows),
                    completed_configuration_ids=[str(item["configuration_id"]) for item in eligibility],
                )
                continue

        strategy = str(row["strategy"])
        params = dict(row["configuration"])
        splitter = crea_splitter(
            strategy,
            embed_model=semantic_model if strategy == "semantic" else None,
            **params,
        )
        config_started = time.perf_counter()
        nodes, chunk_cache_stats = _chunk_documents_cached(
            documents,
            splitter,
            strategy=strategy,
            params=params,
            cache_model_key=str(benchmark_config.settings.embedding_model),
        )
        if not nodes:
            raise ValueError(f"Chunker {row['configuration_id']} produced no chunks.")
        nodes = assegna_chunk_ids(nodes)
        for node in nodes:
            metadata = dict(getattr(node, "metadata", {}) or {})
            metadata["chunker"] = strategy
            metadata["chunker_type"] = strategy
            metadata["chunker_params"] = params
            node.metadata = metadata
        alignment_engine, _ = _annota_provenienza(
            nodes, strategy, params, samples
        )
        by_question: dict[int, list[Any]] = defaultdict(list)
        for node in nodes:
            question_id = int((getattr(node, "metadata", {}) or {}).get("question_id", -1))
            if 0 <= question_id < len(samples):
                by_question[question_id].append(node)

        task_rows: list[dict[str, Any]] = []
        task_chunk_counts: list[int] = []
        for question_id, sample in enumerate(samples):
            task_started = time.perf_counter()
            task = _task_id(sample)
            task_nodes = by_question.get(question_id, [])
            task_chunk_counts.append(len(task_nodes))
            variants = list(getattr(sample, "gold_variants", None) or [])
            variant_metrics: dict[str, Any] = {}
            computed: list[dict[str, Any]] = []
            if variants:
                for variant_index, variant in enumerate(variants, start=1):
                    alignment = alignment_engine.align_index(
                        question_id, task_nodes, gold_variant=variant
                    )
                    metric = calcola_metriche_chunking(
                        list(getattr(sample, "documents", None) or []),
                        task_nodes,
                        target_chunk_size=params.get("chunk_size", params.get("max_chunk_size")),
                        expected_task_id=task,
                        alignment=alignment,
                    )
                    annotator = str(variant.get("annotating_model_name") or "").strip()
                    key = annotator or f"variant_{variant_index}"
                    if key in variant_metrics:
                        key = f"{key}#{variant_index}"
                    variant_metrics[key] = metric
                    computed.append(metric)
            else:
                alignment = alignment_engine.align_index(question_id, task_nodes)
                metric = calcola_metriche_chunking(
                    list(getattr(sample, "documents", None) or []),
                    task_nodes,
                    target_chunk_size=params.get("chunk_size", params.get("max_chunk_size")),
                    expected_task_id=task,
                    alignment=alignment,
                )
                variant_metrics["canonical"] = metric
                computed.append(metric)

            base = dict(computed[0]) if computed else {}
            gold_rows = [dict(item.get("gold") or {}) for item in computed]
            aggregate_gold = _numeric_mean(gold_rows)
            aggregate_gold["evaluable"] = any(bool(item.get("evaluable")) for item in gold_rows)
            aggregate_gold["n_gold_variants"] = len(gold_rows)
            base["gold"] = aggregate_gold
            n_chunks = len(task_nodes)
            elapsed = time.perf_counter() - task_started
            metric_record = make_result_record(
                experiment_id=store.experiment_id,
                example_id=task,
                phase="chunking",
                strategy=strategy,
                configuration_id=str(row["configuration_id"]),
                configuration=params,
                input_artifact_id=input_id,
                output_artifact_id="sha256:" + stable_hash(
                    {"phase": "chunking", "config": row["configuration_id"],
                     "task": task, "metrics": base}, 64
                ),
                metrics={"chunking": base, "chunking_metrics": base,
                         "by_annotator": variant_metrics, "n_chunks": n_chunks},
                execution_time=elapsed,
                model_name=(benchmark_config.settings.embedding_model
                            if strategy == "semantic" else None),
                model_version="configured" if strategy == "semantic" else None,
                status="completed",
            )
            task_rows.append(metric_record)

        configuration_elapsed = time.perf_counter() - config_started
        eligible_config = (
            len(task_chunk_counts) == len(samples)
            and all(count >= min_chunks for count in task_chunk_counts)
        )
        eligibility.append({
            "configuration_id": row["configuration_id"],
            "strategy": strategy,
            "eligible": eligible_config,
            "minimum_chunks_per_question": min(task_chunk_counts) if task_chunk_counts else 0,
            "chunk_counts_by_question": task_chunk_counts,
            "required_minimum": min_chunks,
            "reason": None if eligible_config else "minimum_chunks_per_question_not_met",
        })
        config_chunk_records = (
            [_node_record(node, configuration_id) for node in nodes]
            if eligible_config else []
        )
        if not eligible_config:
            for record in task_rows:
                record["status"] = "skipped"

        metric_sections = [record["metrics"]["chunking"] for record in task_rows]
        gold_sections = [section.get("gold") or {} for section in metric_sections]
        config_summary = {
            "configuration_id": row["configuration_id"],
            "strategy": strategy,
            "eligible": eligible_config,
            "tasks": len(task_rows),
            "total_chunks": sum(task_chunk_counts),
            **chunk_cache_stats,
            "mean_chunks_per_task": (
                mean(task_chunk_counts) if task_chunk_counts else None
            ),
            "mean_gold_span_coverage": (
                mean(float(value["gold_span_coverage"]) for value in gold_sections
                     if isinstance(value.get("gold_span_coverage"), (int, float)))
                if any(isinstance(value.get("gold_span_coverage"), (int, float))
                       for value in gold_sections) else None
            ),
            "mean_gold_span_integrity_single_chunk": (
                mean(float(value["gold_span_integrity_single_chunk"])
                     for value in gold_sections
                     if isinstance(value.get("gold_span_integrity_single_chunk"), (int, float)))
                if any(isinstance(value.get("gold_span_integrity_single_chunk"), (int, float))
                       for value in gold_sections) else None
            ),
            "chunking_elapsed_s": configuration_elapsed,
            "semantic_internal_embedding_s": float(
                getattr(splitter, "embedding_inference_time_s", 0.0)
            ),
            "semantic_internal_embedding_batch_calls": int(
                getattr(splitter, "embedding_batch_calls", 0)
            ),
            "semantic_internal_embeddings_created": int(
                getattr(splitter, "embeddings_created", 0)
            ),
        }
        # Persist every configuration independently before phase aggregation.
        # A resumed run can skip finished chunkers without recomputing them.
        store.write_parquet(
            "chunking", per_config_names["eligibility"], [eligibility[-1]],
            configuration_id=configuration_id, input_artifact_ids=[input_id],
        )
        store.write_parquet(
            "chunking", per_config_names["chunks"], config_chunk_records,
            configuration_id=configuration_id, input_artifact_ids=[input_id],
        )
        store.write_parquet(
            "chunking", per_config_names["configuration_summary"], [config_summary],
            configuration_id=configuration_id, input_artifact_ids=[input_id],
        )
        store.write_parquet(
            "chunking", per_config_names["metrics"], task_rows,
            configuration_id=configuration_id, input_artifact_ids=[input_id],
        )
        store.update_phase_progress(
            "chunking", status="running", total_configurations=len(rows),
            completed_configuration_ids=[str(item["configuration_id"]) for item in eligibility],
        )
        all_chunks.extend(config_chunk_records)
        all_metrics.extend(task_rows)
        configuration_summaries.append(config_summary)

    metrics_id = _write_phase(
        store, "chunking", rows, [input_id],
        {
            "eligibility": eligibility,
            "chunks": all_chunks,
            "configuration_summary": configuration_summaries,
        },
        all_metrics,
        {
            "tasks": len(samples),
            "eligible_configurations": sum(bool(item["eligible"]) for item in eligibility),
            "ineligible_configurations": sum(not bool(item["eligible"]) for item in eligibility),
            "metrics_scope": "chunking_only_no_embedding_index_retrieval_reranking_or_generation",
            "gold_policy": "annotator_variants_evaluated_independently_no_union",
        },
    )
    return {
        "experiment_id": store.experiment_id, "phase": "chunking",
        "results": [], "artifact_id": metrics_id, "directory": str(store.root),
        "eligible_configurations": [x["configuration_id"] for x in eligibility if x["eligible"]],
    }


def run_embedding_phase(
    samples: Sequence[Any], chunk_records: Sequence[Mapping[str, Any]], *,
    benchmark_config: Any, configuration_ids: Sequence[str] | None,
    store: ExperimentStore, input_artifact_id: str, resume: bool = False,
) -> dict[str, Any]:
    """Embed the selected persisted chunks with the single configured model."""
    from ragbench.integrations.llamaindex.models import get_embed_model
    import ragbench.config as runtime
    import ragbench.storage.chunk_cache as chunk_cache

    samples = list(samples)
    chunks = [dict(row) for row in chunk_records]
    if not chunks:
        raise ValueError("Embedding requires persisted chunk records from chunking.")
    rows = _phase_rows(benchmark_config, "embedding", configuration_ids)
    if len(rows) != 1:
        raise ValueError("The embedding phase is intentionally fixed to one model.")
    row = rows[0]
    store.update_phase_progress(
        "embedding", status="running", total_configurations=1,
        completed_configuration_ids=[],
    )
    input_ids = [str(input_artifact_id)]
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_names = ("vectors", "configuration_summary", "metrics")
    if resume:
        reusable = _reusable(store, "embedding", artifact_names, config_fingerprint, input_ids)
        if reusable:
            store.update_phase_progress(
                "embedding", status="completed", total_configurations=1,
                completed_configuration_ids=[str(row["configuration_id"])],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "embedding",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    model_name = str(row["configuration"]["model"])
    unique_texts = sorted({
        str(item.get("text") or "")
        for item in chunks
        if str(item.get("text") or "").strip()
    })
    if not unique_texts:
        raise ValueError("The selected chunk artifact contains no non-empty text.")

    saved_vectors_id = (
        store.reusable_artifact(
            "embedding", "vectors",
            configuration_id=config_fingerprint,
            input_artifact_ids=input_ids,
        )
        if resume else None
    )
    saved_summary_id = (
        store.reusable_artifact(
            "embedding", "configuration_summary",
            configuration_id=config_fingerprint,
            input_artifact_ids=input_ids,
        )
        if resume else None
    )
    saved_summary_rows = (
        store.read_parquet("embedding", "configuration_summary")
        if saved_summary_id else []
    )
    saved_summary = saved_summary_rows[0] if saved_summary_rows else {}

    cache_hits = 0
    missing: list[str] = []
    if saved_vectors_id:
        vector_records = store.read_parquet("embedding", "vectors")
        expected_ids = {str(item.get("chunk_id") or "") for item in chunks}
        actual_ids = [str(item.get("chunk_id") or "") for item in vector_records]
        if set(actual_ids) != expected_ids or len(actual_ids) != len(set(actual_ids)):
            raise ValueError(
                "Persisted embedding vectors do not match the selected chunk artifact."
            )
        if any(str(item.get("embedding_model") or "") != model_name for item in vector_records):
            raise ValueError("Persisted vectors use a different embedding model.")
        embedding_elapsed = float(saved_summary.get("embedding_elapsed_s") or 0.0)
        cache_hits = int(saved_summary.get("cache_hits") or len(unique_texts))
    else:
        if model_name == runtime.EMBED_MODEL:
            model = get_embed_model()
        else:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            model = HuggingFaceEmbedding(model_name=model_name)

        vectors_by_text: dict[str, list[float]] = {}
        for text_value in unique_texts:
            cached = chunk_cache.carica_embedding(text_value, model_name)
            if cached is None:
                missing.append(text_value)
            else:
                vectors_by_text[text_value] = [float(value) for value in cached]
                cache_hits += 1

        embedding_started = time.perf_counter()
        if missing:
            batch_size = max(1, int(row["configuration"].get("batch_size", 64)))
            for offset in range(0, len(missing), batch_size):
                batch_texts = missing[offset : offset + batch_size]
                batch_vectors = model.get_text_embedding_batch(batch_texts)
                if len(batch_vectors) != len(batch_texts):
                    raise ValueError(
                        "Embedding model returned an unexpected number of vectors."
                    )
                # Persist every completed batch; interruptions resume from this cache.
                for text_value, vector in zip(batch_texts, batch_vectors):
                    values = [float(value) for value in vector]
                    vectors_by_text[text_value] = values
                    chunk_cache.salva_embedding(text_value, model_name, values)
        embedding_elapsed = time.perf_counter() - embedding_started

        vector_records = []
        for chunk in chunks:
            text_value = str(chunk.get("text") or "")
            vector = vectors_by_text.get(text_value)
            if vector is None:
                raise ValueError(
                    f"Missing vector for persisted chunk {chunk.get('chunk_id')!r}."
                )
            vector_records.append({
                "configuration_id": row["configuration_id"],
                "chunk_id": str(chunk["chunk_id"]),
                "task_id": str(chunk["task_id"]),
                "question_id": chunk.get("question_id"),
                "embedding_model": model_name,
                "vector": vector,
                "embedding_dimension": len(vector),
                "vector_norm": math.sqrt(sum(float(value) ** 2 for value in vector)),
            })

    by_task: dict[str, list[list[float]]] = defaultdict(list)
    for record in vector_records:
        by_task[str(record.get("task_id") or "")].append(
            [float(value) for value in record.get("vector") or []]
        )

    metrics = []
    unique_texts_by_task = {
        _task_id(sample): {
            str(chunk.get("text") or "")
            for chunk in chunks
            if str(chunk.get("task_id") or "") == _task_id(sample)
            and str(chunk.get("text") or "").strip()
        }
        for sample in samples
    }
    if saved_summary:
        computed_by_task = {
            str(task): int(count)
            for task, count in (saved_summary.get("computed_unique_texts_by_task") or {}).items()
        }
        task_latency_by_id = {
            str(task): float(value)
            for task, value in (saved_summary.get("task_latency_s") or {}).items()
        }
    else:
        # Count shared identical texts once, attributing their embedding cost to
        # the first task in stable dataset order.
        missing_owner: dict[str, str] = {}
        for sample in samples:
            task = _task_id(sample)
            for text_value in sorted(unique_texts_by_task.get(task, set())):
                if text_value in missing and text_value not in missing_owner:
                    missing_owner[text_value] = task
        computed_by_task: dict[str, int] = defaultdict(int)
        for owner in missing_owner.values():
            computed_by_task[owner] += 1
        task_latency_by_id = {
            task: embedding_elapsed * count / len(missing)
            for task, count in computed_by_task.items()
        } if missing else {}

    for sample in samples:
        task = _task_id(sample)
        vectors = by_task.get(task, [])
        task_missing = computed_by_task.get(task, 0)
        task_elapsed = task_latency_by_id.get(task, 0.0)
        diagnostic = calcola_metriche_embedding(vectors, n_input_texts=len(vectors))
        diagnostic.update({
            "embedding_model": model_name,
            "embedding_latency_s": task_elapsed,
            "embedding_throughput_unique_texts_s": (
                task_missing / task_elapsed if task_elapsed > 0 else None
            ),
            "unique_texts_in_task": len(unique_texts_by_task.get(task, set())),
            "computed_unique_texts_in_task": task_missing,
        })
        metrics.append(make_result_record(
            experiment_id=store.experiment_id,
            example_id=task,
            phase="embedding",
            strategy="dense",
            configuration_id=str(row["configuration_id"]),
            configuration=dict(row["configuration"]),
            input_artifact_id=input_artifact_id,
            output_artifact_id="sha256:" + stable_hash(
                {"phase": "embedding", "config": row["configuration_id"],
                 "task": task, "diagnostics": diagnostic}, 64
            ),
            metrics={"embedding": diagnostic, "embedding_metrics": diagnostic},
            execution_time=task_elapsed,
            model_name=model_name,
            model_version="configured",
            status="completed",
        ))

    dimension_values = sorted({int(item["embedding_dimension"]) for item in vector_records})
    summary = saved_summary_rows or [{
        "configuration_id": row["configuration_id"],
        "embedding_model": model_name,
        "chunks": len(vector_records),
        "unique_texts": len(unique_texts),
        "computed_unique_texts": len(missing),
        "cache_hits": cache_hits,
        "embedding_elapsed_s": embedding_elapsed,
        "throughput_unique_texts_s": len(missing) / embedding_elapsed if embedding_elapsed > 0 else None,
        "embedding_dimensions": dimension_values,
        "invalid_vectors": sum(
            1 for item in vector_records
            if not item["vector"] or any(not math.isfinite(float(x)) for x in item["vector"])
        ),
        "computed_unique_texts_by_task": dict(computed_by_task),
        "task_latency_s": dict(task_latency_by_id),
    }]
    metrics_id = _write_phase(
        store, "embedding", rows, input_ids,
        {"vectors": vector_records, "configuration_summary": summary},
        metrics,
        {
            "tasks": len(samples), "chunks_embedded": len(vector_records),
            "unique_texts": len(unique_texts), "cache_hits": cache_hits,
            "computed_unique_texts": len(missing),
            "embedding_model": model_name,
            "metrics_scope": "corpus_chunk_vectors_only_no_retrieval_ranking_or_generation",
        },
    )
    return {
        "experiment_id": store.experiment_id, "phase": "embedding",
        "results": [], "artifact_id": metrics_id, "directory": str(store.root),
        "embedding_configuration_id": row["configuration_id"],
        "embedding_model": model_name,
    }


def run_query_processing_phase(
    samples: Sequence[Any], *, benchmark_config: Any,
    configuration_ids: Sequence[str] | None = None,
    store: ExperimentStore, resume: bool = False,
) -> dict[str, Any]:
    """Transform questions only; do not build an index or invoke retrieval."""
    from llama_index.core import QueryBundle
    from ragbench.integrations.llamaindex.models import get_llm
    from ragbench.query_processing.factory import costruisci_query_transform

    samples = list(samples)
    rows = _phase_rows(benchmark_config, "query_processing", configuration_ids)
    store.update_phase_progress(
        "query_processing", status="running", total_configurations=len(rows),
        completed_configuration_ids=[],
    )
    input_id = _dataset_input_id(
        samples,
        dataset_id=benchmark_config.settings.dataset_id,
        revision=benchmark_config.settings.revision,
        phase="query_processing",
        model_name=benchmark_config.settings.llm,
    )
    config_fingerprint = _artifact_fingerprint(rows)
    artifact_names = ("transformed_queries", "configuration_summary", "metrics")
    if resume:
        reusable = _reusable(store, "query_processing", artifact_names, config_fingerprint, [input_id])
        if reusable:
            store.update_phase_progress(
                "query_processing", status="completed", total_configurations=len(rows),
                completed_configuration_ids=[str(item["configuration_id"]) for item in rows],
            )
            return {
                "experiment_id": store.experiment_id, "phase": "query_processing",
                "results": [], "artifact_id": reusable,
                "directory": str(store.root), "resumed": True,
            }

    transformed_rows: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for row in rows:
        configuration_id = str(row["configuration_id"])
        strategy = str(row["strategy"])
        params = dict(row["configuration"])
        checkpoint_fingerprint = stable_hash(
            {"input_artifact_id": input_id, "configuration_id": configuration_id}, 64
        )
        checkpoint = (
            store.read_checkpoint(
                "query_processing", configuration_id, checkpoint_fingerprint
            )
            if resume else None
        ) or {}
        config_transformed_rows = list(checkpoint.get("transformed_queries") or [])
        config_metric_rows = list(checkpoint.get("metrics") or [])
        completed_tasks = {
            str(item.get("example_id") or "")
            for item in config_transformed_rows
        }
        # Do not initialize (or load) the LLM transform for a configuration
        # whose tasks have all been restored from the checkpoint.
        transform = (
            costruisci_query_transform(strategy, get_llm, **params)
            if len(completed_tasks) < len(samples)
            else None
        )
        # Reconstitute the phase aggregate from the checkpoint before processing
        # only the tasks not already completed.
        transformed_rows.extend(config_transformed_rows)
        metrics.extend(config_metric_rows)
        config_started = time.perf_counter()
        successful = sum(bool(item.get("transform_success")) for item in config_transformed_rows)
        config_latencies = [
            float((item.get("metrics") or {}).get("query_processing", {}).get("transform_latency_s") or 0.0)
            for item in config_metric_rows
        ]
        pending_since_checkpoint = 0
        for sample in samples:
            task = _task_id(sample)
            if task in completed_tasks:
                continue
            question = str(getattr(sample, "question", "") or "")
            started = time.perf_counter()
            error = None
            subquestions: list[str] = []
            transformed = question
            try:
                if transform is not None:
                    bundle = transform.run(QueryBundle(query_str=question))
                    transformed = str(bundle.query_str or question)
                    subquestions = list(getattr(transform, "last_subquestions", None) or [])
                success = bool(transformed.strip())
                if not success:
                    transformed = question
                    error = "empty_transformed_query"
            except Exception as exc:
                success = False
                error = f"{type(exc).__name__}: {exc}"
                transformed = question
                subquestions = []
            elapsed = time.perf_counter() - started
            config_latencies.append(elapsed)
            successful += int(success)
            diagnostic = calcola_metriche_query_processing(
                question, transformed, subquestions, []
            )
            diagnostic.update({
                "transform_success": 1.0 if success else 0.0,
                "transform_latency_s": elapsed,
                "transform_error": error,
                "strategy": strategy,
            })
            transformed_record = {
                "configuration_id": configuration_id,
                "example_id": task,
                "original_query": question,
                "transformed_query": transformed,
                "subquestions": subquestions,
                "transform_success": success,
                "transform_error": error,
            }
            transformed_rows.append(transformed_record)
            config_transformed_rows.append(transformed_record)
            metric_record = make_result_record(
                experiment_id=store.experiment_id,
                example_id=task,
                phase="query_processing",
                strategy=strategy,
                configuration_id=configuration_id,
                configuration=params,
                input_artifact_id=input_id,
                output_artifact_id="sha256:" + stable_hash(
                    {"phase": "query_processing", "config": row["configuration_id"],
                     "task": task, "transformed_query": transformed,
                     "subquestions": subquestions}, 64
                ),
                metrics={"query_processing": diagnostic,
                          "query_processing_metrics": diagnostic},
                execution_time=elapsed,
                model_name=benchmark_config.settings.llm,
                model_version="configured",
                status="completed",
            )
            metrics.append(metric_record)
            config_metric_rows.append(metric_record)
            completed_tasks.add(task)
            pending_since_checkpoint += 1
            if pending_since_checkpoint >= 25:
                store.write_checkpoint(
                    "query_processing", configuration_id, checkpoint_fingerprint,
                    {
                        "transformed_queries": config_transformed_rows,
                        "metrics": config_metric_rows,
                    },
                )
                pending_since_checkpoint = 0
        store.write_checkpoint(
            "query_processing", configuration_id, checkpoint_fingerprint,
            {
                "transformed_queries": config_transformed_rows,
                "metrics": config_metric_rows,
            },
        )
        config_elapsed = sum(config_latencies)
        store.update_phase_progress(
            "query_processing", status="running", total_configurations=len(rows),
            completed_configuration_ids=[
                str(item["configuration_id"]) for item in summaries
            ] + [configuration_id],
        )
        summaries.append({
            "configuration_id": row["configuration_id"],
            "strategy": strategy,
            "tasks": len(samples),
            "successful_transforms": successful,
            "transform_success_rate": successful / len(samples) if samples else None,
            "mean_transform_latency_s": mean(config_latencies) if config_latencies else None,
            "total_transform_latency_s": sum(config_latencies),
            "configuration_elapsed_s": config_elapsed,
        })

    metrics_id = _write_phase(
        store, "query_processing", rows, [input_id],
        {"transformed_queries": transformed_rows, "configuration_summary": summaries},
        metrics,
        {
            "tasks": len(samples),
            "configurations": len(rows),
            "metrics_scope": "query_transformation_only_no_retrieval_reranking_or_generation",
            "selection_note": "Transform success and latency are operational metrics; semantic quality is measured downstream in retrieval.",
        },
    )
    return {
        "experiment_id": store.experiment_id, "phase": "query_processing",
        "results": [], "artifact_id": metrics_id, "directory": str(store.root),
    }


def prepare_embedding_input(
    store: ExperimentStore, samples: Sequence[Any],
    chunk_input: Mapping[str, Any], configuration_id: str | None = None,
) -> dict[str, Any]:
    """Return one verified vector set whose input is the selected chunk artifact."""
    stage = store.metadata.get("stages", {}).get("embedding/vectors")
    metrics_stage = store.metadata.get("stages", {}).get("embedding/metrics")
    if not stage or not metrics_stage or stage.get("status") != "completed" or metrics_stage.get("status") != "completed":
        raise ValueError("A completed embedding phase is required before retrieval.")
    chunk_artifact_id = str(chunk_input.get("artifact_id") or "")
    if chunk_artifact_id not in (stage.get("input_artifact_ids") or []):
        raise ValueError("Saved vectors were computed from a different chunk artifact.")
    metrics = store.read_parquet("embedding", "metrics")
    available = {
        str(row.get("configuration_id") or "")
        for row in metrics if row.get("configuration_id")
    }
    if configuration_id is None:
        if len(available) != 1:
            raise ValueError("Embedding configuration must be selected explicitly.")
        configuration_id = next(iter(available))
    if configuration_id not in available:
        raise ValueError(f"Embedding configuration {configuration_id!r} is not available.")
    records = [
        row for row in store.read_parquet("embedding", "vectors")
        if str(row.get("configuration_id") or "") == configuration_id
    ]
    selected_chunks = list(chunk_input.get("records") or [])
    expected = {str(row.get("chunk_id") or "") for row in selected_chunks}
    actual = [str(row.get("chunk_id") or "") for row in records]
    if not expected or set(actual) != expected or len(actual) != len(set(actual)):
        raise ValueError("Embedding vectors do not form a one-to-one match with selected chunks.")
    expected_tasks = {_task_id(sample) for sample in samples}
    actual_tasks = {str(row.get("task_id") or "") for row in records}
    if not actual_tasks.issubset(expected_tasks):
        raise ValueError("Embedding artifact contains vectors outside the current task cohort.")
    artifact_id = store.write_parquet(
        "embedding", f"selected_vectors_{configuration_id}", records,
        configuration_id=configuration_id,
        input_artifact_ids=[str(stage["artifact_id"]), chunk_artifact_id],
    )
    return {
        "configuration_id": configuration_id,
        "artifact_id": artifact_id,
        "records": records,
    }
