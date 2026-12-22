"""User-facing stage and benchmark execution using the canonical library."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

import ragbench.config as runtime
from ragbench.core import (
    BenchmarkConfig,
    generate_phase_configs,
    load_benchmark_config,
    preflight,
)
from ragbench.experiments.base import profilo_subset
from ragbench.experiments.scheduler import ordered_phases, select_chunk_records
from ragbench.datasets.normalization import generation_model_family
from ragbench.pipeline.types import ConfigEsperimento
from ragbench.storage.manager import ExperimentStore, make_result_record
from ragbench.utils.hashing import stable_hash


_SHARED_PIPELINE_COMPONENTS: OrderedDict[str, Any] = OrderedDict()
_SHARED_PIPELINE_COMPONENTS_LIMIT = 4


def clear_shared_pipeline_component_cache() -> None:
    """Release cached strategy components after the final prerequisite branch."""
    _SHARED_PIPELINE_COMPONENTS.clear()


def _shared_pipeline_component_key(cfg: ConfigEsperimento) -> str:
    """Stable identity for heavyweight components shared by technique configs."""
    import ragbench.config as active_runtime

    relevant = {
        name: getattr(cfg, name, None)
        for name in (
            "reranker",
            "reranker_model",
            "reranker_scoring_method",
            "rerank_top_n",
            "query_transform",
            "query_processing_kwargs",
            "prompting",
            "prompting_kwargs",
            "retrieval_only",
        )
    }
    relevant["embedding_model"] = getattr(active_runtime, "EMBED_MODEL", None)
    relevant["llm_model"] = getattr(active_runtime, "LLM_MODEL", None)
    relevant["llm_context_window"] = getattr(active_runtime, "LLM_CONTEXT_WINDOW", None)
    return stable_hash(relevant, 32)


def _shared_pipeline_components(cfg: ConfigEsperimento, builder: Any) -> Any:
    """Reuse heavyweight strategy/model objects across prerequisite branches."""
    key = _shared_pipeline_component_key(cfg)
    cached = _SHARED_PIPELINE_COMPONENTS.get(key)
    if cached is not None:
        _SHARED_PIPELINE_COMPONENTS.move_to_end(key)
        return cached
    components = builder(cfg)
    _SHARED_PIPELINE_COMPONENTS[key] = components
    _SHARED_PIPELINE_COMPONENTS.move_to_end(key)
    while len(_SHARED_PIPELINE_COMPONENTS) > _SHARED_PIPELINE_COMPONENTS_LIMIT:
        _SHARED_PIPELINE_COMPONENTS.popitem(last=False)
    return components


def _resolve_phase_plan(
    *,
    benchmark_config: BenchmarkConfig,
    phase: str,
    subset: str,
    configuration_ids: Sequence[str] | None,
    retrieval_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[ConfigEsperimento]]:
    """Resolve runnable phase configurations (pure selection/validation)."""
    if subset not in benchmark_config.settings.subsets:
        raise ValueError(f"Unsupported subset {subset!r}.")
    all_rows = generate_phase_configs(benchmark_config, phase)
    rows = all_rows
    selected = set(configuration_ids or [])
    if selected:
        by_id = {row["configuration_id"]: row for row in rows}
        unknown = selected - set(by_id)
        if unknown:
            raise ValueError(f"Unknown {phase} configuration IDs: {sorted(unknown)}")
        invalid = [
            f"{config_id}: {by_id[config_id]['reason']}"
            for config_id in sorted(selected)
            if not by_id[config_id]["runnable"]
        ]
        if invalid:
            raise ValueError(f"Selected {phase} configurations are not runnable: {invalid}")
    rows = [
        row
        for row in rows
        if row["runnable"] and (not selected or row["configuration_id"] in selected)
    ]
    profile = profilo_subset(subset)
    configs = [
        _stage_config(row, profile=profile, retrieval_mode=retrieval_mode)
        for row in rows
    ]
    if not configs:
        raise ValueError(f"No runnable configurations selected for {phase}.")
    return all_rows, rows, configs


def _stage_config(
    row: Mapping[str, Any],
    *,
    profile: Mapping[str, Any],
    retrieval_mode: str,
) -> ConfigEsperimento:
    phase = row["phase"]
    strategy = row["strategy"]
    values = row["configuration"]
    chunker = "recursive"
    chunker_kwargs = {
        "chunk_size": profile["chunk_size"],
        "chunk_overlap": profile["chunk_overlap"],
    }
    retrieval = "hybrid"
    top_k = profile["top_k"]
    cfg: dict[str, Any] = {
        "nome": row["configuration_id"],
        "chunker": chunker,
        "chunker_kwargs": chunker_kwargs,
        "retrieval": retrieval,
        "top_k": top_k,
        "retrieval_mode": retrieval_mode,
        "retrieval_only": phase != "prompting",
    }

    if phase == "chunking":
        cfg["chunker"] = strategy
        if strategy in {"fixed", "recursive", "sentence"} and "chunk_size" in values:
            cfg["chunker_kwargs"] = {
                key: value
                for key, value in values.items()
                if key in {"chunk_size", "chunk_overlap", "separators", "overlap_sentences"}
            }
        elif strategy == "sentence":
            cfg["chunker_kwargs"] = {
                "sentences_per_chunk": values["sentences_per_chunk"],
                "overlap_sentences": values["overlap_sentences"],
            }
        elif strategy == "semantic":
            cfg["chunker_kwargs"] = {
                "similarity_threshold": values["similarity_threshold"],
                "buffer_size": values["buffer_size"],
            }
            if "max_chunk_size" in values:
                cfg["chunker_kwargs"]["max_chunk_size"] = values["max_chunk_size"]
        elif strategy == "sentence_window":
            cfg["chunker_kwargs"] = {"window_size": values["window_size"]}
        elif strategy == "hierarchical":
            cfg["chunker_kwargs"] = {
                "chunk_sizes": list(values["chunk_sizes"]),
                "chunk_overlap": values["chunk_overlap"],
            }
    elif phase == "retrieval":
        cfg["retrieval"] = strategy
        cfg["top_k"] = values["top_k"]
        cfg["candidate_k"] = values["candidate_k"]
        if strategy == "dense":
            cfg["retrieval_similarity"] = values["similarity"]
        elif strategy == "hybrid":
            cfg["hybrid_fusion"] = values["fusion"]
            cfg["dense_weight"] = values["dense_weight"]
            cfg["weighted_fusion_method"] = values.get(
                "weighted_method", "normalized_scores"
            )
    elif phase == "reranking":
        cfg["top_k"] = values["final_k"]
        cfg["rerank_top_n"] = values["final_k"]
        cfg["reranker"] = strategy
        if "candidate_k" in values:
            cfg["candidate_k"] = int(values["candidate_k"])
        cfg["reranker_model"] = (
            values["models"] if strategy == "cross_encoder" else None
        )
        cfg["reranker_scoring_method"] = values.get(
            "scoring_methods", "relevance_score"
        )
    elif phase == "query_processing":
        query_values = dict(values)
        if "methods" in query_values and "method" not in query_values:
            query_values["method"] = query_values.pop("methods")
        cfg["query_transform"] = "hyde" if strategy == "hyde" else strategy
        cfg["query_processing_kwargs"] = query_values
    elif phase == "prompting":
        cfg["prompting"] = strategy
        cfg["prompting_kwargs"] = {
            key: value
            for key, value in values.items()
            if key == "examples_count"
        }
        if "templates" in values:
            cfg["prompting_kwargs"]["template"] = values["templates"]
        if strategy == "query_decomposition":
            cfg["query_transform"] = "decomposition"
            cfg["query_processing_kwargs"] = {
                "max_subqueries": int(values.get("max_subqueries", 3))
            }
    else:
        raise ValueError(f"Unknown phase {phase!r}.")

    return ConfigEsperimento(**cfg)


def _chunk_record(node: Any, configuration_id: str) -> dict[str, Any]:
    metadata = dict(getattr(node, "metadata", {}) or {})
    return {
        "configuration_id": configuration_id,
        "chunk_id": str(metadata.get("chunk_id") or getattr(node, "node_id", "")),
        "task_id": str(metadata.get("task_id") or ""),
        "question_id": metadata.get("question_id"),
        "document_id": metadata.get("document_id"),
        "doc_idx": metadata.get("doc_idx"),
        "text": node.get_content() if hasattr(node, "get_content") else str(node),
        "start_offset": metadata.get("start_offset"),
        "end_offset": metadata.get("end_offset"),
        "sentence_ids": list(metadata.get("sentence_ids") or []),
        "metadata": metadata,
    }


def _phase_records(
    phase: str,
    row: Mapping[str, Any],
    result: Mapping[str, Any],
    *,
    experiment_id: str,
    input_artifact_id: str,
    model_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records = []
    rankings = []
    for detail in result.get("dettagli") or []:
        example_id = str(detail.get("task_id") or detail.get("sample_id") or "")
        raw_gold_variants = list(detail.get("gold_variants") or [])
        by_annotator: dict[str, dict[str, Any]] = {}
        gold_variant_metadata = []
        for variant_index, variant in enumerate(raw_gold_variants, start=1):
            source_generators = list(variant.get("source_generators") or [])
            source_generation_models = [
                item.get("generation_model_name")
                for item in source_generators
                if item.get("generation_model_name")
            ]
            generation_model = generation_model_family(
                variant.get("generation_model_name")
                or (source_generation_models[0] if len(set(source_generation_models)) == 1 else None)
                or variant.get("annotator")
                or variant.get("annotating_model_name")
                or f"variant_{variant_index}"
            )
            annotator = generation_model
            key = generation_model or f"variant_{variant_index}"
            if key in by_annotator:
                key = f"{key}#{variant_index}"
            chunking_gold = (variant.get("chunking") or {}).get("gold")
            embedding_gold = variant.get("embedding") or {}
            embedding_gold_fields = (
                "positive_non_gold_similarity_gap",
                "mean_positive_similarity",
                "mean_non_gold_pair_similarity",
                "n_positive_pairs",
                "n_non_gold_pairs",
                "positive_non_gold_similarity_gap_reason",
                "positive_negative_margin",
                "mean_negative_similarity",
                "n_negative_pairs",
                "n_vectors_without_chunk_alignment",
                "positive_negative_margin_reason",
                "n_total_candidate_pairs",
                "n_sampled_candidate_pairs",
                "n_valid_cosine_pairs",
                "pair_sampling_fraction",
                "pair_sampling_seed",
                "pair_sampling_strategy",
                "similarity_scope",
                "similarity_interpretation",
            )
            variant_metrics = {
                "chunking": {"gold": chunking_gold} if chunking_gold is not None else None,
                "embedding": {
                    key: embedding_gold[key]
                    for key in embedding_gold_fields
                    if key in embedding_gold
                },
                "retrieval": variant.get("retrieval"),
                "candidate_pool": variant.get("candidate_pool_retrieval"),
                "retrieval_before_reranking": variant.get("retrieval_before_reranking"),
                "retrieval_before_context_budget": variant.get("retrieval_before_context_budget"),
                "retrieval_deltas": variant.get("retrieval_deltas"),
                "evidence": variant.get("evidence"),
                "evidence_before_context_budget": variant.get("evidence_before_context_budget"),
            }
            by_annotator[key] = {
                name: value
                for name, value in variant_metrics.items()
                if value is not None
            }
            gold_variant_metadata.append({
                "annotator": key,
                "generation_model_name": key,
                "source_sample_id": variant.get("source_sample_id"),
                "gold_sentence_ids": list(variant.get("gold_sentence_ids") or []),
                "gold_chunk_ids": list(variant.get("gold_chunk_ids") or []),
                "evaluable": variant.get("evaluable"),
                "reason": variant.get("reason"),
                "unmapped_gold_sentence_ids": list(
                    variant.get("unmapped_gold_sentence_ids") or []
                ),
            })
        task_metadata = {
            "question": detail.get("question"),
            "contract_id": detail.get("contract_id"),
            "question_template_id": detail.get("question_template_id"),
            "gold_variants": gold_variant_metadata,
            "annotation_variant_count": len(raw_gold_variants),
            "annotation_split_enabled": len(raw_gold_variants) > 1,
        }
        # A phase record contains its own metrics and only the upstream
        # diagnostics needed to explain its delta; earlier phases are linked
        # by artifact IDs rather than recomputed here.
        if phase == "retrieval":
            metrics = {
                "retrieval": detail.get("retrieval"),
                "candidate_pool": detail.get("candidate_pool_retrieval"),
                "evidence": detail.get("evidence_diagnostics"),
                "by_annotator": by_annotator,
                "annotation_variant_count": len(raw_gold_variants),
                "timings": detail.get("timings"),
                "task_metadata": task_metadata,
            }
        elif phase == "reranking":
            metrics = {
                "reranking": detail.get("reranking_metrics"),
                "retrieval": detail.get("retrieval"),
                "retrieval_before_reranking": detail.get("retrieval_before_reranking"),
                "retrieval_deltas": detail.get("retrieval_deltas"),
                "evidence": detail.get("evidence_diagnostics"),
                "by_annotator": by_annotator,
                "annotation_variant_count": len(raw_gold_variants),
                "timings": detail.get("timings"),
                "task_metadata": task_metadata,
            }
        else:
            metrics = {
                "generation": detail.get("generation_metrics"),
                "ragas": detail.get("ragas") or detail.get("ragas_metrics"),
                "timings": detail.get("timings"),
                "task_metadata": task_metadata,
            }
        record_output_id = stable_hash(
            {
                "phase": phase,
                "configuration_id": row["configuration_id"],
                "detail": detail,
            }
        )
        record = make_result_record(
            experiment_id=experiment_id,
            example_id=example_id,
            phase=phase,
            strategy=str(row["strategy"]),
            configuration_id=str(row["configuration_id"]),
            configuration=dict(row["configuration"]),
            input_artifact_id=input_artifact_id,
            output_artifact_id=record_output_id,
            metrics=metrics,
            execution_time=float(detail.get("total_latency_s") or 0.0),
            model_name=model_name,
            model_version="configured",
            status="completed",
        )
        completed_at = result.get("_benchmark_completed_at")
        if isinstance(completed_at, str) and completed_at:
            record["timestamp"] = completed_at
        records.append(record)
        ranking_items = (
            detail.get("candidate_pool")
            if phase == "retrieval" and detail.get("candidate_pool") is not None
            else detail.get("retrieved")
        ) or []
        for item in ranking_items:
            rankings.append(
                {
                    "configuration_id": row["configuration_id"],
                    "example_id": example_id,
                    "transformed_query": detail.get("transformed_query"),
                    "subquestions": detail.get("subquestions"),
                    **item,
                }
            )
    return records, rankings


def _validate_phase_task_coverage(
    phase: str,
    configuration_id: str,
    result: Mapping[str, Any],
    samples: Sequence[Any],
) -> None:
    """Reject completed phase results unless every selected task has one detail row."""
    details = result.get("dettagli")
    expected_count = len(samples)
    if expected_count == 0:
        raise ValueError(
            f"{phase}/{configuration_id} cannot be completed: the selected cohort is empty."
        )
    if not isinstance(details, list):
        raise ValueError(
            f"{phase}/{configuration_id} cannot be completed: per-task details "
            f"are missing (expected {expected_count} rows)."
        )
    if len(details) != expected_count:
        raise ValueError(
            f"{phase}/{configuration_id} cannot be completed: expected "
            f"{expected_count} per-task metric rows, received {len(details)}. "
            "The configuration result/checkpoint is incomplete."
        )

    expected_ids = [
        str(getattr(sample, "task_id", None) or getattr(sample, "sample_id", None) or "")
        for sample in samples
    ]
    actual_ids = [
        str(detail.get("task_id") or detail.get("sample_id") or "")
        if isinstance(detail, Mapping) else ""
        for detail in details
    ]
    if all(expected_ids) and actual_ids != expected_ids:
        raise ValueError(
            f"{phase}/{configuration_id} cannot be completed: per-task result IDs "
            "do not match the selected cohort in the expected order."
        )
    if any(not task_id for task_id in actual_ids):
        raise ValueError(
            f"{phase}/{configuration_id} cannot be completed: at least one task "
            "metric row has no task_id/sample_id."
        )


def _write_stage(
    store: ExperimentStore,
    phase: str,
    rows: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    *,
    input_artifact_id: str,
    configuration_id: str,
    model_name: str,
    chunks: Sequence[Mapping[str, Any]] = (),
    excluded_configurations: Sequence[Mapping[str, Any]] = (),
    selected_configuration_count: int | None = None,
    total_configuration_count: int | None = None,
    input_artifact_ids: Sequence[str] | None = None,
    upstream_configuration_id: str | None = None,
    metrics_records_override: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    artifact_inputs = list(input_artifact_ids or [input_artifact_id])
    by_name = {row["configuration_id"]: row for row in rows}
    all_records: list[dict[str, Any]] = []
    all_rankings: list[dict[str, Any]] = []
    all_retrieved: list[dict[str, Any]] = []
    query_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    answer_rows: list[dict[str, Any]] = []
    for result in results:
        cfg_name = str((result.get("config") or {}).get("nome", ""))
        row = by_name.get(cfg_name)
        if row is None:
            continue
        records, rankings = _phase_records(
            phase,
            row,
            result,
            experiment_id=store.experiment_id,
            input_artifact_id=input_artifact_id,
            model_name=model_name,
        )
        all_records.extend(records)
        all_rankings.extend(rankings)
        for detail in result.get("dettagli") or []:
            common = {
                "configuration_id": row["configuration_id"],
                "example_id": str(
                    detail.get("task_id") or detail.get("sample_id") or ""
                ),
            }
            if phase == "retrieval":
                all_retrieved.extend(
                    {
                        **common,
                        "transformed_query": detail.get("transformed_query"),
                        "subquestions": detail.get("subquestions"),
                        **item,
                    }
                    for item in (detail.get("retrieved") or [])
                )
            if phase == "query_processing":
                query_rows.append(
                    {
                        **common,
                        "original_query": detail.get("question"),
                        "transformed_query": detail.get("transformed_query"),
                        "subquestions": detail.get("subquestions"),
                    }
                )
            elif phase == "prompting":
                prompt_rows.append(
                    {
                        **common,
                        "question": detail.get("question"),
                        "context": [
                            item.get("text", "")
                            for item in detail.get("retrieved") or []
                        ],
                        "prompt_strategy": row["strategy"],
                        "configuration": row["configuration"],
                        "rendered_prompts": list(detail.get("generation_prompts") or []),
                        "prompt_capture_status": detail.get("prompt_capture_status"),
                        "llm_model": detail.get("llm_model") or model_name,
                        "prompt_event_count": len(detail.get("generation_prompts") or []),
                    }
                )
                answer_rows.append(
                    {
                        **common,
                        "answer": detail.get("answer"),
                        "reference_answer": detail.get("verified_reference_answer"),
                        "metrics": detail.get("generation_metrics"),
                        "prompt_capture_status": detail.get("prompt_capture_status"),
                    }
                )
            elif phase == "reranking":
                before = detail.get("candidate_ids") or []
                after = [
                    item.get("chunk_id")
                    for item in (
                        detail.get("pre_budget_retrieved")
                        or detail.get("retrieved")
                        or []
                    )
                ]
                all_rankings.extend(
                    {
                        **common,
                        "stage": "before",
                        "transformed_query": detail.get("transformed_query"),
                        "subquestions": detail.get("subquestions"),
                        "chunk_id": chunk_id,
                        "rank": rank,
                    }
                    for rank, chunk_id in enumerate(before, start=1)
                )
                all_rankings.extend(
                    {
                        **common,
                        "stage": "after",
                        "transformed_query": detail.get("transformed_query"),
                        "subquestions": detail.get("subquestions"),
                        "chunk_id": chunk_id,
                        "rank": rank,
                    }
                    for rank, chunk_id in enumerate(after, start=1)
                )

    if metrics_records_override is not None:
        all_records = [dict(record) for record in metrics_records_override]

    if phase == "chunking":
        store.write_parquet(
            phase,
            "eligibility",
            list(excluded_configurations),
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
        store.write_parquet(
            phase,
            "chunks",
            chunks,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
    if phase == "query_processing":
        store.write_parquet(
            phase,
            "transformed_queries",
            query_rows,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
    if phase == "retrieval":
        store.write_parquet(
            phase,
            "candidate_pool",
            all_rankings,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
        store.write_parquet(
            phase,
            "retrieved_chunks",
            all_retrieved,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
        store.write_parquet(
            phase,
            "rankings",
            all_rankings,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
    if phase == "reranking":
        store.write_parquet(
            phase,
            "rankings_before",
            [row for row in all_rankings if row.get("stage") == "before"],
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
        store.write_parquet(
            phase,
            "rankings_after",
            [row for row in all_rankings if row.get("stage") == "after"],
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
    if phase == "prompting":
        store.write_parquet(
            phase,
            "prompts",
            prompt_rows,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
        store.write_parquet(
            phase,
            "generated_answers",
            answer_rows,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_inputs,
        )
    artifact_id = store.write_parquet(
        phase,
        "metrics",
        all_records,
        configuration_id=configuration_id,
        input_artifact_ids=artifact_inputs,
    )
    from .lineage import record_phase_configuration_nodes
    phase_artifact_names = {
        "retrieval": ("candidate_pool", "retrieved_chunks", "rankings"),
        "reranking": ("rankings_before", "rankings_after"),
        "prompting": ("prompts", "generated_answers"),
    }.get(phase, ())
    phase_artifacts = {name: store.read_parquet(phase, name) for name in phase_artifact_names}
    with store.batch_metadata_writes():
        record_phase_configuration_nodes(
            store, phase=phase, rows=rows, input_artifact_ids=artifact_inputs,
            artifact_records=phase_artifacts, metrics_records=all_records,
        )
    if phase in {"retrieval", "reranking"}:
        evaluable = sum(
            bool(
                (record.get("metrics", {}).get("retrieval") or {})
                .get("sentence", {})
                .get("evaluable")
            )
            for record in all_records
        )
        coverage = [
            (record.get("metrics", {}).get("evidence") or {}).get("token_coverage_at_k")
            for record in all_records
            if (record.get("metrics", {}).get("evidence") or {}).get("token_coverage_at_k")
            is not None
        ]
        per_configuration: dict[str, dict[str, Any]] = {}
        for record in all_records:
            config_id = str(record["configuration_id"])
            summary = per_configuration.setdefault(
                config_id,
                {
                    "configuration_id": config_id,
                    "strategy": record["strategy"],
                    "total": 0,
                    "evaluable": 0,
                    "non_evaluable": 0,
                    "coverage_values": [],
                    "requested_k_values": set(),
                },
            )
            summary["total"] += 1
            retrieval_metrics = record.get("metrics", {}).get("retrieval") or {}
            sentence = retrieval_metrics.get("sentence") or {}
            if sentence.get("evaluable"):
                summary["evaluable"] += 1
            else:
                summary["non_evaluable"] += 1
            evidence = record.get("metrics", {}).get("evidence") or {}
            token_coverage = evidence.get("token_coverage_at_k")
            if token_coverage is not None:
                summary["coverage_values"].append(token_coverage)
            if evidence.get("requested_k") is not None:
                summary["requested_k_values"].add(evidence["requested_k"])
        configuration_summaries = []
        for summary in per_configuration.values():
            coverage_values = summary.pop("coverage_values")
            summary["requested_k_values"] = sorted(summary["requested_k_values"])
            summary["mean_corpus_coverage_at_k"] = (
                sum(coverage_values) / len(coverage_values) if coverage_values else None
            )
            configuration_summaries.append(summary)
        requested_ks = sorted(
            {
                evidence["requested_k"]
                for record in all_records
                if (evidence := record.get("metrics", {}).get("evidence"))
                and evidence.get("requested_k") is not None
            }
        )
        phase_summary = {
            "evaluable": evaluable,
            "non_evaluable": len(all_records) - evaluable,
            "mean_corpus_coverage_at_k": (
                sum(coverage) / len(coverage) if coverage else None
            ),
            "requested_k_values": requested_ks,
        }
    else:
        # Generation has no retrieval-evaluability statistic. Its denominator
        # is the set of tasks with an actual generation metric.
        per_configuration = {}
        for record in all_records:
            config_id = str(record["configuration_id"])
            summary = per_configuration.setdefault(
                config_id,
                {
                    "configuration_id": config_id,
                    "strategy": record["strategy"],
                    "total": 0,
                    "evaluable": 0,
                    "non_evaluable": 0,
                    "token_f1_values": [],
                    "exact_match_values": [],
                },
            )
            summary["total"] += 1
            generation = record.get("metrics", {}).get("generation") or {}
            token_f1 = generation.get("token_f1")
            exact_match = generation.get("exact_match")
            if isinstance(token_f1, (int, float)):
                summary["evaluable"] += 1
                summary["token_f1_values"].append(float(token_f1))
            else:
                summary["non_evaluable"] += 1
            if isinstance(exact_match, (int, float)):
                summary["exact_match_values"].append(float(exact_match))
        configuration_summaries = []
        for summary in per_configuration.values():
            f1_values = summary.pop("token_f1_values")
            em_values = summary.pop("exact_match_values")
            summary["mean_token_f1"] = (
                sum(f1_values) / len(f1_values) if f1_values else None
            )
            summary["mean_exact_match"] = (
                sum(em_values) / len(em_values) if em_values else None
            )
            configuration_summaries.append(summary)
        evaluable = sum(item["evaluable"] for item in configuration_summaries)
        phase_summary = {
            "evaluable": evaluable,
            "non_evaluable": sum(
                item["non_evaluable"] for item in configuration_summaries
            ),
            "mean_token_f1": (
                sum(item["mean_token_f1"] for item in configuration_summaries
                    if item["mean_token_f1"] is not None)
                / sum(item["mean_token_f1"] is not None for item in configuration_summaries)
                if any(item["mean_token_f1"] is not None for item in configuration_summaries)
                else None
            ),
            "requested_k_values": [],
        }
    store.write_summary(
        phase,
        {
            "phase": phase,
            "expected_sentence_gold_counts": store.metadata.get(
                "expected_sentence_gold_counts"
            ),
            "configurations_total": total_configuration_count or len(rows),
            "configurations_runnable": selected_configuration_count or len(rows),
            "configurations_eligible": len(rows),
            "configurations_excluded": sum(
                not row.get("eligible", False) for row in excluded_configurations
            ),
            "results": len(all_records),
            **phase_summary,
            "per_configuration": configuration_summaries,
            "metrics_scope": (
                "retrieval_ranking_and_evidence"
                if phase in {"retrieval", "reranking"}
                else "generation_answer_quality"
            ),
            "input_artifact_id": input_artifact_id,
            "input_artifact_ids": artifact_inputs,
            "upstream_configuration_id": upstream_configuration_id,
            "metrics_artifact_id": artifact_id,
        },
    )
    return artifact_id


@contextmanager
def _runtime_dataset_context(*, subset: str, split: str):
    old_subset, old_split = runtime.RAGBENCH_CONFIG, runtime.RAGBENCH_SPLIT
    runtime.RAGBENCH_CONFIG = subset
    runtime.RAGBENCH_SPLIT = split
    try:
        yield
    finally:
        runtime.RAGBENCH_CONFIG, runtime.RAGBENCH_SPLIT = old_subset, old_split


def _run_question_major_phase(
    *,
    phase: str,
    samples: Sequence[Any],
    configs: Sequence[ConfigEsperimento],
    selected_chunks: Sequence[Mapping[str, Any]],
    embedding_records: Sequence[Mapping[str, Any]] | None,
    query_embedding_records: Sequence[Mapping[str, Any]] | None,
    chunker: str,
    chunker_kwargs: Mapping[str, Any],
    stage_inputs: Mapping[int, Mapping[str, Any]] | None,
    subset: str,
    experiment_id: str,
    esegui_ragas: bool | None,
    index_observer: Any = None,
    on_result: Any = None,
) -> list[dict[str, Any]]:
    """Execute question-major: materialize one task, run all techniques, then advance.

    Question-scoped nodes, alignments, embeddings and physical indexes are
    reused across techniques. The outer multiphase orchestrator supplies one
    upstream prerequisite branch at a time.
    """
    import copy
    import time
    from collections import defaultdict

    from ragbench.api import build_index_from_chunks
    from ragbench.evaluation.validation import GroundTruthAlignmentEngine
    from ragbench.pipeline.evaluation.run import (
        cache_task_gold_alignments,
        valuta_su_dataset,
    )
    from ragbench.pipeline.executor import PipelineRAG
    from ragbench.utils.hashing import stable_hash

    samples = list(samples)
    configs = list(configs)
    chunks_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in selected_chunks:
        metadata = dict(record.get("metadata") or {})
        task_id = str(record.get("task_id") or metadata.get("task_id") or "")
        if task_id:
            chunks_by_task[task_id].append(dict(record))

    vectors_by_chunk_id = {
        str(record.get("chunk_id") or ""): dict(record)
        for record in (embedding_records or [])
        if record.get("chunk_id")
    }
    query_vectors_by_task = {
        str(record.get("task_id") or ""): dict(record)
        for record in (query_embedding_records or [])
        if record.get("task_id")
    }
    outcomes_by_config: dict[str, dict[int, Any]] = {
        cfg.nome: {} for cfg in configs
    }
    alignment_engine = GroundTruthAlignmentEngine(samples)
    alignment_cache: dict[str, Any] = {}
    def _config_needs_vector_index(cfg: ConfigEsperimento) -> bool:
        return (
            cfg.retrieval in {"dense", "hybrid"}
            and (
                phase == "retrieval"
                or (
                    phase == "prompting"
                    and cfg.query_transform == "decomposition"
                )
            )
        )

    uses_vector_index = any(_config_needs_vector_index(cfg) for cfg in configs)
    # Keep every component variant needed by this phase in the run-scoped
    # cache. The component objects are initialized lazily when the first
    # technique needs them, then reused by every following question.
    global _SHARED_PIPELINE_COMPONENTS_LIMIT
    required_component_keys = {
        _shared_pipeline_component_key(cfg) for cfg in configs
    }
    _SHARED_PIPELINE_COMPONENTS_LIMIT = max(
        _SHARED_PIPELINE_COMPONENTS_LIMIT, len(required_component_keys)
    )
    shared_components: dict[str, Any] = {}

    shared_embedding_model = None
    if uses_vector_index:
        import ragbench.config as runtime
        embedding_model_names = {
            str(record.get("embedding_model") or "")
            for record in (embedding_records or [])
            if record.get("embedding_model")
        }
        if len(embedding_model_names) > 1:
            raise ValueError(
                "Selected task embeddings contain more than one embedding model."
            )
        embedding_model_name = next(iter(embedding_model_names), runtime.EMBED_MODEL)
        if embedding_model_name == runtime.EMBED_MODEL:
            from ragbench.integrations.llamaindex.models import get_embed_model
            shared_embedding_model = get_embed_model()
        else:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            shared_embedding_model = HuggingFaceEmbedding(
                model_name=embedding_model_name
            )

    # Breadth-first across levels is orchestrated by multiphase.py. Within
    # this phase branch, the required order is question -> prerequisite (fixed
    # by the branch) -> every technique. Question-scoped artifacts are reused
    # across techniques; global technique statistics are computed after the
    # entire question cohort has completed.
    all_configs = list(configs)
    configs = all_configs
    results: list[dict[str, Any]] = []
    task_metric_cache: dict[str, Any] = {}
    nodes_by_question: dict[int, list[Any]] = {}
    all_nodes: list[Any] = []
    index_build_observations: list[dict[str, Any]] = []
    vector_similarity_count = len({
        str(cfg.retrieval_similarity or "cosine")
        for cfg in configs
        if _config_needs_vector_index(cfg)
    })
    for question_id, sample in enumerate(samples):
        task_started = time.perf_counter()
        task_id = str(
            getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
        )
        task_chunks = chunks_by_task.get(task_id, [])
        if not task_chunks:
            raise ValueError(
                f"{phase} cannot build an isolated index: task {task_id!r} "
                "has no persisted chunks."
            )

        # Rebase question_id to zero inside this one-task index. task_id and
        # chunk_id remain stable and are checked by the index materializer.
        local_chunks: list[dict[str, Any]] = []
        for record in task_chunks:
            local_record = dict(record)
            metadata = dict(local_record.get("metadata") or {})
            local_record["task_id"] = task_id
            local_record["question_id"] = 0
            metadata["task_id"] = task_id
            metadata["question_id"] = 0
            local_record["metadata"] = metadata
            local_chunks.append(local_record)

        local_chunk_ids = {
            str(record.get("chunk_id") or "") for record in local_chunks
        }
        local_embeddings = [
            vectors_by_chunk_id[chunk_id]
            for chunk_id in local_chunk_ids
            if chunk_id in vectors_by_chunk_id
        ]

        # Build this question's index once and reuse it across all techniques
        # and prerequisite variants in the current phase branch.
        vector_similarities = sorted({
            str(cfg.retrieval_similarity or "cosine")
            for cfg in configs
            if _config_needs_vector_index(cfg)
        })
        missing_vectors = local_chunk_ids - {
            str(record.get("chunk_id") or "") for record in local_embeddings
        }
        if vector_similarities and missing_vectors:
            raise ValueError(
                f"Task {task_id!r} is missing {len(missing_vectors)} persisted "
                "chunk embeddings required by Dense/Hybrid retrieval."
            )

        indices_by_similarity: dict[str, Any] = {}
        index_build_s_by_similarity: dict[str, float] = {}
        node_index = None
        try:
            # Materialize the question's chunk nodes exactly once. Persisted
            # metadata already carries source offsets/sentence provenance, so
            # no technique-specific provenance or gold synchronization is
            # performed while constructing the vector collections.
            from llama_index.core.schema import TextNode
            from ragbench.framework import IndiceRAG
            from ragbench.integrations.llamaindex.indexing import (
                costruisci_indice_da_nodi,
                qdrant_point_id,
            )
            from ragbench.storage.chunk_cache import validate_embedding

            base_nodes = []
            vectors_for_task = {
                str(record.get("chunk_id") or ""): record
                for record in local_embeddings
            }
            if vector_similarities and set(vectors_for_task) != local_chunk_ids:
                raise ValueError(
                    f"Task {task_id!r} embedding records do not exactly match "
                    "its persisted chunk IDs."
                )

            for record in local_chunks:
                metadata = dict(record.get("metadata") or {})
                for field in (
                    "chunk_id", "task_id", "question_id", "document_id",
                    "doc_idx", "sentence_ids",
                ):
                    if record.get(field) is not None:
                        metadata[field] = record[field]
                chunk_id = str(metadata.get("chunk_id") or "")
                node = TextNode(
                    id_=qdrant_point_id(chunk_id),
                    text=str(record.get("text") or ""),
                    metadata=metadata,
                )
                node.excluded_embed_metadata_keys = list(metadata)
                node.excluded_llm_metadata_keys = list(metadata)
                if vector_similarities:
                    vector_record = vectors_for_task[chunk_id]
                    vector = validate_embedding(vector_record.get("vector"))
                    if vector is None:
                        raise ValueError(
                            f"Task {task_id!r} chunk {chunk_id!r} has an invalid "
                            "persisted embedding."
                        )
                    declared_dimension = vector_record.get("embedding_dimension")
                    if declared_dimension is not None and int(declared_dimension) != len(vector):
                        raise ValueError(
                            f"Task {task_id!r} chunk {chunk_id!r} embedding dimension mismatch."
                        )
                    node.embedding = vector
                base_nodes.append(node)

            # This nodes-only IndiceRAG is the single canonical materialization
            # used for Sparse, Reranking, Generation and metric evaluation.
            # It deliberately has no Qdrant collection of its own.
            node_index = IndiceRAG(
                index=None,
                nodes=base_nodes,
                collection_name="",
                client=None,
                vector_store=None,
                chunker_type=chunker,
                chunker_kwargs=dict(chunker_kwargs),
                persist=False,
                alignment_engine=alignment_engine,
                alignments={},
            )
            setattr(node_index, "_question_scoped", True)

            # Build all required physical Qdrant collections now, before
            # running any technique. Each collection receives a deep copy of
            # the already-aligned task nodes and their persisted vectors.
            node_materialization_s = time.perf_counter() - task_started
            for similarity in vector_similarities:
                started = time.perf_counter()
                collection_key = stable_hash({
                    "task_id": task_id,
                    "chunks": [
                        {
                            "chunk_id": str(record.get("chunk_id") or ""),
                            "text": str(record.get("text") or ""),
                            "document_id": record.get("document_id"),
                            "start_offset": record.get("start_offset"),
                            "end_offset": record.get("end_offset"),
                            "metadata": record.get("metadata") or {},
                        }
                        for record in local_chunks
                    ],
                    "embeddings": [
                        {
                            "chunk_id": str(record.get("chunk_id") or ""),
                            "embedding_model": record.get("embedding_model"),
                            "model_revision": record.get("model_revision"),
                            "vector": record.get("vector"),
                        }
                        for record in local_embeddings
                    ],
                    "embedding_model": embedding_model_name,
                    "similarity": similarity,
                }, 64)
                vector_nodes = [
                    node.model_copy(deep=True)
                    if callable(getattr(node, "model_copy", None))
                    else copy.deepcopy(node)
                    for node in base_nodes
                ]
                index = costruisci_indice_da_nodi(
                    vector_nodes,
                    collection_prefix=f"rb_{collection_key}",
                    alignment_engine=None,
                    alignments=None,
                    vector_similarity=similarity,
                    embedding_model=shared_embedding_model,
                    cache_key=collection_key,
                )
                index.alignment_engine = alignment_engine
                index.alignments = {}
                setattr(index, "_question_scoped", True)
                indices_by_similarity[similarity] = index
                index_build_s_by_similarity[similarity] = (
                    node_materialization_s + time.perf_counter() - started
                )
                index_build_observations.append({
                    "task_id": task_id,
                    "question_id": question_id,
                    "similarity": similarity,
                    "index_construction_s": index_build_s_by_similarity[similarity],
                    "qdrant_collection_construction_s": time.perf_counter() - started,
                    "n_indexed_chunks": len(index.nodes),
                    "estimated_embedding_vector_bytes_float32": sum(
                        len(record.get("vector") or []) * 4
                        for record in local_embeddings
                    ),
                    "estimated_chunk_text_bytes_utf8": sum(
                        len(str(record.get("text") or "").encode("utf-8"))
                        for record in local_chunks
                    ),
                    "index_scope": "one_task_one_similarity",
                    "index_cache_reused": bool(
                        getattr(index, "_ragbench_question_cache_reused", False)
                    ),
                    "provenance_alignment_reused": True,
                })

            node_only_build_s = node_materialization_s

            # All per-question indices now exist. Execute every requested
            # configuration before moving on to the next task.
            task_stage_input = dict((stage_inputs or {}).get(question_id) or {})
            if phase == "retrieval" and vector_similarity_count:
                # The original-query vector from the embedding artifact is
                # reused only when the effective retrieval text is identical.
                # Rewritten queries/subqueries are embedded once here and then
                # shared by Dense and Hybrid configurations for this task.
                sample_query = str(getattr(sample, "question", "") or "")
                raw_subquestions = task_stage_input.get("subquestions")
                if isinstance(raw_subquestions, str):
                    effective_query_texts = [raw_subquestions] if raw_subquestions.strip() else []
                elif raw_subquestions:
                    effective_query_texts = [
                        str(value) for value in raw_subquestions if str(value).strip()
                    ]
                else:
                    effective_query_texts = [
                        str(task_stage_input.get("transformed_query") or sample_query)
                    ]
                query_embedding_map: dict[str, list[float]] = {}
                query_record = query_vectors_by_task.get(task_id)
                if (
                    query_record
                    and str(query_record.get("query_text") or "") == sample_query
                    and query_record.get("status") == "completed"
                    and query_record.get("vector")
                ):
                    query_embedding_map[sample_query] = [
                        float(value) for value in query_record["vector"]
                    ]
                for query_text in dict.fromkeys(effective_query_texts):
                    if query_text in query_embedding_map:
                        continue
                    vector = None
                    from ragbench.storage.chunk_cache import (
                        carica_embedding as load_cached_embedding,
                        salva_embedding as save_cached_embedding,
                    )
                    cached_query_vector = load_cached_embedding(
                        query_text, embedding_model_name
                    )
                    if cached_query_vector is not None:
                        vector = [float(value) for value in cached_query_vector]
                    else:
                        for method_name in ("get_query_embedding", "get_text_embedding"):
                            method = getattr(shared_embedding_model, method_name, None)
                            if not callable(method):
                                continue
                            try:
                                vector = [float(value) for value in method(query_text)]
                                break
                            except Exception:
                                continue
                        if vector:
                            save_cached_embedding(
                                query_text, embedding_model_name, vector
                            )
                    if vector:
                        query_embedding_map[query_text] = vector
                if query_embedding_map:
                    task_stage_input["precomputed_query_embeddings"] = query_embedding_map
            local_stage_inputs = (
                {0: task_stage_input} if task_stage_input else {}
            )
            # One BM25 object per task is shared by Sparse and Hybrid configs;
            # only similarity_top_k changes between sequential technique calls.
            shared_retriever_cache: dict[str, Any] = {}
            for cfg in configs:
                if _config_needs_vector_index(cfg):
                    active_index = indices_by_similarity[
                        str(cfg.retrieval_similarity or "cosine")
                    ]
                    index_build_s = index_build_s_by_similarity[
                        str(cfg.retrieval_similarity or "cosine")
                    ]
                else:
                    active_index = node_index
                    index_build_s = node_only_build_s

                task_cfg = copy.deepcopy(cfg)
                task_cfg.retrieval_mode = "per_question"
                components = shared_components.get(cfg.nome)
                if components is None:
                    components = _shared_pipeline_components(
                        cfg, PipelineRAG.build_shared_components
                    )
                    shared_components[cfg.nome] = components
                pipeline = PipelineRAG(
                    active_index,
                    task_cfg,
                    samples=[sample],
                    stage_inputs=local_stage_inputs,
                    dataset_config=subset,
                    scrivi_artefatti=False,
                    esperimento=phase,
                    shared_components=components,
                    shared_retriever_cache=shared_retriever_cache,
                    disable_artifact_cache=True,
                )
                outcome = pipeline.esegui(
                    str(getattr(sample, "question", "") or ""),
                    question_id=0,
                )
                outcome.timings["index_build_s"] = index_build_s
                outcomes_by_config[cfg.nome][question_id] = outcome

            # Restore the original dataset question index only after all
            # task-local pipelines have completed their isolation checks.
            unique_indices = list({
                id(index): index
                for index in [*indices_by_similarity.values(), node_index]
            }.values())
            for index in unique_indices:
                for node in index.nodes:
                    metadata = dict(getattr(node, "metadata", {}) or {})
                    metadata["question_id"] = question_id
                    metadata["task_id"] = task_id
                    node.metadata = metadata

            question_nodes = list(node_index.nodes)
            nodes_by_question[question_id] = question_nodes
            all_nodes.extend(question_nodes)

            # Precompute source/gold alignment once per task. Every technique
            # later reuses these alignment objects and only scores its own
            # candidate/ranking/answer output.
            cache_task_gold_alignments(
                alignment_engine,
                sample,
                question_id,
                question_nodes,
                alignment_cache,
            )

            if index_observer is not None:
                for cfg in configs:
                    if _config_needs_vector_index(cfg):
                        observed_index = indices_by_similarity[
                            str(cfg.retrieval_similarity or "cosine")
                        ]
                    else:
                        observed_index = node_index
                    index_observer(cfg, observed_index)

        finally:
            # Release Qdrant collections/clients before loading the next task.
            unique_indices = list({
                id(index): index
                for index in [*indices_by_similarity.values(), node_index]
                if index is not None
            }.values())
            for index in unique_indices:
                if getattr(index, "_ragbench_question_cache", False):
                    continue
                close = getattr(index, "chiudi", None)
                if callable(close):
                    try:
                        close(force=True)
                    except TypeError:
                        close()

        # Build lightweight evaluators over the already-computed task outputs.
    class _PrecomputedPipeline:
        def __init__(self, cfg: ConfigEsperimento):
            self.cfg = cfg
            self.indice = SimpleNamespace(nodes=all_nodes)
            self._nodi_per_domanda = nodes_by_question
            self._engine = alignment_engine
            self._outcomes = outcomes_by_config[cfg.nome]

        def esegui(self, question: str, question_id: int | None = None):
            if question_id is None or question_id not in self._outcomes:
                raise ValueError(
                    f"No precomputed {phase} result for question_id={question_id!r}."
                )
            return self._outcomes[question_id]

    alignment_engine.per_question_index_build_observations = index_build_observations
    for cfg in configs:
        evaluator = _PrecomputedPipeline(cfg)
        result = valuta_su_dataset(
            evaluator,
            samples,
            esperimento=phase,
            salva=False,
            esegui_ragas=esegui_ragas,
            dataset_config=subset,
            alignment_cache=alignment_cache,
            task_metric_cache=task_metric_cache,
        )
        result["question_prerequisite_technique_execution"] = {
            "execution_order": "question_then_technique_within_prerequisite_branch",
            "prerequisite_scope": "orchestrator_runs_one_branch_at_a_time",
            "global_prerequisite_order": "branch_major",
            "index_scope": "one_physical_index_per_question",
            "vector_indexes_built_per_question": vector_similarity_count,
            "question_scoped_index_reused_across_techniques": True,
            "gold_alignments_precomputed": len(alignment_cache),
            "question_count": len(samples),
            "all_techniques_completed_per_question": True,
        }
        results.append(result)
        if on_result is not None:
            on_result(cfg, result)

    return results


def run_benchmark_phase(
    phase: str,
    samples: Sequence[Any],
    *,
    subset: str = "techqa",
    benchmark_config: BenchmarkConfig | None = None,
    configuration_ids: Sequence[str] | None = None,
    store: ExperimentStore | None = None,
    input_artifact_id: str | None = None,
    split: str | None = None,
    esegui_ragas: bool | None = None,
    chunk_records: Sequence[Mapping[str, Any]] | None = None,
    chunk_configuration_id: str | None = None,
    embedding_records: Sequence[Mapping[str, Any]] | None = None,
    embedding_artifact_id: str | None = None,
    query_embedding_records: Sequence[Mapping[str, Any]] | None = None,
    query_embedding_artifact_id: str | None = None,
    stage_inputs: Mapping[int, Mapping[str, Any]] | None = None,
    stage_input_artifact_ids: Sequence[str] = (),
    upstream_configuration_id: str | None = None,
    resume: bool = False,
    include_ineligible_chunkers: bool = False,
    retain_question_index_cache: bool = False,
) -> dict[str, Any]:
    """Run one configured phase and persist its results as Parquet artifacts."""
    benchmark_config = benchmark_config or load_benchmark_config()
    store = store or ExperimentStore(
        benchmark_config.settings.output_dir,
        metadata={
            "experiment_name": benchmark_config.settings.name,
            "dataset_id": benchmark_config.settings.dataset_id,
            "dataset_revision": benchmark_config.settings.revision,
            "subset": subset,
            "expected_sentence_gold_counts": (
                benchmark_config.settings.expected_sentence_gold_counts.get(subset)
            ),
            "minimum_chunks_per_question": (
                benchmark_config.settings.minimum_chunks_per_question
            ),
            "split": split or benchmark_config.settings.split_roles["comparison"],
            "embedding_model": benchmark_config.settings.embedding_model,
            "llm": benchmark_config.settings.llm,
        },
    )
    # A caller-supplied store must still be pinned to the current source/model
    # identity. Never silently attach new phase artifacts to a different dataset.
    resolved_split = split or benchmark_config.settings.split_roles["comparison"]
    expected_store_identity = {
        "dataset_id": benchmark_config.settings.dataset_id,
        "dataset_revision": benchmark_config.settings.revision,
        "subset": subset,
        "split": resolved_split,
        "embedding_model": benchmark_config.settings.embedding_model,
        "llm": benchmark_config.settings.llm,
    }
    for key, value in expected_store_identity.items():
        previous = store.metadata.get(key)
        if previous not in (None, value):
            raise ValueError(
                f"Experiment store {key}={previous!r} does not match "
                f"the active benchmark value {value!r}."
            )
        store.metadata[key] = value
    store._save_metadata()

    # These phases have independent engines; they never invoke the end-to-end
    # RAG executor or build an index as a side effect.
    from .phase_engines import (
        run_chunking_phase,
        run_embedding_phase,
        run_query_processing_phase,
    )
    if phase == "chunking":
        return run_chunking_phase(
            samples, benchmark_config=benchmark_config,
            configuration_ids=configuration_ids, store=store,
            input_artifact_id=input_artifact_id,
            resume=resume,
            include_ineligible=include_ineligible_chunkers,
        )
    if phase == "embedding":
        if not chunk_records or not input_artifact_id:
            raise ValueError(
                "Embedding requires the selected persisted chunk artifact and its ID."
            )
        return run_embedding_phase(
            samples, chunk_records, benchmark_config=benchmark_config,
            configuration_ids=configuration_ids, store=store,
            input_artifact_id=input_artifact_id, resume=resume,
        )
    if phase == "query_processing":
        return run_query_processing_phase(
            samples, benchmark_config=benchmark_config,
            configuration_ids=configuration_ids, store=store, resume=resume,
        )

    if phase not in {"retrieval", "reranking", "prompting"}:
        raise ValueError(f"Unknown benchmark phase {phase!r}.")
    if not chunk_records or not input_artifact_id:
        raise ValueError(
            f"{phase} requires the selected persisted chunk artifact and its ID."
        )
    if phase == "reranking" and (
        not stage_inputs or any("candidate_ids" not in row for row in stage_inputs.values())
    ):
        raise ValueError("Reranking consumes a completed retrieval candidate-pool artifact.")
    if phase == "prompting" and (
        not stage_inputs or any("selected_ids" not in row for row in stage_inputs.values())
    ):
        raise ValueError("Prompting consumes completed reranking output; it cannot retrieve or rerank.")

    all_rows, rows, configs = _resolve_phase_plan(
        benchmark_config=benchmark_config,
        phase=phase,
        subset=subset,
        configuration_ids=configuration_ids,
        retrieval_mode="per_question",
    )
    requires_embeddings = any(
        cfg.retrieval in {"dense", "hybrid"}
        and (
            phase == "retrieval"
            or (phase == "prompting" and cfg.query_transform == "decomposition")
        )
        for cfg in configs
    )
    if requires_embeddings and (not embedding_records or not embedding_artifact_id):
        raise ValueError(
            "Dense/hybrid retrieval requires persisted vectors; pure BM25 does not."
        )
    profile = profilo_subset(subset)
    selected_chunk_id = None
    selected_chunks = None
    selected_chunker = None
    selected_chunker_kwargs = None
    if chunk_records is not None:
        if phase == "chunking":
            raise ValueError("chunk_records cannot be used for the chunking phase.")
        if not input_artifact_id:
            raise ValueError(
                "input_artifact_id is required when consuming saved chunk records."
            )
        selected_chunk_id, selected_chunks = select_chunk_records(
            chunk_records,
            preferred_size=int(profile["chunk_size"]),
            configuration_id=chunk_configuration_id,
        )
        selected_metadata = selected_chunks[0]["metadata"]
        selected_chunker = str(selected_metadata["chunker"])
        selected_chunker_kwargs = dict(selected_metadata["chunker_params"])
        for cfg in configs:
            cfg.chunker = selected_chunker
            cfg.chunker_kwargs = dict(selected_chunker_kwargs)

        def index_factory(cfg: ConfigEsperimento):
            from ragbench.api import build_index_from_chunks

            return build_index_from_chunks(
                selected_chunks,
                samples,
                chunker=selected_chunker,
                chunker_kwargs=selected_chunker_kwargs,
                collection_prefix=f"ragbench_{store.experiment_id}_{phase}",
                similarity=cfg.retrieval_similarity,
                embedding_records=(
                    embedding_records
                    if phase == "retrieval" and cfg.retrieval in {"dense", "hybrid"}
                    else None
                ),
                build_vector_index=(
                    phase == "retrieval" and cfg.retrieval in {"dense", "hybrid"}
                ),
            )
    else:
        index_factory = None
    sample_identity = [
        str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        for sample in samples
    ]
    input_id = input_artifact_id or f"sha256:{stable_hash(sample_identity, 64)}"
    artifact_input_ids = list(dict.fromkeys([
        input_id,
        *([embedding_artifact_id] if embedding_artifact_id else []),
        *([query_embedding_artifact_id] if query_embedding_artifact_id else []),
        *stage_input_artifact_ids,
    ]))
    configuration_fingerprint = stable_hash({
        "configuration_ids": [row["configuration_id"] for row in rows],
        "execution_protocol": "question-major-physical-isolation-v1",
    }, 64)
    artifact_names = {
        "chunking": ("eligibility", "chunks", "configuration_summary", "metrics"),
        "query_processing": ("transformed_queries", "configuration_summary", "metrics"),
        "retrieval": (
            "candidate_pool",
            "retrieved_chunks",
            "rankings",
            "configuration_summary",
            "metrics",
        ),
        "reranking": (
            "rankings_before",
            "rankings_after",
            "configuration_summary",
            "metrics",
        ),
        "prompting": (
            "prompts",
            "generated_answers",
            "configuration_summary",
            "metrics",
        ),
    }[phase]
    metrics_artifact_id = store.reusable_artifact(
        phase,
        "metrics",
        configuration_id=configuration_fingerprint,
        input_artifact_ids=artifact_input_ids,
    )
    if metrics_artifact_id and all(
        store.reusable_artifact(
            phase,
            name,
            configuration_id=configuration_fingerprint,
            input_artifact_ids=artifact_input_ids,
        )
        for name in artifact_names
        if name != "metrics"
    ):
        store.update_phase_progress(
            phase, status="completed", total_configurations=len(rows),
            completed_configuration_ids=[str(row["configuration_id"]) for row in rows],
        )
        return {
            "experiment_id": store.experiment_id,
            "phase": phase,
            "results": [],
            "artifact_id": metrics_artifact_id,
            "directory": str(store.root),
            "resumed": True,
        }
    selected_configuration_count = len(rows)
    total_configuration_count = len(all_rows)
    chunks: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    completed_configuration_ids: list[str] = []
    store.update_phase_progress(
        phase, status="running", total_configurations=len(configs),
        completed_configuration_ids=completed_configuration_ids,
    )
    phase_split = split or benchmark_config.settings.split_roles["comparison"]
    sample_fingerprint = [
        {
            "sample": (
                __import__("dataclasses").asdict(sample)
                if __import__("dataclasses").is_dataclass(sample)
                else {
                    "sample_id": getattr(sample, "sample_id", None),
                    "task_id": getattr(sample, "task_id", None),
                    "question": getattr(sample, "question", None),
                    "documents": getattr(sample, "documents", None),
                }
            )
        }
        for sample in samples
    ]
    effective_ragas = (
        runtime.RAGAS_ENABLED if esegui_ragas is None else bool(esegui_ragas)
    )

    def checkpoint_fingerprint(cfg: ConfigEsperimento) -> str:
        return stable_hash(
            {
                "schema": 1,
                "phase": phase,
                "configuration_id": cfg.nome,
                "configuration": __import__("dataclasses").asdict(cfg),
                "input_artifact_ids": artifact_input_ids,
                "samples": sample_fingerprint,
                "dataset_id": benchmark_config.settings.dataset_id,
                "dataset_revision": benchmark_config.settings.revision,
                "subset": subset,
                "split": phase_split,
                "embedding_model": benchmark_config.settings.embedding_model,
                "llm": benchmark_config.settings.llm,
                "ragas_enabled": effective_ragas,
                "ragas_model": runtime.RAGAS_LLM_MODEL,
                "ragas_batch_size": runtime.RAGAS_BATCH_SIZE,
                "ragas_max_tokens": runtime.RAGAS_MAX_TOKENS,
                "ragas_temperature": runtime.RAGAS_TEMPERATURE,
                "llm_base_url": runtime.LLM_BASE_URL,
                "llm_temperature": runtime.LLM_TEMPERATURE,
                "llm_context_window": runtime.LLM_CONTEXT_WINDOW,
                "llm_thinking": runtime.LLM_THINKING,
                "llm_timeout": runtime.LLM_TIMEOUT,
                "retrieval_scope": "physically_isolated_per_question_index",
                "checkpoint_algorithm_revision": 3,
            },
            64,
        )

    remaining_configs: list[ConfigEsperimento] = []
    for cfg in configs:
        fingerprint = checkpoint_fingerprint(cfg)
        checkpoint = (
            store.read_checkpoint(phase, cfg.nome, fingerprint)
            if resume
            else None
        )
        if checkpoint is None:
            remaining_configs.append(cfg)
            continue
        result = checkpoint.get("result")
        if not isinstance(result, dict):
            remaining_configs.append(cfg)
            continue
        try:
            _validate_phase_task_coverage(phase, cfg.nome, result, samples)
        except ValueError:
            # A matching fingerprint is not enough: never resume a checkpoint
            # that did not persist one result row for every selected task.
            remaining_configs.append(cfg)
            continue
        results.append(result)
        chunks.extend(checkpoint.get("chunks") or [])
        completed_configuration_ids.append(cfg.nome)

    rows_by_name = {
        row["configuration_id"]: row
        for row in generate_phase_configs(benchmark_config, phase)
    }
    from .lineage import record_configuration_node, start_configuration_node

    def record_completed_configuration_node(
        configuration_id: str,
        result: Mapping[str, Any],
    ) -> None:
        row = rows_by_name.get(configuration_id)
        if row is None:
            raise ValueError(f"No phase configuration metadata for {configuration_id!r}.")
        _validate_phase_task_coverage(phase, configuration_id, result, samples)
        task_records, _ = _phase_records(
            phase,
            row,
            result,
            experiment_id=store.experiment_id,
            input_artifact_id=input_id,
            model_name=benchmark_config.settings.llm,
        )
        if len(task_records) != len(samples):
            raise ValueError(
                f"{phase}/{configuration_id} cannot be completed: expected "
                f"{len(samples)} persisted task metric rows, received {len(task_records)}."
            )
        metrics_id = store.write_parquet(
            phase,
            f"metrics_{configuration_id}",
            task_records,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_input_ids,
        )
        # Persist an inspectable per-question output snapshot and its
        # dataset-wide statistics before the next technique starts.
        import json
        detail_records = [
            {
                "configuration_id": configuration_id,
                "example_id": str(
                    detail.get("task_id")
                    or detail.get("sample_id")
                    or detail.get("example_id")
                    or ""
                ),
                "question_id": int(
                    detail.get("question_id")
                    if detail.get("question_id") is not None else index
                ),
                "detail_json": json.dumps(
                    dict(detail),
                    ensure_ascii=False,
                    default=str,
                    separators=(",", ":"),
                ),
            }
            for index, detail in enumerate(result.get("dettagli") or [])
        ]
        details_id = store.write_parquet(
            phase,
            f"technique_details_{configuration_id}",
            detail_records,
            configuration_id=configuration_id,
            input_artifact_ids=artifact_input_ids,
        )
        from .technique_summary import persist_technique_summary
        _technique_summary, summary_id = persist_technique_summary(
            store,
            phase,
            row,
            task_records,
            input_artifact_ids=artifact_input_ids,
        )
        record_configuration_node(
            store,
            phase=phase,
            configuration_id=configuration_id,
            configuration=dict(row.get("configuration") or {}),
            input_artifact_ids=artifact_input_ids,
            output_artifact_ids=[metrics_id, summary_id, details_id],
            metrics_artifact_id=metrics_id,
            status="completed",
        )

    # Restored configurations have completed checkpoints; restore their DAG
    # state before any new configuration begins.
    for restored_result in results:
        restored_id = str((restored_result.get("config") or {}).get("nome") or "")
        if restored_id:
            record_completed_configuration_node(restored_id, restored_result)

    for cfg in remaining_configs:
        row = rows_by_name.get(cfg.nome)
        if row is not None:
            start_configuration_node(
                store,
                phase=phase,
                row=row,
                input_artifact_ids=artifact_input_ids,
            )

    def observe_index(cfg: ConfigEsperimento, index: Any) -> None:
        row = rows_by_name.get(cfg.nome)
        if row is None:
            return
        chunks.extend(_chunk_record(node, cfg.nome) for node in index.nodes)

    def persist_configuration_checkpoint(
        cfg: ConfigEsperimento, result: Mapping[str, Any]
    ) -> None:
        # Validate before checkpoint persistence: an empty detail list must not
        # become a resumable checkpoint or a completed lineage node.
        _validate_phase_task_coverage(phase, cfg.nome, result, samples)
        completed_at = datetime.now(timezone.utc).isoformat()
        checkpoint_result = dict(result)
        checkpoint_result["_benchmark_completed_at"] = completed_at
        if isinstance(result, dict):
            result["_benchmark_completed_at"] = completed_at

        config_chunks = (
            [
                row for row in chunks
                if str(row.get("configuration_id") or "") == cfg.nome
            ]
            if phase == "chunking"
            else []
        )
        store.write_checkpoint(
            phase,
            cfg.nome,
            checkpoint_fingerprint(cfg),
            {"result": checkpoint_result, "chunks": config_chunks},
        )
        record_completed_configuration_node(cfg.nome, checkpoint_result)
        completed_configuration_ids.append(cfg.nome)
        store.update_phase_progress(
            phase,
            status="running",
            total_configurations=len(configs),
            completed_configuration_ids=completed_configuration_ids,
        )

    if not configs:
        raise ValueError(f"No configurations selected for {phase}.")

    with _runtime_dataset_context(subset=subset, split=phase_split):
        if remaining_configs:
            if phase in {"retrieval", "reranking", "prompting"}:
                try:
                    executed_results = _run_question_major_phase(
                        phase=phase,
                        samples=list(samples),
                        configs=remaining_configs,
                        selected_chunks=selected_chunks,
                        embedding_records=embedding_records,
                        query_embedding_records=query_embedding_records,
                        chunker=selected_chunker or "recursive",
                        chunker_kwargs=selected_chunker_kwargs or {},
                        stage_inputs=stage_inputs,
                        subset=subset,
                        experiment_id=store.experiment_id,
                        esegui_ragas=esegui_ragas,
                        index_observer=observe_index,
                        on_result=persist_configuration_checkpoint,
                    )
                finally:
                    if not retain_question_index_cache:
                        from ragbench.integrations.llamaindex.indexing import (
                            clear_question_index_cache,
                        )
                        try:
                            clear_question_index_cache()
                        except Exception:
                            pass
                        clear_shared_pipeline_component_cache()
            else:
                from ragbench.experiments import esegui_esperimento

                executed_results = esegui_esperimento(
                    phase,
                    list(samples),
                    salva=False,
                    esegui_ragas=esegui_ragas,
                    dataset_config=subset,
                    configurations=remaining_configs,
                    index_observer=observe_index,
                    index_factory=index_factory,
                    stage_inputs=stage_inputs,
                    on_result=persist_configuration_checkpoint,
                    retrieval_mode="per_question",
                )
            results.extend(executed_results)
    excluded_configurations = []
    if phase == "chunking":
        eligible_ids = set()
        for result in results:
            cfg_name = str((result.get("config") or {}).get("nome", ""))
            details = result.get("dettagli") or []
            counts = [int(detail.get("n_chunks_question") or 0) for detail in details]
            eligible = len(counts) == len(samples) and all(
                count >= benchmark_config.settings.minimum_chunks_per_question
                for count in counts
            )
            if eligible:
                eligible_ids.add(cfg_name)
            excluded_configurations.append(
                {
                    "configuration_id": cfg_name,
                    "eligible": eligible,
                    "minimum_chunks_per_question": (min(counts) if counts else 0),
                    "chunk_counts_by_question": counts,
                    "required_minimum": (
                        benchmark_config.settings.minimum_chunks_per_question
                    ),
                    "reason": (
                        None if eligible else "minimum_chunks_per_question_not_met"
                    ),
                }
            )
        rows = [row for row in rows if row["configuration_id"] in eligible_ids]
        results = [
            result
            for result in results
            if str((result.get("config") or {}).get("nome", "")) in eligible_ids
        ]
        chunks = [
            chunk for chunk in chunks if chunk["configuration_id"] in eligible_ids
        ]
        if not rows:
            store.write_parquet(
                phase,
                "eligibility",
                excluded_configurations,
                configuration_id=configuration_fingerprint,
                input_artifact_ids=artifact_input_ids,
            )
            store.write_summary(
                phase,
                {
                    "phase": phase,
                    "configurations_total": selected_configuration_count,
                    "configurations_runnable": selected_configuration_count,
                    "configurations_eligible": 0,
                    "configurations_excluded": len(excluded_configurations),
                    "minimum_chunks_per_question": (
                        benchmark_config.settings.minimum_chunks_per_question
                    ),
                    "input_artifact_id": input_id,
                },
            )
            raise ValueError(
                "No chunking configuration produced the required minimum of "
                f"{benchmark_config.settings.minimum_chunks_per_question} chunks "
                "for every question."
            )
    result_by_configuration = {
        str((result.get("config") or {}).get("nome", "")): result
        for result in results
    }
    results = [
        result_by_configuration[row["configuration_id"]]
        for row in rows
        if row["configuration_id"] in result_by_configuration
    ]
    configuration_order = {
        row["configuration_id"]: position
        for position, row in enumerate(rows)
    }
    chunks.sort(
        key=lambda chunk: configuration_order.get(
            str(chunk.get("configuration_id") or ""), len(configuration_order)
        )
    )

    artifact_id = _write_stage(
        store,
        phase,
        rows,
        results,
        input_artifact_id=input_id,
        configuration_id=configuration_fingerprint,
        model_name=benchmark_config.settings.llm,
        chunks=chunks,
        excluded_configurations=excluded_configurations,
        selected_configuration_count=selected_configuration_count,
        total_configuration_count=total_configuration_count,
        input_artifact_ids=artifact_input_ids,
        upstream_configuration_id=upstream_configuration_id,
    )
    store.update_phase_progress(
        phase,
        status="completed",
        total_configurations=selected_configuration_count,
        completed_configuration_ids=[cfg.nome for cfg in configs],
    )
    store.clear_checkpoints(phase)
    return {
        "experiment_id": store.experiment_id,
        "phase": phase,
        "results": results,
        "artifact_id": artifact_id,
        "directory": str(store.root),
        **(
            {
                "chunk_configuration_id": selected_chunk_id,
                "input_artifact_id": input_artifact_id,
            }
            if selected_chunk_id
            else {}
        ),
    }


def prepare_chunk_input(
    store: ExperimentStore,
    samples: Sequence[Any],
    subset: str,
    configuration_id: str | None,
    *,
    allow_task_subset: bool = False,
) -> dict[str, Any] | None:
    chunk_stage = store.metadata["stages"].get("chunking/chunks")
    if not chunk_stage:
        if configuration_id:
            raise ValueError(
                "chunking_configuration_id requires a completed chunking phase."
            )
        return None
    from .phase_engines import _dataset_input_id
    expected_input_id = _dataset_input_id(
        samples,
        dataset_id=store.metadata.get("dataset_id"),
        revision=store.metadata.get("dataset_revision"),
        phase="chunking",
        model_name=store.metadata.get("embedding_model"),
    )
    if chunk_stage.get("status") != "completed":
        raise ValueError("Saved chunks are not complete.")
    if not allow_task_subset and chunk_stage.get("input_artifact_ids") != [expected_input_id]:
        raise ValueError(
            "Saved chunks do not match the current sample cohort; use a new experiment."
        )
    records = store.read_parquet("chunking", "chunks")
    selected_id, selected_records = select_chunk_records(
        records,
        preferred_size=int(profilo_subset(subset)["chunk_size"]),
        configuration_id=configuration_id,
    )
    if allow_task_subset:
        task_ids = {
            str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
            for sample in samples
        }
        available_task_ids = {
            str(row.get("task_id") or (row.get("metadata") or {}).get("task_id") or "")
            for row in selected_records
        }
        if not task_ids or not task_ids.issubset(available_task_ids):
            raise ValueError("Task-scoped chunk selection is missing one or more requested tasks.")
        selected_records = [
            row for row in selected_records
            if str(row.get("task_id") or (row.get("metadata") or {}).get("task_id") or "") in task_ids
        ]
    per_configuration_name = f"chunks_{selected_id}"
    per_configuration_stage = store.metadata.get("stages", {}).get(
        f"chunking/{per_configuration_name}"
    )
    if per_configuration_stage and per_configuration_stage.get("status") == "completed":
        selected_records = store.read_parquet("chunking", per_configuration_name)
        if allow_task_subset:
            task_ids = {
                str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
                for sample in samples
            }
            selected_records = [
                row for row in selected_records
                if str(row.get("task_id") or (row.get("metadata") or {}).get("task_id") or "") in task_ids
            ]
        artifact_id = str(per_configuration_stage["artifact_id"])
    else:
        artifact_id = store.write_parquet(
            "chunking", f"selected_chunks_{selected_id}", selected_records,
            configuration_id=selected_id,
            input_artifact_ids=[str(chunk_stage["artifact_id"])],
        )
    return {
        "configuration_id": selected_id,
        "artifact_id": artifact_id,
        "records": selected_records,
    }


def _default_upstream_configuration_id(
    phase: str,
    benchmark: BenchmarkConfig,
    subset: str,
    available_ids: set[str] | None = None,
) -> str:
    rows = [
        row
        for row in generate_phase_configs(benchmark, phase)
        if row["runnable"]
        and (available_ids is None or row["configuration_id"] in available_ids)
    ]
    if not rows:
        raise ValueError(f"No runnable configurations exist for {phase}.")
    profile = profilo_subset(subset)
    preferred_strategy = {
        # The independent QP grid is not ranked against retrieval. Unless a
        # transform is explicitly requested, retrieval uses the neutral
        # passthrough baseline.
        "query_processing": "none",
        "retrieval": "hybrid",
        "reranking": "cross_encoder",
    }.get(phase)
    preferred = [row for row in rows if row["strategy"] == preferred_strategy]
    candidates = preferred or rows
    if phase == "retrieval":
        return min(
            candidates,
            key=lambda row: (
                abs(int(row["configuration"]["top_k"]) - int(profile["top_k"])),
                row["configuration_id"],
            ),
        )["configuration_id"]
    if phase == "reranking":
        return min(
            candidates,
            key=lambda row: (
                abs(
                    int(row["configuration"].get("final_k", profile["top_k"]))
                    - int(profile["top_k"])
                ),
                row["configuration_id"],
            ),
        )["configuration_id"]
    if phase == "query_processing":
        return min(
            candidates,
            key=lambda row: (
                int(row["configuration"].get("num_rewrites", 1)),
                row["configuration_id"],
            ),
        )["configuration_id"]
    return candidates[0]["configuration_id"]


def prepare_stage_inputs(
    store: ExperimentStore,
    phase: str,
    samples: Sequence[Any],
    benchmark: BenchmarkConfig,
    subset: str,
    chunk_input: Mapping[str, Any] | None,
    requested_configuration_ids: Mapping[str, str] | None,
    *,
    allow_task_subset: bool = False,
) -> dict[str, Any] | None:
    source = {
        "retrieval": ("query_processing", ("transformed_queries",)),
        "reranking": ("retrieval", ("rankings",)),
        "prompting": ("reranking", ("rankings_before", "rankings_after")),
    }.get(phase)
    if source is None:
        return None
    source_phase, artifact_names = source
    source_metrics = store.metadata["stages"].get(f"{source_phase}/metrics")
    if not source_metrics:
        if requested_configuration_ids and source_phase in requested_configuration_ids:
            raise ValueError(
                f"{source_phase} must be completed before selecting its output."
            )
        return None
    if source_metrics.get("status") != "completed":
        raise ValueError(f"Saved {source_phase} metrics are not complete.")
    if source_phase != "query_processing" and not chunk_input:
        raise ValueError(
            f"Saved {source_phase} outputs require the matching saved chunk artifact."
        )
    from .phase_engines import _query_processing_input_id
    expected_query_input = (
        _query_processing_input_id(samples, benchmark)
        if source_phase == "query_processing" else None
    )
    for artifact_name in artifact_names:
        artifact = store.metadata["stages"].get(f"{source_phase}/{artifact_name}")
        if not artifact or artifact.get("status") != "completed":
            raise ValueError(
                f"Completed {source_phase} output is missing {artifact_name}."
            )
        expected_input = (
            expected_query_input
            if source_phase == "query_processing"
            else chunk_input["artifact_id"]
        )
        if (
            (not allow_task_subset or source_phase != "query_processing")
            and expected_input not in artifact.get("input_artifact_ids", [])
        ):
            raise ValueError(
                f"Saved {source_phase} output was produced from a different upstream "
                "artifact; use matching phase outputs or start a new experiment."
            )

    requested_id = (requested_configuration_ids or {}).get(source_phase)
    source_records = store.read_parquet(source_phase, artifact_names[0])
    source_records_by_name = {artifact_names[0]: source_records}
    for artifact_name in artifact_names[1:]:
        source_records_by_name[artifact_name] = store.read_parquet(
            source_phase, artifact_name
        )
    all_metrics = store.read_parquet(source_phase, "metrics")
    available_ids = {
        str(row.get("configuration_id") or "")
        for row in all_metrics
        if row.get("configuration_id")
    }
    if requested_id is None:
        requested_id = _default_upstream_configuration_id(
            source_phase, benchmark, subset, available_ids
        )
    if requested_id not in available_ids:
        raise ValueError(
            f"Upstream configuration {requested_id!r} is not present in the "
            f"saved {source_phase} output."
        )

    expected_examples = {
        str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        for sample in samples
    }
    metrics = [
        row
        for row in all_metrics
        if str(row.get("configuration_id") or "") == requested_id
        and (
            not allow_task_subset
            or str(row.get("example_id") or "") in expected_examples
        )
    ]
    actual_examples = {str(row.get("example_id") or "") for row in metrics}
    if len(metrics) != len(expected_examples) or actual_examples != expected_examples:
        raise ValueError(
            f"Saved {source_phase} output does not match the current sample cohort."
        )

    if source_phase == "query_processing":
        failed_rows = []
        for metric_row in metrics:
            metric_blocks = metric_row.get("metrics") or {}
            query_metrics = (
                metric_blocks.get("query_processing")
                or metric_blocks.get("query_processing_metrics")
                or {}
            )
            raw_attempted = query_metrics.get("transform_attempted")
            strategy = str(
                metric_row.get("strategy") or query_metrics.get("strategy") or ""
            ).lower()
            success_value = query_metrics.get("transform_success")
            try:
                succeeded = float(success_value) == 1.0
                failed_legacy_transform = float(success_value) == 0.0
            except (TypeError, ValueError):
                succeeded = False
                failed_legacy_transform = False
            attempted = (
                bool(raw_attempted)
                if raw_attempted is not None
                else (
                    strategy not in {"none", "baseline", ""}
                    and (
                        failed_legacy_transform
                        or bool(query_metrics.get("transform_error"))
                    )
                )
            )
            if (
                metric_row.get("status") == "failed"
                or query_metrics.get("transform_status") == "failed"
                or (attempted and not succeeded)
            ):
                failed_rows.append({
                    "task_id": metric_row.get("example_id"),
                    "error": query_metrics.get("transform_error"),
                })
        if failed_rows:
            first = failed_rows[0]
            raise ValueError(
                f"Query-processing configuration {requested_id!r} cannot be used "
                f"for retrieval: {len(failed_rows)}/{len(metrics)} transformations "
                f"failed. First failure on task {first.get('task_id')}: "
                f"{str(first.get('error') or 'errore non specificato')[:400]}. "
                "Correct the transform/model error and rerun query processing."
            )

    records_by_example = {
        artifact_name: {example_id: [] for example_id in expected_examples}
        for artifact_name in artifact_names
    }
    for artifact_name, artifact_rows in source_records_by_name.items():
        grouped_rows = records_by_example[artifact_name]
        for row in artifact_rows:
            if str(row.get("configuration_id") or "") != requested_id:
                continue
            example_id = str(row.get("example_id") or "")
            if example_id not in grouped_rows:
                if allow_task_subset:
                    continue
                raise ValueError(
                    f"Saved {source_phase} output contains unexpected example "
                    f"{example_id!r}."
                )
            grouped_rows[example_id].append(row)

    stage_inputs = {}
    for question_id, sample in enumerate(samples):
        example_id = str(
            getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
        )
        records = records_by_example[artifact_names[0]][example_id]
        if source_phase == "query_processing":
            if len(records) != 1:
                raise ValueError(
                    "Saved query-processing output must contain one row per sample."
                )
            transformed_query = records[0].get("transformed_query")
            if not isinstance(transformed_query, str) or not transformed_query.strip():
                raise ValueError(
                    "Saved query-processing output contains an empty transformed query."
                )
            stage_inputs[question_id] = {
                "transformed_query": transformed_query,
                "subquestions": records[0].get("subquestions"),
            }
        elif source_phase == "retrieval":
            ordered = sorted(records, key=lambda row: int(row.get("rank") or 0))
            candidate_records = []
            for row in ordered:
                chunk_id = row.get("chunk_id")
                if not isinstance(chunk_id, str) or not chunk_id:
                    raise ValueError(
                        "Saved retrieval output contains a missing chunk ID."
                    )
                candidate_records.append(
                    {"chunk_id": chunk_id, "score": row.get("score")}
                )
            if len({row["chunk_id"] for row in candidate_records}) != len(
                candidate_records
            ):
                raise ValueError("Saved retrieval output contains duplicate chunks.")
            stage_inputs[question_id] = {
                "transformed_query": (
                    ordered[0].get("transformed_query") if ordered else None
                ),
                "subquestions": ordered[0].get("subquestions") if ordered else None,
                "candidate_ids": candidate_records,
            }
        else:
            before_rows, after_rows = [], []
            for artifact_name in artifact_names:
                selected_rows = records_by_example[artifact_name][example_id]
                target_rows = (
                    before_rows if artifact_name == "rankings_before" else after_rows
                )
                target_rows.extend(selected_rows)
            before_rows.sort(key=lambda row: int(row.get("rank") or 0))
            after_rows.sort(key=lambda row: int(row.get("rank") or 0))
            if any(
                not isinstance(row.get("chunk_id"), str) or not row["chunk_id"]
                for row in (*before_rows, *after_rows)
            ):
                raise ValueError("Saved reranking output contains a missing chunk ID.")
            before_ids = [row["chunk_id"] for row in before_rows]
            after_ids = [row["chunk_id"] for row in after_rows]
            if len(set(before_ids)) != len(before_ids) or len(set(after_ids)) != len(
                after_ids
            ):
                raise ValueError("Saved reranking output contains duplicate chunks.")
            if not set(after_ids).issubset(before_ids):
                raise ValueError(
                    "Saved reranking output contains chunks outside its candidate pool."
                )
            final_rows = after_rows or before_rows
            stage_inputs[question_id] = {
                "transformed_query": (
                    final_rows[0].get("transformed_query") if final_rows else None
                ),
                "subquestions": final_rows[0].get("subquestions")
                if final_rows
                else None,
                "candidate_ids": [{"chunk_id": chunk_id} for chunk_id in before_ids],
                "selected_ids": [{"chunk_id": chunk_id} for chunk_id in after_ids],
            }
    artifact_ids = []
    for artifact_name in artifact_names:
        source_artifact = store.metadata["stages"][f"{source_phase}/{artifact_name}"]
        selected_records = [
            row
            for row in source_records_by_name[artifact_name]
            if str(row.get("configuration_id") or "") == requested_id
        ]
        selected_artifact_id = store.write_parquet(
            source_phase,
            f"selected_{artifact_name}_{requested_id}",
            selected_records,
            configuration_id=requested_id,
            input_artifact_ids=[str(source_artifact["artifact_id"])],
        )
        artifact_ids.append(selected_artifact_id)
    return {
        "configuration_id": requested_id,
        "artifact_ids": artifact_ids,
        "records": stage_inputs,
    }


_prepare_chunk_input = prepare_chunk_input
_prepare_stage_inputs = prepare_stage_inputs

def run_benchmark(
    *,
    subset: str = "techqa",
    split_role: str = "comparison",
    phases: Sequence[str] | None = None,
    num_samples: int = 0,
    configuration_ids: Mapping[str, Sequence[str]] | None = None,
    config_dir: str | None = None,
    output_root: str | None = None,
    experiment_id: str | None = None,
    resume: bool = False,
    esegui_ragas: bool | None = None,
    chunking_configuration_id: str | None = None,
    upstream_configuration_ids: Mapping[str, str] | None = None,
    selection_experiment_id: str | None = None,
) -> dict[str, Any]:
    """Load one RAGBench subset, run requested phases, and store resumable outputs."""
    benchmark = load_benchmark_config(config_dir)
    if benchmark.settings.mode != "staged":
        raise NotImplementedError(
            "The full_factorial mode is not implemented; select mode: staged."
        )
    if split_role not in benchmark.settings.split_roles:
        raise ValueError(f"Unknown split role {split_role!r}.")
    requested = ordered_phases(tuple(phases or ()), benchmark.default_phases)
    retrieval_rows = [
        row for row in generate_phase_configs(benchmark, "retrieval")
        if row.get("runnable")
        and (
            not (configuration_ids or {}).get("retrieval")
            or row["configuration_id"] in set((configuration_ids or {}).get("retrieval") or [])
        )
    ]
    retrieval_needs_embeddings = (
        "retrieval" in requested
        and any(row["strategy"] in {"dense", "hybrid"} for row in retrieval_rows)
    )
    prompting_rows = [
        row for row in generate_phase_configs(benchmark, "prompting")
        if row.get("runnable")
        and (
            not (configuration_ids or {}).get("prompting")
            or row["configuration_id"] in set((configuration_ids or {}).get("prompting") or [])
        )
    ]
    prompting_needs_embeddings = (
        "prompting" in requested
        and any(row["strategy"] == "query_decomposition" for row in prompting_rows)
    )
    if (
        retrieval_needs_embeddings or prompting_needs_embeddings
    ) and "embedding" not in requested:
        requested = ordered_phases(tuple((*requested, "embedding")), benchmark.default_phases)
    if subset not in benchmark.settings.subsets:
        raise ValueError(f"Unsupported subset {subset!r}.")

    selection_snapshot = None
    if split_role == "confirmation":
        if not selection_experiment_id:
            raise ValueError(
                "Confirmation/test requires selection_experiment_id pointing to the completed validation experiment."
            )
        from .protocol import assert_split_role_allowed, load_validation_selection

        selection_snapshot = load_validation_selection(
            output_root or benchmark.settings.output_dir,
            selection_experiment_id,
        )
        requested_selection = {
            phase: list(ids)
            for phase, ids in (configuration_ids or {}).items()
            if ids
        }
        if set(requested) != set(requested_selection):
            raise ValueError(
                "Confirmation/test requires explicit frozen configuration IDs for every requested phase."
            )
        assert_split_role_allowed(
            split_role=split_role,
            split_roles=benchmark.settings.split_roles,
            selection_snapshot=selection_snapshot,
            selected_configuration_ids=requested_selection,
            dataset_id=benchmark.settings.dataset_id,
            dataset_revision=benchmark.settings.revision,
            dataset_subset=subset,
            seed=benchmark.settings.seed,
        )
        from .protocol import assert_frozen_configuration_ids_available

        available_configurations = {
            phase: [
                str(row["configuration_id"])
                for row in generate_phase_configs(benchmark, phase)
                if row.get("runnable", True)
            ]
            for phase in requested_selection
        }
        assert_frozen_configuration_ids_available(
            requested_selection,
            available_configurations,
        )
    elif selection_experiment_id:
        raise ValueError("selection_experiment_id is only valid for confirmation/test runs.")
    if subset not in benchmark.settings.subsets:
        raise ValueError(f"Unsupported subset {subset!r}.")
    upstream_consumers = {
        "embedding": "retrieval",
        "query_processing": "retrieval",
        "retrieval": "reranking",
        "reranking": "prompting",
    }
    upstream_ids = dict(upstream_configuration_ids or {})
    unknown_upstream = set(upstream_ids) - set(upstream_consumers)
    if unknown_upstream:
        raise ValueError(f"Unknown upstream phases: {sorted(unknown_upstream)}.")
    unused_upstream = {
        phase for phase in upstream_ids if upstream_consumers[phase] not in requested
    }
    if unused_upstream:
        raise ValueError(
            f"Upstream configuration IDs are unused for phases: "
            f"{sorted(unused_upstream)}."
        )
    if any(not isinstance(value, str) or not value for value in upstream_ids.values()):
        raise ValueError("Upstream configuration IDs must be non-empty strings.")
    output_dir = output_root or benchmark.settings.output_dir
    store = ExperimentStore(
        output_dir,
        experiment_id,
        resume=resume,
        metadata={
            "experiment_name": benchmark.settings.name,
            "dataset_id": benchmark.settings.dataset_id,
            "dataset_revision": benchmark.settings.revision,
            "subset": subset,
            "expected_sentence_gold_counts": (
                benchmark.settings.expected_sentence_gold_counts.get(subset)
            ),
            "minimum_chunks_per_question": (
                benchmark.settings.minimum_chunks_per_question
            ),
            "split": benchmark.settings.split_roles[split_role],
            "split_role": split_role,
            "seed": benchmark.settings.seed,
            "embedding_model": benchmark.settings.embedding_model,
            "llm": benchmark.settings.llm,
            "mode": benchmark.settings.mode,
            **(
                {
                    "validation_experiment_id": selection_experiment_id,
                    "validation_selection_id": selection_snapshot["selection_id"],
                    "validation_selection_primary_metric": selection_snapshot["primary_metric"],
                }
                if selection_snapshot else {}
            ),
        },
    )
    from ragbench.api import load_samples

    samples = load_samples(
        subset,
        split=benchmark.settings.split_roles[split_role],
        num_samples=num_samples,
        seed=benchmark.settings.seed,
        sampling="seeded",
        unique=True,
        dataset_id=benchmark.settings.dataset_id,
        revision=benchmark.settings.revision,
    )
    outputs = {}
    chunk_input = None
    try:
        from ragbench.datasets.snapshot import persist_dataset_snapshot

        dataset_snapshot = persist_dataset_snapshot(
            store.root,
            samples,
            identity={
                "dataset_id": benchmark.settings.dataset_id,
                "dataset_revision": benchmark.settings.revision,
                "subset": subset,
                "split": benchmark.settings.split_roles[split_role],
                "split_role": split_role,
                "seed": benchmark.settings.seed,
                "sample_limit": int(num_samples),
            },
        )
        store.metadata["dataset_snapshot_version"] = dataset_snapshot["schema_version"]
        store.metadata["dataset_snapshot_path"] = "dataset/manifest.json"
        store.metadata["dataset_sample_count"] = dataset_snapshot["sample_count"]
        store._save_metadata()
        for phase in requested:
            if phase in {"embedding", "retrieval", "reranking", "prompting"} and chunk_input is None:
                chunk_input = prepare_chunk_input(
                    store, samples, subset, chunking_configuration_id
                )
            stage_input = prepare_stage_inputs(
                store,
                phase,
                samples,
                benchmark,
                subset,
                chunk_input,
                upstream_configuration_ids,
            )
            embedding_input = None
            phase_needs_embeddings = (
                (phase == "retrieval" and retrieval_needs_embeddings)
                or (phase == "prompting" and prompting_needs_embeddings)
            )
            if phase_needs_embeddings:
                if chunk_input is None:
                    raise ValueError("Dense/Hybrid execution requires completed chunking artifacts.")
                from .phase_engines import prepare_embedding_input
                embedding_input = prepare_embedding_input(
                    store, samples, chunk_input,
                    configuration_id=upstream_ids.get("embedding"),
                )
            effective_upstream_ids = dict(upstream_ids)
            if chunk_input:
                effective_upstream_ids["chunking"] = str(chunk_input["configuration_id"])
            stage_source = {
                "retrieval": "query_processing",
                "reranking": "retrieval",
                "prompting": "reranking",
            }.get(phase)
            if stage_input and stage_source:
                effective_upstream_ids[stage_source] = str(stage_input["configuration_id"])
            store.metadata["upstream_configuration_ids"] = effective_upstream_ids
            store._save_metadata()
            selection = (configuration_ids or {}).get(phase)
            outputs[phase] = run_benchmark_phase(
                phase,
                samples,
                subset=subset,
                benchmark_config=benchmark,
                configuration_ids=selection,
                store=store,
                split=benchmark.settings.split_roles[split_role],
                esegui_ragas=esegui_ragas,
                input_artifact_id=(chunk_input["artifact_id"] if chunk_input else None),
                chunk_records=chunk_input["records"] if chunk_input else None,
                chunk_configuration_id=(
                    chunk_input["configuration_id"] if chunk_input else None
                ),
                embedding_records=embedding_input["records"] if embedding_input else None,
                embedding_artifact_id=embedding_input["artifact_id"] if embedding_input else None,
                query_embedding_records=(
                    embedding_input.get("query_records") if embedding_input else None
                ),
                query_embedding_artifact_id=(
                    embedding_input.get("query_artifact_id") if embedding_input else None
                ),
                stage_inputs=stage_input["records"] if stage_input else None,
                stage_input_artifact_ids=(
                    stage_input["artifact_ids"] if stage_input else ()
                ),
                upstream_configuration_id=(
                    stage_input["configuration_id"] if stage_input else None
                ),
                resume=resume,
            )
            if stage_input:
                outputs[phase]["upstream_configuration_id"] = stage_input[
                    "configuration_id"
                ]
                outputs[phase]["upstream_artifact_ids"] = stage_input["artifact_ids"]
            if phase == "chunking":
                chunk_input = prepare_chunk_input(
                    store, samples, subset, chunking_configuration_id
                )
                if chunk_input:
                    outputs[phase]["selected_chunk_configuration_id"] = chunk_input[
                        "configuration_id"
                    ]
                    outputs[phase]["selected_chunks_artifact_id"] = chunk_input[
                        "artifact_id"
                    ]
    except Exception:
        store.finish("failed")
        raise
    store.finish()
    return {
        "experiment_id": store.experiment_id,
        "directory": str(store.root),
        "preflight": preflight(benchmark),
        "phases": outputs,
    }


