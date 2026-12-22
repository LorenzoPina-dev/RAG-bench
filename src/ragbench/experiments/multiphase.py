"""Branching multi-phase execution with immutable artifact references.

Each selected upstream configuration gets an isolated manifest. Completed
Parquet artifacts stay in their originating experiment and are referenced
read-only from downstream branches, avoiding duplicated files.
"""
from __future__ import annotations

import copy
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core import generate_phase_configs, load_benchmark_config, preflight
from ragbench.evaluation.metric_contract import extract_metric
from ragbench.experiments.scheduler import ordered_phases
from ragbench.storage.manager import ExperimentStore
from ragbench.utils.hashing import stable_hash

from .runner import (
    prepare_chunk_input,
    prepare_stage_inputs,
    run_benchmark_phase,
)
from .upstream_selection import SelectionPolicy, select_upstream_configurations


_SELECTABLE_PHASES = (
    "chunking",
    "embedding",
    "query_processing",
    "retrieval",
    "reranking",
    "prompting",
)


def _copy_completed_prefix(source: ExperimentStore, child_id: str, output_dir: str,
                           *, branch_metadata: Mapping[str, Any], resume: bool) -> ExperimentStore:
    # Branches must own their mutable metadata. A shallow copy here shares
    # nested lineage_nodes with the parent and sibling branches, mixing nodes
    # from independent executions into the same manifest.
    inherited = copy.deepcopy({
        key: value for key, value in source.metadata.items()
        if key not in {"schema_version", "experiment_id", "created_at", "status",
                       "stages", "completed_at", "branch_experiments", "branch_failures",
                       "task_shard_experiments", "task_shard_status", "task_shard_index_artifacts"}
    })
    inherited.update(dict(branch_metadata))
    child = ExperimentStore(output_dir, child_id, metadata=inherited, resume=resume)
    for stage_key, stage in sorted(source.metadata.get("stages", {}).items()):
        phase, name = stage_key.split("/", 1)
        child.register_artifact_reference(source, phase, name)
        summary_path = source.phase_dir(phase) / "summary.json"
        child_summary_path = child.phase_dir(phase) / "summary.json"
        if summary_path.is_file() and not child_summary_path.exists():
            child.write_summary(phase, json.loads(summary_path.read_text(encoding="utf-8")))
    return child


def _independent_phase_order(phases: Sequence[str]) -> tuple[str, ...]:
    """Run query transformation once before phases that create prerequisite branches.

    Query processing consumes only the original question. Its transformed-query
    artifacts are then inherited by chunking/embedding branches and selected
    later when retrieval evaluates the query-transform alternatives.
    """
    ordered = tuple(phases)
    if "query_processing" not in ordered:
        return ordered
    return (
        "query_processing",
        *(phase for phase in ordered if phase != "query_processing"),
    )


def _branch_id(parent_id: str, phase: str, configuration_id: str) -> str:
    digest = stable_hash(
        {"parent": parent_id, "phase": phase, "configuration_id": configuration_id}, 12
    )
    safe_phase = re.sub(r"[^a-zA-Z0-9_-]", "_", phase)
    return f"{parent_id}__{safe_phase}__{digest}"


def _select_explicit_single_configuration(
    store: ExperimentStore,
    phase: str,
    configuration_ids: Mapping[str, Sequence[str]] | None,
) -> list[dict[str, Any]] | None:
    """Honor a single explicitly requested configuration without ranking it.

    A baseline is not a competition between alternatives. Ranking its only
    candidate can fail when a quality metric is unavailable even though the
    run itself is valid. Chunking still has to pass the hard retrieval-pool
    eligibility constraint before its persisted chunks can be consumed.
    """
    selected_ids = [
        str(value) for value in (configuration_ids or {}).get(phase, ()) or ()
    ]
    if len(selected_ids) != 1:
        return None

    configuration_id = selected_ids[0]
    if phase == "chunking":
        eligibility_rows = store.read_parquet("chunking", "eligibility")
        eligibility = next(
            (
                row for row in eligibility_rows
                if str(row.get("configuration_id") or "") == configuration_id
            ),
            None,
        )
        if eligibility is not None and not bool(eligibility.get("eligible")):
            observed = eligibility.get("minimum_chunks_per_question", 0)
            required = eligibility.get("required_minimum", 20)
            under_minimum = eligibility.get("under_minimum_task_count")
            detail = (
                f"; {under_minimum} task sotto soglia"
                if under_minimum is not None else ""
            )
            raise ValueError(
                f"La configurazione Chunking esplicita {configuration_id!r} non è idonea: "
                f"minimo osservato {observed} chunk per task, requisito {required}{detail}. "
                "Nessun ranking può rendere utilizzabile una configurazione che non rispetta "
                "il pool minimo richiesto dal benchmark."
            )

    records = store.read_parquet(phase, "metrics")
    matching = [
        row for row in records
        if str(row.get("configuration_id") or "") == configuration_id
    ]
    if phase == "query_processing":
        failed_rows = []
        for row in matching:
            metric_blocks = row.get("metrics") or {}
            query_metrics = (
                metric_blocks.get("query_processing")
                or metric_blocks.get("query_processing_metrics")
                or {}
            )
            raw_attempted = query_metrics.get("transform_attempted")
            strategy = str(
                row.get("strategy") or query_metrics.get("strategy") or ""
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
                row.get("status") == "failed"
                or query_metrics.get("transform_status") == "failed"
                or (attempted and not succeeded)
            ):
                failed_rows.append(row)
        if failed_rows:
            first = failed_rows[0]
            query_metrics = (
                (first.get("metrics") or {}).get("query_processing")
                or (first.get("metrics") or {}).get("query_processing_metrics")
                or {}
            )
            raise ValueError(
                f"La configurazione Query Processing esplicita {configuration_id!r} "
                f"non è utilizzabile: {len(failed_rows)}/{len(matching)} trasformazioni "
                f"fallite. Prima task: {first.get('example_id')}; "
                f"errore: {query_metrics.get('transform_error') or 'non specificato'}."
            )
    completed = [
        row for row in matching
        if row.get("status", "completed") == "completed"
    ]
    if not completed:
        statuses = sorted({str(row.get("status") or "unknown") for row in matching})
        raise ValueError(
            f"La configurazione {phase} esplicita {configuration_id!r} non ha metriche "
            f"task completate (stati: {statuses or ['nessun record']})."
        )

    task_ids = sorted({
        str(row.get("example_id") or row.get("task_id") or "")
        for row in completed
        if row.get("example_id") or row.get("task_id")
    })
    return [{
        "configuration_id": configuration_id,
        "strategy": completed[0].get("strategy"),
        "primary_metric": None,
        "metric_path": None,
        "direction": "none",
        "mean": None,
        "selection_reason": "single_explicit_configuration",
        "rank": 1,
        "n": len(task_ids),
        "common_task_ids": task_ids,
    }]


def _selection_policy(
    policies: Mapping[str, SelectionPolicy | Mapping[str, Any]] | None,
    phase: str,
) -> SelectionPolicy | Mapping[str, Any]:
    return (policies or {}).get(phase, SelectionPolicy(mode="top"))


def _policy_dict(policy: SelectionPolicy | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(policy, Mapping):
        return dict(policy)
    return {
        "mode": policy.mode,
        "k": policy.k,
        "metric_weights": dict(policy.metric_weights),
        "pareto": policy.pareto,
        "include_ineligible": policy.include_ineligible,
    }


def _build_configuration_plan(
    benchmark: Any,
    phases: Sequence[str],
    configuration_ids: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[str]]:
    """Persist the complete runnable configuration set requested for each phase."""
    plan: dict[str, list[str]] = {}
    for phase in phases:
        explicitly_selected = list((configuration_ids or {}).get(phase) or [])
        explicitly_selected_set = set(map(str, explicitly_selected))
        plan[phase] = [
            str(row["configuration_id"])
            for row in generate_phase_configs(benchmark, phase)
            if row.get("runnable", True)
            and (
                not explicitly_selected_set
                or str(row.get("configuration_id")) in explicitly_selected_set
            )
        ]
        unknown_selected = explicitly_selected_set - set(plan[phase])
        if unknown_selected:
            raise ValueError(
                f"Requested {phase} configurations are absent or non-runnable: {sorted(unknown_selected)}"
            )
    return plan


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _selection_row_is_better(
    candidate: Mapping[str, Any],
    incumbent: Mapping[str, Any],
) -> bool:
    """Compare two validation selection rows on their reported primary metric."""
    candidate_mean = _finite_number(candidate.get("mean"))
    incumbent_mean = _finite_number(incumbent.get("mean"))
    direction = str(candidate.get("direction") or incumbent.get("direction") or "max")
    if candidate_mean is not None and incumbent_mean is not None:
        if candidate_mean != incumbent_mean:
            return (
                candidate_mean < incumbent_mean
                if direction == "min"
                else candidate_mean > incumbent_mean
            )
    elif candidate_mean is not None:
        return True
    elif incumbent_mean is not None:
        return False
    candidate_rank = _finite_number(candidate.get("rank"))
    incumbent_rank = _finite_number(incumbent.get("rank"))
    if candidate_rank is not None and incumbent_rank is not None and candidate_rank != incumbent_rank:
        return candidate_rank < incumbent_rank
    return str(candidate.get("configuration_id")) < str(incumbent.get("configuration_id"))


def collect_selected_configurations(tree: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """Collect one best frozen winner per phase and technique from a result tree.

    Validation evaluates configurations inside isolated upstream branches, so
    the same downstream technique (for example ``sparse`` retrieval) can appear
    as a branch winner more than once. Test/confirmation must only execute the
    single best configuration per technique, never re-optimize parameters, so
    merge those winners using their reported validation mean and keep the best.
    """
    selected: dict[str, dict[str, Mapping[str, Any]]] = {}

    def consider(phase: str, row: Mapping[str, Any]) -> None:
        config_id = row.get("configuration_id")
        if not config_id:
            return
        strategy = row.get("strategy")
        key = str(strategy) if strategy else f"configuration_id:{config_id}"
        phase_rows = selected.setdefault(phase, {})
        incumbent = phase_rows.get(key)
        if incumbent is None or _selection_row_is_better(row, incumbent):
            phase_rows[key] = row

    def walk(node: Mapping[str, Any] | None) -> None:
        if not isinstance(node, Mapping):
            return
        phase = node.get("phase")
        if phase:
            for key in ("selection", "final_selection"):
                rows = node.get(key)
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    continue
                for row in rows:
                    if isinstance(row, Mapping):
                        consider(str(phase), row)
        # Query-processing is precomputed once before chunk/embedding branches.
        # Its validation winner is attached to the retrieval-frontier node that
        # evaluated it, not to the earlier standalone phase node.
        query_processing_rows = node.get("query_processing_selection")
        if isinstance(query_processing_rows, Sequence) and not isinstance(
            query_processing_rows, (str, bytes)
        ):
            for row in query_processing_rows:
                if isinstance(row, Mapping):
                    consider("query_processing", row)
        walk(node.get("next") if isinstance(node.get("next"), Mapping) else None)
        for branch in node.get("branches") or ():
            if isinstance(branch, Mapping):
                walk(branch.get("result"))

    walk(tree)
    return {
        phase: [str(row["configuration_id"]) for row in phase_rows.values()]
        for phase, phase_rows in selected.items()
        if phase_rows
    }


_collect_selected_configurations = collect_selected_configurations


def _aggregate_qp_downstream_records(
    candidate_metrics: Sequence[tuple[str, str | None, Sequence[Mapping[str, Any]]]],
) -> list[dict[str, Any]]:
    """Build QP ranking records from mean downstream retrieval nDCG per task."""
    synthetic: list[dict[str, Any]] = []
    for configuration_id, strategy, records in candidate_metrics:
        per_task: dict[str, list[float]] = defaultdict(list)
        for record in records:
            if record.get("status", "completed") != "completed":
                continue
            task_id = str(record.get("example_id") or record.get("task_id") or "")
            if not task_id:
                continue
            value = extract_metric(record, "retrieval")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            number = float(value)
            if math.isfinite(number):
                per_task[task_id].append(number)
        for task_id, values in per_task.items():
            if not values:
                continue
            synthetic.append({
                "configuration_id": configuration_id,
                "example_id": task_id,
                "status": "completed",
                "strategy": strategy,
                "metrics": {
                    "retrieval": {
                        "sentence_strict": {
                            "metrics": {
                                "ndcg": sum(values) / len(values),
                            }
                        }
                    }
                },
            })
    return synthetic


def run_benchmark_candidates(
    *,
    subset: str = "techqa",
    split_role: str = "comparison",
    phases: Sequence[str] | None = None,
    num_samples: int = 0,
    selection: Mapping[str, SelectionPolicy | Mapping[str, Any]] | None = None,
    configuration_ids: Mapping[str, Sequence[str]] | None = None,
    config_dir: str | None = None,
    output_root: str | None = None,
    experiment_id: str | None = None,
    resume: bool = False,
    esegui_ragas: bool | None = None,
    selection_experiment_id: str | None = None,
) -> dict[str, Any]:
    """Run phases sequentially, branching on top/best_k/all upstream results.

    Selection keys identify the source phase: chunking, embedding,
    query_processing, retrieval, reranking or prompting. The next consuming
    phase runs once per selected upstream configuration, with an isolated
    artifact store for each branch.
    """
    from ragbench.api import load_samples
    from ragbench.datasets.content_identity import build_content_catalog
    from ragbench.storage import content_cache

    benchmark = load_benchmark_config(config_dir)
    if benchmark.settings.mode != "staged":
        raise NotImplementedError("Only staged experiment mode is supported.")
    if split_role not in benchmark.settings.split_roles:
        raise ValueError(f"Unknown split role {split_role!r}.")
    if subset not in benchmark.settings.subsets:
        raise ValueError(f"Unsupported subset {subset!r}.")
    requested = ordered_phases(tuple(phases or ()), benchmark.default_phases)
    if not requested:
        raise ValueError("At least one phase must be selected.")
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
    requested = _independent_phase_order(requested)
    output_dir = output_root or benchmark.settings.output_dir

    selection_snapshot = None
    if split_role == "confirmation":
        if not selection_experiment_id:
            raise ValueError(
                "Confirmation/test requires selection_experiment_id pointing to the completed validation experiment."
            )
        from .protocol import assert_split_role_allowed, load_validation_selection

        selection_snapshot = load_validation_selection(output_dir, selection_experiment_id)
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
    split = benchmark.settings.split_roles[split_role]
    allowed_selection_phases = set(_SELECTABLE_PHASES)
    unknown_selection_phases = set(selection or {}) - allowed_selection_phases
    if unknown_selection_phases:
        raise ValueError(
            f"Unknown upstream selection phases: {sorted(unknown_selection_phases)}."
        )
    effective_selection = {
        phase: (
            SelectionPolicy(mode="all")
            if split_role == "confirmation"
            else (selection or {}).get(phase, SelectionPolicy(mode="all"))
        )
        for phase in sorted(allowed_selection_phases)
    }
    configuration_plan = _build_configuration_plan(
        benchmark, requested, configuration_ids
    )

    metadata = {
        "experiment_name": benchmark.settings.name,
        "configuration_plan": configuration_plan,
        "dataset_id": benchmark.settings.dataset_id,
        "dataset_revision": benchmark.settings.revision,
        "subset": subset,
        "expected_sentence_gold_counts": benchmark.settings.expected_sentence_gold_counts.get(subset),
        "minimum_chunks_per_question": benchmark.settings.minimum_chunks_per_question,
        "split": split,
        "split_role": split_role,
        "seed": benchmark.settings.seed,
        "embedding_model": benchmark.settings.embedding_model,
        "llm": benchmark.settings.llm,
        "mode": benchmark.settings.mode,
        "grid_execution": {
            "search_order": "independent_query_processing_then_level_then_question_then_prerequisite_then_technique",
            "technique_order": "query_processing_once_per_question_then_question_then_prerequisite_branch_then_technique",
            "task_shard_persistence": "one_immutable_experiment_per_question_phase_and_prerequisite_branch",
            "default_upstream_selection": "all",
            "aggregate_after_each_technique": False,
            "aggregate_after_each_level": True,
            "aggregation_scope": "all_tasks_and_active_prerequisite_branches_before_next_phase",
            "query_processing_execution": "independent_once_before_chunking_and_embedding",
            "query_processing_reuse": "precomputed_transforms_inherited_by_retrieval_branches",
            "query_processing_selection": "retrieval_frontier_on_validation_frozen_on_confirmation",
            "aggregation": "mean_median_std_min_max_per_metric",
            "gold_variants": "kept_separate_per_annotator",
        },
        **(
            {
                "validation_experiment_id": selection_experiment_id,
                "validation_selection_id": selection_snapshot["selection_id"],
                "validation_selection_primary_metric": selection_snapshot["primary_metric"],
            }
            if selection_snapshot else {}
        ),
        "selection_policy": {
            phase: _policy_dict(policy)
            for phase, policy in effective_selection.items()
        },
    }
    # Persist the experiment identity before loading samples so the workspace
    # can select the new run immediately after launch.
    root = ExperimentStore(output_dir, experiment_id, metadata=metadata, resume=resume)
    try:
        samples = load_samples(
            subset, split=split, num_samples=num_samples, seed=benchmark.settings.seed,
            sampling="seeded", unique=True, dataset_id=benchmark.settings.dataset_id,
            revision=benchmark.settings.revision,
        )
        from ragbench.datasets.snapshot import persist_dataset_snapshot

        dataset_snapshot = persist_dataset_snapshot(
            root.root,
            samples,
            identity={
                "dataset_id": benchmark.settings.dataset_id,
                "dataset_revision": benchmark.settings.revision,
                "subset": subset,
                "split": split,
                "split_role": split_role,
                "seed": benchmark.settings.seed,
                "sample_limit": int(num_samples),
            },
        )
        root.metadata["dataset_snapshot_version"] = dataset_snapshot["schema_version"]
        root.metadata["dataset_snapshot_path"] = "dataset/manifest.json"
        root.metadata["dataset_sample_count"] = dataset_snapshot["sample_count"]
        root._save_metadata()
    except Exception:
        root.finish("failed")
        raise
    catalog_namespace = {
        "dataset_id": benchmark.settings.dataset_id,
        "dataset_revision": benchmark.settings.revision,
        "subset": subset,
        "split": split,
        "split_role": split_role,
        "seed": benchmark.settings.seed,
        "task_ids": [str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")) for sample in samples],
    }
    catalog = build_content_catalog(samples)
    catalog_path = content_cache.save_content_catalog(catalog, namespace=catalog_namespace)
    root.metadata["content_catalog_path"] = catalog_path
    root.metadata["content_catalog_summary"] = dict(catalog.get("summary") or {})
    root.metadata["content_cache_root"] = str(content_cache.cache_root())
    root._save_metadata()
    source_for_consumer = {
        "embedding": "retrieval",
        "query_processing": "retrieval",
        "retrieval": "reranking",
        "reranking": "prompting",
    }
    qp_strategies = {
        str(row["configuration_id"]): str(row["strategy"])
        for row in generate_phase_configs(benchmark, "query_processing")
    }

    def _select_for_phase(store: ExperimentStore, phase: str) -> list[dict[str, Any]]:
        explicit = _select_explicit_single_configuration(
            store, phase, configuration_ids
        )
        if explicit is not None:
            return explicit
        metrics = store.read_parquet(phase, "metrics")
        return select_upstream_configurations(
            metrics, phase, _selection_policy(effective_selection, phase)
        )

    def _task_shard_id(parent_id: str, phase: str, task_id: str) -> str:
        digest = stable_hash(
            {"parent": parent_id, "phase": phase, "task_id": task_id}, 14
        )
        return f"{parent_id}__task_{phase}_{digest}"

    def _phase_input_context(
        store: ExperimentStore,
        phase: str,
        chunk_configuration_id: str | None,
        upstream_ids: Mapping[str, str] | None,
    ) -> dict[str, Any]:
        chunk_input = None
        if phase in {"embedding", "retrieval", "reranking", "prompting"}:
            chunk_input = prepare_chunk_input(
                store, samples, subset, chunk_configuration_id
            )
        stage_input = prepare_stage_inputs(
            store, phase, samples, benchmark, subset, chunk_input, upstream_ids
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
                configuration_id=(upstream_ids or {}).get("embedding"),
            )
        if phase == "chunking":
            from .phase_engines import _dataset_input_id
            primary_input_id = _dataset_input_id(
                samples,
                dataset_id=benchmark.settings.dataset_id,
                revision=benchmark.settings.revision,
                phase="chunking",
                model_name=benchmark.settings.embedding_model,
            )
        elif phase == "query_processing":
            from .phase_engines import _query_processing_input_id
            primary_input_id = _query_processing_input_id(samples, benchmark)
        else:
            primary_input_id = str((chunk_input or {}).get("artifact_id") or "")
        stage_artifact_ids = (
            list(stage_input.get("artifact_ids") or []) if stage_input else []
        )
        artifact_input_ids = list(dict.fromkeys([
            primary_input_id,
            *([embedding_input["artifact_id"]] if embedding_input else []),
            *(
                [embedding_input["query_artifact_id"]]
                if embedding_input and embedding_input.get("query_artifact_id")
                else []
            ),
            *stage_artifact_ids,
        ]))
        return {
            "chunk_input": chunk_input,
            "stage_input": stage_input,
            "embedding_input": embedding_input,
            "primary_input_id": primary_input_id,
            "artifact_input_ids": artifact_input_ids,
        }

    def _merge_task_summaries(
        rows: Sequence[Mapping[str, Any]],
        *,
        phase: str,
    ) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for raw in rows:
            item = dict(raw)
            grouped.setdefault(str(item.get("configuration_id") or ""), []).append(item)
        additive_tokens = (
            "cache_hits", "cache_misses", "created", "invalid", "batches",
            "calls", "truncated", "successful", "failed", "attempts",
            "corpora",
        )
        merged = []
        for configuration_id, items in grouped.items():
            output = dict(items[0])
            keys = {key for item in items for key in item}
            for key in keys:
                values = [item.get(key) for item in items if item.get(key) is not None]
                if not values:
                    continue
                if all(isinstance(value, bool) for value in values):
                    if key in {"eligible", "execution_eligible"}:
                        output[key] = all(values)
                    elif key.startswith("included_"):
                        output[key] = any(values)
                    continue
                if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                    token = key.lower()
                    is_additive = (
                        token in {"tasks", "chunks", "num_chunks"}
                        or token.startswith(("total_", "num_", "count_", "n_", "chunks_", "gold_chunks_"))
                        or token.endswith(("_count", "_calls", "_created", "_invalid", "_labeled", "_any_variant"))
                        or any(part in token for part in additive_tokens)
                    )
                    is_mean = token.startswith(("mean_", "avg_", "average_")) or any(
                        marker in token for marker in ("_rate", "_ratio", "_mean", "_average")
                    )
                    if is_additive and not is_mean:
                        output[key] = sum(float(value) for value in values)
                    elif is_mean:
                        output[key] = sum(float(value) for value in values) / len(values)
                    elif token.endswith("_s") or token.endswith("_elapsed_s"):
                        output[key] = sum(float(value) for value in values)
                        output[key] = sum(float(value) for value in values)
                    elif token.startswith(("min_", "minimum_")):
                        output[key] = min(values)
                    elif token.startswith(("max_", "maximum_")):
                        output[key] = max(values)
                    else:
                        output[key] = sum(float(value) for value in values) / len(values)
                elif all(isinstance(value, list) for value in values):
                    flattened = []
                    for value in values:
                        flattened.extend(value)
                    output[key] = flattened
            output["configuration_id"] = configuration_id
            output["tasks"] = len({
                str(item.get("task_id") or item.get("example_id") or position)
                for position, item in enumerate(items)
            })
            merged.append(output)
        return merged

    def aggregate_task_shards(
        store: ExperimentStore,
        index: int,
        chunk_configuration_id: str | None,
        upstream_ids: Mapping[str, str] | None,
    ) -> dict[str, Any]:
        phase = requested[index]
        shard_map = dict(
            (store.metadata.get("task_shard_experiments") or {}).get(phase) or {}
        )
        task_ids = [
            str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
            for sample in samples
        ]
        missing = [task_id for task_id in task_ids if task_id not in shard_map]
        if missing:
            raise ValueError(
                f"Cannot aggregate {phase}: {len(missing)} task shards are missing; "
                f"first missing task={missing[0]!r}."
            )
        context = _phase_input_context(
            store, phase, chunk_configuration_id, upstream_ids
        )
        input_ids = context["artifact_input_ids"]
        primary_input_id = context["primary_input_id"]
        phase_rows = [
            row for row in generate_phase_configs(benchmark, phase)
            if row.get("runnable", True)
            and (
                not (configuration_ids or {}).get(phase)
                or str(row.get("configuration_id") or "") in set((configuration_ids or {}).get(phase) or [])
            )
        ]
        shard_stores: list[ExperimentStore] = []
        index_rows = []
        for sample in samples:
            task_id = str(
                getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
            )
            shard_id = str(shard_map[task_id])
            shard = ExperimentStore(output_dir, shard_id, resume=True)
            shard_stores.append(shard)
            phase_stages = {
                name.split("/", 1)[1]: stage
                for name, stage in (shard.metadata.get("stages") or {}).items()
                if name.startswith(f"{phase}/")
                and not stage.get("read_only_reference")
            }
            index_rows.append({
                "phase": phase,
                "task_id": task_id,
                "experiment_id": shard_id,
                "status": (store.metadata.get("task_shard_status") or {}).get(phase, {}).get(task_id, "completed"),
                "configuration_ids": [
                    str(row.get("configuration_id") or "")
                    for row in phase_rows
                ],
                "artifact_ids": sorted({
                    str(stage.get("artifact_id") or "")
                    for stage in phase_stages.values()
                    if stage.get("artifact_id")
                }),
            })
        index_id = store.write_parquet(
            phase,
            "task_shard_index",
            index_rows,
            configuration_id=stable_hash(
                {"phase": phase, "tasks": task_ids, "shards": [row["experiment_id"] for row in index_rows]}, 64
            ),
            input_artifact_ids=input_ids,
        )
        store.metadata.setdefault("task_shard_index_artifacts", {})[phase] = index_id
        store._save_metadata()

        if phase in {"chunking", "embedding", "query_processing"}:
            artifact_names = {
                "chunking": ("eligibility", "chunks", "configuration_summary", "corpus_metrics"),
                "embedding": ("vectors", "query_vectors", "configuration_summary", "batches"),
                "query_processing": ("transformed_queries", "configuration_summary"),
            }[phase]
            artifacts: dict[str, list[dict[str, Any]]] = {}
            for name in artifact_names:
                artifacts[name] = []
                for sample, shard in zip(samples, shard_stores):
                    stage_key = f"{phase}/{name}"
                    if (
                        stage_key not in shard.metadata.get("stages", {})
                        or shard.metadata["stages"][stage_key].get("read_only_reference")
                    ):
                        continue
                    task_id = str(
                        getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
                    )
                    for raw_record in shard.read_parquet(phase, name):
                        record = dict(raw_record)
                        record.setdefault("task_id", task_id)
                        artifacts[name].append(record)
            task_position = {task_id: position for position, task_id in enumerate(task_ids)}
            for artifact_rows in artifacts.values():
                for artifact_record in artifact_rows:
                    record_task_id = str(
                        artifact_record.get("task_id")
                        or artifact_record.get("example_id")
                        or ""
                    )
                    if record_task_id in task_position and artifact_record.get("question_id") is not None:
                        artifact_record["question_id"] = task_position[record_task_id]
                    metadata_value = artifact_record.get("metadata")
                    if isinstance(metadata_value, Mapping) and record_task_id in task_position:
                        metadata_copy = dict(metadata_value)
                        if "question_id" in metadata_copy:
                            metadata_copy["question_id"] = task_position[record_task_id]
                        artifact_record["metadata"] = metadata_copy
            metrics = [
                {
                    **dict(record),
                    "experiment_id": store.experiment_id,
                    "input_artifact_id": primary_input_id,
                }
                for shard in shard_stores
                for record in (
                    shard.read_parquet(phase, "metrics")
                    if f"{phase}/metrics" in shard.metadata.get("stages", {})
                    and not shard.metadata["stages"][f"{phase}/metrics"].get("read_only_reference")
                    else []
                )
            ]
            if phase == "chunking":
                eligibility_by_config: dict[str, list[dict[str, Any]]] = {}
                for item in artifacts["eligibility"]:
                    eligibility_by_config.setdefault(str(item.get("configuration_id") or ""), []).append(item)
                artifacts["eligibility"] = []
                for configuration_id, items in eligibility_by_config.items():
                    counts = [
                        int(value)
                        for item in items
                        for value in (item.get("chunk_counts_by_question") or [])
                    ]
                    minimum = min(counts) if counts else 0
                    required = max((int(item.get("required_minimum") or 20) for item in items), default=20)
                    present_task_ids = {
                        str(item.get("task_id") or "") for item in items
                    }
                    coverage_complete = (
                        len(items) == len(samples)
                        and present_task_ids == set(task_ids)
                    )
                    under = [
                        str(item.get("task_id") or "")
                        for item in items
                        if not bool(item.get("eligible"))
                    ]
                    if not coverage_complete:
                        present = {
                            str(item.get("task_id") or "")
                            for item in items
                        }
                        under.extend(
                            task_id for task_id in task_ids if task_id not in present
                        )
                    artifacts["eligibility"].append({
                        "configuration_id": configuration_id,
                        "strategy": next((item.get("strategy") for item in items if item.get("strategy")), ""),
                        "eligible": coverage_complete and bool(counts) and minimum >= required,
                        "execution_eligible": coverage_complete and bool(counts) and all(count > 0 for count in counts),
                        "minimum_chunks_per_question": minimum,
                        "chunk_counts_by_question": counts,
                        "under_minimum_tasks": under,
                        "under_minimum_task_count": len(under),
                        "required_minimum": required,
                        "reason": None if counts and minimum >= required else "minimum_chunks_per_question_not_met",
                    })
            if "configuration_summary" in artifacts:
                artifacts["configuration_summary"] = _merge_task_summaries(
                    artifacts["configuration_summary"], phase=phase
                )
            from .phase_engines import _write_phase
            phase_summary = {
                "tasks": len(samples),
                "configuration_ids": [str(row["configuration_id"]) for row in phase_rows],
                "metrics_scope": f"{phase}_only_task_shard_aggregate",
                "task_shards": len(shard_stores),
            }
            if phase == "chunking":
                phase_summary.update({
                    "eligible_configurations": sum(bool(item.get("eligible")) for item in artifacts["eligibility"]),
                    "ineligible_configurations": sum(not bool(item.get("eligible")) for item in artifacts["eligibility"]),
                    "execution_eligible_configurations": sum(bool(item.get("execution_eligible")) for item in artifacts["eligibility"]),
                    "gold_policy": "annotator_variants_evaluated_independently_no_union",
                })
            _write_phase(
                store, phase, phase_rows, input_ids, artifacts, metrics, phase_summary
            )
            phase_output = {
                "experiment_id": store.experiment_id,
                "phase": phase,
                "artifact_id": store.metadata["stages"][f"{phase}/metrics"]["artifact_id"],
                "directory": str(store.root),
                "task_shards": len(shard_stores),
            }
        else:
            from .runner import _write_stage
            import json
            aggregated_results = []
            for row in phase_rows:
                configuration_id = str(row["configuration_id"])
                details = []
                for shard in shard_stores:
                    artifact_name = f"technique_details_{configuration_id}"
                    stage_key = f"{phase}/{artifact_name}"
                    if stage_key not in shard.metadata.get("stages", {}):
                        continue
                    for detail_row in shard.read_parquet(phase, artifact_name):
                        try:
                            detail = json.loads(str(detail_row.get("detail_json") or "{}"))
                        except (TypeError, ValueError):
                            continue
                        if isinstance(detail, dict):
                            detail_task_id = str(
                                detail.get("task_id") or detail.get("sample_id") or ""
                            )
                            if detail_task_id in task_ids:
                                detail["question_id"] = task_ids.index(detail_task_id)
                            details.append(detail)
                details.sort(key=lambda item: task_ids.index(
                    str(item.get("task_id") or item.get("sample_id") or "")
                ) if str(item.get("task_id") or item.get("sample_id") or "") in task_ids else len(task_ids))
                aggregated_results.append({
                    "config": {"nome": configuration_id},
                    "dettagli": details,
                })
            metrics_position = {task_id: position for position, task_id in enumerate(task_ids)}
            aggregated_metric_records = [
                {
                    **dict(record),
                    "experiment_id": store.experiment_id,
                    "input_artifact_id": primary_input_id,
                    **(
                        {"question_id": metrics_position[str(record.get("example_id") or "")]}
                        if str(record.get("example_id") or "") in metrics_position
                        else {}
                    ),
                }
                for shard in shard_stores
                for record in (
                    shard.read_parquet(phase, "metrics")
                    if f"{phase}/metrics" in shard.metadata.get("stages", {})
                    and not shard.metadata["stages"][f"{phase}/metrics"].get("read_only_reference")
                    else []
                )
            ]
            if not any(result["dettagli"] for result in aggregated_results):
                # Lightweight/mock phase engines may persist metric rows without
                # detail JSON. Preserve their measurable outputs; production
                # retrieval/reranking/generation runners normally take the rich
                # detail path below.
                from .lineage import record_phase_configuration_nodes
                metrics_records = [
                    {
                        **dict(record),
                        "experiment_id": store.experiment_id,
                        "input_artifact_id": primary_input_id,
                    }
                    for shard in shard_stores
                    for record in (
                        shard.read_parquet(phase, "metrics")
                        if f"{phase}/metrics" in shard.metadata.get("stages", {})
                        and not shard.metadata["stages"][f"{phase}/metrics"].get("read_only_reference")
                        else []
                    )
                ]
                if not metrics_records:
                    raise ValueError(f"No per-task metrics or detail artifacts were found for {phase} aggregation.")
                artifact_names = {
                    "retrieval": ("candidate_pool", "retrieved_chunks", "rankings"),
                    "reranking": ("rankings_before", "rankings_after"),
                    "prompting": ("prompts", "generated_answers"),
                }.get(phase, ())
                artifact_records = {
                    name: [
                        dict(record)
                        for shard in shard_stores
                        for record in (
                            shard.read_parquet(phase, name)
                            if f"{phase}/{name}" in shard.metadata.get("stages", {})
                            and not shard.metadata["stages"][f"{phase}/{name}"].get("read_only_reference")
                            else []
                        )
                    ]
                    for name in artifact_names
                }
                fingerprint = stable_hash({
                    "configuration_ids": [row["configuration_id"] for row in phase_rows],
                    "execution_protocol": "question-major-physical-isolation-v1",
                }, 64)
                for name, records in artifact_records.items():
                    store.write_parquet(
                        phase, name, records,
                        configuration_id=fingerprint,
                        input_artifact_ids=input_ids,
                    )
                store.write_parquet(
                    phase, "metrics", metrics_records,
                    configuration_id=fingerprint,
                    input_artifact_ids=input_ids,
                )
                with store.batch_metadata_writes():
                    record_phase_configuration_nodes(
                        store, phase=phase, rows=phase_rows,
                        input_artifact_ids=input_ids,
                        artifact_records=artifact_records,
                        metrics_records=metrics_records,
                    )
                phase_output = {
                    "experiment_id": store.experiment_id,
                    "phase": phase,
                    "artifact_id": store.metadata["stages"][f"{phase}/metrics"]["artifact_id"],
                    "directory": str(store.root),
                    "task_shards": len(shard_stores),
                    "metrics_only_aggregate": True,
                }
            else:
                import json
                for result in aggregated_results:
                    configuration_id = str((result.get("config") or {}).get("nome") or "")
                    detail_rows = [
                        {
                            "configuration_id": configuration_id,
                            "example_id": str(
                                detail.get("task_id") or detail.get("sample_id") or ""
                            ),
                            "question_id": (
                                task_ids.index(str(
                                    detail.get("task_id") or detail.get("sample_id") or ""
                                ))
                                if str(detail.get("task_id") or detail.get("sample_id") or "") in task_ids
                                else None
                            ),
                            "detail_json": json.dumps(
                                dict(detail), ensure_ascii=False, default=str,
                                separators=(",", ":"),
                            ),
                        }
                        for detail in (result.get("dettagli") or [])
                    ]
                    store.write_parquet(
                        phase,
                        f"technique_details_{configuration_id}",
                        detail_rows,
                        configuration_id=configuration_id,
                        input_artifact_ids=input_ids,
                    )
                _write_stage(
                    store,
                    phase,
                    phase_rows,
                    aggregated_results,
                    input_artifact_id=primary_input_id,
                    configuration_id=stable_hash({
                        "configuration_ids": [row["configuration_id"] for row in phase_rows],
                        "execution_protocol": "question-major-physical-isolation-v1",
                    }, 64),
                    model_name=benchmark.settings.llm,
                    input_artifact_ids=input_ids,
                    metrics_records_override=aggregated_metric_records,
                    upstream_configuration_id=(
                        (upstream_ids or {}).get({
                            "retrieval": "query_processing",
                            "reranking": "retrieval",
                            "prompting": "reranking",
                        }.get(phase, ""), None)
                        or chunk_configuration_id
                    ),
                    selected_configuration_count=len(phase_rows),
                    total_configuration_count=len(generate_phase_configs(benchmark, phase)),
                )
                phase_output = {
                    "experiment_id": store.experiment_id,
                    "phase": phase,
                    "artifact_id": store.metadata["stages"][f"{phase}/metrics"]["artifact_id"],
                    "directory": str(store.root),
                    "task_shards": len(shard_stores),
                    "results": aggregated_results,
                }
        store.metadata.setdefault("task_shard_status", {}).setdefault(phase, {})
        for task_id in task_ids:
            store.metadata["task_shard_status"][phase][task_id] = "aggregated"
        store._save_metadata()
        phase_output["task_shard_index_artifact_id"] = index_id
        phase_output["selected_upstream_configuration_id"] = (
            (context.get("stage_input") or {}).get("configuration_id")
            or chunk_configuration_id
        )
        return phase_output

    def execute_task(
        store: ExperimentStore,
        index: int,
        chunk_configuration_id: str | None,
        upstream_ids: Mapping[str, str] | None,
        sample: Any,
    ) -> dict[str, Any]:
        phase = requested[index]
        task_id = str(
            getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
        )
        if not task_id:
            raise ValueError(f"{phase} task shard requires a stable task_id.")
        shard_id = _task_shard_id(store.experiment_id, phase, task_id)
        shard = _copy_completed_prefix(
            store,
            shard_id,
            output_dir,
            branch_metadata={
                "task_shard": True,
                "task_shard_phase": phase,
                "task_shard_task_id": task_id,
                "task_shard_parent_experiment_id": store.experiment_id,
            },
            resume=resume,
        )
        shard.metadata.pop("parent_experiment_id", None)
        shard.metadata.pop("branch_from_phase", None)
        shard.metadata.pop("branch_configuration_id", None)
        shard.metadata.update({
            "task_shard": True,
            "task_shard_phase": phase,
            "task_shard_task_id": task_id,
            "task_shard_parent_experiment_id": store.experiment_id,
        })
        effective_upstream_ids = dict(upstream_ids or {})

        # Publish the task -> shard mapping before resolving any prerequisite
        # input. Preparation errors (missing chunks, vectors or stage records)
        # must leave an explicit failed shard, not an orphan directory.
        store.metadata.setdefault("task_shard_experiments", {}).setdefault(
            phase, {}
        )[task_id] = shard_id
        store.metadata.setdefault("task_shard_status", {}).setdefault(
            phase, {}
        )[task_id] = "running"
        store.metadata["upstream_configuration_ids"] = effective_upstream_ids
        store._save_metadata()
        shard._save_metadata()

        try:
            chunk_input = None
            if phase in {"embedding", "retrieval", "reranking", "prompting"}:
                chunk_input = prepare_chunk_input(
                    shard, [sample], subset, chunk_configuration_id,
                    allow_task_subset=True,
                )
            stage_input = prepare_stage_inputs(
                shard, phase, [sample], benchmark, subset, chunk_input, upstream_ids,
                allow_task_subset=True,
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
                    shard, [sample], chunk_input,
                    configuration_id=(upstream_ids or {}).get("embedding"),
                    allow_task_subset=True,
                )
            stage_source = {
                "retrieval": "query_processing",
                "reranking": "retrieval",
                "prompting": "reranking",
            }.get(phase)
            if stage_input and stage_source:
                effective_upstream_ids[stage_source] = str(stage_input["configuration_id"])
            shard.metadata["upstream_configuration_ids"] = effective_upstream_ids
            store.metadata["upstream_configuration_ids"] = effective_upstream_ids
            store._save_metadata()
            shard._save_metadata()

            with shard.batch_metadata_writes():
                output = run_benchmark_phase(
                    phase,
                    [sample],
                    subset=subset,
                    benchmark_config=benchmark,
                    configuration_ids=(configuration_ids or {}).get(phase),
                    store=shard,
                    split=split,
                    esegui_ragas=esegui_ragas,
                    input_artifact_id=chunk_input["artifact_id"] if chunk_input else None,
                    chunk_records=chunk_input["records"] if chunk_input else None,
                    chunk_configuration_id=chunk_input["configuration_id"] if chunk_input else None,
                    embedding_records=embedding_input["records"] if embedding_input else None,
                    embedding_artifact_id=embedding_input["artifact_id"] if embedding_input else None,
                    query_embedding_records=(
                        embedding_input.get("query_records") if embedding_input else None
                    ),
                    query_embedding_artifact_id=(
                        embedding_input.get("query_artifact_id") if embedding_input else None
                    ),
                    stage_inputs=stage_input["records"] if stage_input else None,
                    stage_input_artifact_ids=stage_input["artifact_ids"] if stage_input else (),
                    upstream_configuration_id=stage_input["configuration_id"] if stage_input else None,
                    resume=resume,
                    include_ineligible_chunkers=(phase == "chunking"),
                    retain_question_index_cache=True,
                )
            shard.finish()
        except Exception as exc:
            from datetime import datetime, timezone
            from .lineage import mark_running_configuration_nodes_failed
            failure = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            # Persist the original exception even when failure occurs before a
            # configuration-level lineage node is created (e.g. data/preflight
            # errors). The parent manifest keeps a compact task -> error index.
            shard.metadata["task_shard_error"] = {
                **failure,
                "phase": phase,
                "task_id": task_id,
            }
            shard._save_metadata()
            mark_running_configuration_nodes_failed(shard, phase=phase, error=exc)
            shard.finish("failed")
            store.metadata.setdefault("task_shard_errors", {}).setdefault(
                phase, {}
            )[task_id] = {
                **failure,
                "experiment_id": shard_id,
            }
            store.metadata.setdefault("task_shard_status", {}).setdefault(
                phase, {}
            )[task_id] = "failed"
            store._save_metadata()
            raise
        store.metadata.setdefault("task_shard_status", {}).setdefault(
            phase, {}
        )[task_id] = "completed"
        store._save_metadata()
        return {"task_id": task_id, "experiment_id": shard_id, "output": output}

    def execute_batch_phase(
        store: ExperimentStore,
        index: int,
        chunk_configuration_id: str | None,
        upstream_ids: Mapping[str, str] | None,
    ) -> dict[str, Any]:
        """Run corpus embedding as one batch while retaining per-task outputs."""
        phase = requested[index]
        if phase != "embedding":
            raise ValueError("Only embedding uses the cohort-batched phase executor.")
        context = _phase_input_context(
            store, phase, chunk_configuration_id, upstream_ids
        )
        chunk_input = context["chunk_input"]
        if chunk_input is None:
            raise ValueError("Embedding requires a completed chunking artifact.")
        store.metadata["upstream_configuration_ids"] = dict(upstream_ids or {})
        store.metadata.setdefault("phase_execution_modes", {})[phase] = "cohort_batch"
        store._save_metadata()
        with store.batch_metadata_writes():
            output = run_benchmark_phase(
                phase,
                samples,
                subset=subset,
                benchmark_config=benchmark,
                configuration_ids=(configuration_ids or {}).get(phase),
                store=store,
                split=split,
                esegui_ragas=esegui_ragas,
                input_artifact_id=chunk_input["artifact_id"],
                chunk_records=chunk_input["records"],
                chunk_configuration_id=chunk_input["configuration_id"],
                resume=resume,
                retain_question_index_cache=True,
            )
        output["execution_mode"] = "cohort_batch"
        output["selected_upstream_configuration_id"] = chunk_input["configuration_id"]
        return output

    def _record_branch_failure(
        parent_store: ExperimentStore,
        *,
        phase: str,
        upstream_phase: str,
        configuration_id: str | None,
        experiment_id: str,
        error: Mapping[str, Any] | BaseException | str,
    ) -> dict[str, Any]:
        if isinstance(error, Mapping):
            error_payload = dict(error)
        elif isinstance(error, BaseException):
            error_payload = {
                "error_type": type(error).__name__,
                "error": str(error),
            }
        else:
            error_payload = {"error": str(error)}
        failure = {
            "phase": phase,
            "upstream_phase": upstream_phase,
            "configuration_id": configuration_id,
            "experiment_id": experiment_id,
            **error_payload,
        }
        failures = parent_store.metadata.setdefault("branch_failures", [])
        identity = (
            failure["phase"],
            failure["upstream_phase"],
            failure["configuration_id"],
            failure["experiment_id"],
        )
        if not any(
            (
                item.get("phase"),
                item.get("upstream_phase"),
                item.get("configuration_id"),
                item.get("experiment_id"),
            ) == identity
            for item in failures
            if isinstance(item, Mapping)
        ):
            failures.append(failure)
        parent_store.metadata["status"] = "failed"
        parent_store.metadata["completed_at"] = (
            parent_store.metadata.get("completed_at")
            or __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat()
        )
        parent_store._save_metadata()
        return failure

    def continue_many_after_phase(
        entries: Sequence[Mapping[str, Any]],
        index: int,
    ) -> list[dict[str, Any]]:
        """Advance a whole prerequisite frontier one level at a time.

        The task loop is outside the prerequisite loop: for each question, all
        active prerequisite branches execute their techniques before the next
        question is scheduled. Aggregation is completed for every branch before
        any subsequent phase starts.
        """
        phase = requested[index]
        next_index = index + 1
        nodes = [
            {"phase": phase, "output": dict(entry["phase_output"])}
            for entry in entries
        ]
        if next_index >= len(requested):
            for entry, node in zip(entries, nodes):
                if phase in allowed_selection_phases:
                    selected = _select_for_phase(entry["store"], phase)
                    node["selection"] = selected
                    node["final_selection"] = selected
                entry["store"].finish()
            return nodes

        next_phase = requested[next_index]
        # Query processing has already run once on the root experiment.
        # Its persisted transformed-query artifacts are inherited by the
        # chunking/embedding branches. At this frontier, evaluate each selected
        # transform against retrieval without recomputing the transform itself.
        if (
            next_phase == "retrieval"
            and "query_processing" in requested[:next_index]
        ):
            selection_phase = "query_processing"
            candidate_states: list[dict[str, Any]] = []
            states_by_parent: dict[int, list[dict[str, Any]]] = {}
            for parent_index, entry in enumerate(entries):
                selected = _select_for_phase(entry["store"], selection_phase)
                candidate_ids = [
                    str(row["configuration_id"]) for row in selected
                ]
                if not candidate_ids:
                    raise ValueError(
                        "No completed query_processing configuration is available for downstream evaluation."
                    )
                states_by_parent[parent_index] = []
                for qp_id in candidate_ids:
                    parent_store = entry["store"]
                    is_branch = len(candidate_ids) > 1
                    if is_branch:
                        child_id = _branch_id(parent_store.experiment_id, selection_phase, qp_id)
                        child = _copy_completed_prefix(
                            parent_store, child_id, output_dir,
                            branch_metadata={
                                "parent_experiment_id": parent_store.experiment_id,
                                "branch_from_phase": selection_phase,
                                "branch_configuration_id": qp_id,
                                "branch_selection": _policy_dict(effective_selection[selection_phase]),
                            },
                            resume=resume,
                        )
                        parent_store.metadata["branch_experiments"] = list(
                            dict.fromkeys([
                                *(parent_store.metadata.get("branch_experiments") or []),
                                child_id,
                            ])
                        )
                        parent_store._save_metadata()
                    else:
                        child_id = parent_store.experiment_id
                        child = parent_store
                    state = {
                        "store": child,
                        "experiment_id": child_id,
                        "configuration_id": qp_id,
                        "branch": is_branch,
                        "chunk_configuration_id": entry["chunk_configuration_id"],
                        "upstream_ids": {
                            **dict(entry.get("upstream_ids") or {}),
                            selection_phase: qp_id,
                        },
                        "parent_index": parent_index,
                        "retrieval_output": None,
                        "failed": False,
                    }
                    candidate_states.append(state)
                    states_by_parent[parent_index].append(state)

            for sample in samples:
                for state in candidate_states:
                    if state["failed"]:
                        continue
                    try:
                        execute_task(
                            state["store"], next_index,
                            state["chunk_configuration_id"],
                            state["upstream_ids"], sample,
                        )
                    except Exception as exc:
                        state["failed"] = True
                        state["store"].finish("failed")
                        state["error"] = {
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
            for state in candidate_states:
                if state["failed"]:
                    continue
                state["store"]._save_metadata()
                try:
                    with state["store"].batch_metadata_writes():
                        state["retrieval_output"] = aggregate_task_shards(
                            state["store"], next_index,
                            state["chunk_configuration_id"], state["upstream_ids"],
                        )
                except Exception as exc:
                    state["failed"] = True
                    state["store"].finish("failed")
                    state["error"] = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }

            recursive_states: list[dict[str, Any]] = []
            recursive_parent_links: list[tuple[int, dict[str, Any]]] = []
            for parent_index, parent_states in states_by_parent.items():
                parent_store = entries[parent_index]["store"]
                for state in parent_states:
                    if state["failed"]:
                        _record_branch_failure(
                            parent_store,
                            phase=next_phase,
                            upstream_phase=selection_phase,
                            configuration_id=state.get("configuration_id"),
                            experiment_id=state["experiment_id"],
                            error=state.get("error") or "task branch failed",
                        )
                usable = [state for state in parent_states if not state["failed"]]
                if not usable:
                    nodes[parent_index]["branch_failures"] = [
                        state.get("error") for state in parent_states if state.get("error")
                    ]
                    continue
                synthetic_records = _aggregate_qp_downstream_records([
                    (
                        state["configuration_id"],
                        qp_strategies.get(state["configuration_id"]),
                        state["store"].read_parquet("retrieval", "metrics"),
                    )
                    for state in usable
                ])
                if split_role == "confirmation":
                    # Preserve every frozen validation winner, including failed
                    # attempts. A failed test branch must be reported as failed;
                    # it must never silently disappear from the confirmation set.
                    selected_qp = [
                        {
                            "configuration_id": state["configuration_id"],
                            "strategy": qp_strategies.get(state["configuration_id"]),
                            "selection_reason": "frozen_confirmation_configuration",
                        }
                        for state in parent_states
                    ]
                else:
                    explicit = _select_explicit_single_configuration(
                        entries[parent_index]["store"],
                        selection_phase,
                        configuration_ids,
                    ) if len(parent_states) == 1 else None
                    selected_qp = explicit or select_upstream_configurations(
                        synthetic_records,
                        selection_phase,
                        _selection_policy(effective_selection, selection_phase),
                    )
                if phase == selection_phase:
                    nodes[parent_index]["selection"] = selected_qp
                else:
                    nodes[parent_index]["query_processing_selection"] = selected_qp
                if len(parent_states) > 1 and not any(
                    state["failed"] for state in parent_states
                ):
                    entries[parent_index]["store"].finish()
                selected_ids = {
                    str(row["configuration_id"]) for row in selected_qp
                }
                for state in parent_states:
                    retrieval_node = {
                        "phase": "retrieval",
                        "output": state.get("retrieval_output") or {},
                    }
                    if state["failed"]:
                        retrieval_node["error"] = state.get("error")
                    if state["configuration_id"] in selected_ids and not state["failed"]:
                        recursive_states.append({
                            "store": state["store"],
                            "phase_output": state["retrieval_output"],
                            "chunk_configuration_id": state["chunk_configuration_id"],
                            "upstream_ids": state["upstream_ids"],
                        })
                        recursive_parent_links.append((parent_index, state))
                    else:
                        if state["branch"]:
                            state["store"].finish()
                            nodes[parent_index].setdefault("branches", []).append({
                                "experiment_id": state["experiment_id"],
                                "configuration_id": state["configuration_id"],
                                "result": retrieval_node,
                            })
                        else:
                            nodes[parent_index]["next"] = retrieval_node
            if recursive_states:
                continued = continue_many_after_phase(recursive_states, next_index)
                for state, child_node in zip(recursive_parent_links, continued):
                    parent_index, candidate_state = state
                    if candidate_state["branch"]:
                        nodes[parent_index].setdefault("branches", []).append({
                            "experiment_id": candidate_state["experiment_id"],
                            "configuration_id": candidate_state["configuration_id"],
                            "result": child_node,
                        })
                    else:
                        nodes[parent_index]["next"] = child_node
            return nodes

        next_states: list[dict[str, Any]] = []
        for parent_index, entry in enumerate(entries):
            parent_store = entry["store"]
            chunk_id = entry.get("chunk_configuration_id")
            upstream = dict(entry.get("upstream_ids") or {})
            is_chunk_source = phase == "chunking" and next_phase != "chunking"
            is_stage_source = source_for_consumer.get(phase) == next_phase
            if is_chunk_source or is_stage_source:
                selected = _select_for_phase(parent_store, phase)
                nodes[parent_index]["selection"] = selected
                if not selected:
                    raise ValueError(
                        f"No completed {phase} configuration is available for {next_phase}."
                    )
                for candidate in selected:
                    chosen_id = str(candidate["configuration_id"])
                    is_branch = len(selected) > 1
                    if is_branch:
                        child_id = _branch_id(parent_store.experiment_id, phase, chosen_id)
                        child = _copy_completed_prefix(
                            parent_store, child_id, output_dir,
                            branch_metadata={
                                "parent_experiment_id": parent_store.experiment_id,
                                "branch_from_phase": phase,
                                "branch_configuration_id": chosen_id,
                                "branch_selection": _policy_dict(effective_selection[phase]),
                            },
                            resume=resume,
                        )
                        parent_store.metadata["branch_experiments"] = list(
                            dict.fromkeys([
                                *(parent_store.metadata.get("branch_experiments") or []),
                                child_id,
                            ])
                        )
                        parent_store._save_metadata()
                    else:
                        child_id = parent_store.experiment_id
                        child = parent_store
                    next_states.append({
                        "store": child,
                        "experiment_id": child_id,
                        "configuration_id": chosen_id,
                        "branch": is_branch,
                        "chunk_configuration_id": (
                            chosen_id if phase == "chunking" else chunk_id
                        ),
                        "upstream_ids": {**upstream, phase: chosen_id},
                        "parent_index": parent_index,
                        "failed": False,
                    })
                if len(selected) > 1:
                    parent_store.finish()
            else:
                if phase in allowed_selection_phases and not (
                    phase == "query_processing"
                    and "retrieval" in requested[next_index:]
                ):
                    nodes[parent_index]["selection"] = _select_for_phase(
                        parent_store, phase
                    )
                next_states.append({
                    "store": parent_store,
                    "experiment_id": parent_store.experiment_id,
                    "configuration_id": None,
                    "branch": False,
                    "chunk_configuration_id": chunk_id,
                    "upstream_ids": upstream,
                    "parent_index": parent_index,
                    "failed": False,
                })

        # Embedding is intentionally cohort-batched: splitting one model
        # batch into per-question calls would reload/serialize the encoder and
        # defeat its batching and content-cache advantages. All other phases
        # use the question -> prerequisite -> technique schedule below.
        if next_phase == "embedding":
            for state in next_states:
                try:
                    state["phase_output"] = execute_batch_phase(
                        state["store"], next_index,
                        state["chunk_configuration_id"], state["upstream_ids"],
                    )
                except Exception as exc:
                    state["failed"] = True
                    from .lineage import mark_running_configuration_nodes_failed
                    mark_running_configuration_nodes_failed(
                        state["store"], phase=next_phase, error=exc
                    )
                    state["store"].finish("failed")
                    state["error"] = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
        else:
            for sample in samples:
                for state in next_states:
                    if state["failed"]:
                        continue
                    try:
                        execute_task(
                            state["store"], next_index,
                            state["chunk_configuration_id"],
                            state["upstream_ids"], sample,
                        )
                    except Exception as exc:
                        state["failed"] = True
                        state["store"].finish("failed")
                        state["error"] = {
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
            active_states = [state for state in next_states if not state["failed"]]
            for state in active_states:
                try:
                    state["store"]._save_metadata()
                    with state["store"].batch_metadata_writes():
                        state["phase_output"] = aggregate_task_shards(
                            state["store"], next_index,
                            state["chunk_configuration_id"], state["upstream_ids"],
                        )
                except Exception as exc:
                    state["failed"] = True
                    state["store"].finish("failed")
                    state["error"] = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
        recursive_states = [
            {
                "store": state["store"],
                "phase_output": state["phase_output"],
                "chunk_configuration_id": state["chunk_configuration_id"],
                "upstream_ids": state["upstream_ids"],
            }
            for state in next_states if not state["failed"]
        ]
        continued = (
            continue_many_after_phase(recursive_states, next_index)
            if recursive_states else []
        )
        continued_by_store = {
            state["store"].experiment_id: node
            for state, node in zip(
                [item for item in next_states if not item["failed"]], continued
            )
        }
        for state in next_states:
            parent_node = nodes[state["parent_index"]]
            if state["failed"]:
                failure = state.get("error") or {"error": "task shard failed"}
                failure_node = {
                    "error": failure,
                    "experiment_id": state["experiment_id"],
                    "configuration_id": state["configuration_id"],
                }
                if state["branch"]:
                    parent_store = entries[state["parent_index"]]["store"]
                    _record_branch_failure(
                        parent_store,
                        phase=next_phase,
                        upstream_phase=phase,
                        configuration_id=state.get("configuration_id"),
                        experiment_id=state["experiment_id"],
                        error=failure,
                    )
                    parent_node.setdefault("branches", []).append(failure_node)
                else:
                    parent_node["next_error"] = failure_node["error"]
                continue
            child_node = continued_by_store.get(state["store"].experiment_id, {})
            if state["branch"]:
                parent_node.setdefault("branches", []).append({
                    "experiment_id": state["experiment_id"],
                    "configuration_id": state["configuration_id"],
                    "result": child_node,
                })
            else:
                parent_node["next"] = child_node
        return nodes

    def execute(store: ExperimentStore, index: int, chunk_configuration_id: str | None,
                upstream_ids: Mapping[str, str] | None, *,
                stop_after_phase: str | None = None) -> dict[str, Any]:
        phase = requested[index]
        existing_metrics = store.metadata.get("stages", {}).get(f"{phase}/metrics")
        if resume and existing_metrics and existing_metrics.get("status") == "completed":
            # The aggregate Parquet/summary may have been committed immediately
            # before a process interruption, while the parent task-status map
            # still says "completed". Reconcile that final transition on resume.
            shard_map = dict(
                (store.metadata.get("task_shard_experiments") or {}).get(phase) or {}
            )
            if shard_map:
                shard_status = store.metadata.setdefault(
                    "task_shard_status", {}
                ).setdefault(phase, {})
                for task_id in shard_map:
                    if shard_status.get(task_id) in {"completed", "aggregated"}:
                        shard_status[task_id] = "aggregated"
                store._save_metadata()
            phase_output = {
                "experiment_id": store.experiment_id,
                "phase": phase,
                "artifact_id": existing_metrics.get("artifact_id"),
                "directory": str(store.root),
                "resumed": True,
            }
        else:
            effective_upstream_ids = dict(upstream_ids or {})
            if phase == "embedding":
                phase_output = execute_batch_phase(
                    store, index, chunk_configuration_id, effective_upstream_ids
                )
            else:
                for sample in samples:
                    execute_task(
                        store, index, chunk_configuration_id, effective_upstream_ids, sample
                    )
                store._save_metadata()
                with store.batch_metadata_writes():
                    phase_output = aggregate_task_shards(
                        store, index, chunk_configuration_id, effective_upstream_ids
                    )
        if stop_after_phase == phase:
            return {"phase": phase, "output": phase_output}
        next_index = index + 1
        entries = [{
            "store": store,
            "phase_output": phase_output,
            "chunk_configuration_id": chunk_configuration_id,
            "upstream_ids": dict(upstream_ids or {}),
        }]
        return continue_many_after_phase(entries, index)[0]

    try:
        tree = execute(root, 0, None, None)
    except Exception:
        root.finish("failed")
        raise
    finally:
        # Keep identical task-scoped Qdrant collections alive across every
        # prerequisite branch, then release them once the staged run is done.
        try:
            from ragbench.integrations.llamaindex.indexing import (
                clear_question_index_cache,
            )
            from .runner import clear_shared_pipeline_component_cache
            clear_question_index_cache()
            clear_shared_pipeline_component_cache()
        except Exception:
            pass
    return {
        "experiment_id": root.experiment_id,
        "directory": str(root.root),
        "preflight": preflight(benchmark),
        "configuration_plan": configuration_plan,
        "selection_policy": metadata["selection_policy"],
        "tree": tree,
        "branch_experiments": root.metadata.get("branch_experiments", []),
    }


def run_validation_and_confirmation(
    *,
    subset: str = "techqa",
    phases: Sequence[str] | None = None,
    num_samples: int = 0,
    selection: Mapping[str, SelectionPolicy | Mapping[str, Any]] | None = None,
    configuration_ids: Mapping[str, Sequence[str]] | None = None,
    config_dir: str | None = None,
    output_root: str | None = None,
    validation_experiment_id: str | None = None,
    confirmation_experiment_id: str | None = None,
    resume: bool = False,
    esegui_ragas: bool | None = None,
    primary_metric: str | None = None,
) -> dict[str, Any]:
    """Tune on validation, freeze per-phase winners, then confirm on test."""
    from .protocol import freeze_experiment_selection

    workflow_selection: dict[str, SelectionPolicy | Mapping[str, Any]] = {
        # Validation selects one winner per strategy; exhaustive exploration is
        # the default for run_benchmark_candidates, not the frozen holdout flow.
        phase: SelectionPolicy(mode="per_strategy")
        for phase in _SELECTABLE_PHASES
    }
    if selection:
        workflow_selection.update(dict(selection))

    validation = run_benchmark_candidates(
        subset=subset,
        split_role="comparison",
        phases=phases,
        num_samples=num_samples,
        selection=workflow_selection,
        configuration_ids=configuration_ids,
        config_dir=config_dir,
        output_root=output_root,
        experiment_id=validation_experiment_id,
        resume=resume,
        esegui_ragas=esegui_ragas,
    )
    selected = collect_selected_configurations(validation["tree"])
    planned_phases = set((validation.get("configuration_plan") or {}).keys())
    missing = planned_phases - set(selected)
    if missing:
        raise ValueError(
            f"Validation run produced no selected winner for phases: {sorted(missing)}"
        )

    benchmark = load_benchmark_config(config_dir)
    resolved_output_root = output_root or benchmark.settings.output_dir
    snapshot = freeze_experiment_selection(
        resolved_output_root,
        validation["experiment_id"],
        selected_configurations=selected,
        primary_metric=(
            primary_metric
            or "level_native_primary_metric_per_strategy"
        ),
    )
    confirmation_phases = list((validation.get("configuration_plan") or {}).keys())
    confirmation = run_benchmark_candidates(
        subset=subset,
        split_role="confirmation",
        phases=confirmation_phases,
        num_samples=num_samples,
        selection=workflow_selection,
        configuration_ids=selected,
        config_dir=config_dir,
        output_root=output_root,
        experiment_id=confirmation_experiment_id,
        resume=resume,
        esegui_ragas=esegui_ragas,
        selection_experiment_id=validation["experiment_id"],
    )
    return {
        "validation_experiment_id": validation["experiment_id"],
        "confirmation_experiment_id": confirmation["experiment_id"],
        "selected_configurations": snapshot["selected_configurations"],
        "selection_id": snapshot["selection_id"],
        "frozen_selection": snapshot,
        "validation": validation,
        "confirmation": confirmation,
    }


__all__ = [
    "collect_selected_configurations",
    "run_benchmark_candidates",
    "run_validation_and_confirmation",
]
