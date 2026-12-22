"""Branching multi-phase execution with immutable artifact references.

Each selected upstream configuration gets an isolated manifest. Completed
Parquet artifacts stay in their originating experiment and are referenced
read-only from downstream branches, avoiding duplicated files.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core import generate_phase_configs, load_benchmark_config, preflight
from ragbench.experiments.scheduler import ordered_phases
from ragbench.storage.manager import ExperimentStore
from ragbench.utils.hashing import stable_hash

from .runner import (
    prepare_chunk_input,
    prepare_stage_inputs,
    run_benchmark_phase,
)
from .upstream_selection import SelectionPolicy, select_upstream_configurations


_LOGGER = logging.getLogger(__name__)


_SELECTABLE_PHASES = (
    "chunking",
    "embedding",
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
                       "task_shard_experiments", "task_shard_status", "task_shard_index_artifacts",
                       "question_progress"}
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

    Query processing consumes only the original question. It is executed once
    before chunking/embedding can create prerequisite branches; its artifacts
    are inherited read-only by those branches. QP configurations are not crossed
    with chunking configurations and are not ranked by downstream retrieval.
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



def _question_task_id(sample: Any) -> str:
    return str(
        getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")
    )


def _release_question_index_cache(*, phase: str, task_id: str) -> None:
    """Release Qdrant indexes after all branches for one task have finished."""
    try:
        from ragbench.integrations.llamaindex.indexing import clear_question_index_cache

        clear_question_index_cache()
    except Exception as exc:
        # Cleanup is best-effort; retain the diagnostic without masking the
        # retrieval failure that caused the task to stop.
        _LOGGER.warning(
            "Qdrant temporary-index cleanup failed after %s task %s: %s",
            phase,
            task_id,
            exc,
        )


def _initialize_question_progress(
    store: ExperimentStore,
    phase: str,
    samples: Sequence[Any],
    *,
    now: datetime | None = None,
) -> None:
    """Pre-register the full ordered question cohort before processing it."""
    task_ids = [_question_task_id(sample) for sample in samples]
    if any(not task_id for task_id in task_ids):
        raise ValueError(f"{phase} question progress requires stable task IDs.")
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{phase} question progress contains duplicate task IDs.")
    timestamp = (now or datetime.now(timezone.utc)).isoformat()
    statuses = {task_id: "pending" for task_id in task_ids}
    item = {
        "status": "running" if task_ids else "completed",
        "stage": "preparing_inputs" if task_ids else "completed",
        "preparation_started_at": timestamp,
        "preparation_elapsed_s": None,
        "task_ids": task_ids,
        "total": len(task_ids),
        "statuses": statuses,
        "task_started_at": {},
        "durations_s": {},
        "current_task_id": None,
        "started_at": timestamp,
        "updated_at": timestamp,
    }
    if not task_ids:
        item["ended_at"] = timestamp
    store.metadata.setdefault("question_progress", {})[phase] = item
    # A stable denominator makes progress meaningful before the first shard
    # directory is created, instead of growing as tasks happen to start.
    store.metadata.setdefault("task_shard_status", {})[phase] = dict(statuses)
    store._save_metadata()


def _update_question_progress(
    store: ExperimentStore,
    phase: str,
    task_id: str,
    status: str,
    *,
    now: datetime | None = None,
) -> None:
    """Persist one question transition and its wall-clock duration."""
    item = (store.metadata.get("question_progress") or {}).get(phase)
    if not isinstance(item, dict):
        return
    statuses = item.setdefault("statuses", {})
    if task_id not in statuses:
        return
    timestamp = now or datetime.now(timezone.utc)
    timestamp_text = timestamp.isoformat()
    if status == "running":
        item["stage"] = "processing_questions"
        statuses[task_id] = "running"
        item.setdefault("task_started_at", {})[task_id] = timestamp_text
        item["current_task_id"] = task_id
        item["status"] = "running"
    else:
        statuses[task_id] = status
        started_text = (item.get("task_started_at") or {}).get(task_id)
        if started_text:
            try:
                started = datetime.fromisoformat(str(started_text))
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                item.setdefault("durations_s", {})[task_id] = round(
                    max(0.0, (timestamp - started).total_seconds()), 3
                )
            except (TypeError, ValueError):
                pass
        if item.get("current_task_id") == task_id:
            item["current_task_id"] = None
        terminal = {"completed", "failed", "skipped"}
        if statuses and all(value in terminal for value in statuses.values()):
            item["status"] = (
                "failed" if any(value == "failed" for value in statuses.values())
                else "completed"
            )
            item["stage"] = item["status"]
            item["ended_at"] = timestamp_text
        else:
            item["status"] = "running"
    item["updated_at"] = timestamp_text
    store.metadata.setdefault("task_shard_status", {}).setdefault(phase, {})[
        task_id
    ] = status


def _stop_question_progress(
    store: ExperimentStore,
    phase: str,
    *,
    now: datetime | None = None,
) -> None:
    """Close the current phase after a branch failure and mark unvisited questions skipped."""
    item = (store.metadata.get("question_progress") or {}).get(phase)
    if not isinstance(item, dict):
        return
    timestamp = (now or datetime.now(timezone.utc)).isoformat()
    statuses = item.setdefault("statuses", {})
    task_statuses = store.metadata.setdefault("task_shard_status", {}).setdefault(
        phase, {}
    )
    for task_id, status in list(statuses.items()):
        if status in {"pending", "running"}:
            statuses[task_id] = "skipped"
            task_statuses[task_id] = "skipped"
    item["current_task_id"] = None
    item["status"] = "failed"
    item["stage"] = "failed"
    item["ended_at"] = timestamp
    item["updated_at"] = timestamp
    store._save_metadata()



def _set_question_progress_stage(
    store: ExperimentStore,
    phase: str,
    stage: str,
    *,
    now: datetime | None = None,
) -> None:
    item = (store.metadata.get("question_progress") or {}).get(phase)
    if not isinstance(item, dict):
        return
    timestamp = now or datetime.now(timezone.utc)
    if stage == "processing_questions" and item.get("stage") == "preparing_inputs":
        started_text = item.get("preparation_started_at") or item.get("started_at")
        try:
            started = datetime.fromisoformat(str(started_text))
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            item["preparation_elapsed_s"] = round(
                max(0.0, (timestamp - started).total_seconds()), 3
            )
        except (TypeError, ValueError):
            pass
    item["stage"] = stage
    item["updated_at"] = timestamp.isoformat()
    store._save_metadata()


def _record_task_id(record: Mapping[str, Any]) -> str:
    metadata = record.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return str(
        record.get("task_id")
        or record.get("example_id")
        or metadata.get("task_id")
        or ""
    )


def _slice_question_phase_context(
    context: Mapping[str, Any],
    sample: Any,
    question_index: int,
) -> dict[str, Any]:
    """Slice the already-loaded cohort inputs without reading any Parquet file."""
    task_id = _question_task_id(sample)
    chunk_source = context.get("chunk_input")
    chunk_input = None
    chunk_ids: set[str] = set()
    if chunk_source is not None:
        local_chunks = [
            dict(row)
            for row in (chunk_source.get("records") or [])
            if _record_task_id(row) == task_id
        ]
        chunk_ids = {
            str(row.get("chunk_id") or "")
            for row in local_chunks
            if row.get("chunk_id")
        }
        if not local_chunks or not chunk_ids:
            raise ValueError(
                f"Preloaded chunk artifacts contain no chunks for task {task_id!r}."
            )
        chunk_input = {**dict(chunk_source), "records": local_chunks}

    stage_source = context.get("stage_input")
    stage_input = None
    if stage_source is not None:
        records_by_question = stage_source.get("records") or {}
        question_records = records_by_question.get(question_index)
        if question_records is None:
            question_records = records_by_question.get(str(question_index))
        if question_records is None:
            raise ValueError(
                f"Preloaded stage inputs have no entry for question index {question_index}."
            )
        stage_input = {
            **dict(stage_source),
            "records": {0: question_records},
        }

    embedding_source = context.get("embedding_input")
    embedding_input = None
    if embedding_source is not None:
        if not chunk_ids:
            raise ValueError(
                f"Embedding inputs for task {task_id!r} have no matching selected chunks."
            )
        local_vectors = [
            dict(row)
            for row in (embedding_source.get("records") or [])
            if str(row.get("chunk_id") or "") in chunk_ids
        ]
        vector_ids = [str(row.get("chunk_id") or "") for row in local_vectors]
        if set(vector_ids) != chunk_ids or len(vector_ids) != len(set(vector_ids)):
            raise ValueError(
                f"Preloaded embeddings do not form a one-to-one match for task {task_id!r}."
            )
        local_query_vectors = [
            dict(row)
            for row in (embedding_source.get("query_records") or [])
            if _record_task_id(row) == task_id
        ]
        all_query_vectors = embedding_source.get("query_records") or []
        if all_query_vectors and len(local_query_vectors) != 1:
            raise ValueError(
                f"Expected exactly one preloaded query embedding for task {task_id!r}; "
                f"found {len(local_query_vectors)}."
            )
        embedding_input = {
            **dict(embedding_source),
            "records": local_vectors,
            "query_records": local_query_vectors,
        }

    return {
        "chunk_input": chunk_input,
        "stage_input": stage_input,
        "embedding_input": embedding_input,
    }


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


def collect_selected_configurations(
    tree: Mapping[str, Any] | None,
    *,
    configuration_plan: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[str]]:
    """Collect ranked winners and the complete independent Query Processing grid.

    Ranked phases contribute their frozen per-strategy winners. Query
    Processing is deliberately different: it is an independent experiment level,
    not a prerequisite grid to optimize against retrieval. Therefore all QP
    configurations in the execution plan are retained, without selecting a best.
    """
    selected: dict[str, dict[str, Mapping[str, Any]]] = {}

    def consider(phase: str, row: Mapping[str, Any]) -> None:
        config_id = row.get("configuration_id")
        if not config_id or phase == "query_processing":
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
        walk(node.get("next") if isinstance(node.get("next"), Mapping) else None)
        for branch in node.get("branches") or ():
            if isinstance(branch, Mapping):
                walk(branch.get("result"))

    walk(tree)
    result = {
        phase: [str(row["configuration_id"]) for row in phase_rows.values()]
        for phase, phase_rows in selected.items()
        if phase_rows
    }
    query_processing_ids = [
        str(configuration_id)
        for configuration_id in (configuration_plan or {}).get("query_processing", ())
    ]
    if query_processing_ids:
        # This is the complete independent QP grid, not a metric-ranked winner set.
        result["query_processing"] = list(dict.fromkeys(query_processing_ids))
    return result


_collect_selected_configurations = collect_selected_configurations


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

    Selection keys identify branching prerequisite phases: chunking, embedding,
    retrieval, reranking or prompting. Query Processing is an independent grid;
    it is executed once and never creates branches for downstream phases.
    The next consuming phase runs once per selected upstream configuration, with an isolated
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
            "query_processing_ranking": "disabled_all_configurations_run_as_independent_level",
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
        "retrieval": "reranking",
        "reranking": "prompting",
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
        *,
        input_context: Mapping[str, Any] | None = None,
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
        context = dict(input_context) if input_context is not None else _phase_input_context(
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
        *,
        input_context: Mapping[str, Any] | None = None,
        question_index: int = 0,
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
        _update_question_progress(store, phase, task_id, "running")
        store.metadata["upstream_configuration_ids"] = effective_upstream_ids
        store._save_metadata()
        shard._save_metadata()

        try:
            phase_needs_embeddings = (
                (phase == "retrieval" and retrieval_needs_embeddings)
                or (phase == "prompting" and prompting_needs_embeddings)
            )
            if input_context is None:
                # Compatibility path for callers that execute one isolated task.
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
                if phase_needs_embeddings:
                    if chunk_input is None:
                        raise ValueError("Dense/Hybrid execution requires completed chunking artifacts.")
                    from .phase_engines import prepare_embedding_input
                    embedding_input = prepare_embedding_input(
                        shard, [sample], chunk_input,
                        configuration_id=(upstream_ids or {}).get("embedding"),
                        allow_task_subset=True,
                    )
            else:
                sliced_inputs = _slice_question_phase_context(
                    input_context, sample, question_index
                )
                chunk_input = sliced_inputs["chunk_input"]
                stage_input = sliced_inputs["stage_input"]
                embedding_input = sliced_inputs["embedding_input"]
                if phase_needs_embeddings and embedding_input is None:
                    raise ValueError(
                        "Dense/Hybrid execution requires preloaded embedding artifacts."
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
            _update_question_progress(store, phase, task_id, "failed")
            store._save_metadata()
            raise
        _update_question_progress(store, phase, task_id, "completed")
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

        next_states: list[dict[str, Any]] = []
        for parent_index, entry in enumerate(entries):
            parent_store = entry["store"]
            chunk_id = entry.get("chunk_configuration_id")
            upstream = dict(entry.get("upstream_ids") or {})
            is_chunk_source = phase == "chunking" and next_phase != "chunking"
            is_stage_source = (
                phase != "query_processing"
                and source_for_consumer.get(phase) == next_phase
            )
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
                if phase in allowed_selection_phases:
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
            initialized_stores: set[str] = set()
            for state in next_states:
                question_store = state["store"]
                if question_store.experiment_id in initialized_stores:
                    continue
                _initialize_question_progress(question_store, next_phase, samples)
                initialized_stores.add(question_store.experiment_id)
                state["input_context"] = None
                state["input_context_prepared"] = False

            for question_index, sample in enumerate(samples):
                for state in next_states:
                    if state["failed"]:
                        continue
                    question_store = state["store"]
                    if not state.get("input_context_prepared"):
                        # Load this branch once, just before its first question.
                        # Other branches do not delay the first branch's first index.
                        try:
                            state["input_context"] = _phase_input_context(
                                question_store,
                                next_phase,
                                state["chunk_configuration_id"],
                                state["upstream_ids"],
                            )
                            state["input_context_prepared"] = True
                            _set_question_progress_stage(
                                question_store, next_phase, "processing_questions"
                            )
                        except Exception as exc:
                            _stop_question_progress(question_store, next_phase)
                            state["failed"] = True
                            question_store.finish("failed")
                            state["error"] = {
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                            continue
                    try:
                        execute_task(
                            question_store, next_index,
                            state["chunk_configuration_id"],
                            state["upstream_ids"], sample,
                            input_context=state["input_context"],
                            question_index=question_index,
                        )
                    except Exception as exc:
                        _update_question_progress(
                            question_store, next_phase, _question_task_id(sample), "failed"
                        )
                        _stop_question_progress(question_store, next_phase)
                        state["failed"] = True
                        question_store.finish("failed")
                        state["error"] = {
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                # All active prerequisite branches have now finished this task.
                # Their identical question index was reusable across branches;
                # it is no longer needed when advancing to the next question.
                _release_question_index_cache(
                    phase=next_phase,
                    task_id=_question_task_id(sample),
                )
            active_states = [state for state in next_states if not state["failed"]]
            for state in active_states:
                try:
                    state["store"]._save_metadata()
                    with state["store"].batch_metadata_writes():
                        state["phase_output"] = aggregate_task_shards(
                            state["store"], next_index,
                            state["chunk_configuration_id"], state["upstream_ids"],
                            input_context=state["input_context"],
                        )
                    state["input_context"] = None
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
                _initialize_question_progress(store, phase, samples)
                try:
                    input_context = _phase_input_context(
                        store, phase, chunk_configuration_id, effective_upstream_ids
                    )
                    _set_question_progress_stage(
                        store, phase, "processing_questions"
                    )
                except Exception:
                    _stop_question_progress(store, phase)
                    raise
                for question_index, sample in enumerate(samples):
                    try:
                        execute_task(
                            store, index, chunk_configuration_id,
                            effective_upstream_ids, sample,
                            input_context=input_context,
                            question_index=question_index,
                        )
                    except Exception:
                        _update_question_progress(
                            store, phase, _question_task_id(sample), "failed"
                        )
                        _stop_question_progress(store, phase)
                        raise
                    finally:
                        _release_question_index_cache(
                            phase=phase,
                            task_id=_question_task_id(sample),
                        )
                store._save_metadata()
                with store.batch_metadata_writes():
                    phase_output = aggregate_task_shards(
                        store, index, chunk_configuration_id, effective_upstream_ids,
                        input_context=input_context,
                    )
                input_context = None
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

    from ragbench.integrations.llamaindex.indexing import (
        begin_question_index_cache_scope,
    )
    begin_question_index_cache_scope()
    try:
        tree = execute(root, 0, None, None)
    except Exception:
        root.finish("failed")
        raise
    finally:
        # Per-task cleanup happens after the complete branch frontier; this
        # final cleanup is a safety net for interrupted/failed task execution.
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
        if phase != "query_processing"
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
    selected = collect_selected_configurations(
        validation["tree"],
        configuration_plan=validation.get("configuration_plan"),
    )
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
