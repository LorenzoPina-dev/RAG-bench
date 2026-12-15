"""Branching multi-phase execution with immutable artifact references.

Each selected upstream configuration gets an isolated manifest. Completed
Parquet artifacts stay in their originating experiment and are referenced
read-only from downstream branches, avoiding duplicated files.
"""
from __future__ import annotations

import json
import re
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


def _copy_completed_prefix(source: ExperimentStore, child_id: str, output_dir: str,
                           *, branch_metadata: Mapping[str, Any], resume: bool) -> ExperimentStore:
    inherited = {
        key: value for key, value in source.metadata.items()
        if key not in {"schema_version", "experiment_id", "created_at", "status",
                       "stages", "completed_at", "branch_experiments"}
    }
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


def _branch_id(parent_id: str, phase: str, configuration_id: str) -> str:
    digest = stable_hash(
        {"parent": parent_id, "phase": phase, "configuration_id": configuration_id}, 12
    )
    safe_phase = re.sub(r"[^a-zA-Z0-9_-]", "_", phase)
    return f"{parent_id}__{safe_phase}__{digest}"


def _selection_policy(
    policies: Mapping[str, SelectionPolicy | Mapping[str, Any]] | None,
    phase: str,
) -> SelectionPolicy | Mapping[str, Any]:
    return (policies or {}).get(phase, SelectionPolicy(mode="top"))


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

    Selection keys identify the source phase: chunking, query_processing,
    retrieval or reranking. The next consuming phase runs once per selected
    upstream configuration, with an isolated artifact store for each branch.
    """
    import ragbench.config as runtime
    from ragbench.api import load_samples
    from ragbench.experiments.base import profilo_subset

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
    if retrieval_needs_embeddings and "embedding" not in requested:
        requested = ordered_phases(tuple((*requested, "embedding")), benchmark.default_phases)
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
    allowed_selection_phases = {"chunking", "embedding", "query_processing", "retrieval", "reranking"}
    unknown_selection_phases = set(selection or {}) - allowed_selection_phases
    if unknown_selection_phases:
        raise ValueError(
            f"Unknown upstream selection phases: {sorted(unknown_selection_phases)}."
        )
    effective_selection = {
        phase: (
            SelectionPolicy(mode="all")
            if split_role == "confirmation"
            else (selection or {}).get(phase, SelectionPolicy(mode="top"))
        )
        for phase in sorted(allowed_selection_phases)
    }
    samples = load_samples(
        subset, split=split, num_samples=num_samples, seed=benchmark.settings.seed,
        sampling="seeded", unique=True, dataset_id=benchmark.settings.dataset_id,
        revision=benchmark.settings.revision,
    )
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
        **(
            {
                "validation_experiment_id": selection_experiment_id,
                "validation_selection_id": selection_snapshot["selection_id"],
                "validation_selection_primary_metric": selection_snapshot["primary_metric"],
            }
            if selection_snapshot else {}
        ),
        "selection_policy": {
            phase: (dict(policy) if isinstance(policy, Mapping)
                    else {
                        "mode": policy.mode, "k": policy.k,
                        "metric_weights": dict(policy.metric_weights),
                        "pareto": policy.pareto,
                    })
            for phase, policy in effective_selection.items()
        },
    }
    root = ExperimentStore(output_dir, experiment_id, metadata=metadata, resume=resume)
    source_for_consumer = {
        "embedding": "retrieval",
        "query_processing": "retrieval",
        "retrieval": "reranking",
        "reranking": "prompting",
    }
    outputs: dict[str, Any] = {}

    def execute(store: ExperimentStore, index: int, chunk_configuration_id: str | None,
                upstream_ids: Mapping[str, str] | None) -> dict[str, Any]:
        phase = requested[index]
        chunk_input = None
        if phase in {"embedding", "retrieval", "reranking", "prompting"}:
            chunk_input = prepare_chunk_input(
                store, samples, subset, chunk_configuration_id
            )
        stage_input = prepare_stage_inputs(
            store, phase, samples, benchmark, subset, chunk_input, upstream_ids
        )
        embedding_input = None
        if phase == "retrieval" and retrieval_needs_embeddings:
            if chunk_input is None:
                raise ValueError("Vector retrieval requires a completed chunking phase.")
            from .phase_engines import prepare_embedding_input
            embedding_input = prepare_embedding_input(
                store, samples, chunk_input,
                configuration_id=(upstream_ids or {}).get("embedding"),
            )
        effective_upstream_ids = dict(upstream_ids or {})
        stage_source = {
            "retrieval": "query_processing",
            "reranking": "retrieval",
            "prompting": "reranking",
        }.get(phase)
        if stage_input and stage_source:
            effective_upstream_ids[stage_source] = str(stage_input["configuration_id"])
        store.metadata["upstream_configuration_ids"] = effective_upstream_ids
        store._save_metadata()
        try:
            phase_output = run_benchmark_phase(
                phase,
                samples,
                subset=subset,
                benchmark_config=benchmark,
                configuration_ids=(configuration_ids or {}).get(phase),
                store=store,
                split=split,
                esegui_ragas=esegui_ragas,
                input_artifact_id=chunk_input["artifact_id"] if chunk_input else None,
                chunk_records=chunk_input["records"] if chunk_input else None,
                chunk_configuration_id=chunk_input["configuration_id"] if chunk_input else None,
                embedding_records=embedding_input["records"] if embedding_input else None,
                embedding_artifact_id=embedding_input["artifact_id"] if embedding_input else None,
                stage_inputs=stage_input["records"] if stage_input else None,
                stage_input_artifact_ids=stage_input["artifact_ids"] if stage_input else (),
                upstream_configuration_id=stage_input["configuration_id"] if stage_input else None,
                resume=resume,
            )
        except Exception as exc:
            from .lineage import mark_running_configuration_nodes_failed

            mark_running_configuration_nodes_failed(store, phase=phase, error=exc)
            raise
        phase_output["selected_upstream_configuration_id"] = (
            stage_input["configuration_id"] if stage_input else chunk_configuration_id
        )
        result: dict[str, Any] = {"phase": phase, "output": phase_output}
        next_index = index + 1
        if next_index >= len(requested):
            store.finish()
            return result

        next_phase = requested[next_index]
        is_chunk_source = phase == "chunking" and next_phase != "chunking"
        is_stage_source = source_for_consumer.get(phase) == next_phase
        if not (is_chunk_source or is_stage_source):
            result["next"] = execute(
                store, next_index, chunk_configuration_id, upstream_ids
            )
            return result

        metrics = store.read_parquet(phase, "metrics")
        selected = select_upstream_configurations(
            metrics, phase, _selection_policy(effective_selection, phase)
        )
        result["selection"] = selected
        branch_ids = []
        if len(selected) == 1:
            chosen_id = selected[0]["configuration_id"]
            next_chunk_id = chosen_id if phase == "chunking" else chunk_configuration_id
            next_upstream = {**dict(upstream_ids or {}), phase: chosen_id}
            result["next"] = execute(store, next_index, next_chunk_id, next_upstream)
            return result

        for candidate in selected:
            chosen_id = str(candidate["configuration_id"])
            child_id = _branch_id(store.experiment_id, phase, chosen_id)
            child = _copy_completed_prefix(
                store, child_id, output_dir,
                branch_metadata={
                    "parent_experiment_id": store.experiment_id,
                    "branch_from_phase": phase,
                    "branch_configuration_id": chosen_id,
                    "branch_selection": dict(
                        effective_selection[phase]
                    ) if isinstance(effective_selection[phase], Mapping)
                    else {
                        "mode": effective_selection[phase].mode,
                        "k": effective_selection[phase].k,
                        "metric_weights": dict(effective_selection[phase].metric_weights),
                        "pareto": effective_selection[phase].pareto,
                    },
                },
                resume=resume,
            )
            next_chunk_id = chosen_id if phase == "chunking" else chunk_configuration_id
            try:
                child_result = execute(
                    child, next_index, next_chunk_id,
                    {**dict(upstream_ids or {}), phase: chosen_id},
                )
            except Exception:
                child.finish("failed")
                raise
            branch_ids.append(child_id)
            result.setdefault("branches", []).append(
                {"experiment_id": child_id, "configuration_id": chosen_id, "result": child_result}
            )
        store.metadata["branch_experiments"] = list(
            dict.fromkeys([*(store.metadata.get("branch_experiments") or []), *branch_ids])
        )
        store._save_metadata()
        store.finish()
        return result

    try:
        tree = execute(root, 0, None, None)
    except Exception:
        root.finish("failed")
        raise
    return {
        "experiment_id": root.experiment_id,
        "directory": str(root.root),
        "preflight": preflight(benchmark),
        "selection_policy": metadata["selection_policy"],
        "tree": tree,
        "branch_experiments": root.metadata.get("branch_experiments", []),
    }


__all__ = ["run_benchmark_candidates"]

