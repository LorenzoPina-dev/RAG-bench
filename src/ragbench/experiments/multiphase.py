"""Branching multi-phase execution driven by measured upstream rankings.

Each selected upstream configuration gets an isolated ExperimentStore branch.
Artifacts from completed upstream phases are copied by content and retain their
artifact IDs, so downstream branches remain reproducible and auditable.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core import load_benchmark_config, preflight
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
        records = source.read_parquet(phase, name)
        child.write_parquet(
            phase,
            name,
            records,
            configuration_id=stage.get("configuration_id"),
            input_artifact_ids=stage.get("input_artifact_ids") or [],
        )
        summary_path = source.phase_dir(phase) / "summary.json"
        if summary_path.is_file():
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
    output_dir = output_root or benchmark.settings.output_dir
    split = benchmark.settings.split_roles[split_role]
    allowed_selection_phases = {"chunking", "embedding", "query_processing", "retrieval", "reranking"}
    unknown_selection_phases = set(selection or {}) - allowed_selection_phases
    if unknown_selection_phases:
        raise ValueError(
            f"Unknown upstream selection phases: {sorted(unknown_selection_phases)}."
        )
    effective_selection = {
        phase: (selection or {}).get(phase, SelectionPolicy(mode="top"))
        for phase in sorted(allowed_selection_phases)
    }
    samples = load_samples(
        subset, split=split, num_samples=num_samples, seed=benchmark.settings.seed,
        sampling="seeded", unique=True, dataset_id=benchmark.settings.dataset_id,
        revision=benchmark.settings.revision,
    )
    metadata = {
        "experiment_name": benchmark.settings.name,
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
        "selection_policy": {
            phase: (dict(policy) if isinstance(policy, Mapping)
                    else {"mode": policy.mode, "k": policy.k})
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
        embedding_input = None
        if phase in {"retrieval", "reranking", "prompting"}:
            if chunk_input is None:
                raise ValueError(f"{phase} requires a completed chunking phase.")
            from .phase_engines import prepare_embedding_input
            embedding_input = prepare_embedding_input(
                store,
                samples,
                chunk_input,
                configuration_id=(upstream_ids or {}).get("embedding"),
            )
        stage_input = prepare_stage_inputs(
            store, phase, samples, benchmark, subset, chunk_input, upstream_ids
        )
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
            next_upstream = {phase: chosen_id}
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
                    else {"mode": effective_selection[phase].mode,
                          "k": effective_selection[phase].k},
                },
                resume=resume,
            )
            next_chunk_id = chosen_id if phase == "chunking" else chunk_configuration_id
            try:
                child_result = execute(child, next_index, next_chunk_id, {phase: chosen_id})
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

