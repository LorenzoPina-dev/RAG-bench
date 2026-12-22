"""Persistent configuration-level experiment DAG and artifact lineage."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ragbench.utils.hashing import stable_hash

_PARENT_PHASES: dict[str, tuple[str, ...]] = {
    "chunking": (),
    "embedding": ("chunking",),
    "query_processing": (),
    "retrieval": ("chunking", "embedding", "query_processing"),
    "reranking": ("retrieval",),
    "prompting": ("reranking",),
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _node_identity(store: Any, phase: str, configuration_id: str, config_hash: str) -> str:
    return (
        f"{phase}:{configuration_id}:"
        + stable_hash({
            "experiment": store.experiment_id,
            "phase": phase,
            "configuration_id": configuration_id,
            "config_hash": config_hash,
        }, 16)
    )


def _parent_nodes(
    store: Any,
    phase: str,
    input_ids: set[str],
) -> list[str]:
    nodes = store.metadata.setdefault("lineage_nodes", {})
    upstream_ids = dict(store.metadata.get("upstream_configuration_ids") or {})
    branch_phase = store.metadata.get("branch_from_phase")
    branch_config = store.metadata.get("branch_configuration_id")
    if branch_phase and branch_config:
        upstream_ids.setdefault(str(branch_phase), str(branch_config))
    parents: set[str] = set()
    for parent_phase in _PARENT_PHASES[phase]:
        expected_config = upstream_ids.get(parent_phase)
        candidates = [
            (node_id, node) for node_id, node in nodes.items()
            if node.get("phase") == parent_phase
            and (expected_config is None or node.get("configuration_id") == expected_config)
        ]
        for parent_id, parent in candidates:
            outputs = {str(value) for value in parent.get("output_artifact_ids", [])}
            if expected_config is not None or input_ids.intersection(outputs) or len(candidates) == 1:
                parents.add(str(parent_id))
    return sorted(parents)


def record_configuration_node(
    store: Any,
    *,
    phase: str,
    configuration_id: str,
    configuration: Mapping[str, Any],
    input_artifact_ids: Sequence[str],
    strategy: str | None = None,
    output_artifact_ids: Sequence[str] = (),
    metrics_artifact_id: str | None = None,
    status: str = "completed",
    started_at: str | None = None,
    failure_reason: str | None = None,
    skip_reason: str | None = None,
) -> dict[str, Any]:
    """Create/update a DAG node, preserving its original start and transition history."""
    if phase not in _PARENT_PHASES:
        raise ValueError(f"Unknown DAG phase: {phase}")
    if status not in {"pending", "running", "completed", "failed", "skipped"}:
        raise ValueError(f"Invalid DAG node status: {status}")
    nodes = store.metadata.setdefault("lineage_nodes", {})
    config_hash = stable_hash(dict(configuration), 64)
    node_id = _node_identity(store, phase, configuration_id, config_hash)
    now = _now()
    input_ids = sorted({str(value) for value in input_artifact_ids if value})
    output_ids = sorted({str(value) for value in output_artifact_ids if value})
    existing = nodes.get(node_id) or {}
    previous_status = existing.get("status")
    if previous_status in {"completed", "failed", "skipped"} and status == "running":
        return existing

    events = list(existing.get("events") or [])
    if not events or previous_status != status:
        events.append({
            "status": status,
            "timestamp": now,
            **({"failure_reason": failure_reason} if failure_reason else {}),
            **({"skip_reason": skip_reason} if skip_reason else {}),
        })
    timestamps = dict(existing.get("timestamps") or {})
    first_started = (
        timestamps.get("started_at")
        or started_at
        or now
    )
    timestamps.update({
        "started_at": first_started,
        "updated_at": now,
        "completed_at": (
            timestamps.get("completed_at") or now
            if status in {"completed", "failed", "skipped"}
            else timestamps.get("completed_at")
        ),
    })
    node = {
        "node_id": node_id,
        "experiment_id": store.experiment_id,
        "phase": phase,
        "configuration_id": configuration_id,
        "configuration": dict(configuration),
        "strategy": str(
            strategy or existing.get("strategy") or configuration.get("strategy") or ""
        ),
        "parent_node_ids": existing.get("parent_node_ids")
            or _parent_nodes(store, phase, set(input_ids)),
        "input_artifact_ids": input_ids or list(existing.get("input_artifact_ids") or []),
        "output_artifact_ids": output_ids or list(existing.get("output_artifact_ids") or []),
        "metrics_artifact_id": metrics_artifact_id or existing.get("metrics_artifact_id"),
        "status": status,
        "config_hash": config_hash,
        "timestamps": timestamps,
        "events": events,
    }
    if failure_reason:
        node["failure_reason"] = failure_reason
    if skip_reason:
        node["skip_reason"] = skip_reason
    elif status == "completed":
        node.pop("skip_reason", None)
    elif existing.get("skip_reason"):
        node["skip_reason"] = existing["skip_reason"]
    nodes[node_id] = node
    store._save_metadata()
    return node


def start_configuration_node(
    store: Any,
    *,
    phase: str,
    row: Mapping[str, Any],
    input_artifact_ids: Sequence[str],
) -> dict[str, Any]:
    """Persist a running node before doing potentially long configuration work."""
    return record_configuration_node(
        store,
        phase=phase,
        configuration_id=str(row["configuration_id"]),
        configuration=dict(row.get("configuration") or {}),
        input_artifact_ids=input_artifact_ids,
        strategy=str(row.get("strategy") or ""),
        status="running",
    )


def mark_running_configuration_nodes_failed(
    store: Any,
    *,
    phase: str,
    error: BaseException | str,
) -> list[str]:
    """Close every active node for a failed phase and preserve the failure in history."""
    message = (
        f"{type(error).__name__}: {error}"
        if isinstance(error, BaseException)
        else str(error)
    )
    now = _now()
    failed: list[str] = []
    nodes = store.metadata.setdefault("lineage_nodes", {})
    for node_id, node in nodes.items():
        if node.get("phase") != phase or node.get("status") != "running":
            continue
        node["status"] = "failed"
        node["failure_reason"] = message
        timestamps = dict(node.get("timestamps") or {})
        timestamps.update({"updated_at": now, "completed_at": now})
        node["timestamps"] = timestamps
        events = list(node.get("events") or [])
        events.append({
            "status": "failed",
            "timestamp": now,
            "failure_reason": message,
        })
        node["events"] = events
        failed.append(str(node_id))
    if failed:
        store._save_metadata()
    return failed


def record_phase_configuration_nodes(
    store: Any,
    *,
    phase: str,
    rows: Sequence[Mapping[str, Any]],
    input_artifact_ids: Sequence[str],
    artifact_records: Mapping[str, Sequence[Mapping[str, Any]]],
    metrics_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Persist per-configuration Parquets and complete the matching DAG nodes."""
    recorded = []
    output_artifacts_by_configuration: dict[str, list[str]] = {}
    metrics_artifacts_by_configuration: dict[str, str] = {}
    lineage_nodes_by_configuration: dict[str, str] = {}
    from .technique_summary import (
        persist_technique_summary,
        persist_technique_summary_index,
    )

    for row in rows:
        configuration_id = str(row["configuration_id"])
        output_ids: list[str] = []
        for artifact_name, records in artifact_records.items():
            selected = [
                dict(record) for record in records
                if str(record.get("configuration_id") or "") == configuration_id
            ]
            artifact_name_on_disk = (
                f"summary_{configuration_id}"
                if phase == "chunking" and artifact_name == "configuration_summary"
                else f"{artifact_name}_{configuration_id}"
            )
            aggregate_stage = store.metadata.get("stages", {}).get(f"{phase}/{artifact_name}")
            if (
                phase == "embedding"
                and len(rows) == 1
                and selected == list(records)
                and isinstance(aggregate_stage, Mapping)
                and aggregate_stage.get("status") == "completed"
                and aggregate_stage.get("input_artifact_ids") == list(input_artifact_ids)
            ):
                artifact_id = str(aggregate_stage["artifact_id"])
            else:
                artifact_id = store.write_parquet(
                    phase,
                    artifact_name_on_disk,
                    selected,
                    configuration_id=configuration_id,
                    input_artifact_ids=input_artifact_ids,
                )
            output_ids.append(artifact_id)

        selected_metrics = [
            dict(record) for record in metrics_records
            if str(record.get("configuration_id") or "") == configuration_id
        ]
        aggregate_metrics = store.metadata.get("stages", {}).get(f"{phase}/metrics")
        if (
            phase == "embedding"
            and len(rows) == 1
            and selected_metrics == list(metrics_records)
            and isinstance(aggregate_metrics, Mapping)
            and aggregate_metrics.get("status") == "completed"
            and aggregate_metrics.get("input_artifact_ids") == list(input_artifact_ids)
        ):
            metrics_id = str(aggregate_metrics["artifact_id"])
        else:
            metrics_id = store.write_parquet(
                phase,
                f"metrics_{configuration_id}",
                selected_metrics,
                configuration_id=configuration_id,
                input_artifact_ids=input_artifact_ids,
            )
        output_ids.append(metrics_id)
        _technique_summary, technique_summary_id = persist_technique_summary(
            store,
            phase,
            row,
            selected_metrics,
            input_artifact_ids=input_artifact_ids,
        )
        output_ids.append(technique_summary_id)
        detail_stage = store.metadata.get("stages", {}).get(
            f"{phase}/technique_details_{configuration_id}"
        )
        if isinstance(detail_stage, Mapping) and detail_stage.get("status") == "completed":
            output_ids.append(str(detail_stage.get("artifact_id") or ""))
        task_shard_index_id = (
            (store.metadata.get("task_shard_index_artifacts") or {}).get(phase)
        )
        if task_shard_index_id:
            output_ids.append(str(task_shard_index_id))
        output_artifacts_by_configuration[configuration_id] = list(output_ids)
        metrics_artifacts_by_configuration[configuration_id] = metrics_id
        metrics_statuses = {str(record.get("status") or "completed") for record in selected_metrics}
        eligibility_rows = [
            record for record in artifact_records.get("eligibility", [])
            if str(record.get("configuration_id") or "") == configuration_id
        ]
        skip_reason = None
        failure_reason = None
        if phase == "chunking" and eligibility_rows and not bool(
            eligibility_rows[0].get("eligible")
        ):
            eligibility = eligibility_rows[0]
            # Grid-search runs can deliberately include a below-threshold
            # chunker. It is executable when every task has at least one
            # chunk and its persisted task metrics are completed. Keep the
            # threshold warning in the eligibility artifact, but do not
            # overwrite a successfully executed branch as "skipped".
            included_for_grid = (
                bool(eligibility.get("execution_eligible"))
                and metrics_statuses == {"completed"}
            )
            node_status = "completed" if included_for_grid else "skipped"
            if not included_for_grid:
                skip_reason = str(
                    eligibility.get("reason") or "configuration_not_eligible"
                )
                observed = eligibility.get("minimum_chunks_per_question")
                required = eligibility.get("required_minimum")
                if observed is not None and required is not None:
                    skip_reason += f": minimum observed={observed}, required={required}"
        elif phase == "query_processing":
            failed_transforms = []
            for metric_record in selected_metrics:
                metric_blocks = metric_record.get("metrics") or {}
                query_metrics = (
                    metric_blocks.get("query_processing")
                    or metric_blocks.get("query_processing_metrics")
                    or {}
                )
                transform_success = query_metrics.get("transform_success")
                raw_attempted = query_metrics.get("transform_attempted")
                strategy = str(
                    metric_record.get("strategy") or query_metrics.get("strategy") or ""
                ).lower()
                try:
                    transform_succeeded = float(transform_success) == 1.0
                    failed_legacy_transform = float(transform_success) == 0.0
                except (TypeError, ValueError):
                    transform_succeeded = False
                    failed_legacy_transform = False
                transform_attempted = (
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
                    query_metrics.get("transform_status") == "failed"
                    or metric_record.get("status") == "failed"
                    or (transform_attempted and not transform_succeeded)
                ):
                    failed_transforms.append({
                        "task_id": metric_record.get("example_id"),
                        "error": query_metrics.get("transform_error"),
                    })
            if failed_transforms:
                node_status = "failed"
                first = failed_transforms[0]
                first_error = str(first.get("error") or "Errore non specificato")
                failure_reason = (
                    f"{len(failed_transforms)}/{len(selected_metrics)} query transformations "
                    f"failed. First failure on task {first.get('task_id')}: "
                    f"{first_error[:400]}"
                )
            else:
                node_status = "skipped" if metrics_statuses == {"skipped"} else "completed"
                failure_reason = None
        else:
            node_status = "skipped" if metrics_statuses == {"skipped"} else "completed"
            failure_reason = None
        existing_node_id = _node_identity(
            store,
            phase,
            configuration_id,
            stable_hash(dict(row.get("configuration") or {}), 64),
        )
        existing_node = store.metadata.get("lineage_nodes", {}).get(existing_node_id) or {}
        output_ids = list(dict.fromkeys([
            *(existing_node.get("output_artifact_ids") or []),
            *output_ids,
        ]))
        lineage_nodes_by_configuration[configuration_id] = existing_node_id
        recorded.append(record_configuration_node(
            store,
            phase=phase,
            configuration_id=configuration_id,
            configuration=dict(row.get("configuration") or {}),
            input_artifact_ids=input_artifact_ids,
            strategy=str(row.get("strategy") or ""),
            output_artifact_ids=output_ids,
            metrics_artifact_id=metrics_id,
            status=node_status,
            failure_reason=failure_reason if node_status == "failed" else None,
            skip_reason=skip_reason,
        ))

    # One phase-level index exposes every method's dataset-wide distribution
    # to the UI without forcing consumers to scan each metrics_<configuration>
    # artifact independently.
    _summaries, _summary_index_id = persist_technique_summary_index(
        store,
        phase,
        rows,
        metrics_records,
        input_artifact_ids=input_artifact_ids,
    )

    # A task-first trace is the UI's canonical index for following every
    # phase/configuration result belonging to one question without re-running
    # models or scanning unrelated Parquet files.
    trace_records = []
    upstream_ids = dict(store.metadata.get("upstream_configuration_ids") or {})
    for metric_record in metrics_records:
        configuration_id = str(metric_record.get("configuration_id") or "")
        task_id = str(metric_record.get("example_id") or metric_record.get("task_id") or "")
        if not configuration_id or not task_id:
            continue
        metric_blocks = metric_record.get("metrics") or {}
        task_metadata = metric_blocks.get("task_metadata") or {}
        trace_records.append({
            "phase": phase,
            "task_id": task_id,
            "example_id": task_id,
            "configuration_id": configuration_id,
            "strategy": metric_record.get("strategy"),
            "configuration": dict(metric_record.get("configuration") or {}),
            "status": metric_record.get("status", "completed"),
            "execution_time_s": metric_record.get("execution_time"),
            "timings": metric_blocks.get("timings") or {},
            "metrics": metric_blocks,
            "question": task_metadata.get("question"),
            "input_artifact_ids": list(input_artifact_ids),
            "output_artifact_ids": list(
                output_artifacts_by_configuration.get(configuration_id) or []
            ),
            "metrics_artifact_id": metrics_artifacts_by_configuration.get(configuration_id),
            "lineage_node_id": lineage_nodes_by_configuration.get(configuration_id),
            "upstream_configuration_ids": upstream_ids,
            "task_shard_experiment_id": (
                (store.metadata.get("task_shard_experiments") or {})
                .get(phase, {}).get(task_id)
            ),
            "task_shard_status": (
                (store.metadata.get("task_shard_status") or {})
                .get(phase, {}).get(task_id)
            ),
            "task_shard_index_artifact_id": (
                (store.metadata.get("task_shard_index_artifacts") or {}).get(phase)
            ),
            "execution_mode": (
                (store.metadata.get("phase_execution_modes") or {}).get(phase)
                or (
                    "question_task_shards"
                    if (store.metadata.get("task_shard_experiments") or {}).get(phase)
                    else "legacy_or_unknown"
                )
            ),
        })
    trace_artifact_id = store.write_parquet(
        phase,
        "question_trace",
        trace_records,
        configuration_id=stable_hash(
            [str(row.get("configuration_id") or "") for row in rows], 64
        ),
        input_artifact_ids=input_artifact_ids,
    )
    for node in recorded:
        node["output_artifact_ids"] = list(dict.fromkeys([
            *(node.get("output_artifact_ids") or []),
            trace_artifact_id,
        ]))
    store.metadata.setdefault("question_trace_artifacts", {})[phase] = {
        "artifact_id": trace_artifact_id,
        "records": len(trace_records),
        "task_count": len({row["task_id"] for row in trace_records}),
    }
    store._save_metadata()
    return recorded


__all__ = [
    "mark_running_configuration_nodes_failed",
    "record_configuration_node",
    "record_phase_configuration_nodes",
    "start_configuration_node",
]
