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


def record_configuration_node(
    store: Any, *, phase: str, configuration_id: str,
    configuration: Mapping[str, Any], input_artifact_ids: Sequence[str],
    output_artifact_ids: Sequence[str], metrics_artifact_id: str | None,
    status: str = "completed", started_at: str | None = None,
) -> dict[str, Any]:
    """Record one deterministic DAG node for a phase configuration."""
    if phase not in _PARENT_PHASES:
        raise ValueError(f"Unknown DAG phase: {phase}")
    if status not in {"pending", "running", "completed", "failed", "skipped"}:
        raise ValueError(f"Invalid DAG node status: {status}")
    nodes = store.metadata.setdefault("lineage_nodes", {})
    upstream_ids = dict(store.metadata.get("upstream_configuration_ids") or {})
    branch_phase, branch_config = store.metadata.get("branch_from_phase"), store.metadata.get("branch_configuration_id")
    if branch_phase and branch_config:
        upstream_ids.setdefault(str(branch_phase), str(branch_config))
    input_ids = {str(value) for value in input_artifact_ids if value}
    parents: set[str] = set()
    for parent_phase in _PARENT_PHASES[phase]:
        expected_config = upstream_ids.get(parent_phase)
        candidates = [
            (node_id, node) for node_id, node in nodes.items()
            if node.get("phase") == parent_phase
            and (expected_config is None or node.get("configuration_id") == expected_config)
        ]
        for parent_id, parent in candidates:
            if (
                expected_config is not None
                or input_ids.intersection(str(value) for value in parent.get("output_artifact_ids", []))
                or len(candidates) == 1
            ):
                parents.add(str(parent_id))
    config_hash = stable_hash(dict(configuration), 64)
    node_id = f"{phase}:{configuration_id}:{stable_hash({'experiment': store.experiment_id, 'phase': phase, 'configuration_id': configuration_id, 'config_hash': config_hash}, 16)}"
    now = datetime.now(timezone.utc).isoformat()
    node = {
        "node_id": node_id, "experiment_id": store.experiment_id,
        "phase": phase, "configuration_id": configuration_id,
        "configuration": dict(configuration),
        "parent_node_ids": sorted(parents),
        "input_artifact_ids": sorted(input_ids),
        "output_artifact_ids": sorted({str(value) for value in output_artifact_ids if value}),
        "metrics_artifact_id": metrics_artifact_id, "status": status,
        "config_hash": config_hash,
        "timestamps": {
            "started_at": started_at or now,
            "completed_at": now if status in {"completed", "failed", "skipped"} else None,
            "updated_at": now,
        },
    }
    existing = nodes.get(node_id)
    if existing and existing.get("status") == "completed" and node["status"] != "completed":
        return existing
    nodes[node_id] = node
    store._save_metadata()
    return node


def record_phase_configuration_nodes(
    store: Any, *, phase: str, rows: Sequence[Mapping[str, Any]],
    input_artifact_ids: Sequence[str],
    artifact_records: Mapping[str, Sequence[Mapping[str, Any]]],
    metrics_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Persist per-configuration Parquets and register their DAG nodes."""
    recorded = []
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
            aggregate_stage = store.metadata.get("stages", {}).get(
                f"{phase}/{artifact_name}"
            )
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
                    phase, artifact_name_on_disk, selected,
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
                phase, f"metrics_{configuration_id}", selected_metrics,
                configuration_id=configuration_id,
                input_artifact_ids=input_artifact_ids,
            )
        output_ids.append(metrics_id)
        recorded.append(record_configuration_node(
            store, phase=phase, configuration_id=configuration_id,
            configuration=dict(row.get("configuration") or {}),
            input_artifact_ids=input_artifact_ids,
            output_artifact_ids=output_ids, metrics_artifact_id=metrics_id,
        ))
    return recorded


__all__ = ["record_configuration_node", "record_phase_configuration_nodes"]
