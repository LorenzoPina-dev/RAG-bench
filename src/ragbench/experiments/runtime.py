"""Execution, progress and analysis services for the standalone RAGBench frontend."""
from __future__ import annotations

import hashlib
import json
import random
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import PHASES, generate_phase_configs
from ragbench.experiments.upstream_selection import SelectionPolicy
from ragbench.storage.manager import ExperimentStore

_ACTIVE: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_SELECTION_PHASES = (
    "chunking",
    "embedding",
    "retrieval",
    "reranking",
    "prompting",
)


def validate_phase_dependencies(phases: Sequence[str]) -> tuple[str, ...]:
    selected = set(phases)
    unknown = selected - set(PHASES)
    if unknown:
        raise ValueError(f"Unknown phases: {sorted(unknown)}")
    dependencies = {
        "embedding": {"chunking"},
        "retrieval": {"chunking"},
        "reranking": {"chunking", "retrieval"},
        "prompting": {"chunking", "retrieval", "reranking"},
    }
    missing = {
        phase: sorted(required - selected)
        for phase, required in dependencies.items()
        if phase in selected and not required.issubset(selected)
    }
    if missing:
        detail = "; ".join(f"{phase} richiede {', '.join(req)}" for phase, req in missing.items())
        raise ValueError(f"Selezione fasi incompleta: {detail}.")
    return tuple(phase for phase in PHASES if phase in selected)


def _metadata(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _stores(
    root: Path,
    experiment_id: str,
    *,
    include_task_shards: bool = False,
) -> list[tuple[Path, dict[str, Any]]]:
    base = root / experiment_id
    if not base.is_dir():
        return []
    # Index branch candidates once instead of re-globbing inside the BFS loop.
    branch_children: dict[str, list[Path]] = {}
    for child in root.glob(f"{experiment_id}__*"):
        parent_id = _metadata(child / "metadata.json").get("parent_experiment_id")
        if parent_id:
            branch_children.setdefault(str(parent_id), []).append(child)
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    pending = [base]
    seen_paths: set[Path] = set()
    while pending:
        path = pending.pop()
        if path in seen_paths:
            continue
        seen_paths.add(path)
        meta = _metadata(path / "metadata.json")
        if not meta:
            continue
        key = str(meta.get("experiment_id") or path.name)
        if key in found:
            continue
        found[key] = (path, meta)
        for child_id in meta.get("branch_experiments") or []:
            child_path = root / str(child_id)
            if child_path not in seen_paths:
                pending.append(child_path)
        if include_task_shards:
            for task_map in (meta.get("task_shard_experiments") or {}).values():
                if not isinstance(task_map, Mapping):
                    continue
                for child_id in task_map.values():
                    child_path = root / str(child_id)
                    if child_path not in seen_paths:
                        pending.append(child_path)
        for child_path in branch_children.get(key, ()):
            if child_path not in seen_paths:
                pending.append(child_path)
    return list(found.values())


def progress_snapshot(root: str | Path, experiment_id: str) -> dict[str, Any]:
    """Read progress, including configuration lineage from task-shard stores."""
    root_path = Path(root)
    stores = _stores(root_path, experiment_id)
    # Keep phase-progress rows at experiment/branch level, but include task
    # shards in the lineage view so their persisted failure_reason events reach
    # the UI logs. The shard counters are already summarized by the parent.
    lineage_stores = _stores(root_path, experiment_id, include_task_shards=True)
    rows: list[dict[str, Any]] = []
    dag_nodes_by_id: dict[str, dict[str, Any]] = {}
    for path, meta in lineage_stores:
        for node_id, node in (meta.get("lineage_nodes") or {}).items():
            dag_nodes_by_id.setdefault(str(node_id), {
                **dict(node),
                "experiment": meta.get("experiment_id", path.name),
                "branch": meta.get("branch_configuration_id") or (
                    f"task:{meta.get('task_shard_task_id')}"
                    if meta.get("task_shard") else "root"
                ),
            })
        shard_error = meta.get("task_shard_error")
        if meta.get("task_shard") and isinstance(shard_error, Mapping):
            error_type = str(shard_error.get("error_type") or "TaskShardError")
            error_message = str(shard_error.get("error") or "Unknown task-shard failure")
            timestamp = shard_error.get("timestamp")
            shard_id = str(meta.get("experiment_id") or path.name)
            dag_nodes_by_id.setdefault(f"task-shard-error:{shard_id}", {
                "node_id": f"task-shard-error:{shard_id}",
                "experiment_id": shard_id,
                "phase": str(shard_error.get("phase") or meta.get("task_shard_phase") or ""),
                "configuration_id": f"task:{meta.get('task_shard_task_id') or 'unknown'}",
                "strategy": "task-shard",
                "status": "failed",
                "branch": f"task:{meta.get('task_shard_task_id') or 'unknown'}",
                "events": [{
                    "status": "failed",
                    "timestamp": timestamp,
                    "failure_reason": f"{error_type}: {error_message}",
                }],
            })
    for path, meta in stores:
        progress = meta.get("phase_progress") or {}
        for phase in PHASES:
            item = progress.get(phase) or {}
            total = int(item.get("total_configurations") or 0)
            completed_ids = set(item.get("completed_configuration_ids") or [])
            if phase == "chunking":
                for key, artifact in (meta.get("stages") or {}).items():
                    prefix = "chunking/chunks_"
                    if key.startswith(prefix) and artifact.get("status") == "completed":
                        completed_ids.add(key[len(prefix):])
            completed = len(completed_ids)
            if item or total:
                rows.append({
                    "experiment": meta.get("experiment_id", path.name),
                    "branch": meta.get("branch_configuration_id") or "root",
                    "phase": phase,
                    "status": item.get("status") or (
                        "completed" if total and completed >= total else
                        "running" if completed else "pending"
                    ),
                    "completed": completed,
                    "total": total,
                    "percent": round(100 * completed / total, 1) if total else 0.0,
                    "configurations": ", ".join(sorted(completed_ids)),
                })
    root_meta = next((meta for path, meta in stores if path.name == experiment_id), {})
    task_shards = []
    for path, meta in stores:
        status_by_phase = meta.get("task_shard_status") or {}
        shard_ids_by_phase = meta.get("task_shard_experiments") or {}
        for phase in sorted(set(status_by_phase) | set(shard_ids_by_phase)):
            statuses = status_by_phase.get(phase) or {}
            shard_ids = shard_ids_by_phase.get(phase) or {}
            if not isinstance(statuses, Mapping):
                statuses = {}
            if not isinstance(shard_ids, Mapping):
                shard_ids = {}
            values = [str(value or "pending") for value in statuses.values()]
            total = max(len(statuses), len(shard_ids))
            completed = sum(value in {"completed", "aggregated"} for value in values)
            failed = sum(value == "failed" for value in values)
            skipped = sum(value == "skipped" for value in values)
            running = sum(value == "running" for value in values)
            task_shards.append({
                "experiment": meta.get("experiment_id", path.name),
                "branch": meta.get("branch_configuration_id") or "root",
                "phase": str(phase),
                "total": total,
                "completed": completed,
                "aggregated": sum(value == "aggregated" for value in values),
                "failed": failed,
                "skipped": skipped,
                "running": running,
                "pending": max(0, total - completed - failed - skipped - running),
                "percent": (
                    round(100 * (completed + failed + skipped) / total, 1)
                    if total else 0.0
                ),
                "status": (
                    "failed" if failed and not running and completed + failed + skipped == total
                    else "running" if running or completed + failed + skipped < total
                    else "completed" if total and completed == total
                    else "pending"
                ),
            })
    question_progress = []
    now = datetime.now(timezone.utc)

    def parse_timestamp(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    for path, meta in stores:
        for phase, item in (meta.get("question_progress") or {}).items():
            if not isinstance(item, Mapping):
                continue
            statuses = item.get("statuses") or {}
            if not isinstance(statuses, Mapping):
                statuses = {}
            task_ids = [str(value) for value in (item.get("task_ids") or statuses.keys())]
            total = int(item.get("total") or len(task_ids))
            values = [str(statuses.get(task_id) or "pending") for task_id in task_ids]
            completed = sum(value == "completed" for value in values)
            failed = sum(value == "failed" for value in values)
            skipped = sum(value == "skipped" for value in values)
            running = sum(value == "running" for value in values)
            pending = max(0, total - completed - failed - skipped - running)
            started_at = parse_timestamp(item.get("started_at"))
            ended_at = parse_timestamp(item.get("ended_at"))
            elapsed_s = (
                max(0.0, ((ended_at or now) - started_at).total_seconds())
                if started_at else 0.0
            )
            durations = []
            duration_by_task = item.get("durations_s") or {}
            for task_id in task_ids:
                if statuses.get(task_id) != "completed":
                    continue
                try:
                    value = float(duration_by_task.get(task_id))
                    if value >= 0:
                        durations.append(value)
                except (TypeError, ValueError):
                    continue
            average_s = sum(durations) / len(durations) if durations else None
            questions_per_minute = (
                completed * 60.0 / elapsed_s if elapsed_s > 0 else 0.0
            )
            remaining = pending + running
            eta_s = average_s * remaining if average_s is not None and remaining else (
                0.0 if remaining == 0 else None
            )
            current_task_id = item.get("current_task_id")
            current_question_number = (
                task_ids.index(str(current_task_id)) + 1
                if current_task_id is not None and str(current_task_id) in task_ids
                else None
            )
            current_started = parse_timestamp(
                (item.get("task_started_at") or {}).get(str(current_task_id))
            ) if current_task_id is not None else None
            current_elapsed_s = (
                max(0.0, (now - current_started).total_seconds())
                if current_started else None
            )
            question_progress.append({
                "experiment": meta.get("experiment_id", path.name),
                "branch": meta.get("branch_configuration_id") or "root",
                "phase": str(phase),
                "status": str(item.get("status") or "pending"),
                "stage": str(item.get("stage") or "pending"),
                "total": total,
                "completed": completed,
                "failed": failed,
                "skipped": skipped,
                "running": running,
                "pending": pending,
                "percent": round(
                    100 * (completed + failed + skipped) / total, 1
                ) if total else 0.0,
                "current_task_id": current_task_id,
                "current_question_number": current_question_number,
                "current_question_elapsed_s": current_elapsed_s,
                "preparation_elapsed_s": (
                    round(float(item.get("preparation_elapsed_s")), 1)
                    if item.get("preparation_elapsed_s") is not None else None
                ),
                "elapsed_s": round(elapsed_s, 1),
                "questions_per_minute": round(questions_per_minute, 2),
                "avg_seconds_per_question": round(average_s, 1) if average_s is not None else None,
                "eta_seconds": round(eta_s, 1) if eta_s is not None else None,
                "started_at": item.get("started_at"),
                "ended_at": item.get("ended_at"),
            })

    dag_nodes = list(dag_nodes_by_id.values())
    dag_nodes.sort(key=lambda node: (
        PHASES.index(node["phase"]) if node.get("phase") in PHASES else len(PHASES),
        node.get("experiment", ""),
        node.get("configuration_id", ""),
    ))
    return {
        "rows": rows,
        "metadata": root_meta,
        "stores": len(stores),
        "nodes": dag_nodes,
        "task_shards": task_shards,
        "question_progress": question_progress,
    }


def load_node_task_records(
    root: str | Path,
    experiment_id: str,
    node_id: str,
) -> list[dict[str, Any]]:
    """Load per-task metrics and linked per-task outputs for one DAG node."""
    root_path = Path(root)

    def read_stage_records(store_path: Path, stage: Mapping[str, Any]) -> list[dict[str, Any]]:
        reference = stage.get("artifact_ref")
        if isinstance(reference, Mapping):
            source_id = str(reference.get("experiment_id") or "")
            relative = Path(str(reference.get("artifact") or ""))
            if (
                not source_id or Path(source_id).name != source_id
                or relative.is_absolute() or ".." in relative.parts or not relative.parts
            ):
                raise ValueError("Invalid DAG artifact reference.")
            source_root = (root_path / source_id).resolve()
            artifact_path = (source_root / relative).resolve()
            if source_root not in artifact_path.parents:
                raise ValueError("DAG artifact reference escapes its source store.")
        else:
            relative = Path(str(stage.get("artifact") or ""))
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Invalid DAG artifact path.")
            artifact_path = (store_path / relative).resolve()
            store_root = store_path.resolve()
            if store_root not in artifact_path.parents:
                raise ValueError("DAG artifact path escapes its store.")
        from ragbench.storage.parquet import read_records

        return read_records(artifact_path)

    for store_path, metadata in _stores(root_path, experiment_id):
        node = (metadata.get("lineage_nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            continue
        metrics_artifact_id = node.get("metrics_artifact_id")
        if not metrics_artifact_id:
            return []
        stages = metadata.get("stages") or {}
        metrics_stage = next(
            (
                stage for stage in stages.values()
                if stage.get("artifact_id") == metrics_artifact_id
            ),
            None,
        )
        if metrics_stage is None:
            return []
        metric_records = read_stage_records(store_path, metrics_stage)
        linked_stages = {
            str(name).split("/", 1)[1]: stage
            for name, stage in stages.items()
            if stage.get("artifact_id") in set(node.get("output_artifact_ids") or [])
            and stage.get("artifact_id") != metrics_artifact_id
        }
        linked_records = {
            artifact_name: read_stage_records(store_path, stage)
            for artifact_name, stage in linked_stages.items()
        }

        output = []
        for record in metric_records:
            task_id = str(
                record.get("example_id")
                or record.get("task_id")
                or record.get("sample_id")
                or ""
            )
            task_artifacts = {}
            for artifact_name, artifact_rows in linked_records.items():
                matches = [
                    item for item in artifact_rows
                    if str(
                        item.get("example_id")
                        or item.get("task_id")
                        or item.get("sample_id")
                        or ""
                    ) == task_id
                ]
                if matches:
                    task_artifacts[artifact_name] = (
                        matches[0] if len(matches) == 1 else matches
                    )
            output.append({
                "task_id": task_id,
                "status": str(record.get("status") or "completed"),
                "execution_time_s": record.get("execution_time"),
                "metrics": json.dumps(
                    record.get("metrics") or {}, ensure_ascii=False,
                    separators=(",", ":"), default=str,
                ),
                "_record": {
                    **dict(record),
                    "task_artifacts": task_artifacts,
                },
            })
        return output
    return []




def load_node_task_ids(
    root: str | Path,
    experiment_id: str,
    node_id: str,
) -> list[str]:
    """Read task identifiers from one node's metrics artifact without loading outputs."""
    root_path = Path(root)
    for store_path, metadata in _stores(root_path, experiment_id):
        node = (metadata.get("lineage_nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            continue
        metrics_artifact_id = node.get("metrics_artifact_id")
        if not metrics_artifact_id:
            return []
        stages = metadata.get("stages") or {}
        stage = next(
            (
                value for value in stages.values()
                if value.get("artifact_id") == metrics_artifact_id
            ),
            None,
        )
        if stage is None:
            return []
        reference = stage.get("artifact_ref")
        if isinstance(reference, Mapping):
            source_id = str(reference.get("experiment_id") or "")
            relative = Path(str(reference.get("artifact") or ""))
            if (
                not source_id or Path(source_id).name != source_id
                or relative.is_absolute() or ".." in relative.parts or not relative.parts
            ):
                raise ValueError("Invalid DAG artifact reference.")
            source_root = (root_path / source_id).resolve()
            artifact_path = (source_root / relative).resolve()
            if source_root not in artifact_path.parents:
                raise ValueError("DAG artifact reference escapes its source store.")
        else:
            relative = Path(str(stage.get("artifact") or ""))
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Invalid DAG artifact path.")
            artifact_path = (store_path / relative).resolve()
            if store_path.resolve() not in artifact_path.parents:
                raise ValueError("DAG artifact path escapes its store.")
        if not artifact_path.is_file():
            return []
        try:
            import pyarrow.parquet as pq

            schema = pq.read_schema(artifact_path)
            field = next(
                (
                    name for name in ("example_id", "task_id", "sample_id")
                    if name in schema.names
                ),
                None,
            )
            if field:
                table = pq.read_table(artifact_path, columns=[field])
                values = table.column(field).to_pylist()
                return list(dict.fromkeys(str(value) for value in values if value not in (None, "")))
        except Exception:
            pass
        from ragbench.storage.parquet import read_records

        rows = read_records(artifact_path)
        values = [
            str(row.get("example_id") or row.get("task_id") or row.get("sample_id") or "")
            for row in rows
        ]
        return list(dict.fromkeys(value for value in values if value))
    return []


def load_node_task_record(
    root: str | Path,
    experiment_id: str,
    node_id: str,
    task_id: str,
) -> dict[str, Any] | None:
    """Load one task's metrics and linked outputs without materializing other tasks."""
    root_path = Path(root)
    task_id = str(task_id)

    def read_stage_records(
        store_path: Path,
        stage: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        reference = stage.get("artifact_ref")
        if isinstance(reference, Mapping):
            source_id = str(reference.get("experiment_id") or "")
            relative = Path(str(reference.get("artifact") or ""))
            if (
                not source_id or Path(source_id).name != source_id
                or relative.is_absolute() or ".." in relative.parts or not relative.parts
            ):
                raise ValueError("Invalid DAG artifact reference.")
            source_root = (root_path / source_id).resolve()
            artifact_path = (source_root / relative).resolve()
            if source_root not in artifact_path.parents:
                raise ValueError("DAG artifact reference escapes its source store.")
        else:
            relative = Path(str(stage.get("artifact") or ""))
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("Invalid DAG artifact path.")
            artifact_path = (store_path / relative).resolve()
            if store_path.resolve() not in artifact_path.parents:
                raise ValueError("DAG artifact path escapes its store.")
        if not artifact_path.is_file():
            return []

        # scalar_columns() stores task_id / example_id alongside record_json.
        # Use the scalar index when available, especially for large embedding
        # artifacts where loading all vectors for every UI selection is wasteful.
        try:
            import pyarrow.parquet as pq

            schema = pq.read_schema(artifact_path)
            filter_field = next(
                (
                    field for field in ("task_id", "example_id", "sample_id")
                    if field in schema.names
                ),
                None,
            )
            if filter_field:
                table = pq.read_table(
                    artifact_path,
                    columns=["record_json"],
                    filters=[(filter_field, "=", task_id)],
                )
                return [
                    json.loads(value)
                    for value in table.column("record_json").to_pylist()
                    if value
                ]
        except Exception:
            # Older artifacts may not expose scalar columns consistently.
            pass

        from ragbench.storage.parquet import read_records

        rows = read_records(artifact_path)
        return [
            row for row in rows
            if str(
                row.get("task_id")
                or row.get("example_id")
                or row.get("sample_id")
                or ""
            ) == task_id
        ]

    for store_path, metadata in _stores(root_path, experiment_id):
        node = (metadata.get("lineage_nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            continue
        metrics_artifact_id = node.get("metrics_artifact_id")
        if not metrics_artifact_id:
            return None
        stages = metadata.get("stages") or {}
        metrics_stage = next(
            (
                stage for stage in stages.values()
                if stage.get("artifact_id") == metrics_artifact_id
            ),
            None,
        )
        if metrics_stage is None:
            return None
        metric_records = read_stage_records(store_path, metrics_stage)
        metric_record = next(
            (
                record for record in metric_records
                if str(
                    record.get("example_id")
                    or record.get("task_id")
                    or record.get("sample_id")
                    or ""
                ) == task_id
            ),
            None,
        )
        if metric_record is None:
            return None

        linked_stages = {
            str(name).split("/", 1)[1]: stage
            for name, stage in stages.items()
            if stage.get("artifact_id") in set(node.get("output_artifact_ids") or [])
            and stage.get("artifact_id") != metrics_artifact_id
        }
        task_artifacts: dict[str, Any] = {}
        for artifact_name, stage in linked_stages.items():
            matches = read_stage_records(store_path, stage)
            if matches:
                task_artifacts[artifact_name] = (
                    matches[0] if len(matches) == 1 else matches
                )

        return {
            "task_id": task_id,
            "status": str(metric_record.get("status") or "completed"),
            "execution_time_s": metric_record.get("execution_time"),
            "metrics": json.dumps(
                metric_record.get("metrics") or {},
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            ),
            "_record": {
                **dict(metric_record),
                "task_artifacts": task_artifacts,
            },
        }
    return None


def _lineage_figure(nodes):
    """Render the saved phase/configuration dependency graph."""
    import plotly.graph_objects as go

    fig = go.Figure()
    if not nodes:
        fig.update_layout(
            title="Nessun nodo DAG ancora disponibile",
            xaxis={"visible": False}, yaxis={"visible": False},
            template="plotly_white",
        )
        return fig
    phase_x = {phase: index for index, phase in enumerate(PHASES)}
    positions = {}
    counters = {}
    for node in nodes:
        phase = str(node.get("phase") or "")
        experiment = str(node.get("experiment") or "")
        key = (phase, experiment)
        counters[key] = counters.get(key, 0) + 1
        positions[str(node["node_id"])] = (phase_x.get(phase, 0), -counters[key])
    edge_x, edge_y = [], []
    for node in nodes:
        child_id = str(node.get("node_id"))
        for parent_id in node.get("parent_node_ids") or []:
            if parent_id not in positions:
                continue
            x0, y0 = positions[parent_id]
            x1, y1 = positions[child_id]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
    if edge_x:
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line={"width": 1}, hoverinfo="skip", name="dipendenze",
        ))
    node_ids = [str(node.get("node_id")) for node in nodes]
    fig.add_trace(go.Scatter(
        x=[positions[node_id][0] for node_id in node_ids],
        y=[positions[node_id][1] for node_id in node_ids],
        mode="markers+text",
        text=[str(node.get("configuration_id", ""))[:18] for node in nodes],
        textposition="top center",
        customdata=node_ids,
        marker={"size": 14},
        hovertext=[
            str(node.get("phase")) + " / " + str(node.get("configuration_id"))
            + "<br>status=" + str(node.get("status"))
            + "<br>parents=" + str(len(node.get("parent_node_ids") or []))
            for node in nodes
        ],
        hoverinfo="text", name="configurazioni",
    ))
    fig.update_layout(
        title="DAG delle configurazioni e dipendenze tra fasi",
        template="plotly_white",
        xaxis={
            "tickmode": "array", "tickvals": list(range(len(PHASES))),
            "ticktext": [phase.replace("_", " ").title() for phase in PHASES],
            "range": [-0.5, len(PHASES) - 0.5],
        },
        yaxis={"visible": False},
        margin={"l": 10, "r": 10, "t": 45, "b": 60},
        showlegend=False,
    )
    return fig


def _worker(args: dict[str, Any]) -> None:
    experiment_id = args["experiment_id"]
    try:
        from ragbench.experiments.multiphase import run_benchmark_candidates
        policies = {
            phase: SelectionPolicy(
                mode=(args.get("selection_modes") or {}).get(phase, "all"),
                k=args["selection_k"],
                metric_weights=args["chunking_metric_weights"],
                pareto=args["chunking_pareto"],
                include_ineligible=(
                    phase == "chunking"
                    and bool(args.get("include_ineligible_chunking", False))
                ),
            )
            for phase in _SELECTION_PHASES
        }
        run_benchmark_candidates(
            subset=args["dataset"], split_role=args["split_role"], phases=args["phases"],
            num_samples=args["samples"], selection=policies,
            configuration_ids=args["configuration_ids"], config_dir=args["config_dir"],
            output_root=args["output_root"], experiment_id=experiment_id,
            esegui_ragas=not args["disable_ragas"],
            selection_experiment_id=args.get("selection_experiment_id"),
        )
    except Exception as exc:
        with _LOCK:
            _ACTIVE[experiment_id]["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        cleanup_config_dir = args.get("cleanup_config_dir")
        if cleanup_config_dir:
            import shutil

            try:
                experiment_root = Path(args["output_root"]) / experiment_id
                source_config = Path(args["config_dir"])
                if (experiment_root / "metadata.json").is_file() and source_config.is_dir():
                    # Persist the exact generated grid for reproducibility, but
                    # only after ExperimentStore has created its own root.
                    shutil.copytree(
                        source_config,
                        experiment_root / ".config",
                        dirs_exist_ok=True,
                    )
            except Exception as exc:
                with _LOCK:
                    state = _ACTIVE.get(experiment_id)
                    if state is not None and not state.get("error"):
                        state["error"] = f"Could not persist custom config snapshot: {type(exc).__name__}: {exc}"
            finally:
                shutil.rmtree(cleanup_config_dir, ignore_errors=True)
        with _LOCK:
            _ACTIVE[experiment_id]["finished"] = True





def confirmation_run_rows(output_root: str | Path) -> list[dict[str, Any]]:
    """Return real confirmation-split runs and their persisted completion metadata."""
    root = Path(output_root)
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        metadata = _metadata(path / "metadata.json")
        if (
            metadata.get("split_role") != "confirmation"
            or metadata.get("parent_experiment_id")
        ):
            # A confirmation experiment may create one child store per frozen
            # upstream configuration. Show the top-level experiment only.
            continue
        experiment_id = str(metadata.get("experiment_id") or path.name)
        family = _stores(root, experiment_id)
        all_stages = [
            stage
            for _, store_metadata in family
            for stage in (store_metadata.get("stages") or {}).values()
        ]
        completed_phases = sorted({
            phase
            for _, store_metadata in family
            for phase in PHASES
            if (
                (store_metadata.get("stages") or {}).get(f"{phase}/metrics") or {}
            ).get("status") == "completed"
        })
        rows.append({
            "experiment_id": experiment_id,
            "dataset": metadata.get("subset") or metadata.get("dataset_id"),
            "split": metadata.get("split"),
            "status": metadata.get("status", "unknown"),
            "validation_experiment_id": metadata.get("validation_experiment_id"),
            "selection_id": metadata.get("validation_selection_id"),
            "phases_completed": ", ".join(completed_phases),
            "completed_phase_count": len(completed_phases),
            "artifact_count": len(all_stages),
            "branch_count": max(0, len(family) - 1),
            "completed_at": metadata.get("completed_at"),
        })
    return rows


def artifact_catalog_rows(
    output_root: str | Path,
    experiment_id: str | None,
) -> list[dict[str, Any]]:
    """Build a compact catalog from actual artifact manifests, without loading payloads."""
    if not experiment_id:
        return []
    rows = []
    for store_path, metadata in _stores(
        Path(output_root), experiment_id, include_task_shards=True
    ):
        for stage_key, stage in (metadata.get("stages") or {}).items():
            phase, _, name = str(stage_key).partition("/")
            reference = stage.get("artifact_ref")
            physical_experiment_id = (
                str(reference.get("experiment_id"))
                if isinstance(reference, Mapping) and reference.get("experiment_id")
                else str(metadata.get("experiment_id") or store_path.name)
            )
            rows.append({
                "experiment_id": physical_experiment_id,
                "manifest_experiment_id": metadata.get("experiment_id") or store_path.name,
                "phase": phase,
                "artifact": name or stage_key,
                "artifact_id": stage.get("artifact_id"),
                "status": stage.get("status"),
                "records": stage.get("records"),
                "configuration_id": stage.get("configuration_id"),
                "input_count": len(stage.get("input_artifact_ids") or []),
                "task_id": metadata.get("task_shard_task_id"),
                "task_shard_phase": metadata.get("task_shard_phase"),
                "store_kind": (
                    "task_shard" if metadata.get("task_shard") else
                    "branch" if metadata.get("branch_configuration_id") else
                    "experiment"
                ),
                "format": Path(str(stage.get("artifact") or "")).suffix.lstrip(".").upper() or "REFERENCE",
            })
    return sorted(rows, key=lambda row: (row["phase"], row["artifact"], row["experiment_id"]))





def _finite_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    import math
    return number if math.isfinite(number) else None


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile from an empty sample.")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower]) + (
        float(sorted_values[upper]) - float(sorted_values[lower])
    ) * fraction


def _bootstrap_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


@lru_cache(maxsize=8192)
def _bootstrap_mean_interval_cached(
    values: tuple[float, ...],
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """Deterministic percentile bootstrap CI for an independent sample mean."""
    if len(values) < 2:
        return None, None
    rng = random.Random(seed)
    size = len(values)
    draws = [
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(n_boot)
    ]
    draws.sort()
    return _percentile(draws, alpha / 2), _percentile(draws, 1 - alpha / 2)


@lru_cache(maxsize=8192)
def _bootstrap_independent_delta_interval_cached(
    validation_values: tuple[float, ...],
    test_values: tuple[float, ...],
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """CI for test mean minus validation mean using independent resampling."""
    if len(validation_values) < 2 or len(test_values) < 2:
        return None, None
    rng = random.Random(seed)
    validation_size = len(validation_values)
    test_size = len(test_values)
    draws = []
    for _ in range(n_boot):
        validation_mean = sum(
            validation_values[rng.randrange(validation_size)]
            for _ in range(validation_size)
        ) / validation_size
        test_mean = sum(
            test_values[rng.randrange(test_size)]
            for _ in range(test_size)
        ) / test_size
        draws.append(test_mean - validation_mean)
    draws.sort()
    return _percentile(draws, alpha / 2), _percentile(draws, 1 - alpha / 2)


@lru_cache(maxsize=4096)
def _bootstrap_hierarchical_interval_cached(
    dataset_values: tuple[tuple[str, tuple[float, ...]], ...],
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float | None, float | None]:
    """Equal-dataset, within-dataset query bootstrap for a macro mean."""
    if not dataset_values or any(len(values) < 2 for _, values in dataset_values):
        return None, None
    rng = random.Random(seed)
    dataset_count = len(dataset_values)
    draws = []
    for _ in range(n_boot):
        sampled_dataset_means = []
        for _ in range(dataset_count):
            _, values = dataset_values[rng.randrange(dataset_count)]
            size = len(values)
            sampled_dataset_means.append(
                sum(values[rng.randrange(size)] for _ in range(size)) / size
            )
        draws.append(sum(sampled_dataset_means) / dataset_count)
    draws.sort()
    return _percentile(draws, alpha / 2), _percentile(draws, 1 - alpha / 2)


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    seed_parts: Sequence[Any],
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    clean = tuple(sorted(
        value for item in values
        if (value := _finite_metric(item)) is not None
    ))
    if len(clean) < 2:
        return None, None
    seed = _bootstrap_seed(*seed_parts)
    return _bootstrap_mean_interval_cached(clean, n_boot, alpha, seed)


def _bootstrap_independent_delta_ci(
    validation_values: Sequence[float],
    test_values: Sequence[float],
    *,
    seed_parts: Sequence[Any],
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    validation = tuple(sorted(
        value for item in validation_values
        if (value := _finite_metric(item)) is not None
    ))
    test = tuple(sorted(
        value for item in test_values
        if (value := _finite_metric(item)) is not None
    ))
    if len(validation) < 2 or len(test) < 2:
        return None, None
    seed = _bootstrap_seed(*seed_parts)
    return _bootstrap_independent_delta_interval_cached(
        validation, test, n_boot, alpha, seed
    )


def _bootstrap_hierarchical_ci(
    dataset_values: Mapping[str, Sequence[float]],
    *,
    seed_parts: Sequence[Any],
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    canonical = tuple(
        (
            str(dataset),
            tuple(sorted(
                value for item in values
                if (value := _finite_metric(item)) is not None
            )),
        )
        for dataset, values in sorted(dataset_values.items())
    )
    seed = _bootstrap_seed(*seed_parts)
    return _bootstrap_hierarchical_interval_cached(canonical, n_boot, alpha, seed)


def _query_metric_values(row: Mapping[str, Any], metric: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for query in row.get("query_metrics") or []:
        query_id = str(query.get("query_id") or "")
        value = _finite_metric(query.get(metric))
        if query_id and value is not None and query_id not in values:
            values[query_id] = value
    return values


_RETRIEVAL_RANKING_METRICS = (
    "ndcg", "map", "mrr", "f1", "recall", "precision", "hit_rate",
)
_RETRIEVAL_RANKING_LABELS = {
    "ndcg": "nDCG@K",
    "map": "MAP@K",
    "mrr": "MRR@K",
    "f1": "F1@K",
    "recall": "Recall@K",
    "precision": "Precision@K",
    "hit_rate": "Hit Rate@K",
}


def _retrieval_metric(record: Mapping[str, Any], metric: str) -> float | None:
    payload = record.get("metrics") or {}
    retrieval = payload.get("retrieval") or {}
    for level in ("sentence_strict", "sentence", "chunk", "document"):
        section = retrieval.get(level) or {}
        metrics = section.get("metrics") or section
        value = _finite_metric(metrics.get(metric))
        if value is not None:
            return value
    evidence = payload.get("evidence") or payload.get("evidence_diagnostics") or {}
    if metric in {"evidence_recall", "evidence_coverage"}:
        for key in ("evidence_recall_at_k", "evidence_coverage_at_k", "token_coverage_at_k"):
            value = _finite_metric(evidence.get(key))
            if value is not None:
                return value
    return None


def retrieval_interaction_rows(
    output_root: str | Path,
    experiment_id: str,
) -> list[dict[str, Any]]:
    """Aggregate persisted per-query retrieval metrics and deterministic CIs."""
    from statistics import mean
    from ragbench.storage.manager import ExperimentStore

    rows: list[dict[str, Any]] = []
    for store_path, metadata in _stores(Path(output_root), experiment_id):
        stages = metadata.get("stages") or {}
        retrieval_stage = stages.get("retrieval/metrics")
        if not isinstance(retrieval_stage, Mapping) or retrieval_stage.get("status") != "completed":
            continue
        store_id = str(metadata.get("experiment_id") or store_path.name)
        try:
            store = ExperimentStore(output_root, store_id, resume=True)
            retrieval_records = store.read_parquet("retrieval", "metrics")
        except (OSError, ValueError, KeyError):
            continue
        upstream = metadata.get("upstream_configuration_ids") or {}
        chunking_id = str(
            upstream.get("chunking")
            or (
                metadata.get("branch_configuration_id")
                if metadata.get("branch_from_phase") == "chunking"
                else ""
            )
        )
        chunker_strategy = ""
        if chunking_id:
            chunking_stage = stages.get("chunking/metrics")
            if isinstance(chunking_stage, Mapping) and chunking_stage.get("status") == "completed":
                try:
                    chunking_records = store.read_parquet("chunking", "metrics")
                    chunker_strategy = next(
                        (
                            str(record.get("strategy"))
                            for record in chunking_records
                            if str(record.get("configuration_id") or "") == chunking_id
                        ),
                        "",
                    )
                except (OSError, ValueError, KeyError):
                    chunker_strategy = ""

        grouped: dict[str, dict[str, Any]] = {}
        for record in retrieval_records:
            if record.get("status", "completed") != "completed":
                continue
            configuration_id = str(record.get("configuration_id") or "")
            strategy = str(record.get("strategy") or "").lower()
            if not configuration_id or not strategy:
                continue
            target = grouped.setdefault(
                configuration_id,
                {
                    **{metric: [] for metric in _RETRIEVAL_RANKING_METRICS},
                    "latency": [],
                    "query_metrics": [],
                },
            )
            metric_values = {
                metric: _retrieval_metric(record, metric)
                for metric in _RETRIEVAL_RANKING_METRICS
            }
            for metric, value in metric_values.items():
                if value is not None:
                    target[metric].append(value)
            timings = (record.get("metrics") or {}).get("timings") or {}
            latency = _finite_metric(
                timings.get("retrieval_s")
                or timings.get("retrieval")
                or record.get("execution_time")
            )
            if latency is not None:
                target["latency"].append(latency)
            query_id = str(
                record.get("example_id")
                or record.get("task_id")
                or record.get("sample_id")
                or ""
            )
            if query_id:
                target["query_metrics"].append({
                    "query_id": query_id,
                    **metric_values,
                    "latency_s": latency,
                })

        by_config = {
            str(record.get("configuration_id") or ""): record
            for record in retrieval_records
            if record.get("configuration_id")
        }
        for configuration_id, values in grouped.items():
            source = by_config.get(configuration_id) or {}
            strategy = str(source.get("strategy") or "").lower()
            retriever = {
                "sparse": "BM25",
                "bm25": "BM25",
                "dense": "Dense",
                "hybrid": "Hybrid",
            }.get(strategy, strategy.title())
            query_metrics = values["query_metrics"]
            row_seed = (
                str(metadata.get("dataset_id") or metadata.get("subset") or ""),
                str(metadata.get("dataset_revision") or ""),
                chunking_id,
                configuration_id,
                store_id,
            )
            row = {
                "experiment_id": store_id,
                "chunker": chunker_strategy or "Non identificato",
                "chunking_configuration_id": chunking_id or None,
                "embedding_configuration_id": str(upstream.get("embedding") or "") or None,
                "dataset": str(metadata.get("subset") or metadata.get("dataset_id") or ""),
                "dataset_revision": metadata.get("dataset_revision"),
                "split": metadata.get("split"),
                "split_role": metadata.get("split_role"),
                "retriever": retriever,
                "retrieval_configuration_id": configuration_id,
                "query_count": len({str(item["query_id"]) for item in query_metrics}),
                "latency_s": mean(values["latency"]) if values["latency"] else None,
                # Query traces are consumed by paired panel analysis and are
                # intentionally omitted from the compact DataTable payload.
                "query_metrics": query_metrics,
            }
            for metric in _RETRIEVAL_RANKING_METRICS:
                metric_values = [
                    item[metric] for item in query_metrics if item.get(metric) is not None
                ]
                query_ids = [
                    str(item["query_id"]) for item in query_metrics if item.get(metric) is not None
                ]
                duplicate_count = len(query_ids) - len(set(query_ids))
                ci = (
                    _bootstrap_mean_ci(metric_values, seed_parts=(*row_seed, metric))
                    if duplicate_count == 0 else (None, None)
                )
                row[f"{metric}_n"] = len(metric_values)
                row[f"{metric}_duplicate_query_count"] = duplicate_count
                row[metric] = (
                    mean(metric_values)
                    if metric_values and duplicate_count == 0 else None
                )
                row[f"{metric}_ci_low"] = ci[0]
                row[f"{metric}_ci_high"] = ci[1]
            rows.append(row)
    return sorted(
        rows,
        key=lambda row: (
            row.get("dataset") or "",
            row.get("chunker") or "",
            row.get("retriever") or "",
            row.get("chunking_configuration_id") or "",
            row.get("retrieval_configuration_id") or "",
        ),
    )


def validation_confirmation_comparison_rows(output_root: str | Path) -> list[dict[str, Any]]:
    """Compare frozen validation/test configs using independent query resampling.

    Validation and test are distinct query splits, so their difference is not
    treated as paired. Any query-ID overlap suppresses the delta interval and
    is surfaced as a cohort-integrity warning.
    """
    output: list[dict[str, Any]] = []
    for test_run in confirmation_run_rows(output_root):
        validation_id = str(test_run.get("validation_experiment_id") or "")
        if not validation_id or not test_run.get("selection_id"):
            continue
        test_rows = retrieval_interaction_rows(output_root, str(test_run["experiment_id"]))
        validation_rows = retrieval_interaction_rows(output_root, validation_id)
        validation_by_key = {
            (
                row.get("dataset"),
                row.get("dataset_revision"),
                row.get("chunking_configuration_id"),
                row.get("retrieval_configuration_id"),
            ): row
            for row in validation_rows
        }
        for row in test_rows:
            key = (
                row.get("dataset"),
                row.get("dataset_revision"),
                row.get("chunking_configuration_id"),
                row.get("retrieval_configuration_id"),
            )
            validation = validation_by_key.get(key) or {}
            validation_queries = {
                "recall": _query_metric_values(validation, "recall"),
                "ndcg": _query_metric_values(validation, "ndcg"),
            }
            test_queries = {
                "recall": _query_metric_values(row, "recall"),
                "ndcg": _query_metric_values(row, "ndcg"),
            }
            overlaps = {
                metric: sorted(set(validation_queries[metric]).intersection(test_queries[metric]))
                for metric in ("recall", "ndcg")
            }
            duplicate_queries = {
                "recall": (
                    int(validation.get("recall_duplicate_query_count") or 0)
                    + int(row.get("recall_duplicate_query_count") or 0)
                ),
                "ndcg": (
                    int(validation.get("ndcg_duplicate_query_count") or 0)
                    + int(row.get("ndcg_duplicate_query_count") or 0)
                ),
            }
            same_dataset_revision = bool(validation) and (
                validation.get("dataset") == row.get("dataset")
                and validation.get("dataset_revision") == row.get("dataset_revision")
            )
            item = {
                **row,
                "validation_experiment_id": validation_id,
                "test_experiment_id": test_run["experiment_id"],
                "validation_recall": validation.get("recall"),
                "test_recall": row.get("recall"),
                "delta_recall": None,
                "validation_recall_n": len(validation_queries["recall"]),
                "test_recall_n": len(test_queries["recall"]),
                "validation_recall_ci_low": validation.get("recall_ci_low"),
                "validation_recall_ci_high": validation.get("recall_ci_high"),
                "test_recall_ci_low": row.get("recall_ci_low"),
                "test_recall_ci_high": row.get("recall_ci_high"),
                "delta_recall_ci_low": None,
                "delta_recall_ci_high": None,
                "recall_cohort_overlap_count": len(overlaps["recall"]),
                "recall_duplicate_query_count": duplicate_queries["recall"],
                "validation_ndcg": validation.get("ndcg"),
                "test_ndcg": row.get("ndcg"),
                "delta_ndcg": None,
                "validation_ndcg_n": len(validation_queries["ndcg"]),
                "test_ndcg_n": len(test_queries["ndcg"]),
                "validation_ndcg_ci_low": validation.get("ndcg_ci_low"),
                "validation_ndcg_ci_high": validation.get("ndcg_ci_high"),
                "test_ndcg_ci_low": row.get("ndcg_ci_low"),
                "test_ndcg_ci_high": row.get("ndcg_ci_high"),
                "delta_ndcg_ci_low": None,
                "delta_ndcg_ci_high": None,
                "ndcg_cohort_overlap_count": len(overlaps["ndcg"]),
                "ndcg_duplicate_query_count": duplicate_queries["ndcg"],
                "independent_split_comparison_valid": same_dataset_revision,
            }
            valid_delta_metrics = {
                metric: (
                    same_dataset_revision
                    and not overlaps[metric]
                    and duplicate_queries[metric] == 0
                    and validation.get(metric) is not None
                    and row.get(metric) is not None
                )
                for metric in ("recall", "ndcg")
            }
            if same_dataset_revision:
                for metric in ("recall", "ndcg"):
                    if not valid_delta_metrics[metric]:
                        continue
                    validation_mean = float(validation[metric])
                    test_mean = float(row[metric])
                    item[f"delta_{metric}"] = test_mean - validation_mean
                    ci = _bootstrap_independent_delta_ci(
                        list(validation_queries[metric].values()),
                        list(test_queries[metric].values()),
                        seed_parts=(
                            validation_id,
                            test_run["experiment_id"],
                            key,
                            metric,
                            "independent-validation-test",
                        ),
                    )
                    item[f"delta_{metric}_ci_low"] = ci[0]
                    item[f"delta_{metric}_ci_high"] = ci[1]
            if not same_dataset_revision:
                item["comparison_note"] = "Dataset/revision differ: delta suppressed."
            else:
                comparison_issues = []
                for metric in ("recall", "ndcg"):
                    if overlaps[metric]:
                        comparison_issues.append(
                            f"{metric}: Query IDs overlap across splits; this metric's delta and CI are suppressed."
                        )
                    if duplicate_queries[metric]:
                        comparison_issues.append(
                            f"{metric}: Duplicate query IDs within a split; this metric's CI and delta are suppressed."
                        )
                item["comparison_note"] = (
                    " ".join(comparison_issues)
                    if comparison_issues
                    else "Independent split bootstrap; test minus validation."
                )
            output.append(item)
    return output


def chunking_panel_baselines(benchmark_config: Any) -> dict[str, str]:
    """Resolve one deterministic fixed baseline per Dense, BM25 and Hybrid family.

    Baselines are chosen from the declared retrieval grid, not from observed
    validation/test results. This is a fixed Top-10 panel, not yet a fixed-token
    context-budget panel.
    """
    rows = [
        row for row in generate_phase_configs(benchmark_config, "retrieval")
        if row.get("runnable")
    ]
    chosen: dict[str, str] = {}
    for family in ("dense", "sparse", "hybrid"):
        candidates = [row for row in rows if row.get("strategy") == family]
        if not candidates:
            raise ValueError(f"The retrieval grid does not provide a runnable {family} baseline.")

        def score(row: Mapping[str, Any]) -> tuple[Any, ...]:
            values = row.get("configuration") or {}
            top_k = int(values.get("top_k") or 10)
            candidate_k = int(values.get("candidate_k") or 20)
            similarity = str(values.get("similarity") or "")
            fusion = str(values.get("fusion") or "")
            dense_weight = float(values.get("dense_weight") or 0.3)
            return (
                abs(top_k - 10),
                abs(candidate_k - 20),
                0 if family != "dense" or similarity == "cosine" else 1,
                0 if family != "hybrid" or fusion.upper() == "RRF" else 1,
                abs(dense_weight - 0.3) if family == "hybrid" else 0.0,
                str(row.get("configuration_id") or ""),
            )

        winner = min(candidates, key=score)
        chosen[family] = str(winner["configuration_id"])
    return chosen


def chunking_panel_scores(
    rows: Sequence[Mapping[str, Any]],
    metric: str = "recall",
) -> list[dict[str, Any]]:
    """Compute equal-weight retrieval macro scores and query-bootstrap CIs.

    The same Dense/BM25/Hybrid configuration IDs and the intersection of
    evaluable query IDs are used for every chunker configuration in a dataset.
    """
    if metric not in _RETRIEVAL_RANKING_METRICS:
        raise ValueError(
            f"Chunking panel metric must be one of {_RETRIEVAL_RANKING_METRICS}."
        )
    families = ("Dense", "BM25", "Hybrid")
    baseline_ids: dict[str, set[str]] = {family: set() for family in families}
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    all_datasets = set()
    for row in rows:
        dataset = str(row.get("dataset") or "")
        chunker = str(row.get("chunker") or "")
        chunking_id = str(row.get("chunking_configuration_id") or "")
        retriever = str(row.get("retriever") or "")
        retrieval_id = str(row.get("retrieval_configuration_id") or "")
        if dataset:
            all_datasets.add(dataset)
        if retriever in baseline_ids and retrieval_id:
            baseline_ids[retriever].add(retrieval_id)
        if dataset and chunker and chunking_id and retriever in families:
            grouped.setdefault((dataset, chunking_id, retriever), []).append(row)

    baseline_errors = {
        family: sorted(ids)
        for family, ids in baseline_ids.items()
        if len(ids) != 1
    }
    output: list[dict[str, Any]] = []
    for dataset in sorted(all_datasets):
        dataset_rows = {
            key: value for key, value in grouped.items() if key[0] == dataset
        }
        chunking_ids = sorted({key[1] for key in dataset_rows})
        common_query_ids: set[str] | None = None
        query_maps: dict[tuple[str, str], dict[str, float]] = {}
        duplicate_query_groups: list[str] = []
        incomplete_combinations: list[str] = []

        for chunking_id in chunking_ids:
            for retriever in families:
                candidates = dataset_rows.get((dataset, chunking_id, retriever)) or []
                combo_label = f"{chunking_id}/{retriever}"
                if not candidates:
                    incomplete_combinations.append(combo_label)
                    continue
                if len(candidates) != 1:
                    incomplete_combinations.append(f"{combo_label}:duplicate-config-rows")
                    continue
                source = candidates[0]
                observed_retrieval_id = str(source.get("retrieval_configuration_id") or "")
                expected_ids = baseline_ids[retriever]
                if len(expected_ids) != 1 or observed_retrieval_id not in expected_ids:
                    incomplete_combinations.append(f"{combo_label}:baseline-mismatch")
                per_query: dict[str, float] = {}
                seen: set[str] = set()
                for query_row in source.get("query_metrics") or []:
                    query_id = str(query_row.get("query_id") or "")
                    value = _finite_metric(query_row.get(metric))
                    if not query_id or value is None:
                        continue
                    if query_id in seen:
                        duplicate_query_groups.append(combo_label)
                        continue
                    seen.add(query_id)
                    per_query[query_id] = value
                query_maps[(chunking_id, retriever)] = per_query
                query_ids = set(per_query)
                common_query_ids = (
                    query_ids if common_query_ids is None
                    else common_query_ids.intersection(query_ids)
                )

        complete_matrix = (
            bool(chunking_ids)
            and not incomplete_combinations
            and not duplicate_query_groups
            and not baseline_errors
        )
        cohort = common_query_ids or set()
        if not cohort:
            complete_matrix = False
        ordered_cohort = sorted(cohort)
        for chunking_id in chunking_ids:
            family = next(
                (
                    str(row.get("chunker") or "")
                    for row in dataset_rows.get((dataset, chunking_id, "Dense"), [])
                ),
                "",
            )
            scores: dict[str, float | None] = {}
            intervals: dict[str, tuple[float | None, float | None]] = {}
            retrieval_ids: dict[str, str | None] = {}
            for retriever in families:
                candidates = dataset_rows.get((dataset, chunking_id, retriever)) or []
                retrieval_ids[retriever] = (
                    str(candidates[0].get("retrieval_configuration_id") or "")
                    if len(candidates) == 1 else None
                )
                values = query_maps.get((chunking_id, retriever), {})
                metric_values = [values[query_id] for query_id in ordered_cohort if query_id in values]
                scores[retriever] = (
                    sum(metric_values) / len(metric_values)
                    if complete_matrix and cohort and len(metric_values) == len(cohort)
                    else None
                )
                intervals[retriever] = (
                    _bootstrap_mean_ci(
                        metric_values,
                        seed_parts=(
                            dataset, chunking_id, retriever, metric,
                            "fixed-retrieval-panel",
                        ),
                    )
                    if scores[retriever] is not None else (None, None)
                )

            complete = (
                complete_matrix
                and all(scores[retriever] is not None for retriever in families)
            )
            macro_query_metrics = []
            macro_query_scores = []
            if complete:
                for query_id in ordered_cohort:
                    per_query_scores = [
                        query_maps[(chunking_id, retriever)][query_id]
                        for retriever in families
                    ]
                    macro_value = sum(per_query_scores) / len(families)
                    macro_query_metrics.append({
                        "query_id": query_id,
                        "score": macro_value,
                    })
                    macro_query_scores.append(macro_value)
            macro_score = (
                sum(macro_query_scores) / len(macro_query_scores)
                if macro_query_scores else None
            )
            macro_ci = (
                _bootstrap_mean_ci(
                    macro_query_scores,
                    seed_parts=(dataset, chunking_id, metric, "retriever-macro-panel"),
                )
                if complete else (None, None)
            )
            output.append({
                "dataset": dataset,
                "chunker": family or "Non identificato",
                "chunking_configuration_id": chunking_id,
                "metric": metric,
                "dense_score": scores["Dense"],
                "dense_ci_low": intervals["Dense"][0],
                "dense_ci_high": intervals["Dense"][1],
                "bm25_score": scores["BM25"],
                "bm25_ci_low": intervals["BM25"][0],
                "bm25_ci_high": intervals["BM25"][1],
                "hybrid_score": scores["Hybrid"],
                "hybrid_ci_low": intervals["Hybrid"][0],
                "hybrid_ci_high": intervals["Hybrid"][1],
                "macro_score": macro_score,
                "macro_ci_low": macro_ci[0],
                "macro_ci_high": macro_ci[1],
                "retrieval_configuration_ids": retrieval_ids,
                "complete_panel": complete,
                "common_query_count": len(cohort),
                "macro_query_metrics": macro_query_metrics,
                "panel_missing_combinations": ", ".join(sorted(set(incomplete_combinations))),
                "duplicate_query_combinations": ", ".join(sorted(set(duplicate_query_groups))),
                # Stable labels used by the frontend results table.
                "missing_retrievers": ", ".join(sorted(set(incomplete_combinations))),
                "duplicate_retrievers": ", ".join(sorted(set(duplicate_query_groups))),
                "changed_baselines": ", ".join(sorted(set(incomplete_combinations))),
                "baseline_errors": baseline_errors,
                "baseline_configuration_ids": {
                    family_name: next(iter(ids)) if len(ids) == 1 else None
                    for family_name, ids in baseline_ids.items()
                },
                "panel_weighting": {"Dense": 1 / 3, "BM25": 1 / 3, "Hybrid": 1 / 3},
                "ci_confidence": 0.95,
                "bootstrap_method": "percentile bootstrap over common query cohort",
                "bootstrap_replicates": 1000,
            })
    return sorted(
        output,
        key=lambda row: (
            row["dataset"], row["chunker"],
            row["macro_score"] is None,
            -(row["macro_score"] if row["macro_score"] is not None else -1.0),
            row["chunking_configuration_id"],
        ),
    )


def chunking_panel_family_winners(
    rows: Sequence[Mapping[str, Any]],
    metric: str = "recall",
) -> dict[str, dict[str, Any]]:
    """Select a family winner using equal dataset weights and hierarchical CI."""
    scored = chunking_panel_scores(rows, metric)
    all_datasets = {str(row.get("dataset") or "") for row in scored}
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in scored:
        if row.get("complete_panel") and row.get("macro_score") is not None:
            grouped.setdefault(
                (str(row.get("chunker") or ""), str(row.get("chunking_configuration_id") or "")),
                [],
            ).append(row)

    candidates: dict[str, list[dict[str, Any]]] = {}
    for (family, configuration_id), dataset_rows in grouped.items():
        by_dataset = {str(row.get("dataset") or ""): row for row in dataset_rows}
        if set(by_dataset) != all_datasets or not all_datasets:
            continue
        dataset_scores = {
            dataset: float(by_dataset[dataset]["macro_score"])
            for dataset in sorted(all_datasets)
        }
        dataset_query_scores = {
            dataset: [
                float(query["score"])
                for query in by_dataset[dataset].get("macro_query_metrics") or []
                if _finite_metric(query.get("score")) is not None
            ]
            for dataset in sorted(all_datasets)
        }
        macro_ci = _bootstrap_hierarchical_ci(
            dataset_query_scores,
            seed_parts=(family, configuration_id, metric, "equal-dataset-query-bootstrap"),
        )
        candidate = {
            "chunker": family,
            "chunking_configuration_id": configuration_id,
            "metric": metric,
            "macro_score": sum(dataset_scores.values()) / len(dataset_scores),
            "macro_ci_low": macro_ci[0],
            "macro_ci_high": macro_ci[1],
            "dataset_scores": dataset_scores,
            "dataset_count": len(dataset_scores),
            "query_count_by_dataset": {
                dataset: len(values) for dataset, values in dataset_query_scores.items()
            },
            "retrieval_configuration_ids": dict(
                by_dataset[sorted(by_dataset)[0]].get("baseline_configuration_ids") or {}
            ),
            "ci_confidence": 0.95,
            "bootstrap_method": "hierarchical equal-dataset / query percentile bootstrap",
            "bootstrap_replicates": 1000,
        }
        candidates.setdefault(family, []).append(candidate)

    winners: dict[str, dict[str, Any]] = {}
    for family, family_rows in candidates.items():
        winners[family] = max(
            family_rows,
            key=lambda row: (float(row["macro_score"]), str(row["chunking_configuration_id"])),
        )
    return winners


def chunking_panel_pairwise_comparisons(
    rows: Sequence[Mapping[str, Any]],
    metric: str = "recall",
) -> list[dict[str, Any]]:
    """Compare chunker candidates with paired query-level bootstrap deltas.

    Candidate differences are computed per identical query ID, then sampled
    hierarchically: datasets receive equal weight and queries are resampled
    within each dataset. These are exploratory pairwise intervals; no
    multiple-comparison adjustment is applied.
    """
    if metric not in _RETRIEVAL_RANKING_METRICS:
        raise ValueError(
            f"Chunking panel metric must be one of {_RETRIEVAL_RANKING_METRICS}."
        )
    scored = chunking_panel_scores(rows, metric)
    all_datasets = sorted({
        str(row.get("dataset") or "")
        for row in scored
        if row.get("dataset")
    })
    grouped: dict[str, dict[str, dict[str, Mapping[str, Any]]]] = {}
    for row in scored:
        if not row.get("complete_panel") or row.get("macro_score") is None:
            continue
        family = str(row.get("chunker") or "")
        configuration_id = str(row.get("chunking_configuration_id") or "")
        dataset = str(row.get("dataset") or "")
        if family and configuration_id and dataset:
            grouped.setdefault(family, {}).setdefault(configuration_id, {})[dataset] = row

    output: list[dict[str, Any]] = []
    for family, candidates in sorted(grouped.items()):
        complete_candidates = {
            configuration_id: by_dataset
            for configuration_id, by_dataset in candidates.items()
            if set(by_dataset) == set(all_datasets)
        }
        configuration_ids = sorted(complete_candidates)
        for index, candidate_id in enumerate(configuration_ids):
            for reference_id in configuration_ids[index + 1:]:
                paired_by_dataset: dict[str, list[float]] = {}
                query_counts: dict[str, int] = {}
                cohort_mismatch_datasets: list[str] = []
                too_small_datasets: list[str] = []
                for dataset in all_datasets:
                    candidate_queries = {
                        str(query.get("query_id")): float(query["score"])
                        for query in (
                            complete_candidates[candidate_id][dataset].get("macro_query_metrics") or []
                        )
                        if query.get("query_id") and _finite_metric(query.get("score")) is not None
                    }
                    reference_queries = {
                        str(query.get("query_id")): float(query["score"])
                        for query in (
                            complete_candidates[reference_id][dataset].get("macro_query_metrics") or []
                        )
                        if query.get("query_id") and _finite_metric(query.get("score")) is not None
                    }
                    if set(candidate_queries) != set(reference_queries):
                        cohort_mismatch_datasets.append(dataset)
                        continue
                    query_ids = sorted(candidate_queries)
                    query_counts[dataset] = len(query_ids)
                    if len(query_ids) < 2:
                        too_small_datasets.append(dataset)
                        continue
                    paired_by_dataset[dataset] = [
                        candidate_queries[query_id] - reference_queries[query_id]
                        for query_id in query_ids
                    ]

                valid = (
                    bool(all_datasets)
                    and len(paired_by_dataset) == len(all_datasets)
                    and not cohort_mismatch_datasets
                    and not too_small_datasets
                )
                delta = (
                    sum(sum(values) / len(values) for values in paired_by_dataset.values())
                    / len(paired_by_dataset)
                    if valid else None
                )
                interval = (
                    _bootstrap_hierarchical_ci(
                        paired_by_dataset,
                        seed_parts=(
                            family, candidate_id, reference_id, metric,
                            "paired-validation-candidate-delta",
                        ),
                    )
                    if valid else (None, None)
                )
                notes = []
                if cohort_mismatch_datasets:
                    notes.append(
                        "Query cohort differs: " + ", ".join(sorted(cohort_mismatch_datasets))
                    )
                if too_small_datasets:
                    notes.append(
                        "Fewer than two paired queries: " + ", ".join(sorted(too_small_datasets))
                    )
                if valid:
                    notes.append(
                        "Paired hierarchical bootstrap; no multiple-comparison correction."
                    )
                output.append({
                    "chunker": family,
                    "metric": metric,
                    "candidate_configuration_id": candidate_id,
                    "reference_configuration_id": reference_id,
                    "delta_macro_score": delta,
                    "delta_ci_low": interval[0],
                    "delta_ci_high": interval[1],
                    "ci_includes_zero": (
                        interval[0] <= 0 <= interval[1]
                        if interval[0] is not None and interval[1] is not None
                        else None
                    ),
                    "dataset_count": len(paired_by_dataset),
                    "paired_query_count": sum(query_counts.values()),
                    "paired_query_count_by_dataset": query_counts,
                    "comparison_valid": valid,
                    "comparison_note": " ".join(notes) if notes else "No complete shared query cohort.",
                    "bootstrap_method": "paired query bootstrap, equal dataset weights",
                    "bootstrap_replicates": 1000,
                    "multiple_comparison_adjustment": "none",
                })
    return output


def validate_chunking_panel_coverage(
    configuration_plan: Mapping[str, Sequence[str]],
    rows: Sequence[Mapping[str, Any]],
    *,
    panel_chunking_ids: Sequence[str],
    panel_baseline_ids: Mapping[str, str],
) -> dict[str, set[str]]:
    """Require the completed run to cover the full planned fixed panel."""
    expected_chunking = set(map(str, configuration_plan.get("chunking") or []))
    expected_retrieval = set(map(str, configuration_plan.get("retrieval") or []))
    expected_embedding = set(map(str, configuration_plan.get("embedding") or []))
    if not expected_chunking or expected_chunking != set(map(str, panel_chunking_ids)):
        raise ValueError(
            "il manifest non contiene l'intero piano Fixed/Recursive/Sentence/Semantic previsto dal panel fisso"
        )
    if expected_retrieval != set(map(str, panel_baseline_ids.values())):
        raise ValueError("il manifest non contiene esattamente i tre baseline retrieval fissati")
    if len(expected_embedding) != 1:
        raise ValueError("il piano deve contenere esattamente un embedding configuration ID")

    observed_chunking = {
        str(row.get("chunking_configuration_id") or "")
        for row in rows
        if row.get("chunking_configuration_id")
    }
    missing_chunking = sorted(expected_chunking - observed_chunking)
    unexpected_chunking = sorted(observed_chunking - expected_chunking)
    if missing_chunking or unexpected_chunking:
        raise ValueError(
            "risultati incompleti: configurazioni chunking senza retrieval "
            f"{missing_chunking}; configurazioni inattese {unexpected_chunking}"
        )

    observed_retrieval = {
        str(row.get("retrieval_configuration_id") or "")
        for row in rows
        if row.get("retriever") in {"Dense", "BM25", "Hybrid"}
    }
    if observed_retrieval != expected_retrieval:
        raise ValueError(
            "risultati incompleti: non sono presenti tutti e soli i tre baseline retrieval pianificati"
        )

    observed_embedding = {
        str(row.get("embedding_configuration_id"))
        for row in rows
        if row.get("embedding_configuration_id")
        and row.get("retriever") in {"Dense", "Hybrid"}
    }
    if observed_embedding != expected_embedding:
        raise ValueError(
            "le run Dense/Hybrid non usano esattamente l'embedding configuration ID dichiarato nel piano"
        )

    # Every planned chunker must have exactly one metric row for each of the
    # three fixed retrievers. The score routine also verifies one shared
    # evaluable query cohort and rejects duplicate rows/query IDs.
    for chunking_id in sorted(expected_chunking):
        present = {
            str(row.get("retriever"))
            for row in rows
            if str(row.get("chunking_configuration_id") or "") == chunking_id
        }
        missing = {"Dense", "BM25", "Hybrid"} - present
        if missing:
            raise ValueError(
                f"risultati retrieval mancanti per {chunking_id}: {sorted(missing)}"
            )

    return {
        "chunking": expected_chunking,
        "retrieval": expected_retrieval,
        "embedding": expected_embedding,
    }


def chunking_panel_score_figure(rows: Sequence[Mapping[str, Any]], metric: str = "recall"):
    """Plot only complete, fixed-baseline macro scores."""
    import plotly.graph_objects as go

    winners = chunking_panel_family_winners(rows, metric)
    if not winners:
        figure = go.Figure()
        figure.update_layout(
            title="Panel non completo: manca almeno un baseline Dense/BM25/Hybrid",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font={"family": "Inter, sans-serif", "color": "#14223b"},
        )
        return figure
    ordered = sorted(winners.values(), key=lambda row: row["chunker"])
    ci_available = any(
        row.get("macro_ci_low") is not None and row.get("macro_ci_high") is not None
        for row in ordered
    )
    figure = go.Figure(data=go.Bar(
        x=[row["chunker"].title() for row in ordered],
        y=[row["macro_score"] for row in ordered],
        text=[f"{row['macro_score']:.3f}" for row in ordered],
        textposition="outside",
        error_y={
            "type": "data",
            "array": [
                max(0.0, float(row["macro_ci_high"]) - float(row["macro_score"]))
                if row.get("macro_ci_high") is not None else 0.0
                for row in ordered
            ],
            "arrayminus": [
                max(0.0, float(row["macro_score"]) - float(row["macro_ci_low"]))
                if row.get("macro_ci_low") is not None else 0.0
                for row in ordered
            ],
            "visible": ci_available,
        },
        customdata=[
            [
                row["chunking_configuration_id"],
                row["dataset_count"],
                row.get("macro_ci_low"),
                row.get("macro_ci_high"),
            ]
            for row in ordered
        ],
        hovertemplate=(
            "%{x}<br>Macro score: %{y:.3f}<br>"
            "95% CI: [%{customdata[2]:.3f}, %{customdata[3]:.3f}]<br>"
            "Config: %{customdata[0]}<br>Dataset: %{customdata[1]}<extra></extra>"
        ),
    ))
    figure.update_layout(
        title=f"Macro-media Dense / BM25 / Hybrid · {metric.upper()} (95% bootstrap CI)",
        yaxis={"title": metric.upper(), "range": [0, 1]},
        xaxis_title="Famiglia di chunking",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin={"l": 50, "r": 30, "t": 65, "b": 45},
        font={"family": "Inter, sans-serif", "color": "#14223b"},
    )
    return figure


def retrieval_matrix_figure(rows: Sequence[Mapping[str, Any]], metric: str = "recall"):
    """Build a chunker × retriever heatmap from real aggregated retrieval records."""
    import plotly.graph_objects as go

    if not rows:
        figure = go.Figure()
        figure.update_layout(
            title="Nessun artefatto retrieval disponibile per questa run",
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            font={"family": "Inter, sans-serif", "color": "#14223b"},
        )
        return figure
    chunker_labels = sorted({
        f"{row.get('chunker')} · {str(row.get('chunking_configuration_id') or '')[:12]}"
        for row in rows
    })
    retrievers = ["Dense", "BM25", "Hybrid"]
    values: list[list[float | None]] = []
    for chunker_label in chunker_labels:
        chunker_name, _, chunking_id = chunker_label.partition(" · ")
        row_values = []
        for retriever in retrievers:
            candidates = [
                _finite_metric(row.get(metric))
                for row in rows
                if row.get("chunker") == chunker_name
                and str(row.get("chunking_configuration_id") or "").startswith(chunking_id)
                and row.get("retriever") == retriever
            ]
            available = [value for value in candidates if value is not None]
            row_values.append(max(available) if available else None)
        values.append(row_values)
    figure = go.Figure(data=go.Heatmap(
        z=values,
        x=retrievers,
        y=chunker_labels,
        zmin=0,
        zmax=1,
        colorscale="Blues",
        colorbar={"title": metric.upper()},
        hovertemplate="%{y}<br>%{x}: %{z:.3f}<extra></extra>",
        connectgaps=False,
    ))
    figure.update_layout(
        title=f"Chunker × retriever · {metric.upper()} disponibile",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin={"l": 190, "r": 30, "t": 55, "b": 45},
        font={"family": "Inter, sans-serif", "color": "#14223b"},
        xaxis_title="Famiglia di retrieval",
        yaxis_title="Configurazione di chunking",
    )
    return figure

