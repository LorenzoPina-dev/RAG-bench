"""Server FastAPI + frontend statico per il workspace RAGBench.

Espone i dati reali persistiti in ``results/experiments`` (manifest, lineage,
metriche Parquet, artefatti) tramite API JSON e serve la SPA in ``frontend/``.

Uso::

    uv sync --extra frontend
    uv run python frontend/server.py \
        --results-dir results/experiments --config-dir configs --port 8070
"""
from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

FRONTEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = FRONTEND_DIR.parent

PHASE_CARDS: tuple[tuple[str, str], ...] = (
    ("dataset", "Dataset"),
    ("chunking", "Chunking"),
    ("embedding", "Embedding"),
    ("query_processing", "Query Processing"),
    ("retrieval", "Retrieval"),
    ("reranking", "Reranking"),
    ("prompting", "Generation"),
)

PHASE_LABELS = {
    "chunking": "Chunking",
    "embedding": "Embedding",
    "query_processing": "Query Processing",
    "retrieval": "Retrieval",
    "reranking": "Reranking",
    "prompting": "Generation",
    "dataset": "Dataset",
}

PHASE_PRIMARY_LABELS = {
    "chunking": "Copertura gold",
    "embedding": "Invalid vector rate",
    "query_processing": "Transform success rate",
    "retrieval": "Sentence nDCG (strict)",
    "reranking": "Sentence nDCG (strict)",
    "prompting": "Answer token F1",
}

SPLIT_ROLE_LABELS = {
    "exploration": "Train",
    "comparison": "Validation",
    "confirmation": "Test",
}

METRIC_REGISTRY = [
    {
        "group": "Retrieval",
        "items": "Precision@K, Recall@K, F1@K, Hit Rate@K, MRR@K, MAP@K, nDCG@K",
    },
    {
        "group": "Evidence",
        "items": "Evidence Recall, Evidence Precision, token-IoU",
    },
    {
        "group": "Risposta",
        "items": "Answer F1 / EM, correctness, relevancy, faithfulness, citation correctness",
    },
]

STATUS_LABELS = {
    "completed": "Pronto",
    "running": "In corso",
    "failed": "Errore",
    "skipped": "Saltato",
    "pending": "In attesa",
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _safe_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _configuration_label(row: Mapping[str, Any]) -> str:
    parameters = row.get("configuration") or {}
    settings = " · ".join(
        f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str)}"
        for key, value in parameters.items()
    )
    strategy = str(row.get("strategy") or "")
    label = f"{strategy} · {settings}" if settings else strategy
    if not row.get("runnable", True):
        label += f" · esclusa: {row.get('reason')}"
    return label


def _failure_reason(node: Mapping[str, Any]) -> str | None:
    reason = node.get("skip_reason")
    if reason:
        return str(reason)
    for event in reversed(list(node.get("events") or [])):
        if isinstance(event, Mapping) and event.get("failure_reason"):
            return str(event["failure_reason"])
    return None


def _node_timestamp(node: Mapping[str, Any]) -> str:
    stamps = node.get("timestamps") or {}
    return str(stamps.get("completed_at") or stamps.get("updated_at") or stamps.get("started_at") or "")


def _short_time(timestamp: str) -> str:
    if not timestamp:
        return ""
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        return parsed.strftime("%H:%M")
    except ValueError:
        return timestamp[11:16] if len(timestamp) >= 16 else timestamp


def _experiment_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    dirs = [
        entry for entry in root.iterdir()
        if entry.is_dir() and "__" not in entry.name and (entry / "metadata.json").exists()
    ]
    dirs.sort(key=lambda entry: entry.name, reverse=True)
    return dirs


def _experiment_summary(
    root: Path, experiment_id: str, *, include_progress: bool = False
) -> dict[str, Any] | None:
    base = root / experiment_id
    metadata = _safe_json(base / "metadata.json")
    if not metadata:
        return None
    rows: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    stores = 0
    percent = 100.0 if metadata.get("status") == "completed" else 0.0
    if include_progress:
        from ragbench.experiments import runtime as ds

        snapshot = ds.progress_snapshot(root, experiment_id)
        rows = snapshot.get("rows") or []
        nodes = snapshot.get("nodes") or []
        task_shards = snapshot.get("task_shards") or []
        stores = snapshot.get("stores", 0)
        completed = sum(int(row.get("completed") or 0) for row in rows)
        total = sum(int(row.get("total") or 0) for row in rows)
        percent = round(100 * completed / total, 1) if total else percent
    return {
        "experiment_id": str(metadata.get("experiment_id") or experiment_id),
        "status": str(metadata.get("status") or "unknown"),
        "subset": metadata.get("subset") or metadata.get("dataset_id") or "",
        "split_role": metadata.get("split_role") or "",
        "split": metadata.get("split") or "",
        "seed": metadata.get("seed"),
        "created_at": metadata.get("created_at"),
        "completed_at": metadata.get("completed_at"),
        "stores": stores,
        "nodes": len(nodes),
        "percent": percent,
        "progress_rows": rows,
        "task_shards": task_shards if include_progress else [],
        "metadata": metadata,
    }


def _dedupe_retrieval_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        key = (
            row.get("chunker"),
            row.get("retriever"),
            row.get("chunking_configuration_id"),
            row.get("retrieval_configuration_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _phase_status(nodes: list[Mapping[str, Any]]) -> str:
    statuses = [str(node.get("status") or "pending") for node in nodes]
    if not statuses:
        return "pending"
    if "running" in statuses:
        return "running"
    if all(status == "completed" for status in statuses):
        return "completed"
    if "completed" in statuses:
        return "running"
    if "failed" in statuses:
        return "failed"
    if all(status == "skipped" for status in statuses):
        return "skipped"
    return "pending"


_FLOW_PHASE_ORDER = (
    "chunking",
    "embedding",
    "query_processing",
    "retrieval",
    "reranking",
    "prompting",
)
_FLOW_TECHNIQUE_PHASES = (
    "chunking",
    "query_processing",
    "retrieval",
    "reranking",
    "prompting",
)


def _flow_technique(value: Any) -> str:
    token = str(value or "").strip().lower().replace("_", "-")
    token = "-".join(part for part in token.split("-") if part)
    return {
        "rewriting": "rewrite",
        "baseline": "none",
        "zero-shot": "zero-shot",
    }.get(token, token or "none")


def _flow_sequence_catalog(nodes: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build only real ancestor paths; never combine unrelated phase configurations."""
    by_id = {
        str(node.get("node_id")): dict(node)
        for node in nodes
        if node.get("node_id")
    }
    endpoints = [
        node for node in by_id.values()
        if str(node.get("phase") or "") in {"prompting", "reranking", "retrieval", "chunking"}
        and node.get("metrics_artifact_id")
    ]
    if endpoints:
        furthest_phase = max(
            (str(node.get("phase")) for node in endpoints),
            key=lambda phase: _FLOW_PHASE_ORDER.index(phase),
        )
        endpoints = [
            node for node in endpoints if str(node.get("phase")) == furthest_phase
        ]
    endpoints.sort(
        key=lambda node: (
            _FLOW_PHASE_ORDER.index(str(node.get("phase")))
            if node.get("phase") in _FLOW_PHASE_ORDER else -1,
            str((node.get("timestamps") or {}).get("completed_at") or ""),
            str(node.get("node_id") or ""),
        ),
        reverse=True,
    )
    sequences = []
    seen_paths: set[tuple[tuple[str, str], ...]] = set()
    for endpoint in endpoints:
        selected: dict[str, dict[str, Any]] = {}
        pending = [str(endpoint["node_id"])]
        visited: set[str] = set()
        # Breadth-first traversal gives the nearest valid ancestor for each phase.
        while pending:
            node_id = pending.pop(0)
            if not node_id or node_id in visited:
                continue
            visited.add(node_id)
            node = by_id.get(node_id)
            if node is None:
                continue
            phase = str(node.get("phase") or "")
            if phase in _FLOW_PHASE_ORDER and phase not in selected:
                selected[phase] = node
            pending.extend(
                str(parent_id)
                for parent_id in (node.get("parent_node_ids") or [])
                if parent_id
            )
        if "chunking" not in selected:
            continue
        path_key = tuple(
            (phase, str(selected[phase].get("node_id") or ""))
            for phase in _FLOW_PHASE_ORDER if phase in selected
        )
        if path_key in seen_paths:
            continue
        seen_paths.add(path_key)

        techniques = {
            phase: _flow_technique(selected[phase].get("strategy"))
            for phase in _FLOW_TECHNIQUE_PHASES
            if phase in selected
        }
        label_parts = [
            techniques.get("chunking", "unknown"),
            techniques.get("query_processing", "none"),
            techniques.get("retrieval", "none"),
            techniques.get("reranking", "none"),
            techniques.get("prompting", "no-generation"),
        ]
        end_phase = str(endpoint.get("phase") or "")
        sequences.append({
            "id": str(endpoint["node_id"]),
            "label": "-".join(label_parts),
            "node_ids": {
                phase: str(selected[phase]["node_id"])
                for phase in _FLOW_PHASE_ORDER if phase in selected
            },
            # Expose immutable configuration identity separately from the
            # human-readable technique. The UI can then select exact persisted
            # variants (e.g. fixed/64 vs fixed/128) without inventing a run.
            "configuration_ids": {
                phase: str(selected[phase].get("configuration_id") or "")
                for phase in _FLOW_PHASE_ORDER if phase in selected
            },
            "configurations": {
                phase: dict(selected[phase].get("configuration") or {})
                for phase in _FLOW_PHASE_ORDER if phase in selected
            },
            "strategies": {
                phase: str(selected[phase].get("strategy") or "")
                for phase in _FLOW_PHASE_ORDER if phase in selected
            },
            "techniques": techniques,
            "end_phase": end_phase,
            "complete": end_phase == "prompting" and all(
                phase in selected
                for phase in ("chunking", "retrieval", "reranking", "prompting")
            ),
            "status": str(endpoint.get("status") or "pending"),
            "branch": str(endpoint.get("branch") or "root"),
        })
    sequences.sort(
        key=lambda item: (
            item["complete"],
            item["status"] == "completed",
            item["label"],
            item["id"],
        ),
        reverse=True,
    )
    return sequences


def _flow_records(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [dict(value)]
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    return []


def _flow_chunk_identifier(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("chunk_id") or value.get("node_id") or "")
    return str(value or "")


def _flow_cosine_similarity(left: Any, right: Any) -> float | None:
    try:
        a = [float(value) for value in left]
        b = [float(value) for value in right]
        if not a or len(a) != len(b):
            return None
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        if not norm_a or not norm_b:
            return None
        value = dot / (norm_a * norm_b)
        return max(-1.0, min(1.0, value))
    except (TypeError, ValueError):
        return None



# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------

def create_app(
    results_dir: str | Path | None = None,
    config_dir: str | Path | None = None,
) -> FastAPI:
    from ragbench.core.configuration import (
        PHASES,
        generate_phase_configs,
        load_benchmark_config,
        preflight,
    )

    root = Path(results_dir or REPO_ROOT / "results" / "experiments").resolve()
    cfg_dir = Path(config_dir or REPO_ROOT / "configs").resolve()
    config = load_benchmark_config(cfg_dir)
    settings = config.settings

    app = FastAPI(title="RAGBench Frontend API", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.results_dir = root
    app.state.config_dir = cfg_dir

    def require_experiment(experiment_id: str | None) -> str:
        if not experiment_id:
            experiments = _experiment_dirs(root)
            if not experiments:
                raise HTTPException(status_code=404, detail="Nessun esperimento persistito in results/experiments.")
            return experiments[0].name
        if not (root / experiment_id / "metadata.json").exists():
            raise HTTPException(status_code=404, detail=f"Esperimento non trovato: {experiment_id}")
        return experiment_id

    # ------------------------------ context ------------------------------
    @app.get("/api/context")
    def api_context() -> dict[str, Any]:
        import ragbench

        try:
            from importlib.metadata import version as package_version

            app_version = package_version("ragbench")
        except Exception:
            app_version = getattr(ragbench, "__version__", "0.0.0")

        experiments = []
        for path in _experiment_dirs(root):
            summary = _experiment_summary(root, path.name, include_progress=True)
            if not summary:
                continue
            experiments.append({
                key: summary[key]
                for key in (
                    "experiment_id", "status", "subset", "split_role", "split",
                    "seed", "created_at", "completed_at", "stores", "nodes", "percent",
                )
            })
        configured_subsets = list(getattr(settings, "subsets", ()) or ())
        return _jsonable({
            "project": "Atlas Research",
            "app": "RAGBench",
            "version": app_version,
            "results_dir": str(root),
            "config_dir": str(cfg_dir),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "selected_experiment": experiments[0]["experiment_id"] if experiments else None,
            "experiments": experiments,
            "dataset": {
                "id": getattr(settings, "dataset_id", ""),
                "revision": getattr(settings, "revision", ""),
                "subsets": configured_subsets,
                "split_roles": {
                    key: SPLIT_ROLE_LABELS.get(key, str(value))
                    for key, value in (getattr(settings, "split_roles", {}) or {}).items()
                },
                "seed": getattr(settings, "seed", None),
                "embedding_model": getattr(settings, "embedding_model", ""),
                "llm": getattr(settings, "llm", ""),
            },
        })

    # -------------------------- dataset analysis -------------------------
    @app.get("/api/dataset-analysis")
    def api_dataset_analysis(
        experiment: str | None = Query(default=None),
        subset: str | None = Query(default=None),
        role: str | None = Query(default=None),
    ) -> dict[str, Any]:
        from ragbench.datasets.snapshot import load_dataset_snapshot

        experiment_id = require_experiment(experiment)
        snapshot = load_dataset_snapshot(root, experiment_id)
        if snapshot is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Questa run non contiene uno snapshot del dataset. "
                    "Le run precedenti a questa versione devono essere rieseguite "
                    "per rendere la UI indipendente da Hugging Face."
                ),
            )
        identity = snapshot["identity"]
        selected_subset = str(identity.get("subset") or "")
        selected_role = str(identity.get("split_role") or "")
        if subset and subset != selected_subset:
            raise HTTPException(status_code=409, detail="Il dataset selezionato non coincide con lo snapshot della run.")
        if role and role != selected_role:
            raise HTTPException(status_code=409, detail="La partizione selezionata non coincide con lo snapshot della run.")
        profile = dict(snapshot["profile"])
        task_rows = list(profile.get("tasks") or [])
        profile["tasks_total"] = len(task_rows)
        profile["tasks_truncated"] = len(task_rows) > 200
        profile["tasks"] = task_rows[:200]
        split = str(identity.get("split") or "")
        return _jsonable({
            "experiment_id": experiment_id,
            "profile": profile,
            "subset": selected_subset,
            "role": selected_role,
            "split": split,
            "sample_limit": int(identity.get("sample_limit") or 0),
            "sample_count": int(snapshot["manifest"].get("sample_count") or 0),
            "seed": int(identity.get("seed") or 0),
            "split_options": [{
                "value": selected_role,
                "label": SPLIT_ROLE_LABELS.get(selected_role, selected_role),
                "split": split,
            }],
            "subsets": [selected_subset],
        })


    @app.get("/api/dataset-task")
    def api_dataset_task(
        task_id: str = Query(min_length=1, max_length=256),
        experiment: str | None = Query(default=None),
    ) -> dict[str, Any]:
        from ragbench.datasets.snapshot import load_dataset_snapshot, load_dataset_task

        experiment_id = require_experiment(experiment)
        snapshot = load_dataset_snapshot(root, experiment_id, include_profile=False)
        if snapshot is None:
            raise HTTPException(
                status_code=409,
                detail="Dettaglio task non disponibile: la run non contiene uno snapshot del dataset.",
            )
        task = load_dataset_task(snapshot, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"Task non presente nello snapshot della run: {task_id}")
        identity = snapshot["identity"]
        return _jsonable({
            **(task.get("task_detail") or {}),
            "subset": identity.get("subset"),
            "role": identity.get("split_role"),
            "split": identity.get("split"),
            "experiment_id": experiment_id,
        })


    # ------------------------------ overview -----------------------------
    @app.get("/api/overview")
    def api_overview(experiment: str | None = Query(default=None)) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds
        from ragbench.experiments.live_analytics import build_live_analytics

        experiment_id = require_experiment(experiment)
        summary = _experiment_summary(root, experiment_id) or {}
        snapshot = ds.progress_snapshot(root, experiment_id)
        nodes = list(snapshot.get("nodes") or [])
        stores = ds._stores(root, experiment_id)

        by_phase: dict[str, list[Mapping[str, Any]]] = {}
        for node in nodes:
            by_phase.setdefault(str(node.get("phase") or ""), []).append(node)

        task_shards_by_phase: dict[str, list[Mapping[str, Any]]] = {}
        for shard_row in snapshot.get("task_shards") or []:
            task_shards_by_phase.setdefault(
                str(shard_row.get("phase") or ""), []
            ).append(shard_row)

        cards = []
        for index, (phase, label) in enumerate(PHASE_CARDS, start=1):
            if phase == "dataset":
                status = "completed" if nodes else "pending"
            else:
                status = _phase_status(by_phase.get(phase, []))
                shard_rows = task_shards_by_phase.get(phase, [])
                shard_statuses = {
                    str(item.get("status") or "pending") for item in shard_rows
                }
                # A partially failed branch should not hide still-running
                # alternatives; once all branches settle, surface the failure.
                if "running" in shard_statuses:
                    status = "running"
                elif "failed" in shard_statuses:
                    status = "failed"
                elif shard_rows and shard_statuses == {"completed"}:
                    status = "completed"
            cards.append({
                "index": f"{index:02d}",
                "phase": phase,
                "label": label,
                "status": status,
                "status_label": STATUS_LABELS.get(status, status),
            })

        counts = {
            status: sum(1 for node in nodes if str(node.get("status") or "pending") == status)
            for status in ("completed", "running", "failed", "skipped", "pending")
        }
        total_nodes = len(nodes) or 1
        completed_nodes = counts["completed"]

        analytics_error = None
        try:
            analytics = build_live_analytics(root, experiment_id, stores)
        except Exception as exc:
            analytics = {"phases": [], "chunking": []}
            analytics_error = f"{type(exc).__name__}: {exc}"

        phase_rows = analytics.get("phases") or []
        chunking_rows = analytics.get("chunking") or []

        kpis: list[dict[str, Any]] = []
        for row in phase_rows:
            value = row.get("primary_metric")
            if value is None:
                continue
            kpis.append({
                "label": f"{PHASE_LABELS.get(str(row.get('phase')), str(row.get('phase')))} · {row.get('primary_metric_label') or ''}",
                "value": round(float(value), 4),
                "foot": str(row.get("configuration_id") or ""),
                "tone": "positive",
            })
        if len(kpis) < 4 and chunking_rows:
            row = chunking_rows[0]
            for label, key in (
                ("Chunking · Gold span coverage", "mean_gold_span_coverage"),
                ("Chunking · Gold span integrity", "mean_gold_span_integrity"),
                ("Chunking · Boundary break rate", "mean_gold_boundary_break_rate"),
            ):
                value = row.get(key)
                if value is not None and len(kpis) < 4:
                    kpis.append({
                        "label": label,
                        "value": round(float(value), 4),
                        "foot": str(row.get("configuration_id") or ""),
                        "tone": "neutral",
                    })
        fallback_kpis = [
            {
                "label": "Configurazioni completate",
                "value": f"{completed_nodes}/{len(nodes)}",
                "foot": f"{round(100 * completed_nodes / total_nodes, 1)}% dei nodi DAG",
                "tone": "positive" if completed_nodes else "neutral",
            },
            {
                "label": "Errori registrati",
                "value": counts["failed"],
                "foot": "Nodi con stato failed",
                "tone": "danger" if counts["failed"] else "neutral",
            },
            {
                "label": "Fasi eseguibili",
                "value": sum(1 for card in cards if card["status"] == "completed"),
                "foot": "Fasi operative del flusso",
                "tone": "neutral",
            },
            {
                "label": "Store / branch",
                "value": snapshot.get("stores", 0),
                "foot": "Directory persistite dell'esperimento",
                "tone": "neutral",
            },
        ]
        for fallback in fallback_kpis:
            if len(kpis) >= 4:
                break
            kpis.append(fallback)
        kpis = kpis[:4]

        enriched = []
        for node in nodes:
            enriched.append({
                **node,
                "failure_reason": _failure_reason(node),
                "timestamp": _node_timestamp(node),
                "time": _short_time(_node_timestamp(node)),
            })
        enriched.sort(key=lambda node: node["timestamp"], reverse=True)

        recent = [
            {
                "node_id": node.get("node_id"),
                "phase": node.get("phase"),
                "phase_label": PHASE_LABELS.get(str(node.get("phase")), str(node.get("phase"))),
                "configuration_id": node.get("configuration_id"),
                "label": _configuration_label({"strategy": "", "configuration": node.get("configuration") or {}}),
                "status": node.get("status"),
                "status_label": STATUS_LABELS.get(str(node.get("status")), str(node.get("status"))),
                "branch": node.get("branch") or "root",
                "experiment": node.get("experiment") or experiment_id,
                "time": node.get("time"),
                "timestamp": node.get("timestamp"),
            }
            for node in enriched[:8]
        ]
        diagnostics = [
            {
                "node_id": node.get("node_id"),
                "phase": node.get("phase"),
                "phase_label": PHASE_LABELS.get(str(node.get("phase")), str(node.get("phase"))),
                "configuration_id": node.get("configuration_id"),
                "status": node.get("status"),
                "status_label": STATUS_LABELS.get(str(node.get("status")), str(node.get("status"))),
                "reason": node.get("failure_reason"),
                "time": node.get("time"),
                "timestamp": node.get("timestamp"),
            }
            for node in enriched
            if node.get("status") in {"failed", "skipped"}
        ]

        metadata = snapshot.get("metadata") or {}
        total_configs = len(nodes)
        return _jsonable({
            "experiment_id": experiment_id,
            "metadata": {
                "status": metadata.get("status", summary.get("status")),
                "subset": metadata.get("subset") or summary.get("subset") or "",
                "split_role": metadata.get("split_role") or summary.get("split_role") or "",
                "split_label": SPLIT_ROLE_LABELS.get(
                    str(metadata.get("split_role") or summary.get("split_role") or ""), ""
                ),
                "seed": metadata.get("seed") if metadata.get("seed") is not None else summary.get("seed"),
                "created_at": metadata.get("created_at") or summary.get("created_at"),
                "stores": snapshot.get("stores", 0),
                "task_shards": snapshot.get("task_shards") or [],
            },
            "banner": {
                "title": f"Benchmark {metadata.get('subset') or summary.get('subset') or 'rag'} · {experiment_id.rsplit('_', 1)[-1]}",
                "experiment_short": experiment_id.rsplit("_", 1)[-1],
                "status": str(metadata.get("status") or summary.get("status") or "unknown"),
                "percent": round(100 * completed_nodes / total_nodes, 1) if nodes else 0.0,
                "counts": counts,
                "total": total_configs,
                "detail": (
                    f"{completed_nodes} di {total_configs} nodi configurazione · "
                    f"{counts['running']} in corso · {counts['failed']} errori · "
                    f"{sum(int(item.get('completed') or 0) for item in (snapshot.get('task_shards') or []))}/"
                    f"{sum(int(item.get('total') or 0) for item in (snapshot.get('task_shards') or []))} "
                    f"task-shard completati · "
                    f"{sum(int(item.get('failed') or 0) for item in (snapshot.get('task_shards') or []))} falliti"
                ),
            },
            "kpis": kpis,
            "pipeline_cards": cards,
            "recent_activity": recent,
            "diagnostics": diagnostics,
            "live_results": {
                "chunking": chunking_rows,
                "phases": phase_rows,
                "embedding_chunker_coverage": analytics.get(
                    "embedding_chunker_coverage"
                ) or {"expected": 0, "embedded": 0, "missing": [], "chunkers": []},
                "branch_failures": analytics.get("branch_failures") or [],
                "task_shards": snapshot.get("task_shards") or [],
                "analytics_error": analytics_error,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        })

    # ------------------------------- studio ------------------------------
    @app.get("/api/studio")
    def api_studio() -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        phases = list(PHASES)
        rows_by_phase = {
            phase: generate_phase_configs(config, phase) for phase in phases
        }
        rows_payload = {}
        for phase, rows in rows_by_phase.items():
            # The Studio starts with exactly one editable configuration per
            # technique. The full YAML grid remains untouched for CLI studies.
            defaults_by_strategy: dict[str, dict[str, Any]] = {}
            for row in rows:
                strategy = str(row.get("strategy") or "")
                if not strategy:
                    continue
                previous = defaults_by_strategy.get(strategy)
                if previous is None or (
                    not previous.get("runnable") and row.get("runnable")
                ):
                    values = dict(row.get("configuration") or {})
                    technique_grid = dict((config.grids.get(phase) or {}).get(strategy) or {})

                    if phase == "chunking":
                        # Token-based chunkers start from 64 tokens; preserve the
                        # configured overlap ratio when translating to token overlap.
                        if "chunk_size" in values:
                            old_size = int(values.get("chunk_size") or 64)
                            ratio = technique_grid.get("overlap_ratio")
                            if ratio is None:
                                variants = technique_grid.get("variants") or []
                                if variants and isinstance(variants[0], Mapping):
                                    ratio = variants[0].get("overlap_ratio")
                            if ratio is None and old_size > 0 and "chunk_overlap" in values:
                                ratio = float(values["chunk_overlap"]) / old_size
                            values["chunk_size"] = 64
                            if "chunk_overlap" in values and ratio is not None:
                                values["chunk_overlap"] = int(round(64 * float(ratio)))
                        if "max_chunk_size" in values:
                            values["max_chunk_size"] = 64
                        if "chunk_sizes" in values:
                            values["chunk_sizes"] = [64 for _ in values["chunk_sizes"]]

                    elif phase == "retrieval":
                        if "top_k" in values:
                            values["top_k"] = 5
                        if "candidate_k" in values:
                            values["candidate_k"] = 20

                    elif phase == "reranking":
                        if "final_k" in values:
                            values["final_k"] = 5
                        if strategy != "none":
                            values["candidate_k"] = 20

                    default_row = {
                        "configuration_id": row["configuration_id"],
                        "strategy": strategy,
                        "configuration": values,
                        "runnable": bool(row.get("runnable", True)),
                        "reason": row.get("reason"),
                    }
                    default_row["label"] = _configuration_label({
                        **row, "configuration": values
                    })
                    defaults_by_strategy[strategy] = default_row

            rows_payload[phase] = list(defaults_by_strategy.values())
        baselines = ds.chunking_panel_baselines(config)
        return _jsonable({
            "settings": asdict(settings) if is_dataclass(settings) else dict(vars(settings)),
            "phases": phases,
            "phase_labels": PHASE_LABELS,
            "split_roles": [
                {"value": key, "label": SPLIT_ROLE_LABELS.get(key, value)}
                for key, value in (getattr(settings, "split_roles", {}) or {}).items()
            ],
            "metrics_by_phase": PHASE_PRIMARY_LABELS,
            "rows_by_phase": rows_payload,
            "panel_baselines": baselines,
            "embedding_rows": rows_payload.get("embedding", []),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        })

    # ----------------------------- validation ----------------------------
    @app.get("/api/validation")
    def api_validation(
        experiment: str | None = Query(default=None),
        metric: str = Query(default="recall"),
    ) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        experiment_id = require_experiment(experiment)
        rows = _dedupe_retrieval_rows(ds.retrieval_interaction_rows(root, experiment_id))
        metric = metric if metric in ds._RETRIEVAL_RANKING_METRICS else "recall"
        try:
            panel_scores = ds.chunking_panel_scores(rows, metric)
        except Exception:
            panel_scores = []
        try:
            pairwise = ds.chunking_panel_pairwise_comparisons(rows, metric)
        except Exception:
            pairwise = []
        selected: dict[str, list[str]] = {}
        snapshot = None
        try:
            from ragbench.experiments.protocol import load_validation_selection

            snapshot = load_validation_selection(root, experiment_id)
            selected = {
                str(phase): [str(item) for item in ids]
                for phase, ids in (snapshot.get("selected_configurations") or {}).items()
            }
        except Exception:
            selected = {}
        selected_ids = sorted({item for ids in selected.values() for item in ids})
        return _jsonable({
            "experiment_id": experiment_id,
            "metric": metric,
            "rows": rows,
            "panel_scores": panel_scores,
            "pairwise": pairwise,
            "selected_configurations": selected,
            "selected_ids": selected_ids,
            "snapshot": snapshot,
            "has_data": bool(rows),
        })

    # ----------------------------- test results --------------------------
    @app.get("/api/test-results")
    def api_test_results() -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        runs = ds.confirmation_run_rows(root)
        comparisons = ds.validation_confirmation_comparison_rows(root)
        return _jsonable({
            "runs": runs,
            "comparisons": comparisons,
            "n_runs": len(runs),
            "n_frozen": sum(1 for run in runs if run.get("selection_id") and run.get("validation_experiment_id")),
            "n_artifacts": sum(int(run.get("artifact_count") or 0) for run in runs),
        })

    # ---------------------------- lineage / dag --------------------------
    @app.get("/api/lineage")
    def api_lineage(experiment: str | None = Query(default=None)) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        experiment_id = require_experiment(experiment)
        snapshot = ds.progress_snapshot(root, experiment_id)
        nodes = []
        for node in snapshot.get("nodes") or []:
            node = dict(node)
            stamps = node.get("timestamps") or {}
            status = str(node.get("status") or "pending")
            nodes.append({
                "node_id": node.get("node_id"),
                "experiment": node.get("experiment") or experiment_id,
                "branch": node.get("branch") or "root",
                "phase": node.get("phase"),
                "phase_label": PHASE_LABELS.get(str(node.get("phase")), str(node.get("phase"))),
                "configuration_id": node.get("configuration_id"),
                "configuration": node.get("configuration") or {},
                "label": _configuration_label({"strategy": "", "configuration": node.get("configuration") or {}}),
                "status": status,
                "status_label": STATUS_LABELS.get(status, status),
                "skip_reason": _failure_reason(node),
                "parent_node_ids": list(node.get("parent_node_ids") or []),
                "input_artifact_ids": list(node.get("input_artifact_ids") or []),
                "output_artifact_ids": list(node.get("output_artifact_ids") or []),
                "metrics_artifact_id": node.get("metrics_artifact_id"),
                "started_at": stamps.get("started_at"),
                "completed_at": stamps.get("completed_at"),
                "events": node.get("events") or [],
            })
        return _jsonable({
            "experiment_id": experiment_id,
            "nodes": nodes,
            "has_data": bool(nodes),
        })

    # ------------------------------ explorer -----------------------------
    @app.get("/api/explorer")
    def api_explorer(
        experiment: str | None = Query(default=None),
        node_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        experiment_id = require_experiment(experiment)
        snapshot = ds.progress_snapshot(root, experiment_id)
        raw_nodes = list(snapshot.get("nodes") or [])
        nodes = [
            {
                "node_id": node.get("node_id"),
                "phase": node.get("phase"),
                "phase_label": PHASE_LABELS.get(str(node.get("phase")), str(node.get("phase"))),
                "configuration_id": node.get("configuration_id"),
                "configuration": node.get("configuration") or {},
                "label": _configuration_label({"strategy": "", "configuration": node.get("configuration") or {}}),
                "status": node.get("status"),
                "status_label": STATUS_LABELS.get(str(node.get("status")), str(node.get("status"))),
                "failure_reason": _failure_reason(node),
                "has_metrics": bool(node.get("metrics_artifact_id")),
            }
            for node in raw_nodes
        ]
        selected_node_id = node_id
        if not selected_node_id and nodes:
            preferred = next(
                (node for node in nodes if node["has_metrics"] and node["status"] == "completed"),
                next((node for node in nodes if node["has_metrics"]), nodes[0]),
            )
            selected_node_id = str(preferred["node_id"])
        selected_node = next((node for node in raw_nodes if str(node.get("node_id")) == str(selected_node_id)), None)
        tasks: list[dict[str, Any]] = []
        if selected_node is not None:
            try:
                raw_tasks = ds.load_node_task_records(root, experiment_id, str(selected_node_id))
            except Exception:
                raw_tasks = []
            for task in raw_tasks[:60]:
                record = task.get("_record") or {}
                metrics_raw = task.get("metrics")
                if isinstance(metrics_raw, str):
                    try:
                        metrics = json.loads(metrics_raw)
                    except ValueError:
                        metrics = metrics_raw
                else:
                    metrics = metrics_raw or {}
                tasks.append({
                    "task_id": task.get("task_id"),
                    "status": task.get("status"),
                    "execution_time_s": task.get("execution_time_s"),
                    "metrics": metrics,
                    "record": record,
                })
        node_detail = None
        if selected_node is not None:
            node_detail = {
                "node_id": selected_node.get("node_id"),
                "phase": selected_node.get("phase"),
                "phase_label": PHASE_LABELS.get(str(selected_node.get("phase")), str(selected_node.get("phase"))),
                "configuration_id": selected_node.get("configuration_id"),
                "configuration": selected_node.get("configuration") or {},
                "status": selected_node.get("status"),
                "failure_reason": _failure_reason(selected_node),
                "parent_node_ids": list(selected_node.get("parent_node_ids") or []),
                "input_artifact_ids": list(selected_node.get("input_artifact_ids") or []),
                "output_artifact_ids": list(selected_node.get("output_artifact_ids") or []),
                "metrics_artifact_id": selected_node.get("metrics_artifact_id"),
                "events": selected_node.get("events") or [],
            }
        return _jsonable({
            "experiment_id": experiment_id,
            "nodes": nodes,
            "selected_node_id": selected_node_id,
            "node_detail": node_detail,
            "tasks": tasks,
            "has_data": bool(nodes),
        })


    # -------------------------- end-to-end flow --------------------------
    @app.get("/api/flow")
    def api_flow(
        experiment: str | None = Query(default=None),
        sequence_id: str | None = Query(default=None),
        task_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Read one persisted question through one real lineage path."""
        from ragbench.experiments import runtime as ds
        from ragbench.datasets.snapshot import load_dataset_snapshot, load_dataset_task

        experiment_id = require_experiment(experiment)
        snapshot = ds.progress_snapshot(root, experiment_id)
        raw_nodes = list(snapshot.get("nodes") or [])
        node_by_id = {
            str(node.get("node_id")): dict(node)
            for node in raw_nodes if node.get("node_id")
        }
        sequences = _flow_sequence_catalog(raw_nodes)
        if not sequences:
            return _jsonable({
                "experiment_id": experiment_id,
                "sequences": [],
                "tasks": [],
                "selected_sequence_id": None,
                "selected_task_id": None,
                "available": False,
                "message": "Nessuna sequenza con artefatti di fase persistiti.",
            })

        selected_sequence = next(
            (item for item in sequences if item["id"] == sequence_id),
            sequences[0],
        )
        if sequence_id and selected_sequence["id"] != sequence_id:
            raise HTTPException(status_code=404, detail="Sequenza non trovata nell'esperimento.")

        dataset_snapshot = load_dataset_snapshot(root, experiment_id, include_profile=False)
        if dataset_snapshot is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Questa run non contiene lo snapshot degli input del dataset. "
                    "Riesegui il benchmark con la versione aggiornata per usare il Flusso "
                    "senza ricaricare Hugging Face."
                ),
            )
        root_metadata = snapshot.get("metadata") or {}
        dataset_tasks = {
            str(item.get("task_id") or ""): item
            for item in (dataset_snapshot.get("tasks") or [])
            if isinstance(item, Mapping) and item.get("task_id")
        }
        chunk_node_id = str(selected_sequence["node_ids"].get("chunking") or "")
        try:
            task_ids = ds.load_node_task_ids(root, experiment_id, chunk_node_id)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Impossibile leggere l'indice dei task del chunking: {type(exc).__name__}: {exc}",
            ) from exc
        ordered_task_ids = [
            str(current_task) for current_task in task_ids if str(current_task) in dataset_tasks
        ]
        tasks = [
            {
                "task_id": current_task,
                "question": str(dataset_tasks[current_task].get("question") or ""),
                "gold_models": list(dataset_tasks[current_task].get("gold_models") or []),
                "gold_variant_count": int(dataset_tasks[current_task].get("gold_variant_count") or 0),
            }
            for current_task in ordered_task_ids
        ]
        if not tasks:
            return _jsonable({
                "experiment_id": experiment_id,
                "sequences": sequences,
                "selected_sequence_id": selected_sequence["id"],
                "tasks": [],
                "selected_task_id": None,
                "available": False,
                "message": "Il nodo di chunking non contiene task associati allo snapshot del dataset.",
            })
        selected_task_id = task_id or tasks[0]["task_id"]
        if selected_task_id not in dataset_tasks or selected_task_id not in set(ordered_task_ids):
            raise HTTPException(status_code=404, detail="Domanda non presente nella sequenza selezionata.")
        task_snapshot = load_dataset_task(dataset_snapshot, selected_task_id)
        if task_snapshot is None:
            raise HTTPException(status_code=404, detail="Input persistito non disponibile per la domanda selezionata.")
        selected_question = str(task_snapshot.get("question") or "")
        response_variants = list(task_snapshot.get("response_variants") or [])
        documents = [str(value or "") for value in (task_snapshot.get("documents") or [])]

        # Resolve one metric record plus linked phase artifacts for this task.
        phase_records: dict[str, dict[str, Any] | None] = {}
        for phase in _FLOW_PHASE_ORDER:
            current_node_id = selected_sequence["node_ids"].get(phase)
            if not current_node_id:
                phase_records[phase] = None
                continue
            try:
                phase_records[phase] = ds.load_node_task_record(
                    root, experiment_id, str(current_node_id), selected_task_id
                )
            except Exception:
                # A partially written or legacy node remains visible as an
                # unavailable step; never fill it with inferred output.
                phase_records[phase] = None

        def task_artifacts(phase: str) -> dict[str, Any]:
            detail = phase_records.get(phase) or {}
            record = detail.get("_record") or {}
            artifacts = record.get("task_artifacts") or {}
            return dict(artifacts) if isinstance(artifacts, Mapping) else {}

        def artifact_rows(phase: str, *names: str) -> list[dict[str, Any]]:
            artifacts = task_artifacts(phase)
            phase_node_id = selected_sequence["node_ids"].get(phase)
            phase_node = node_by_id.get(str(phase_node_id or ""), {})
            configuration_id = str(phase_node.get("configuration_id") or "")
            for name in names:
                candidates = [name]
                if configuration_id:
                    candidates.append(f"{name}_{configuration_id}")
                for candidate in candidates:
                    if candidate in artifacts:
                        rows = _flow_records(artifacts.get(candidate))
                        if rows:
                            return rows
            return []

        # Chunk artifacts in per-configuration nodes are named chunks_<config id>.
        chunk_artifacts = task_artifacts("chunking")
        chunk_node = node_by_id.get(chunk_node_id, {})
        chunk_config_id = str(chunk_node.get("configuration_id") or "")
        chunk_records = _flow_records(
            chunk_artifacts.get(f"chunks_{chunk_config_id}")
            or chunk_artifacts.get("chunks")
        )
        if not chunk_records:
            chunk_candidates = [
                (name, value) for name, value in chunk_artifacts.items()
                if str(name).startswith("chunks_")
            ]
            if chunk_candidates:
                chunk_records = _flow_records(chunk_candidates[0][1])
        chunk_records.sort(key=lambda item: (
            int(item.get("doc_idx") or 0),
            int(item.get("start_offset") or 0),
            str(item.get("chunk_id") or ""),
        ))
        chunk_indexes = {
            str(item.get("chunk_id") or ""): index + 1
            for index, item in enumerate(chunk_records)
        }

        # Gold offsets were computed and persisted during the run; render is read-only.
        spans_by_model: dict[str, dict[int, list[tuple[int, int]]]] = {}
        for variant_key, per_document in (task_snapshot.get("gold_source_spans") or {}).items():
            model = str(variant_key).split("|", 1)[0] or "Gold"
            spans_by_model.setdefault(model, {})
            for doc_index, ranges in (per_document or {}).items():
                spans_by_model[model].setdefault(int(doc_index), []).extend(
                    (int(item[0]), int(item[1]))
                    for item in (ranges or [])
                    if isinstance(item, (list, tuple)) and len(item) >= 2
                )

        chunks = []
        chunk_gold_by_id: dict[str, list[str]] = {}
        for index, item in enumerate(chunk_records, start=1):
            chunk_id = str(item.get("chunk_id") or "")
            metadata = dict(item.get("metadata") or {})
            doc_index = int(item.get("doc_idx", metadata.get("doc_idx", 0)) or 0)
            start = item.get("start_offset", metadata.get("start_offset"))
            end = item.get("end_offset", metadata.get("end_offset"))
            try:
                start, end = int(start), int(end)
            except (TypeError, ValueError):
                start, end = None, None
            text_value = str(item.get("text") or "")
            variant_flags = dict(
                item.get("isGoldByVariant")
                or metadata.get("isGoldByVariant")
                or {}
            )
            gold_models = {
                str(key).split("|", 1)[0]
                for key, is_gold in variant_flags.items() if is_gold
            }
            segments = []
            if start is not None and end is not None and end > start and text_value:
                boundaries = {0, min(len(text_value), end - start)}
                candidate_spans = []
                for model, per_document in spans_by_model.items():
                    for span_start, span_end in per_document.get(doc_index, []):
                        overlap_start = max(start, span_start)
                        overlap_end = min(end, span_end)
                        if overlap_end <= overlap_start:
                            continue
                        relative_start = max(0, min(len(text_value), overlap_start - start))
                        relative_end = max(0, min(len(text_value), overlap_end - start))
                        if relative_end > relative_start:
                            candidate_spans.append((relative_start, relative_end, model))
                            boundaries.update((relative_start, relative_end))
                            gold_models.add(model)
                ordered_boundaries = sorted(boundaries)
                for left, right in zip(ordered_boundaries, ordered_boundaries[1:]):
                    if right <= left:
                        continue
                    models = sorted({
                        model for span_start, span_end, model in candidate_spans
                        if span_start < right and span_end > left
                    })
                    if not models:
                        continue
                    if segments and segments[-1]["end"] == left and segments[-1]["gold_models"] == models:
                        segments[-1]["end"] = right
                    else:
                        segments.append({
                            "start": left,
                            "end": right,
                            "gold_models": models,
                        })
            for key, is_gold in variant_flags.items():
                if is_gold:
                    gold_models.add(str(key).split("|", 1)[0])
            chunk_gold_by_id[chunk_id] = sorted(gold_models)
            chunks.append({
                "index": index,
                "chunk_id": chunk_id,
                "document_index": doc_index,
                "document_label": f"Documento {doc_index + 1}",
                "start_offset": start,
                "end_offset": end,
                "text": text_value,
                "token_count": item.get("token_count"),
                "gold_models": sorted(gold_models),
                "gold_segments": segments,
                "has_exact_gold_offsets": bool(segments),
            })

        # The embedding plot uses cosine distance from the stored question vector.
        embedding_vectors = artifact_rows("embedding", "vectors")
        query_vector_rows = artifact_rows("embedding", "query_vectors")
        query_vector_row = next(
            (item for item in query_vector_rows if item.get("vector")),
            {},
        )
        query_vector = query_vector_row.get("vector")
        vectors_by_chunk = {
            str(item.get("chunk_id") or ""): item
            for item in embedding_vectors if item.get("vector")
        }
        embedding_node = node_by_id.get(
            str(selected_sequence["node_ids"].get("embedding") or ""), {}
        )
        embedding_points = []
        if query_vector:
            for chunk in chunks:
                vector_row = vectors_by_chunk.get(chunk["chunk_id"])
                if not vector_row:
                    continue
                similarity = _flow_cosine_similarity(query_vector, vector_row.get("vector"))
                if similarity is None:
                    continue
                embedding_points.append({
                    "index": chunk["index"],
                    "chunk_id": chunk["chunk_id"],
                    "cosine_similarity": similarity,
                    "cosine_distance": 1.0 - similarity,
                    "gold_models": chunk["gold_models"],
                    "text": chunk["text"],
                })
        embedding = {
            "available": bool(embedding_points),
            "model": (
                next(
                    (
                        str(item.get("embedding_model"))
                        for item in vectors_by_chunk.values()
                        if item.get("embedding_model")
                    ),
                    str(root_metadata.get("embedding_model") or ""),
                )
            ),
            "query_embedding_available": bool(query_vector),
            "query_vector_dimension": len(query_vector) if isinstance(query_vector, list) else None,
            "points": embedding_points,
            "status": (
                "available" if embedding_points
                else "query_vector_missing" if not query_vector and selected_sequence["node_ids"].get("embedding")
                else "chunk_vectors_missing" if selected_sequence["node_ids"].get("embedding")
                else "not_in_sequence"
            ),
            "configuration_id": embedding_node.get("configuration_id"),
        }

        query_rows = artifact_rows("query_processing", "transformed_queries")
        query_row = query_rows[0] if query_rows else {}
        transformed_query = str(query_row.get("transformed_query") or selected_question)
        query_processing = {
            "available": bool(selected_sequence["node_ids"].get("query_processing")),
            "original_query": str(query_row.get("original_query") or selected_question),
            "transformed_query": transformed_query,
            "subquestions": list(query_row.get("subquestions") or []),
            "transform_status": query_row.get("transform_status"),
            "transform_success": query_row.get("transform_success"),
            "error": query_row.get("transform_error"),
            "is_passthrough": not bool(selected_sequence["node_ids"].get("query_processing")),
        }

        chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}

        def ranking_view(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
            normalized = []
            for position, row in enumerate(rows, start=1):
                chunk_id = _flow_chunk_identifier(row.get("chunk_id"))
                chunk = chunks_by_id.get(chunk_id, {})
                try:
                    rank = int(row.get("rank") or position)
                except (TypeError, ValueError):
                    rank = position
                normalized.append({
                    "rank": rank,
                    "chunk_index": chunk.get("index") or chunk_indexes.get(chunk_id),
                    "chunk_id": chunk_id,
                    "score": row.get("score"),
                    "text": str(row.get("text") or chunk.get("text") or ""),
                    "gold_models": chunk_gold_by_id.get(chunk_id, []),
                })
            normalized.sort(key=lambda item: (item["rank"], item["chunk_index"] or 10**9))
            return normalized

        retrieval_rows = artifact_rows(
            "retrieval", "retrieved_chunks", "rankings", "candidate_pool"
        )
        if retrieval_rows and any(row.get("stage") for row in retrieval_rows):
            retrieval_rows = [row for row in retrieval_rows if row.get("stage") != "after"]
        retrieval = {
            "available": bool(selected_sequence["node_ids"].get("retrieval")),
            "query": (
                str(retrieval_rows[0].get("transformed_query") or transformed_query)
                if retrieval_rows else transformed_query
            ),
            "ranking": ranking_view(retrieval_rows),
        }

        before_rows = artifact_rows("reranking", "rankings_before")
        after_rows = artifact_rows("reranking", "rankings_after")
        if not after_rows:
            # Some legacy records store both lists in the per-task metrics trace.
            rerank_metric = ((phase_records.get("reranking") or {}).get("_record") or {}).get("metrics") or {}
            before_rows = before_rows or _flow_records(rerank_metric.get("candidate_pool"))
            after_rows = after_rows or _flow_records(rerank_metric.get("retrieval"))
        reranking = {
            "available": bool(selected_sequence["node_ids"].get("reranking")),
            "before": ranking_view(before_rows),
            "after": ranking_view(after_rows),
        }

        prompt_rows = artifact_rows("prompting", "prompts")
        answer_rows = artifact_rows("prompting", "generated_answers")
        prompt_row = prompt_rows[0] if prompt_rows else {}
        answer_row = answer_rows[0] if answer_rows else {}
        rendered_prompts = prompt_row.get("rendered_prompts") or []
        if isinstance(rendered_prompts, str):
            rendered_prompts = [rendered_prompts]
        elif not isinstance(rendered_prompts, list):
            rendered_prompts = []
        response_references = []
        for response in response_variants:
            model = str(response.get("generation_model_name") or "Modello non specificato")
            answer = str(response.get("response") or "").strip()
            if answer:
                response_references.append({
                    "model": model,
                    "answer": answer,
                    "source_record_id": response.get("source_record_id"),
                })
        generation = {
            "available": bool(selected_sequence["node_ids"].get("prompting")),
            "prompt": "\n\n".join(str(value) for value in rendered_prompts if str(value).strip()),
            "prompt_capture_status": (
                prompt_row.get("prompt_capture_status")
                or ("captured" if rendered_prompts else "not_recorded")
            ),
            "llm_model": prompt_row.get("llm_model") or root_metadata.get("llm"),
            "answer": str(answer_row.get("answer") or ""),
            "reference_answer": str(answer_row.get("reference_answer") or ""),
            "references": response_references,
            "generation_metrics": answer_row.get("metrics") or {},
        }

        execution_trace: dict[str, Any] = {}
        for trace_phase in _FLOW_PHASE_ORDER:
            trace_rows = artifact_rows(trace_phase, "question_trace")
            trace_row = next(
                (
                    item for item in trace_rows
                    if str(item.get("task_id") or item.get("example_id") or "") == selected_task_id
                ),
                None,
            )
            shard_rows = artifact_rows(trace_phase, "task_shard_index")
            shard_row = next(
                (
                    item for item in shard_rows
                    if str(item.get("task_id") or "") == selected_task_id
                ),
                None,
            )
            if trace_row is not None:
                if shard_row is not None:
                    trace_row = {
                        **trace_row,
                        "task_shard_experiment_id": (
                            shard_row.get("experiment_id")
                            or trace_row.get("task_shard_experiment_id")
                        ),
                        "task_shard_status": (
                            shard_row.get("status")
                            or trace_row.get("task_shard_status")
                        ),
                        "execution_mode": trace_row.get("execution_mode") or "legacy_or_unknown",
                        "task_shard_artifact_ids": list(
                            shard_row.get("artifact_ids") or []
                        ),
                    }
                execution_trace[trace_phase] = trace_row

        gold_models = sorted({
            model for chunk in chunks for model in (chunk.get("gold_models") or [])
        })
        return _jsonable({
            "experiment_id": experiment_id,
            "sequences": sequences,
            "selected_sequence_id": selected_sequence["id"],
            "selected_task_id": selected_task_id,
            "tasks": tasks,
            "question": selected_question,
            "execution_trace": execution_trace,
            "documents": [
                {"document_index": index, "text": value}
                for index, value in enumerate(documents)
            ],
            "gold_models": gold_models,
            "sequence": selected_sequence,
            "phases": {
                "chunking": {
                    "available": bool(selected_sequence["node_ids"].get("chunking")),
                    "node_id": chunk_node_id,
                    "configuration_id": chunk_node.get("configuration_id"),
                    "strategy": chunk_node.get("strategy"),
                    "chunks": chunks,
                },
                "embedding": embedding,
                "query_processing": query_processing,
                "retrieval": retrieval,
                "reranking": reranking,
                "generation": generation,
            },
            "available": True,
        })

    # -------------------------------- runs -------------------------------
    @app.get("/api/runs")
    def api_runs(experiment: str | None = Query(default=None)) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        summaries = []
        for path in _experiment_dirs(root):
            summary = _experiment_summary(root, path.name)
            if summary:
                summaries.append(summary)
        experiment_id = require_experiment(experiment) if experiment else (
            summaries[0]["experiment_id"] if summaries else None
        )
        rows: list[dict[str, Any]] = []
        logs: list[dict[str, Any]] = []
        resources: dict[str, Any] | None = None
        snapshot = None
        if experiment_id:
            snapshot = ds.progress_snapshot(root, experiment_id)
            rows = snapshot.get("rows") or []
            events = []
            for node in snapshot.get("nodes") or []:
                phase = str(node.get("phase") or "")
                config_id = node.get("configuration_id")
                for event in node.get("events") or []:
                    if not isinstance(event, Mapping):
                        continue
                    event_status = str(event.get("status") or "info")
                    message = f"{phase} · {config_id} → {event_status}"
                    if event.get("failure_reason"):
                        message += f": {event['failure_reason']}"
                    level = "ERROR" if event.get("failure_reason") or event_status == "failed" else (
                        "WARN" if event_status == "skipped" else "INFO"
                    )
                    events.append({
                        "timestamp": event.get("timestamp"),
                        "time": _short_time(str(event.get("timestamp") or "")),
                        "level": level,
                        "message": message,
                        "phase": phase,
                        "configuration_id": config_id,
                    })
            events.sort(key=lambda item: str(item.get("timestamp") or ""), reverse=True)
            logs = events[:40]
            metadata = snapshot.get("metadata") or {}
            raw_resources = metadata.get("resources") or metadata.get("monitor")
            if isinstance(raw_resources, Mapping):
                resources = _jsonable([raw_resources])[0] if isinstance(raw_resources, dict) else None

        run_rows = []
        for summary in summaries:
            run_rows.append({
                "experiment_id": summary["experiment_id"],
                "status": summary["status"],
                "subset": summary["subset"],
                "split_role": summary["split_role"],
                "split_label": SPLIT_ROLE_LABELS.get(str(summary["split_role"]), str(summary["split_role"])),
                "seed": summary["seed"],
                "created_at": summary["created_at"],
                "percent": summary["percent"],
                "stores": summary["stores"],
                "nodes": summary["nodes"],
                "progress_rows": summary["progress_rows"],
                "task_shards": summary.get("task_shards") or [],
            })
        phase_metrics: list[dict[str, Any]] = []
        active_run = any(not state.get("finished") for state in ds._ACTIVE.values())
        if experiment_id:
            by_phase_rows: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                by_phase_rows.setdefault(str(row.get("phase") or ""), []).append(row)
            for phase in PHASES:
                p_rows = by_phase_rows.get(phase, [])
                if not p_rows and not (root / experiment_id / phase).exists():
                    continue
                # Results ranking is rendered separately; live progress reads persisted metadata only.
                best = None
                done = sum(1 for r in p_rows if r.get("status") == "completed")
                failed_cnt = sum(1 for r in p_rows if r.get("status") == "failed")
                running_cnt = sum(1 for r in p_rows if r.get("status") == "running")
                status = (
                    "running" if running_cnt > 0
                    else "failed" if failed_cnt > 0 and done == 0
                    else "completed" if p_rows and done + failed_cnt == len(p_rows)
                    else "completed" if best is not None
                    else "pending"
                )
                phase_metrics.append({
                    "phase": phase,
                    "label": PHASE_LABELS.get(phase, phase),
                    "status": status,
                    "completed": done,
                    "total": len(p_rows),
                    "failed": failed_cnt,
                    "metric_label": (best.get("metric") if best else None) or PHASE_PRIMARY_LABELS.get(phase, "—"),
                    "best_score": best.get("mean") if best else None,
                    "best_config": best.get("configuration_id") if best else None,
                    "elapsed_s": sum(float(r.get("elapsed_s") or 0.0) for r in p_rows) if p_rows else None,
                })

        return _jsonable({
            "experiment_id": experiment_id,
            "active": active_run,
            "runs": run_rows,
            "progress_rows": rows,
            "task_shards": (snapshot.get("task_shards") or []) if snapshot else [],
            "question_progress": (snapshot.get("question_progress") or []) if snapshot else [],
            "phase_metrics": phase_metrics,
            "logs": logs,
            "resources": resources,
            "has_data": bool(run_rows),
        })

    # ------------------------------ artifacts ----------------------------
    @app.get("/api/artifacts")
    def api_artifacts(
        experiment: str | None = Query(default=None),
        q: str = Query(default=""),
    ) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds

        experiment_id = require_experiment(experiment)
        rows = ds.artifact_catalog_rows(root, experiment_id)
        seen_artifacts: set[str] = set()
        unique_rows: list[dict[str, Any]] = []
        for row in rows:
            artifact_id = str(row.get("artifact_id") or "")
            if artifact_id and artifact_id in seen_artifacts:
                continue
            if artifact_id:
                seen_artifacts.add(artifact_id)
            unique_rows.append(row)
        rows = unique_rows
        query = q.strip().casefold()
        if query:
            rows = [
                row for row in rows
                if query in " ".join(
                    str(row.get(key) or "")
                    for key in ("experiment_id", "phase", "artifact", "artifact_id", "configuration_id", "format", "task_id", "task_shard_phase")
                ).casefold()
            ]
        return _jsonable({
            "experiment_id": experiment_id,
            "rows": rows,
            "total": len(rows),
            "query": q,
            "has_data": bool(rows),
        })

    def _find_artifact(experiment_id: str, artifact_id: str) -> tuple[Path, dict[str, Any]]:
        from ragbench.experiments import runtime as ds

        for store_path, metadata in ds._stores(
            root, experiment_id, include_task_shards=True
        ):
            for stage_key, stage in (metadata.get("stages") or {}).items():
                if str(stage.get("artifact_id")) != artifact_id:
                    continue
                reference = stage.get("artifact_ref")
                if isinstance(reference, Mapping):
                    source_id = str(reference.get("experiment_id") or "")
                    relative = Path(str(reference.get("artifact") or ""))
                    if (
                        not source_id or Path(source_id).name != source_id
                        or relative.is_absolute() or ".." in relative.parts or not relative.parts
                    ):
                        raise HTTPException(
                            status_code=400, detail="Riferimento artefatto non valido."
                        )
                    source_root = (root / source_id).resolve()
                    artifact_path = (source_root / relative).resolve()
                    if source_root not in artifact_path.parents:
                        raise HTTPException(
                            status_code=400, detail="Riferimento artefatto fuori dallo store sorgente."
                        )
                else:
                    relative = Path(str(stage.get("artifact") or ""))
                    if relative.is_absolute() or ".." in relative.parts:
                        raise HTTPException(status_code=400, detail="Percorso artefatto non valido.")
                    artifact_path = (store_path / relative).resolve()
                    if store_path.resolve() not in artifact_path.parents:
                        raise HTTPException(status_code=400, detail="Percorso artefatto fuori dallo store.")
                if not artifact_path.exists():
                    raise HTTPException(status_code=404, detail="File artefatto non trovato su disco.")
                return artifact_path, {"stage_key": stage_key, **stage}
        raise HTTPException(status_code=404, detail="Artefatto non presente nei manifest dell'esperimento.")

    @app.get("/api/artifact")
    def api_artifact(
        experiment: str = Query(...),
        artifact_id: str = Query(...),
        download: bool = Query(default=False),
    ) -> Any:
        artifact_path, stage = _find_artifact(experiment, artifact_id)
        if download:
            return FileResponse(artifact_path, filename=artifact_path.name)
        suffix = artifact_path.suffix.lower()
        size_bytes = artifact_path.stat().st_size
        preview_text = ""
        preview_records: list[Any] | None = None
        if suffix == ".parquet":
            try:
                import pandas as pd

                frame = pd.read_parquet(artifact_path)
                preview_records = _jsonable(frame.head(4).to_dict(orient="records"))
                preview_text = f"{len(frame)} righe · {len(frame.columns)} colonne"
            except Exception as exc:  # pragma: no cover - corrupt file
                preview_text = f"Anteprima Parquet non disponibile: {exc}"
        elif suffix in {".json", ".jsonl"}:
            try:
                with artifact_path.open("r", encoding="utf-8") as handle:
                    chunk = handle.read(8000)
                if suffix == ".json":
                    parsed = json.loads(chunk)
                    preview_records = _jsonable(parsed if isinstance(parsed, list) else [parsed])
                else:
                    preview_records = [
                        _jsonable(json.loads(line))
                        for line in chunk.splitlines()[:6]
                        if line.strip()
                    ]
            except Exception:
                preview_text = chunk[:4000] if "chunk" in locals() else ""
        else:
            try:
                with artifact_path.open("r", encoding="utf-8", errors="replace") as handle:
                    preview_text = handle.read(4000)
            except OSError:
                preview_text = ""
        return _jsonable({
            "artifact": {
                "artifact_id": artifact_id,
                "name": artifact_path.name,
                "stage_key": stage.get("stage_key"),
                "phase": stage.get("phase"),
                "configuration_id": stage.get("configuration_id"),
                "status": stage.get("status"),
                "records": stage.get("records"),
                "format": stage.get("format") or suffix.lstrip(".").upper(),
            },
            "size_bytes": size_bytes,
            "preview_text": preview_text,
            "preview_records": preview_records,
        })

    # ------------------------------ settings -----------------------------
    @app.get("/api/settings")
    def api_settings() -> dict[str, Any]:
        data = asdict(settings) if is_dataclass(settings) else dict(vars(settings))
        checklist = None
        try:
            checklist = preflight(config)
        except Exception as exc:  # pragma: no cover - defensive
            checklist = {"error": str(exc)}
        embedding_rows = generate_phase_configs(config, "embedding")
        embedding_models = sorted({
            str((row.get("configuration") or {}).get("model") or "")
            for row in embedding_rows
        } - {""})
        reranking_rows = generate_phase_configs(config, "reranking")
        reranker_models = sorted({
            str(
                (row.get("configuration") or {}).get("model")
                or (row.get("configuration") or {}).get("reranker")
                or row.get("strategy")
                or ""
            )
            for row in reranking_rows
        } - {""})
        split_table = []
        for role, split_name in (getattr(settings, "split_roles", {}) or {}).items():
            split_table.append({
                "role": SPLIT_ROLE_LABELS.get(str(role), str(role)),
                "split": str(split_name),
                "use": {
                    "exploration": "Sviluppo",
                    "comparison": "Selezione configurazioni",
                    "confirmation": "Valutazione bloccata",
                }.get(str(role), ""),
            })
        expected = getattr(settings, "expected_sentence_gold_counts", {}) or {}
        return _jsonable({
            "settings": data,
            "preflight": checklist,
            "models": [
                {"role": "Embedding", "model": ", ".join(embedding_models) or str(getattr(settings, "embedding_model", "")), "version": ""},
                {"role": "Reranking", "model": ", ".join(reranker_models) or "n/d", "version": ""},
                {"role": "Generazione", "model": str(getattr(settings, "llm", "")), "version": ""},
            ],
            "split_table": split_table,
            "expected_gold": expected,
            "metric_registry": METRIC_REGISTRY,
        })

    # -------------------------------- run --------------------------------
    @app.post("/api/run")
    def api_run(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
        from ragbench.experiments import runtime as ds
        from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS, SelectionPolicy
        from ragbench.storage.manager import ExperimentStore

        raw_metric_weights = payload.get("chunking_metric_weights")
        if raw_metric_weights is None:
            metric_weights = dict(DEFAULT_CHUNKING_WEIGHTS)
        elif not isinstance(raw_metric_weights, Mapping):
            raise HTTPException(status_code=400, detail="chunking_metric_weights deve essere un oggetto JSON.")
        else:
            metric_weights = dict(raw_metric_weights)
            try:
                SelectionPolicy(metric_weights=metric_weights)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        dataset = str(payload.get("dataset") or next(iter(getattr(settings, "subsets", ["techqa"]))))
        if dataset not in set(getattr(settings, "subsets", ()) or ()):
            raise HTTPException(status_code=400, detail=f"Dataset non supportato: {dataset}")
        split_role = str(payload.get("split_role") or "comparison")
        if split_role not in set((getattr(settings, "split_roles", {}) or {}).keys()):
            raise HTTPException(status_code=400, detail=f"split_role non valido: {split_role}")
        if split_role == "confirmation":
            raise HTTPException(
                status_code=400,
                detail=(
                    "Il Test non si avvia direttamente dallo Studio: richiede prima "
                    "uno snapshot Validation congelato. Usa il workflow run-validation-confirmation."
                ),
            )
        try:
            samples = max(0, int(payload.get("samples") or 0))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="samples deve essere un intero >= 0")
        phases = payload.get("phases")
        if not isinstance(phases, list) or not phases:
            raise HTTPException(
                status_code=400,
                detail="Seleziona almeno una fase e almeno una configurazione prima di avviare il benchmark.",
            )
        try:
            ordered = ds.validate_phase_dependencies([str(phase) for phase in phases])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        run_phases = list(ordered)

        raw_configuration_ids = payload.get("configuration_ids") or {}
        if not isinstance(raw_configuration_ids, Mapping):
            raise HTTPException(status_code=400, detail="configuration_ids deve essere un oggetto.")
        configuration_ids = {
            str(phase): [str(item) for item in ids]
            for phase, ids in raw_configuration_ids.items()
            if ids and str(phase) in set(run_phases)
        }

        custom_configs = payload.get("custom_configs") or {}
        if not isinstance(custom_configs, Mapping):
            raise HTTPException(status_code=400, detail="custom_configs deve essere un oggetto.")
        custom_config_phases: set[str] = set()
        for phase_name, items in custom_configs.items():
            phase_name = str(phase_name)
            if phase_name not in set(ordered):
                raise HTTPException(
                    status_code=400,
                    detail=f"custom_configs contiene la fase non selezionata: {phase_name}",
                )
            if phase_name == "embedding":
                raise HTTPException(
                    status_code=400,
                    detail="Embedding usa il modello fisso definito nelle impostazioni e non accetta varianti personalizzate.",
                )
            if not isinstance(items, list) or not items:
                raise HTTPException(
                    status_code=400,
                    detail=f"Seleziona almeno una configurazione per {phase_name}.",
                )
            if any(
                not isinstance(item, Mapping)
                or not str(item.get("strategy") or "").strip()
                or not isinstance(item.get("configuration") or {}, Mapping)
                for item in items
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"Configurazione personalizzata non valida per {phase_name}.",
                )
            valid_strategies = {
                str(row.get("strategy"))
                for row in generate_phase_configs(config, phase_name)
            }
            requested_strategies = {
                str(item["strategy"]).strip() for item in items
            }
            unknown_strategies = requested_strategies - valid_strategies
            if unknown_strategies:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Strategie {phase_name} non supportate: "
                        f"{sorted(unknown_strategies)}"
                    ),
                )
            custom_config_phases.add(phase_name)

        if custom_config_phases and any(configuration_ids.values()):
            raise HTTPException(
                status_code=400,
                detail="Usa custom_configs oppure configuration_ids, non entrambi.",
            )

        missing_selection = [
            phase for phase in ordered
            if phase != "embedding"
            and phase not in custom_config_phases
            and not configuration_ids.get(phase)
        ]
        if missing_selection:
            raise HTTPException(
                status_code=400,
                detail="Nessuna configurazione selezionata per: " + ", ".join(missing_selection),
            )

        retrieval_rows = {
            str(row["configuration_id"]): row
            for row in generate_phase_configs(config, "retrieval")
        }
        if "retrieval" in custom_config_phases:
            retrieval_strategies = {
                str(item["strategy"]) for item in custom_configs.get("retrieval", [])
            }
            known_strategies = {str(row.get("strategy")) for row in retrieval_rows.values()}
            unknown_strategies = retrieval_strategies - known_strategies
            if unknown_strategies:
                raise HTTPException(
                    status_code=400,
                    detail=f"Strategie retrieval non supportate: {sorted(unknown_strategies)}",
                )
            retrieval_candidates = [{"strategy": item} for item in retrieval_strategies]
        else:
            selected_retrieval = configuration_ids.get("retrieval") or []
            unknown_ids = set(selected_retrieval) - set(retrieval_rows)
            if unknown_ids:
                raise HTTPException(
                    status_code=400,
                    detail=f"Configurazioni retrieval sconosciute: {sorted(unknown_ids)}",
                )
            retrieval_candidates = [
                row for cid, row in retrieval_rows.items()
                if cid in set(selected_retrieval)
            ]

        needs_embeddings = any(
            str(row.get("strategy")) in {"dense", "hybrid"}
            for row in retrieval_candidates
        )
        if "retrieval" in run_phases and needs_embeddings and "embedding" not in run_phases:
            run_phases = list(ds.validate_phase_dependencies([*run_phases, "embedding"]))

        configuration_ids = {
            phase: ids for phase, ids in configuration_ids.items() if phase in set(run_phases)
        }
        experiment_id = ExperimentStore.new_experiment_id()
        effective_cfg_dir = cfg_dir
        cleanup_config_dir = None
        if custom_configs:
            import yaml

            # The ExperimentStore constructor must own creation of the experiment
            # root. Materialize the editable config snapshot outside that root so
            # it does not make ExperimentStore fail with FileExistsError.
            config_workspace = root.parent / ".ragbench-run-configs" / experiment_id
            config_workspace.mkdir(parents=True, exist_ok=False)
            custom_dir = config_workspace / ".config"
            shutil.copytree(cfg_dir, custom_dir)
            cleanup_config_dir = str(config_workspace)
            for phase_name, items in custom_configs.items():
                by_strategy: dict[str, list[dict[str, Any]]] = {}
                for item in items:
                    strat = str(item["strategy"]).strip()
                    cfg_vals = dict(item.get("configuration") or {})
                    by_strategy.setdefault(strat, []).append(cfg_vals)
                yaml_body = {
                    phase_name: {
                        strat: {"variants": variants}
                        for strat, variants in by_strategy.items()
                    }
                }
                target_yaml = custom_dir / phase_name / "default.yaml"
                target_yaml.parent.mkdir(parents=True, exist_ok=True)
                target_yaml.write_text(
                    yaml.safe_dump(yaml_body, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
            effective_cfg_dir = custom_dir
            configuration_ids = {}

        args = {
            "experiment_id": experiment_id,
            "output_root": str(root),
            "config_dir": str(effective_cfg_dir),
            "cleanup_config_dir": cleanup_config_dir,
            "dataset": dataset,
            "split_role": split_role,
            "samples": samples,
            "phases": run_phases,
            "configuration_ids": configuration_ids,
            "selection_experiment_id": None,
            "selection_modes": {
                "chunking": "all",
                "query_processing": "all",
                "retrieval": "all",
                "reranking": "all",
                "prompting": "all",
            },
            # Studio grid searches include chunkers below the recommended
            # 20-chunk threshold when they still produce at least one chunk
            # for every task. Their reduced candidate availability is exposed
            # in the chunking diagnostics instead of silently pruning them.
            "include_ineligible_chunking": bool(
                payload.get("include_ineligible_chunking", False)
            ),
            "selection_k": 1,
            "chunking_metric_weights": metric_weights,
            "chunking_pareto": False,
            "disable_ragas": bool(payload.get("disable_ragas", True)),
        }
        with ds._LOCK:
            if any(not state.get("finished") for state in ds._ACTIVE.values()):
                if cleanup_config_dir:
                    shutil.rmtree(cleanup_config_dir, ignore_errors=True)
                raise HTTPException(status_code=409, detail="È già attivo un benchmark in questo processo.")
            ds._ACTIVE[experiment_id] = {"finished": False, "error": None}
        threading.Thread(
            target=ds._worker,
            args=(args,),
            daemon=True,
            name=f"ragbench-{experiment_id}",
        ).start()
        # Wait briefly for the worker to persist metadata so the new run is
        # immediately selectable and visible in /api/context.
        metadata_path = root / experiment_id / "metadata.json"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not metadata_path.exists():
            state = ds._ACTIVE.get(experiment_id) or {}
            if state.get("finished"):
                break
            time.sleep(0.05)
        state = ds._ACTIVE.get(experiment_id) or {}
        if not metadata_path.exists() and state.get("error"):
            raise HTTPException(status_code=400, detail=str(state["error"]))
        return {"experiment_id": experiment_id, "phases": run_phases, "dataset": dataset, "split_role": split_role}

    # --------------------------- static frontend -------------------------
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAGBench frontend + API server")
    parser.add_argument("--results-dir", default=str(REPO_ROOT / "results" / "experiments"))
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8070)
    args = parser.parse_args(argv)
    import uvicorn

    app = create_app(args.results_dir, args.config_dir)
    print(f"RAGBench frontend: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
