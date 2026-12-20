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
from functools import lru_cache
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


@lru_cache(maxsize=24)
def _cached_dataset_samples(subset: str, split: str, sample_limit: int, seed: int,
                            dataset_id: str, revision: str) -> tuple[Any, ...]:
    """Cache normalized samples so profile and click-through detail share one dataset load."""
    from ragbench.api import load_samples
    samples = load_samples(
        subset, split=split, num_samples=sample_limit or None, seed=seed,
        sampling="seeded", unique=True, dataset_id=dataset_id, revision=revision,
    )
    return tuple(samples)


@lru_cache(maxsize=24)
def _cached_dataset_profile(subset: str, split: str, sample_limit: int, seed: int,
                            dataset_id: str, revision: str) -> dict[str, Any]:
    """Cache token-aware dataset profiles by immutable dataset and sampling settings."""
    from ragbench.datasets.profile import load_dataset_profile
    return load_dataset_profile(
        subset, split, sample_limit=sample_limit, seed=seed,
        dataset_id=dataset_id, revision=revision,
    )
\n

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
            "label": " → ".join(label_parts),
            "node_ids": {
                phase: str(selected[phase]["node_id"])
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
            summary = _experiment_summary(root, path.name)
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
        subset: str | None = Query(default=None),
        role: str = Query(default="comparison"),
        samples: int = Query(default=200, ge=0, le=50000),
    ) -> dict[str, Any]:
        subsets = tuple(getattr(settings, "subsets", ()) or ())
        selected_subset = subset or (subsets[0] if subsets else "")
        if selected_subset not in subsets:
            raise HTTPException(status_code=400, detail=f"Dataset non supportato: {selected_subset or '(vuoto)'}.")
        split_roles = dict(getattr(settings, "split_roles", {}) or {})
        if role not in split_roles:
            raise HTTPException(status_code=400, detail=f"Split role non valido: {role}")
        split = str(split_roles[role])
        seed = int(getattr(settings, "seed", 42))
        try:
            profile = _cached_dataset_profile(
                selected_subset, split, samples, seed,
                str(getattr(settings, "dataset_id", "")),
                str(getattr(settings, "revision", "")),
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Analisi dataset non riuscita: {type(exc).__name__}: {exc}",
            ) from exc
        profile_view = dict(profile)
        task_rows = list(profile_view.get("tasks") or [])
        profile_view["tasks_total"] = len(task_rows)
        profile_view["tasks_truncated"] = len(task_rows) > 200
        profile_view["tasks"] = task_rows[:200]
        return _jsonable({
            "profile": profile_view, "subset": selected_subset, "role": role,
            "split": split, "sample_limit": samples, "seed": seed,
            "split_options": [
                {"value": key, "label": SPLIT_ROLE_LABELS.get(str(key), str(key)), "split": str(value)}
                for key, value in split_roles.items()
            ],
            "subsets": list(subsets),
        })

    @app.get("/api/dataset-task")
    def api_dataset_task(
        task_id: str = Query(min_length=1, max_length=256),
        subset: str | None = Query(default=None),
        role: str = Query(default="comparison"),
        samples: int = Query(default=200, ge=0, le=50000),
    ) -> dict[str, Any]:
        from ragbench.datasets.profile import build_dataset_task_detail
        from ragbench.storage.content_cache import (
            load_analysis_artifact, save_analysis_artifact,
        )

        subsets = tuple(getattr(settings, "subsets", ()) or ())
        selected_subset = subset or (subsets[0] if subsets else "")
        if selected_subset not in subsets:
            raise HTTPException(status_code=400, detail=f"Dataset non supportato: {selected_subset or '(vuoto)'}.")
        split_roles = dict(getattr(settings, "split_roles", {}) or {})
        if role not in split_roles:
            raise HTTPException(status_code=400, detail=f"Split role non valido: {role}")
        split = str(split_roles[role])
        seed = int(getattr(settings, "seed", 42))
        dataset_id = str(getattr(settings, "dataset_id", ""))
        dataset_revision = str(getattr(settings, "revision", ""))
        detail_cache_key = {
            "dataset_id": dataset_id,
            "dataset_revision": dataset_revision,
            "subset": selected_subset,
            "split": split,
            "sample_limit": samples,
            "seed": seed,
            "sampling": "seeded",
            "canonical_tasks": True,
            "task_id": task_id,
            "task_detail_version": 1,
        }
        try:
            cached_detail = load_analysis_artifact(
                "dataset_task_detail_by_cohort", detail_cache_key
            )
            if isinstance(cached_detail, dict):
                return _jsonable({
                    **cached_detail,
                    "subset": selected_subset,
                    "role": role,
                    "split": split,
                })
            dataset_samples = _cached_dataset_samples(
                selected_subset, split, samples, seed,
                dataset_id, dataset_revision,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Caricamento del dettaglio dataset non riuscito: {type(exc).__name__}: {exc}",
            ) from exc
        selected = next(
            (sample for sample in dataset_samples
             if str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", "")) == task_id),
            None,
        )
        if selected is None:
            raise HTTPException(status_code=404, detail=f"Task non trovato nel campione selezionato: {task_id}")
        detail = build_dataset_task_detail(selected)
        save_analysis_artifact(
            "dataset_task_detail_by_cohort", detail_cache_key, detail
        )
        return _jsonable({
            **detail,
            "subset": selected_subset,
            "role": role,
            "split": split,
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

        cards = []
        for index, (phase, label) in enumerate(PHASE_CARDS, start=1):
            if phase == "dataset":
                status = "completed" if nodes else "pending"
            else:
                status = _phase_status(by_phase.get(phase, []))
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
            },
            "banner": {
                "title": f"Benchmark {metadata.get('subset') or summary.get('subset') or 'rag'} · {experiment_id.rsplit('_', 1)[-1]}",
                "experiment_short": experiment_id.rsplit("_", 1)[-1],
                "status": str(metadata.get("status") or summary.get("status") or "unknown"),
                "percent": round(100 * completed_nodes / total_nodes, 1) if nodes else 0.0,
                "counts": counts,
                "total": total_configs,
                "detail": (
                    f"{completed_nodes} di {total_configs} configurazioni · "
                    f"{counts['running']} in corso · {counts['failed']} errori"
                ),
            },
            "kpis": kpis,
            "pipeline_cards": cards,
            "recent_activity": recent,
            "diagnostics": diagnostics,
            "live_results": {
                "chunking": chunking_rows,
                "phases": phase_rows,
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
                    for key in ("experiment_id", "phase", "artifact", "artifact_id", "configuration_id", "format")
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

        for store_path, metadata in ds._stores(root, experiment_id):
            for stage_key, stage in (metadata.get("stages") or {}).items():
                if str(stage.get("artifact_id")) != artifact_id:
                    continue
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
            },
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
