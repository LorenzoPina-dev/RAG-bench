"""Interactive launcher and live progress monitor for staged RAGBench runs."""
from __future__ import annotations

import hashlib
import json
import random
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import PHASES, generate_phase_configs, load_benchmark_config
from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS, SelectionPolicy
from ragbench.storage.manager import ExperimentStore
from ragbench.experiments.dashboard_analytics import (
    build_live_analytics,
    chunking_figures,
    chunking_table_rows,
    lineage_figure,
    phase_primary_figure,
    phase_progress_figure,
)

_ACTIVE: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_SELECTION_PHASES = ("chunking", "query_processing", "retrieval", "reranking")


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


def _stores(root: Path, experiment_id: str) -> list[tuple[Path, dict[str, Any]]]:
    base = root / experiment_id
    if not base.is_dir():
        return []
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    pending = [base]
    while pending:
        path = pending.pop()
        meta = _metadata(path / "metadata.json")
        if not meta:
            continue
        key = str(meta.get("experiment_id") or path.name)
        if key in found:
            continue
        found[key] = (path, meta)
        pending.extend(root / str(child) for child in meta.get("branch_experiments") or [])
        # Branch stores are created before their parent records the branch link.
        known_parent_ids = set(found)
        pending.extend(
            child for child in root.glob(f"{experiment_id}__*")
            if _metadata(child / "metadata.json").get("parent_experiment_id") in known_parent_ids
        )
    return list(found.values())


def progress_snapshot(root: str | Path, experiment_id: str) -> dict[str, Any]:
    """Read progress and configuration-level lineage from all experiment branches."""
    stores = _stores(Path(root), experiment_id)
    rows: list[dict[str, Any]] = []
    dag_nodes_by_id: dict[str, dict[str, Any]] = {}
    for path, meta in stores:
        for node_id, node in (meta.get("lineage_nodes") or {}).items():
            dag_nodes_by_id.setdefault(str(node_id), {
                **dict(node),
                "experiment": meta.get("experiment_id", path.name),
                "branch": meta.get("branch_configuration_id") or "root",
            })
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
    dag_nodes = list(dag_nodes_by_id.values())
    dag_nodes.sort(key=lambda node: (
        PHASES.index(node["phase"]) if node.get("phase") in PHASES else len(PHASES),
        node.get("experiment", ""),
        node.get("configuration_id", ""),
    ))
    return {"rows": rows, "metadata": root_meta, "stores": len(stores), "nodes": dag_nodes}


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
                mode=args["selection_modes"][phase],
                k=args["selection_k"],
                metric_weights=args["chunking_metric_weights"],
                pareto=args["chunking_pareto"],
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
    for store_path, metadata in _stores(Path(output_root), experiment_id):
        for stage_key, stage in (metadata.get("stages") or {}).items():
            phase, _, name = str(stage_key).partition("/")
            rows.append({
                "experiment_id": metadata.get("experiment_id") or store_path.name,
                "phase": phase,
                "artifact": name or stage_key,
                "artifact_id": stage.get("artifact_id"),
                "status": stage.get("status"),
                "records": stage.get("records"),
                "configuration_id": stage.get("configuration_id"),
                "input_count": len(stage.get("input_artifact_ids") or []),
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
                {"recall": [], "ndcg": [], "latency": [], "query_metrics": []},
            )
            recall = _retrieval_metric(record, "recall")
            ndcg = _retrieval_metric(record, "ndcg")
            if recall is not None:
                target["recall"].append(recall)
            if ndcg is not None:
                target["ndcg"].append(ndcg)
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
                    "recall": recall,
                    "ndcg": ndcg,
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
            recall_values = [item["recall"] for item in query_metrics if item["recall"] is not None]
            ndcg_values = [item["ndcg"] for item in query_metrics if item["ndcg"] is not None]
            recall_query_ids = [
                str(item["query_id"]) for item in query_metrics if item["recall"] is not None
            ]
            ndcg_query_ids = [
                str(item["query_id"]) for item in query_metrics if item["ndcg"] is not None
            ]
            recall_duplicate_count = len(recall_query_ids) - len(set(recall_query_ids))
            ndcg_duplicate_count = len(ndcg_query_ids) - len(set(ndcg_query_ids))
            row_seed = (
                str(metadata.get("dataset_id") or metadata.get("subset") or ""),
                str(metadata.get("dataset_revision") or ""),
                chunking_id,
                configuration_id,
                store_id,
            )
            recall_ci = (
                _bootstrap_mean_ci(recall_values, seed_parts=(*row_seed, "recall"))
                if recall_duplicate_count == 0 else (None, None)
            )
            ndcg_ci = (
                _bootstrap_mean_ci(ndcg_values, seed_parts=(*row_seed, "ndcg"))
                if ndcg_duplicate_count == 0 else (None, None)
            )
            rows.append({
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
                "recall_n": len(recall_values),
                "recall_duplicate_query_count": recall_duplicate_count,
                "ndcg_n": len(ndcg_values),
                "ndcg_duplicate_query_count": ndcg_duplicate_count,
                "recall": (
                    mean(recall_values)
                    if recall_values and recall_duplicate_count == 0 else None
                ),
                "recall_ci_low": recall_ci[0],
                "recall_ci_high": recall_ci[1],
                "ndcg": (
                    mean(ndcg_values)
                    if ndcg_values and ndcg_duplicate_count == 0 else None
                ),
                "ndcg_ci_low": ndcg_ci[0],
                "ndcg_ci_high": ndcg_ci[1],
                "latency_s": mean(values["latency"]) if values["latency"] else None,
                # Query traces are consumed by paired panel analysis and are
                # intentionally omitted from the compact DataTable payload.
                "query_metrics": query_metrics,
            })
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
    if metric not in {"recall", "ndcg"}:
        raise ValueError("Chunking panel metric must be 'recall' or 'ndcg'.")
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
                # Backwards-compatible labels used by the dashboard table.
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
    if metric not in {"recall", "ndcg"}:
        raise ValueError("Chunking panel metric must be 'recall' or 'ndcg'.")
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


def create_app(output_root: str | Path = "results/experiments", config_dir: str | Path | None = None):
    try:
        from dash import Dash, Input, Output, State, dcc, html, dash_table, no_update
    except ImportError as exc:
        raise RuntimeError("Installa le dipendenze con: uv sync --extra dashboard") from exc

    config = load_benchmark_config(config_dir)
    root = Path(output_root)
    phase_options = [{"label": p.replace("_", " ").title(), "value": p} for p in PHASES]
    embed_rows = generate_phase_configs(config, "embedding")
    embed_model = str(embed_rows[0]["configuration"]["model"])
    configurable_phases = (
        "chunking", "query_processing", "retrieval", "reranking", "prompting",
    )
    phase_labels = {
        "chunking": "Chunking",
        "query_processing": "Query Processing",
        "retrieval": "Retrieval",
        "reranking": "Reranking",
        "prompting": "Prompting",
    }

    def configuration_label(row: Mapping[str, Any]) -> str:
        """Show human-readable parameter values while keeping the ID internal."""
        parameters = row.get("configuration") or {}
        settings = " · ".join(
            f"{key}={value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str)}"
            for key, value in parameters.items()
        )
        label = f"{row['strategy']} · {settings}" if settings else str(row["strategy"])
        if not row.get("runnable", True):
            label += f" · esclusa: {row.get('reason')}"
        return label

    configuration_rows = {
        phase: generate_phase_configs(config, phase)
        for phase in configurable_phases
    }
    panel_baseline_ids = chunking_panel_baselines(config)
    default_strategies = {
        "chunking": ("recursive", lambda values: values.get("chunk_size") == 128),
        "query_processing": ("rewriting", lambda values: values.get("num_rewrites") == 1),
        "retrieval": ("dense", lambda values: values.get("top_k") == 5),
        "reranking": ("cross_encoder", lambda values: values.get("final_k") == 5),
        "prompting": ("zero_shot", lambda values: values.get("templates") == "basic"),
    }
    default_configuration_ids = {}
    for phase, (strategy, predicate) in default_strategies.items():
        matches = [row for row in configuration_rows[phase] if row.get("runnable") and row.get("strategy") == strategy and predicate(row.get("configuration") or {})]
        if not matches:
            matches = [row for row in configuration_rows[phase] if row.get("runnable") and row.get("strategy") == strategy]
        if not matches:
            matches = [row for row in configuration_rows[phase] if row.get("runnable")]
        default_configuration_ids[phase] = [str(matches[0]["configuration_id"])] if matches else []
    retrieval_rows_by_id = {
        str(row["configuration_id"]): row
        for row in generate_phase_configs(config, "retrieval")
    }
    panel_chunking_ids = [
        str(row["configuration_id"])
        for row in configuration_rows["chunking"]
        if row.get("runnable") and row.get("strategy") in {"fixed", "recursive", "sentence", "semantic"}
    ]
    panel_baseline_labels = [
        f"{family.upper()} · {configuration_label(retrieval_rows_by_id[config_id])}"
        for family, config_id in panel_baseline_ids.items()
    ]
    assets_folder = Path(__file__).resolve().parents[3] / "assets"
    app = Dash(
        __name__,
        title="RAGBench",
        assets_folder=str(assets_folder),
    )

    # Keep one canonical visible navigation, in the same order as the page content.
    navigation = [
        ("Overview", "nav-overview", "overview"),
        ("Experiment Studio", "nav-studio", "configuration"),
        ("Dataset", "nav-dataset", "dataset"),
        ("Validation", "nav-validation", "metrics"),
        ("Test Results", "nav-test", "test-results"),
        ("Run Monitor", "nav-runs", "progress"),
    ]
    app.layout = html.Div([
        html.Aside([
            html.Div([
                html.Div("▧", className="bench-brand-mark"),
                html.Div("RAG Bench", className="bench-brand-title"),
            ], className="bench-brand"),
            html.Div([
                html.Span("▣", className="bench-workspace-mark"),
                html.Span("Atlas Research", className="bench-workspace-name"),
            ], className="bench-workspace"),
            html.Div("WORKSPACE", className="bench-nav-label"),
            *[
                html.Button(
                    label,
                    id=button_id,
                    n_clicks=0,
                    className="bench-nav-button is-active" if page == "overview" else "bench-nav-button",
                    type="button",
                )
                for label, button_id, page in navigation
            ],
            html.Div([
                html.Div(className="bench-sidebar-divider"),
                html.Div("◈  AMBIENTE LOCALE", className="bench-environment-label"),
                html.Div("RAGBench / staged pipeline", className="bench-environment-detail"),
            ], className="bench-environment"),
        ], className="bench-sidebar"),
        html.Div([
            html.Header([
                html.Div([
                    html.Div("Progetto", className="bench-context-label"),
                    html.Div("RAGBench", className="bench-context-value"),
                ]),
                html.Span("/", className="bench-context-separator"),
                html.Div([
                    html.Div("Dataset", className="bench-context-label"),
                    html.Div(config.settings.dataset_id, id="workspace-dataset-context", className="bench-context-value"),
                ]),
                html.Span("/", className="bench-context-separator"),
                html.Div([
                    html.Div("Esperimento", className="bench-context-label"),
                    html.Div("Nessuna run", id="workspace-experiment-context", className="bench-context-value"),
                ]),
                html.Div("VALIDATION / TEST ISOLATI", className="bench-context-badge"),
            ], className="bench-topbar"),
            html.Main([
                html.Div([
                    html.Div([
                        html.Div("01 / MONITORAGGIO", id="workspace-page-eyebrow", className="bench-eyebrow"),
                        html.H2("Overview", id="workspace-page-title"),
                        html.P(
                            "Monitora lo stato delle fasi, le configurazioni e gli artefatti persistiti.",
                            id="workspace-page-description",
                        ),
                    ]),
                    html.Div([
                        html.Button(
                            "＋  Nuovo esperimento",
                            id="overview-new-experiment",
                            n_clicks=0,
                            className="bench-button-primary",
                        ),
                    ], className="bench-page-actions", id="workspace-page-actions"),
                ], className="bench-page-heading"),
        dcc.Tabs(
            id="studio-tabs",
            value="overview",
            className="bench-tabs",
            children=[
                dcc.Tab(label="Overview", value="overview", children=[
                    html.Div(id="overview-status", className="bench-run-banner"),
                    html.Div(id="overview-kpis", className="bench-kpi-grid"),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Div([
                                    html.H3("Pipeline end-to-end"),
                                    html.P("Stato delle fasi e delle configurazioni registrate nei manifest persistiti."),
                                ]),
                                html.Button(
                                    "Apri DAG / Lineage  →", id="overview-open-lineage",
                                    n_clicks=0, className="bench-button-secondary",
                                ),
                            ], className="bench-panel-header"),
                            html.Div(id="overview-phase-table", className="bench-pipeline-strip"),
                        ], className="bench-panel"),
                    ], className="bench-pipeline-scroll"),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Attività recente"),
                                html.Button(
                                    "Apri avanzamento  →", id="overview-open-runs",
                                    n_clicks=0, className="bench-button-secondary",
                                ),
                            ], className="bench-panel-header"),
                            html.Div(id="overview-recent-activity"),
                        ], className="bench-panel"),
                        html.Div([
                            html.Div([
                                html.H3("Diagnostica"),
                                html.Span("STATO RUN", className="bench-panel-tag"),
                            ], className="bench-panel-header"),
                            html.Div(id="overview-diagnostics"),
                        ], className="bench-panel"),
                    ], className="bench-two-column"),
                ]),
                dcc.Tab(label="Experiment Studio", value="configuration", children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                html.Div([
                                    html.Span("01", className="bench-step-number"),
                                    html.Span("Dati e fasi"),
                                ], className="bench-step is-current"),
                                html.Div([
                                    html.Span("02", className="bench-step-number"),
                                    html.Span("Metodo e parametri"),
                                ], className="bench-step"),
                                html.Div([
                                    html.Span("03", className="bench-step-number"),
                                    html.Span("Metriche e criteri"),
                                ], className="bench-step"),
                                html.Div([
                                    html.Span("04", className="bench-step-number"),
                                    html.Span("Anteprima"),
                                ], className="bench-step"),
                            ], className="bench-stepper"),
                            html.Div([
                                html.Div([
                                    html.Div([
                                        html.H3("Dati e fase"),
                                        html.P("Lo split Test è riservato alle configurazioni congelate. Le query di test non partecipano alla ricerca."),
                                    ], className="bench-panel-header"),
                                    html.Div([
                                        html.Div([
                                            html.Label("Dataset"),
                                            dcc.Dropdown(
                                                id="dataset",
                                                options=[{"label": x.upper(), "value": x} for x in config.settings.subsets],
                                                value=config.settings.subsets[0], clearable=False,
                                            ),
                                        ]),
                                        html.Div([
                                            html.Label("Split"),
                                            dcc.Dropdown(
                                                id="split-role",
                                                options=[{"label": x.title(), "value": x} for x in config.settings.split_roles],
                                                value="comparison", clearable=False,
                                            ),
                                        ]),
                                        html.Div([
                                            html.Label("Task (0 = tutti)"),
                                            dcc.Input(id="samples", type="number", min=0, value=20),
                                        ]),
                                        html.Div([
                                            html.Label("Seed"),
                                            html.Div(str(config.settings.seed), className="bench-resource-value"),
                                        ]),
                                    ], className="bench-freeze-grid"),
                                    html.H4("Fasi del benchmark"),
                                    dcc.Checklist(
                                        id="phases", options=phase_options,
                                        value=list(config.default_phases), inline=True,
                                    ),
                                    html.Div(
                                        "Le dipendenze upstream sono obbligatorie. Dense/Hybrid aggiunge automaticamente Embedding se necessario.",
                                        className="bench-callout",
                                    ),
                                ], className="bench-panel"),
                                html.Div([
                                    html.Div([
                                        html.H3("Metodo e configurazioni"),
                                        html.P(
                                            "Scegli esplicitamente le configurazioni da confrontare. "
                                            "La selezione iniziale è una baseline leggera; aggiungi varianti solo quando servono."
                                        ),
                                    ], className="bench-panel-header"),
                                    html.Div([
                                        html.Div([
                                            html.Label(
                                                f"{phase_labels[phase]} · "
                                                f"{sum(bool(row['runnable']) for row in configuration_rows[phase])} runnable"
                                            ),
                                            dcc.Dropdown(
                                                id=f"config-ids-{phase}",
                                                options=[{
                                                    "label": configuration_label(row),
                                                    "value": row["configuration_id"],
                                                    "disabled": not row["runnable"],
                                                } for row in configuration_rows[phase]],
                                                value=default_configuration_ids[phase], multi=True, searchable=True,
                                                placeholder="Seleziona almeno una configurazione",
                                            ),
                                        ])
                                        for phase in configurable_phases
                                    ], className="bench-freeze-grid"),
                                    html.Div([
                                        html.Label("Embedding model configuration"),
                                        dcc.Dropdown(
                                            id="config-ids-embedding",
                                            options=[{
                                                "label": configuration_label(row),
                                                "value": row["configuration_id"],
                                            } for row in embed_rows],
                                            value=[embed_rows[0]["configuration_id"]],
                                            multi=True, searchable=True,
                                        ),
                                    ]),
                                    html.P(
                                        f"Embedding: configurazione disponibile ({embed_model}); "
                                        "viene eseguita quando è richiesta da Dense/Hybrid Retrieval."
                                    ),
                                    html.Div(
                                        id="config-selection-summary",
                                        className="bench-inline-summary",
                                    ),
                                ], className="bench-panel"),
                                html.Div([
                                    html.Div([
                                        html.H3("Selezione upstream"),
                                        html.P(
                                            "Controlla quante configurazioni completate passano alle fasi successive. "
                                            "Query Processing passa sempre tutte le configurazioni completate a Retrieval."
                                        ),
                                    ], className="bench-panel-header"),
                                    html.Div([
                                        html.Div([
                                            html.Label(label),
                                            dcc.Dropdown(
                                                id=component,
                                                options=[
                                                    {"label": "Top", "value": "top"},
                                                    {"label": "Best K", "value": "best_k"},
                                                    {"label": "Tutte", "value": "all"},
                                                ],
                                                value=default, clearable=False,
                                                disabled=(component == "select-query"),
                                            ),
                                        ])
                                        for label, component, default in [
                                            ("Dopo Chunking", "select-chunking", "best_k"),
                                            ("Dopo Query Processing", "select-query", "all"),
                                            ("Dopo Retrieval", "select-retrieval", "top"),
                                            ("Dopo Reranking", "select-reranking", "top"),
                                        ]
                                    ] + [
                                        html.Div([
                                            html.Label("K per Best K"),
                                            dcc.Input(id="selection-k", type="number", min=1, value=3),
                                        ])
                                    ], className="bench-freeze-grid"),
                                ], className="bench-panel"),
                                html.Div([
                                    html.Div([
                                        html.H3("Metriche e criteri"),
                                        html.P(
                                            f"Idoneità Chunking: ogni task deve produrre almeno "
                                            f"{config.settings.minimum_chunks_per_question} chunk. "
                                            "Le configurazioni sotto soglia sono marcate come skipped/non idonee."
                                        ),
                                    ], className="bench-panel-header"),
                                    html.Label("Pesi delle metriche Chunking (JSON)"),
                                    dcc.Textarea(
                                        id="chunking-weights",
                                        value=json.dumps(DEFAULT_CHUNKING_WEIGHTS, ensure_ascii=False, indent=2),
                                        rows=6,
                                        style={"width": "100%", "fontFamily": "monospace"},
                                    ),
                                    dcc.Checklist(
                                        id="chunking-pareto",
                                        options=[{"label": "Ordina prima per fronti Pareto", "value": "yes"}],
                                        value=["yes"],
                                    ),
                                    dcc.Checklist(
                                        id="disable-ragas",
                                        options=[{"label": "Disabilita RAGAS", "value": "yes"}],
                                        value=["yes"],
                                    ),
                                ], className="bench-panel"),
                            ], className="bench-studio-main"),
                            html.Div([
                                html.Div([
                                    html.Span("◇  ANTEPRIMA", className="bench-panel-tag"),
                                    html.H3("Configurazione run", style={"marginTop": "12px"}),
                                    html.P(
                                        "Riepilogo dei parametri attualmente selezionati. "
                                        "La stima non avvia il benchmark."
                                    ),
                                    html.Div([
                                        html.Div([
                                            html.Div("Dataset", className="bench-summary-label"),
                                            html.Div(id="studio-preview-dataset", className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                        html.Div([
                                            html.Div("Split", className="bench-summary-label"),
                                            html.Div(id="studio-preview-split", className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                        html.Div([
                                            html.Div("Fasi", className="bench-summary-label"),
                                            html.Div(id="studio-preview-phases", className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                        html.Div([
                                            html.Div("Configurazioni", className="bench-summary-label"),
                                            html.Div(id="studio-preview-configs", className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                        html.Div([
                                            html.Div("Task", className="bench-summary-label"),
                                            html.Div(id="studio-preview-samples", className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                        html.Div([
                                            html.Div("Seed", className="bench-summary-label"),
                                            html.Div(str(config.settings.seed), className="bench-summary-value"),
                                        ], className="bench-summary-row"),
                                    ], className="bench-summary-list"),
                                    html.Button("Avvia benchmark", id="start-run", className="bench-button-primary"),
                                    html.Div(id="launch-message"),
                                ], className="bench-panel"),
                                html.Div([
                                    html.H3("Protezione dello split Test"),
                                    html.P(
                                        "Il Test rimane escluso dalla ricerca. Per avviarlo devi caricare "
                                        "uno snapshot Validation congelato; le configurazioni non potranno "
                                        "essere riottimizzate sui risultati di test."
                                    ),
                                    html.Label("Snapshot Validation (obbligatorio per Test)"),
                                    dcc.Input(
                                        id="selection-experiment-id", type="text",
                                        placeholder="ID esperimento Validation congelato",
                                        value="", className="bench-text-input",
                                    ),
                                    html.Button(
                                        "Carica snapshot congelato",
                                        id="load-frozen-selection", n_clicks=0,
                                        className="bench-button-secondary",
                                    ),
                                    html.Div(
                                        id="frozen-selection-load-status",
                                        className="bench-inline-summary",
                                    ),
                                ], className="bench-panel"),
                            ], className="bench-studio-aside"),
                        ], className="bench-studio-layout"),
                    ]),
                ]),
                dcc.Tab(label="Dataset", value="dataset", children=[
                    html.Div([
                        html.Div([
                            html.H3("Profilo del dataset"),
                            html.P(
                                "Analisi descrittiva di documenti, domande, frasi e annotazioni. "
                                "Non carica embedding o LLM e non modifica i dati del benchmark."
                            ),
                        ], className="bench-panel-header"),
                        html.Div([
                            html.Div([
                                html.Label("Sotto-dataset"),
                                dcc.Dropdown(
                                    id="dataset-profile-subset",
                                    options=[{"label": value.upper(), "value": value} for value in config.settings.subsets],
                                    value=config.settings.subsets[0], clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Split da analizzare"),
                                dcc.Dropdown(
                                    id="dataset-profile-split",
                                    options=[
                                        {"label": f"{role.title()} · {split}", "value": split}
                                        for role, split in config.settings.split_roles.items()
                                        if role != "confirmation"
                                    ],
                                    value=config.settings.split_roles["comparison"], clearable=False,
                                ),
                            ]),
                            html.Div([
                                html.Label("Task (0 = tutti)"),
                                dcc.Input(id="dataset-profile-sample-limit", type="number", min=0, value=50),
                            ]),
                            html.Div([
                                html.Label(" "),
                                html.Button("Analizza dataset", id="dataset-profile-analyze", n_clicks=0, className="bench-button-primary"),
                            ]),
                        ], className="bench-freeze-grid"),
                        html.Div(
                            "Seleziona dataset e split, poi avvia l'analisi. Il profilo usa il seed fisso del benchmark; lo split Test resta escluso dalla fase esplorativa.",
                            id="dataset-profile-status", className="bench-inline-summary",
                        ),
                        html.Div(id="dataset-profile-kpis", className="bench-kpi-grid"),
                        html.Div([
                            html.Div([
                                html.H3("Lunghezza dei documenti"),
                                dcc.Graph(id="dataset-profile-doc-length-graph", style={"height": "340px"}),
                            ], className="bench-panel"),
                            html.Div([
                                html.H3("Documenti e frasi per task"),
                                dcc.Graph(id="dataset-profile-task-structure-graph", style={"height": "340px"}),
                            ], className="bench-panel"),
                        ], className="bench-two-column"),
                        html.Div([
                            html.H3("Copertura delle annotazioni"),
                            dcc.Graph(id="dataset-profile-coverage-graph", style={"height": "340px"}),
                        ], className="bench-panel"),
                        html.Div([
                            html.H3("Dettaglio task"),
                            dash_table.DataTable(
                                id="dataset-profile-table",
                                columns=[
                                    {"name": label, "id": key} for label, key in [
                                        ("Task", "task_id"), ("Documenti", "documents"),
                                        ("Frasi", "sentences"), ("Parole documenti", "document_words"),
                                        ("Parole domanda", "question_words"),
                                        ("Annotazioni rilevanti", "relevant_annotations"),
                                        ("Annotazioni utilizzate", "utilized_annotations"),
                                        ("Varianti gold", "gold_variants"), ("Annotatori", "annotators"),
                                    ]
                                ],
                                data=[], page_size=20, sort_action="native", filter_action="native",
                                style_table={"overflowX": "auto"},
                            ),
                        ], className="bench-panel"),
                    ], className="bench-panel"),
                ]),
                dcc.Tab(label="Run Monitor", value="progress", children=[
                    html.Div(id="progress-run-context", className="bench-inline-summary"),
                    html.Div(id="progress-summary", className="bench-kpi-grid"),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Avanzamento per fase e branch"),
                                html.P("Percentuale calcolata dalle configurazioni terminali registrate nel manifest."),
                            ], className="bench-panel-header"),
                            dcc.Graph(id="phase-progress-graph", style={"height": "390px"}),
                        ], className="bench-panel"),
                    ]),
                    html.Div([
                        html.Div([
                            html.H3("Dettaglio esecuzioni"),
                            html.P("Configurazioni, branch e stato letti dai manifest effettivi."),
                            dash_table.DataTable(id="progress-table", columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Esperimento", "experiment"), ("Branch", "branch"), ("Fase", "phase"),
                                    ("Stato", "status"), ("Terminali", "completed"), ("Totali", "total"),
                                    ("Avanzamento %", "percent"), ("Configurazioni", "configurations"),
                                ]
                            ], data=[], page_size=20, sort_action="native", filter_action="native",
                               style_table={"overflowX": "auto"}),
                        ], className="bench-panel"),
                        html.Div([
                            html.H3("Attività recente"),
                            html.P("Ultimi nodi aggiornati nella pipeline selezionata."),
                            html.Div(id="progress-activity"),
                        ], className="bench-panel"),
                    ], className="bench-progress-bottom"),
                    html.Div(id="overview", style={"display": "none"}),
                ]),
                dcc.Tab(label="DAG / Lineage", value="lineage", children=[
                    html.Div(id="dag-status-summary", className="bench-kpi-grid"),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Dipendenze dell'esperimento"),
                                html.P("Percorso di provenienza tra fasi, configurazioni e artefatti."),
                            ], className="bench-panel-header"),
                            dcc.Graph(id="lineage-graph", style={"height": "590px"}),
                        ], className="bench-panel"),
                    ]),
                    html.Div([
                        html.Div([
                            html.H3("Nodi e dipendenze"),
                            html.P("Seleziona un nodo per caricare metriche, task e artefatti collegati."),
                            dash_table.DataTable(id="dag-table", columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Node ID", "node_id"), ("Branch", "branch"), ("Fase", "phase"),
                                    ("Configurazione", "configuration"),
                                    ("Stato", "status"), ("Motivo", "skip_reason"),
                                    ("Min chunk/task", "min_chunks_per_task"),
                                    ("Soglia", "required_minimum"),
                                    ("Task sotto soglia", "under_minimum_tasks"),
                                    ("Genitori", "parents"), ("Input", "input_artifacts"),
                                    ("Output", "output_artifacts"), ("Metriche", "metrics_artifact"),
                                    ("Avvio", "started_at"), ("Fine", "completed_at"),
                                ]
                            ], data=[], page_size=15, sort_action="native", filter_action="native",
                               style_table={"overflowX": "auto"}),
                        ], className="bench-panel"),
                    ]),
                    html.Div([
                        html.Div([
                            html.H3("Nodo selezionato"),
                            html.Pre(id="dag-node-detail", className="bench-code-panel"),
                        ], className="bench-panel"),
                        html.Div([
                            html.H3("Task della configurazione"),
                            dash_table.DataTable(id="dag-task-table", columns=[
                                {"name": "Task ID", "id": "task_id"},
                                {"name": "Stato", "id": "status"},
                                {"name": "Tempo (s)", "id": "execution_time_s"},
                                {"name": "Metriche", "id": "metrics"},
                            ], data=[], page_size=10, sort_action="native",
                               style_table={"overflowX": "auto"}),
                            html.H4("Dettaglio task"),
                            html.Pre(id="dag-task-detail", className="bench-code-panel"),
                        ], className="bench-panel"),
                    ], className="bench-two-column"),
                ]),
                dcc.Tab(label="Validation Lab", value="metrics", children=[
                    html.Div([
                        html.Span("SPLIT · VALIDATION", className="bench-filter-chip"),
                        html.Span("3 retriever baseline", className="bench-filter-chip"),
                        html.Span("4 famiglie chunking", className="bench-filter-chip"),
                        html.Span("Top-10 · candidate pool 20", className="bench-filter-chip"),
                        html.Span(
                            "Metriche calcolate solo sugli artefatti disponibili",
                            className="bench-filter-meta",
                        ),
                    ], className="bench-filter-row"),
                    html.Div([
                        html.Span("I risultati provengono dagli artefatti persistiti nello split comparison / validation."),
                    ], className="bench-callout"),
                    html.Div([
                        html.H3("Freeze validation selection"),
                        html.P("Seleziona esplicitamente le configurazioni candidate da congelare. Il test consumerà esattamente questo insieme senza ri-selezionare in base ai risultati test."),
                        html.Div([
                            html.Div([
                                html.Label("Chunking"),
                                dcc.Dropdown(id="freeze-config-chunking", options=[{"label": configuration_label(r), "value": r["configuration_id"]} for r in configuration_rows["chunking"] if r["runnable"]], value=[], multi=True, searchable=True),
                            ]),
                            html.Div([
                                html.Label("Embedding"),
                                dcc.Dropdown(id="freeze-config-embedding", options=[{"label": configuration_label(r), "value": r["configuration_id"]} for r in embed_rows], value=[embed_rows[0]["configuration_id"]], multi=True, searchable=True),
                            ]),
                            *[
                                html.Div([
                                    html.Label(phase_labels[phase]),
                                    dcc.Dropdown(id=f"freeze-config-{phase}", options=[{"label": configuration_label(r), "value": r["configuration_id"]} for r in configuration_rows[phase] if r["runnable"]], value=[], multi=True, searchable=True),
                                ])
                                for phase in ("query_processing", "retrieval", "reranking", "prompting")
                            ],
                        ], className="bench-freeze-grid"),
                        html.Div([
                            html.Label("Metrica primaria utilizzata per la selezione"),
                            dcc.Input(id="freeze-primary-metric", type="text", value="retrieval.sentence_strict.metrics.ndcg", className="bench-text-input"),
                            html.Button("Freeze selection", id="freeze-selection", n_clicks=0),
                        ], className="bench-freeze-actions"),
                        html.Div(id="freeze-selection-result", className="bench-inline-summary"),
                    ], className="bench-panel bench-freeze-panel"),
                    html.Div([
                        html.H3("Protocollo di selezione chunker · panel fisso"),
                        html.P(
                            "Prepara un esperimento che esegue tutte le configurazioni Fixed, Recursive, Sentence e Semantic "
                            "con gli stessi tre baseline retrieval. Il pannello usa Top-10 e candidate pool 20; non è ancora "
                            "un confronto a budget token fisso e non va interpretato come Evidence Recall."
                        ),
                        html.Ul([html.Li(label) for label in panel_baseline_labels]),
                        html.Div([
                            html.Button("Prepara esperimento chunking × retrieval", id="prepare-chunking-panel", n_clicks=0),
                            html.Button("Congela i migliori 4 chunker per macro-media", id="freeze-chunking-panel", n_clicks=0),
                        ], className="bench-freeze-actions"),
                        html.Div(id="chunking-panel-action-status", className="bench-inline-summary"),
                        html.Div([
                            html.Label("Metrica primaria del panel"),
                            dcc.Dropdown(
                                id="chunking-panel-metric",
                                options=[
                                    {"label": "Recall@K", "value": "recall"},
                                    {"label": "nDCG@K", "value": "ndcg"},
                                ],
                                value="recall", clearable=False,
                            ),
                        ], style={"maxWidth": "250px", "marginTop": "12px"}),
                        dcc.Graph(id="chunking-panel-score-graph", style={"height": "380px"}),
                        dash_table.DataTable(
                            id="chunking-panel-score-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Dataset", "dataset"), ("Famiglia", "chunker"),
                                    ("Configurazione", "chunking_configuration_id"),
                                    ("Dense", "dense_score"), ("Dense 95% CI", "dense_ci"),
                                    ("BM25", "bm25_score"), ("BM25 95% CI", "bm25_ci"),
                                    ("Hybrid", "hybrid_score"), ("Hybrid 95% CI", "hybrid_ci"),
                                    ("Macro-media", "macro_score"), ("Macro 95% CI", "macro_ci"),
                                    ("Query comuni", "common_query_count"),
                                    ("Panel completo", "complete_panel"),
                                    ("Mancanti", "missing_retrievers"),
                                    ("Baseline duplicati", "duplicate_retrievers"),
                                    ("Baseline diversi", "changed_baselines"),
                                ]
                            ],
                            data=[], page_size=15, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                        html.H3("Confronto appaiato tra configurazioni"),
                        html.P(
                            "Differenza A − B calcolata sulle stesse query. La stima assegna peso uguale ai dataset e usa bootstrap gerarchico appaiato. Gli intervalli sono esplorativi: non è applicata una correzione per confronti multipli."
                        ),
                        dash_table.DataTable(
                            id="chunking-paired-comparison-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Famiglia", "chunker"),
                                    ("Configurazione A", "candidate_configuration_id"),
                                    ("Configurazione B", "reference_configuration_id"),
                                    ("Δ macro A − B", "delta_macro_score"),
                                    ("IC 95%", "delta_macro_ci"),
                                    ("Dataset", "dataset_count"),
                                    ("Query appaiate", "paired_query_count"),
                                    ("Query per dataset", "paired_query_count_by_dataset"),
                                    ("IC include 0", "ci_includes_zero"),
                                    ("Correzione multipli confronti", "multiple_comparison_adjustment"),
                                    ("Validità / nota", "comparison_note"),
                                ]
                            ],
                            data=[], page_size=12, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                    ], className="bench-panel"),
                    html.Div([
                        html.H3("Interazione chunker × retriever"),
                        html.P(
                            "Aggregazione delle metriche per query realmente persistite. La heatmap mostra il miglior valore osservato per coppia; i dettagli per configurazione restano nella tabella. Non sostituisce la selezione multi-retriever con panel congelata."
                        ),
                        html.Div([
                            html.Label("Metrica visualizzata"),
                            dcc.Dropdown(
                                id="retrieval-interaction-metric",
                                options=[
                                    {"label": "Recall", "value": "recall"},
                                    {"label": "nDCG", "value": "ndcg"},
                                ],
                                value="recall", clearable=False,
                            ),
                        ], style={"maxWidth": "260px", "marginBottom": "8px"}),
                        dcc.Graph(id="retrieval-interaction-matrix", style={"height": "420px"}),
                        dash_table.DataTable(
                            id="retrieval-interaction-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Chunker", "chunker"),
                                    ("Chunk config", "chunking_configuration_id"),
                                    ("Retriever", "retriever"),
                                    ("Retrieval config", "retrieval_configuration_id"),
                                    ("Query", "query_count"),
                                    ("Recall", "recall"),
                                    ("Recall 95% CI", "recall_ci"),
                                    ("Recall duplicate IDs", "recall_duplicate_query_count"),
                                    ("nDCG", "ndcg"),
                                    ("nDCG 95% CI", "ndcg_ci"),
                                    ("nDCG duplicate IDs", "ndcg_duplicate_query_count"),
                                    ("Latenza media (s)", "latency_s"),
                                ]
                            ],
                            data=[], page_size=12, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                    ], className="bench-panel"),
                    html.Div([
                        html.Div([
                            html.H3("Chunking · qualità e ranking"),
                            html.P("Indicatori di struttura e integrità calcolati sui chunk effettivamente prodotti."),
                        ], className="bench-panel-header"),
                        dcc.Graph(id="chunking-rank-graph", style={"height": "440px"}),
                    ], className="bench-panel"),
                    html.Div([
                        dcc.Graph(id="chunking-fragmentation-graph", style={"height": "390px"}),
                        dcc.Graph(id="chunking-preservation-graph", style={"height": "390px"}),
                        dcc.Graph(id="chunking-boundary-graph", style={"height": "390px"}),
                        dcc.Graph(id="chunking-runtime-graph", style={"height": "390px"}),
                        dcc.Graph(id="chunking-structure-graph", style={"height": "390px"}),
                        dcc.Graph(id="chunking-redundancy-graph", style={"height": "390px"}),
                    ], className="bench-three-column"),
                    html.Div([
                        html.H4("Idoneità e metriche per configurazione"),
                        dash_table.DataTable(
                            id="chunking-config-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Configurazione", "configurazione"), ("Stato", "stato"),
                                    ("Idonea downstream", "idonea"), ("Task", "task"),
                                    ("Chunk totali", "chunk_totali"), ("Min chunk/task", "min_chunk_per_task"),
                                    ("Soglia", "soglia"), ("Task sotto soglia", "task_sotto_soglia"),
                                    ("Esempi task", "task_esempio"), ("Gold integrity single", "gold_integrity_single"),
                                    ("Gold fragmentation", "gold_fragmentation"), ("Tempo (s)", "tempo_s"),
                                    ("Motivo esclusione", "motivo"),
                                ]
                            ],
                            data=[], page_size=15, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                    ], className="bench-panel"),
                    html.Div([
                        html.Div([
                            html.H3("Metriche delle altre fasi"),
                            html.P("Seleziona una fase per visualizzare la metrica primaria disponibile."),
                        ], className="bench-panel-header"),
                        dcc.Dropdown(
                            id="phase-analytics",
                            options=[
                                {"label": phase_labels.get(phase, phase.replace("_", " ").title()), "value": phase}
                                for phase in ("embedding", "query_processing", "retrieval", "reranking", "prompting")
                            ],
                            value="retrieval", clearable=False,
                        ),
                        dcc.Graph(id="phase-primary-graph", style={"height": "430px"}),
                    ], className="bench-panel"),
                ]),
                dcc.Tab(label="Test Results", value="test-results", children=[
                    html.Div(id="test-results-summary", className="bench-inline-summary"),
                    html.Div(id="test-results-kpis", className="bench-three-column"),
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Chunker × retriever · Test"),
                                html.P("Valori derivati esclusivamente dagli artefatti dello split Test."),
                            ], className="bench-panel-header"),
                            dcc.Graph(id="test-retrieval-matrix", style={"height": "390px"}),
                        ], className="bench-panel"),
                        html.Div([
                            html.H3("Protocollo di test"),
                            html.Span("SPLIT ISOLATO", className="bench-panel-tag"),
                            html.P(
                                "Sono incluse soltanto run confirmation che referenziano uno snapshot "
                                "Validation congelato. Nessuna selezione viene ripetuta sui risultati Test."
                            ),
                            html.P(
                                "Il delta Validation → Test usa bootstrap indipendente perché i due split "
                                "contengono query distinte. Sovrapposizioni e ID duplicati invalidano il delta "
                                "della metrica interessata."
                            ),
                            html.Button(
                                "Apri Validation Lab  →", id="test-open-validation",
                                n_clicks=0, className="bench-button-secondary",
                            ),
                        ], className="bench-panel"),
                    ], className="bench-results-grid"),
                    html.Div([
                        html.Div([
                            html.H3("Validation vs Test · configurazioni congelate"),
                            html.P(
                                "Confronto per configurazione e retriever. Gli intervalli sono soppressi "
                                "quando l'integrità della coorte non consente una stima valida."
                            ),
                        ], className="bench-panel-header"),
                        dash_table.DataTable(
                            id="test-validation-delta-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Chunker", "chunker"),
                                    ("Retriever", "retriever"),
                                    ("Chunk config", "chunking_configuration_id"),
                                    ("Retrieval config", "retrieval_configuration_id"),
                                    ("Validation Recall", "validation_recall"),
                                    ("Val n", "validation_recall_n"),
                                    ("Val 95% CI", "validation_recall_ci"),
                                    ("Test Recall", "test_recall"),
                                    ("Test n", "test_recall_n"),
                                    ("Test 95% CI", "test_recall_ci"),
                                    ("Δ Recall", "delta_recall"),
                                    ("Δ 95% CI", "delta_recall_ci"),
                                    ("Query overlap", "recall_cohort_overlap_count"),
                                    ("Validation nDCG", "validation_ndcg"),
                                    ("Val nDCG 95% CI", "validation_ndcg_ci"),
                                    ("Test nDCG", "test_ndcg"),
                                    ("Test nDCG 95% CI", "test_ndcg_ci"),
                                    ("Δ nDCG", "delta_ndcg"),
                                    ("Δ nDCG 95% CI", "delta_ndcg_ci"),
                                    ("nDCG overlap", "ndcg_cohort_overlap_count"),
                                    ("Nota", "comparison_note"),
                                ]
                            ],
                            data=[], page_size=12, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                    ], className="bench-panel"),
                    html.Div([
                        html.H3("Run di test registrate"),
                        html.P("Run confirmation e riferimenti agli snapshot Validation persistiti."),
                        dash_table.DataTable(
                            id="test-results-table",
                            columns=[
                                {"name": label, "id": key} for label, key in [
                                    ("Experiment ID", "experiment_id"), ("Dataset", "dataset"),
                                    ("Split", "split"), ("Stato", "status"),
                                    ("Validation source", "validation_experiment_id"),
                                    ("Selection ID", "selection_id"),
                                    ("Fasi completate", "phases_completed"),
                                    ("Artefatti", "artifact_count"), ("Completato", "completed_at"),
                                ]
                            ],
                            data=[], page_size=15, sort_action="native", filter_action="native",
                            style_table={"overflowX": "auto"},
                        ),
                    ], className="bench-panel"),
                ]),
                dcc.Tab(label="Pipeline Explorer", value="pipeline-explorer", children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Traccia della pipeline"),
                                html.P(
                                    "Seleziona prima un nodo e poi un task nella vista DAG / Lineage. "
                                    "Qui vengono mostrati soltanto input, output e metriche realmente persistiti."
                                ),
                            ]),
                            html.Button(
                                "Apri DAG / Lineage  →", id="pipeline-open-lineage",
                                n_clicks=0, className="bench-button-secondary",
                            ),
                        ], className="bench-panel-header"),
                        html.Div([
                            html.Div([
                                html.Span("NODO / CONFIGURAZIONE", className="bench-panel-tag"),
                                html.H4("Metadati del nodo"),
                                html.Div(id="pipeline-node-detail", className="bench-query-detail"),
                            ], className="bench-panel"),
                            html.Div([
                                html.Span("TASK / ARTEFATTI COLLEGATI", className="bench-panel-tag"),
                                html.H4("Dettaglio task"),
                                html.Div(id="pipeline-task-detail", className="bench-query-detail"),
                            ], className="bench-panel"),
                        ], className="bench-two-column"),
                    ], className="bench-panel"),
                ]),
                dcc.Tab(label="Artifacts", value="artifacts", children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                dcc.Input(
                                    id="artifact-search", type="text",
                                    placeholder="Cerca per ID, artefatto, fase o run",
                                    value="", className="bench-text-input",
                                ),
                                html.Button(
                                    "Apri DAG / Lineage  →", id="artifact-open-lineage",
                                    n_clicks=0, className="bench-button-secondary",
                                ),
                            ], className="bench-freeze-actions"),
                        ], className="bench-panel"),
                        html.Div([
                            html.Div([
                                html.Div([
                                    html.H3("Catalogo artefatti"),
                                    html.P("Catalogo costruito dai manifest della run selezionata e dei suoi branch."),
                                ], className="bench-panel-header"),
                                dash_table.DataTable(
                                    id="artifact-catalog-table",
                                    columns=[
                                        {"name": label, "id": key} for label, key in [
                                            ("Esperimento", "experiment_id"), ("Fase", "phase"),
                                            ("Artefatto", "artifact"), ("ID", "artifact_id"),
                                            ("Stato", "status"), ("Record", "records"),
                                            ("Configurazione", "configuration_id"),
                                            ("Input", "input_count"), ("Formato", "format"),
                                        ]
                                    ],
                                    data=[], page_size=20, sort_action="native", filter_action="native",
                                    style_table={"overflowX": "auto"},
                                ),
                            ], className="bench-panel"),
                            html.Div([
                                html.Span("DETTAGLIO METADATI", className="bench-panel-tag"),
                                html.H3("Artefatto selezionato", style={"marginTop": "12px"}),
                                html.Div(
                                    "Seleziona una riga del catalogo per visualizzare i metadati persistiti.",
                                    id="artifact-detail-summary",
                                    className="bench-inline-summary",
                                ),
                                html.Pre(id="artifact-detail", className="bench-code-panel"),
                                html.P(
                                    "La vista mostra il riferimento e i metadati del manifest. "
                                    "Non carica in memoria il payload completo dell'artefatto.",
                                    className="bench-panel-subtitle",
                                ),
                            ], className="bench-panel"),
                        ], className="bench-artifact-layout"),
                    ]),
                ]),
                dcc.Tab(label="Settings", value="settings", children=[
                    html.Div([
                        html.Div([
                            html.Div([
                                html.H3("Dataset e protocollo"),
                                html.P("Impostazioni caricate dalla configurazione YAML attiva."),
                            ], className="bench-panel-header"),
                            html.Div([
                                html.Div([
                                    html.Div("Dataset predefinito", className="bench-resource-label"),
                                    html.Div(str(config.settings.dataset_id), className="bench-resource-value"),
                                ], className="bench-resource-card"),
                                html.Div([
                                    html.Div("Revisione", className="bench-resource-label"),
                                    html.Div(str(config.settings.revision), className="bench-resource-value"),
                                ], className="bench-resource-card"),
                                html.Div([
                                    html.Div("Seed", className="bench-resource-label"),
                                    html.Div(str(config.settings.seed), className="bench-resource-value"),
                                ], className="bench-resource-card"),
                                html.Div([
                                    html.Div("Subsets", className="bench-resource-label"),
                                    html.Div(", ".join(config.settings.subsets), className="bench-resource-value"),
                                ], className="bench-resource-card"),
                            ], className="bench-three-column"),
                            html.H4("Split consentiti"),
                            html.Pre(
                                json.dumps(dict(config.settings.split_roles), ensure_ascii=False, indent=2),
                                className="bench-code-panel",
                            ),
                        ], className="bench-panel"),
                        html.Div([
                            html.Div([
                                html.H3("Modelli"),
                                html.P("Provider e identificativi effettivamente dichiarati nella configurazione."),
                            ], className="bench-panel-header"),
                            html.Div([
                                html.Div([
                                    html.Div("Embedding", className="bench-resource-label"),
                                    html.Pre(
                                        json.dumps(config.settings.embedding_model, ensure_ascii=False, indent=2, default=str),
                                        className="bench-code-inline",
                                    ),
                                ], className="bench-resource-card"),
                                html.Div([
                                    html.Div("LLM", className="bench-resource-label"),
                                    html.Pre(
                                        json.dumps(config.settings.llm, ensure_ascii=False, indent=2, default=str),
                                        className="bench-code-inline",
                                    ),
                                ], className="bench-resource-card"),
                            ], className="bench-two-column"),
                        ], className="bench-panel"),
                        html.Div([
                            html.H3("Preflight e configurazione completa"),
                            html.P("Valori risolti e controlli preflight, senza impostazioni dimostrative."),
                            html.Pre(
                                json.dumps({
                                    "dataset_id": config.settings.dataset_id,
                                    "dataset_revision": config.settings.revision,
                                    "subsets": list(config.settings.subsets),
                                    "split_roles": dict(config.settings.split_roles),
                                    "seed": config.settings.seed,
                                    "embedding_model": config.settings.embedding_model,
                                    "llm": config.settings.llm,
                                    "preflight": __import__(
                                        "ragbench.core.configuration",
                                        fromlist=["preflight"],
                                    ).preflight(config),
                                }, ensure_ascii=False, indent=2, default=str),
                                className="bench-code-panel",
                            ),
                        ], className="bench-panel"),
                    ]),
                ]),
            ],
        ),
        dcc.Store(id="active-experiment"),
        dcc.Interval(id="poll", interval=2000, n_intervals=0),
            ], className="bench-content"),
        ], className="bench-main"),
    ], className="bench-shell")

    @app.callback(
        Output("workspace-page-title", "children"),
        Output("workspace-page-eyebrow", "children"),
        Output("workspace-page-description", "children"),
        Output("workspace-experiment-context", "children"),
        Output("workspace-dataset-context", "children"),
        Output("overview-new-experiment", "style"),
        Input("studio-tabs", "value"),
        Input("active-experiment", "data"),
        Input("dataset", "value"),
    )
    def refresh_workspace_context(tab, active, selected_dataset):
        page_context = {
            "overview": (
                "Overview", "01 / MONITORAGGIO",
                "Monitora lo stato delle fasi, le configurazioni e gli artefatti persistiti.",
            ),
            "configuration": (
                "Experiment Studio", "02 / PROGETTAZIONE",
                "Configura un benchmark controllato, visualizza il carico previsto e avvia il run.",
            ),
            "dataset": (
                "Dataset", "03 / DATA UNDERSTANDING",
                "Esplora dimensioni, struttura dei documenti e copertura delle annotazioni del dataset selezionato.",
            ),
            "progress": (
                "Avanzamento", "03 / OPERAZIONI",
                "Controlla avanzamento delle fasi, stati dei nodi e attività recenti.",
            ),
            "lineage": (
                "DAG / Lineage", "04 / PROVENIENZA",
                "Segui le dipendenze tra configurazioni, run e artefatti persistiti.",
            ),
            "metrics": (
                "Validation Lab", "05 / ANALISI COMPARATIVA",
                "Valuta i candidati sullo split Validation e isola le configurazioni da congelare.",
            ),
            "test-results": (
                "Test Results", "06 / GENERALIZZAZIONE",
                "Confronta le configurazioni congelate sullo split Test, senza riottimizzare.",
            ),
            "pipeline-explorer": (
                "Pipeline Explorer", "07 / DIAGNOSTICA PER QUERY",
                "Ispeziona metadati dei nodi, input, output e metriche collegati ai task.",
            ),
            "artifacts": (
                "Artifacts", "08 / OUTPUT",
                "Cerca artefatti nei manifest e ispeziona i metadati effettivamente persistiti.",
            ),
            "settings": (
                "Settings", "09 / CONFIGURAZIONE",
                "Consulta dataset, modelli e impostazioni effettive del benchmark.",
            ),
        }
        title, eyebrow, description = page_context.get(
            tab, ("RAGBench", "RAG BENCHMARK PLATFORM", "Benchmark workspace")
        )
        experiment_id = (
            str(active.get("experiment_id") or "Nessuna run")
            if isinstance(active, Mapping) else "Nessuna run"
        )
        return (
            title, eyebrow, description, experiment_id,
            str(selected_dataset or config.settings.dataset_id),
            {"display": "inline-flex"} if tab in {"overview", "progress"} else {"display": "none"},
        )

    @app.callback(
        Output("studio-tabs", "value"),
        *[Output(button_id, "className") for _, button_id, _ in navigation],
        *[Input(button_id, "n_clicks") for _, button_id, _ in navigation],
        Input("overview-open-lineage", "n_clicks"),
        Input("overview-open-runs", "n_clicks"),
        Input("overview-new-experiment", "n_clicks"),
        Input("test-open-validation", "n_clicks"),
        Input("pipeline-open-lineage", "n_clicks"),
        Input("artifact-open-lineage", "n_clicks"),
        prevent_initial_call=True,
    )
    def navigate_workspace(*_clicks):
        import dash

        triggered = dash.callback_context.triggered_id
        shortcut_pages = {
            "overview-open-lineage": "lineage",
            "overview-open-runs": "progress",
            "overview-new-experiment": "configuration",
            "test-open-validation": "metrics",
            "pipeline-open-lineage": "lineage",
            "artifact-open-lineage": "lineage",
        }
        selected_page = shortcut_pages.get(triggered) or next(
            (page for _, button_id, page in navigation if button_id == triggered),
            "overview",
        )
        nav_classes = [
            "bench-nav-button is-active" if page == selected_page else "bench-nav-button"
            for _, _, page in navigation
        ]
        return (selected_page, *nav_classes)

    @app.callback(
        Output("overview-status", "children"),
        Output("overview-kpis", "children"),
        Output("overview-phase-table", "children"),
        Output("overview-recent-activity", "children"),
        Output("overview-diagnostics", "children"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
    )
    def refresh_overview(_tick, active):
        if not active:
            empty_banner = html.Div([
                html.Div("NESSUNA RUN SELEZIONATA", className="bench-banner-label"),
                html.Div(
                    "Avvia un esperimento per visualizzare metriche e avanzamento reali.",
                    className="bench-banner-title",
                ),
                html.Div(
                    "I valori compariranno dopo la persistenza dei primi manifest.",
                    className="bench-banner-foot",
                ),
            ], className="bench-run-banner-inner")
            empty_cards = [
                html.Div([
                    html.Div(label, className="bench-kpi-label"),
                    html.Div("—", className="bench-kpi-value"),
                    html.Div("Non disponibile senza una run selezionata", className="bench-kpi-foot"),
                ], className="bench-kpi-card")
                for label in ("Configurazioni", "Completate", "In esecuzione", "Artefatti")
            ]
            return (
                empty_banner,
                empty_cards,
                [html.Div("In attesa di un esperimento.", className="bench-empty-state")],
                html.Div("Nessuna attività persistita.", className="bench-empty-state"),
                html.Div(
                    "Non sono ancora presenti dati di esecuzione per questa sessione.",
                    className="bench-empty-state",
                ),
            )

        experiment_id = str(active.get("experiment_id") or "")
        if not experiment_id:
            message = html.Div("ID esperimento non valido.", className="bench-empty-state")
            return message, [], [], message, "Metadati non disponibili."

        snapshot = progress_snapshot(root, experiment_id)
        nodes = snapshot.get("nodes") or []
        phase_rows = snapshot.get("rows") or []
        metadata = snapshot.get("metadata") or {}
        statuses = {
            key: sum(1 for node in nodes if node.get("status") == key)
            for key in ("completed", "running", "failed", "skipped", "pending")
        }
        total_configs = len(nodes)
        artifact_count = sum(
            len((store_meta.get("stages") or {}))
            for _, store_meta in _stores(root, experiment_id)
        )
        status = str(metadata.get("status") or "starting")
        completed_pct = round(100 * statuses["completed"] / total_configs) if total_configs else 0
        banner = html.Div([
            html.Div([
                html.Div(f"{status.upper()}  /  {experiment_id}", className="bench-banner-label"),
                html.Div(
                    f"{metadata.get('subset', 'dataset non specificato')}  /  "
                    f"{metadata.get('split_role', 'split non specificato')}  /  "
                    f"seed {metadata.get('seed', '—')}",
                    className="bench-banner-title",
                ),
                html.Div(
                    f"{statuses['completed']} configurazioni completate  ·  "
                    f"{statuses['pending']} in attesa  ·  {statuses['running']} in corso  ·  "
                    f"{statuses['failed']} errori",
                    className="bench-banner-foot",
                ),
            ]),
            html.Div([
                html.Div([
                    html.Span("Configurazioni completate"),
                    html.Strong(f"{completed_pct}%"),
                ], className="bench-banner-progress-head"),
                html.Div([
                    html.Div(
                        style={"width": f"{completed_pct}%"},
                        className="bench-progress-fill",
                    ),
                ], className="bench-progress-track"),
            ], className="bench-banner-progress"),
        ], className="bench-run-banner-inner")

        cards = [
            html.Div([
                html.Div(label, className="bench-kpi-label"),
                html.Div(str(value), className="bench-kpi-value"),
                html.Div(foot, className="bench-kpi-foot"),
            ], className="bench-kpi-card")
            for label, value, foot in [
                ("Configurazioni", total_configs, "Nodi reali nel lineage"),
                ("Completate", statuses["completed"], "Configurazioni terminali riuscite"),
                ("In esecuzione", statuses["running"], "Stato registrato dal backend"),
                ("Artefatti", artifact_count, "Voci presenti nei manifest"),
            ]
        ]

        phase_names = {
            "chunking": "Chunking",
            "embedding": "Embedding",
            "query_processing": "Query Processing",
            "retrieval": "Retrieval",
            "reranking": "Reranking",
            "prompting": "Prompting",
        }
        phase_cards = []
        for index, phase in enumerate(PHASES, start=1):
            rows_for_phase = [row for row in phase_rows if row.get("phase") == phase]
            nodes_for_phase = [node for node in nodes if node.get("phase") == phase]
            if not rows_for_phase and not nodes_for_phase:
                continue
            total = sum(int(row.get("total") or 0) for row in rows_for_phase)
            completed = sum(int(row.get("completed") or 0) for row in rows_for_phase)
            observed_statuses = {str(node.get("status") or "pending") for node in nodes_for_phase}
            if "failed" in observed_statuses:
                phase_status = "failed"
            elif "running" in observed_statuses:
                phase_status = "running"
            elif total and completed >= total:
                phase_status = "completed"
            elif observed_statuses and observed_statuses.issubset({"skipped"}):
                phase_status = "skipped"
            else:
                phase_status = "pending"
            status_labels = {
                "completed": "✓ Completato",
                "running": "● In corso",
                "failed": "! Errore",
                "skipped": "Saltata",
                "pending": "In attesa",
            }
            phase_cards.append(html.Div([
                html.Div(f"{index:02d}", className="bench-phase-index"),
                html.Div(
                    phase_names.get(phase, phase.replace("_", " ").title()),
                    className="bench-phase-name",
                ),
                html.Div(
                    status_labels.get(phase_status, phase_status),
                    className=f"bench-phase-status is-{phase_status}",
                ),
            ], className=f"bench-phase-card is-{phase_status}"))

        diagnostics = [
            html.Div([
                html.Span(str(statuses[key]), className=f"bench-status-count bench-status-{key}"),
                html.Span(label),
            ], className="bench-diagnostic-row")
            for key, label in [
                ("completed", "Completate"),
                ("running", "In corso"),
                ("pending", "In coda / in attesa"),
                ("skipped", "Non idonee / skipped"),
                ("failed", "Errori"),
            ]
        ]
        failures = [
            node for node in nodes
            if node.get("status") in {"failed", "skipped"}
            and (node.get("failure_reason") or node.get("skip_reason"))
        ]
        if failures:
            diagnostics.append(html.H4("Motivi registrati"))
            diagnostics.extend(
                html.Div([
                    html.Strong(
                        f"{node.get('phase')}  ·  "
                        f"{node.get('configuration_id') or node.get('node_id')}"
                    ),
                    html.Div(
                        str(node.get("failure_reason") or node.get("skip_reason")),
                        className="bench-diagnostic-reason",
                    ),
                ], className="bench-diagnostic-item")
                for node in failures[:6]
            )
        else:
            diagnostics.append(
                html.Div(
                    "Nessun errore o motivo di skip registrato.",
                    className="bench-empty-state",
                )
            )

        def timestamp_for(node):
            timestamps = node.get("timestamps") or {}
            return str(timestamps.get("completed_at") or timestamps.get("started_at") or "")

        recent_nodes = sorted(nodes, key=timestamp_for, reverse=True)[:4]
        if recent_nodes:
            recent_activity = [
                html.Div([
                    html.Div([
                        html.Div(
                            f"{node.get('phase', 'Fase')}  ·  "
                            f"{node.get('configuration_id') or node.get('node_id')}",
                            className="bench-activity-main",
                        ),
                        html.Div(
                            str(node.get("branch") or node.get("experiment") or experiment_id)
                            + (f"  ·  {timestamp_for(node)}" if timestamp_for(node) else ""),
                            className="bench-activity-meta",
                        ),
                    ]),
                    html.Span(
                        str(node.get("status") or "unknown").replace("_", " ").title(),
                        className=f"bench-status-pill {node.get('status') or 'pending'}",
                    ),
                ], className="bench-activity-row")
                for node in recent_nodes
            ]
        else:
            recent_activity = html.Div(
                "Non ci sono ancora nodi persistiti per questa esecuzione.",
                className="bench-empty-state",
            )

        return banner, cards, phase_cards, recent_activity, diagnostics

    @app.callback(
        Output("phases", "value", allow_duplicate=True),
        Output("config-ids-chunking", "value", allow_duplicate=True),
        Output("config-ids-query_processing", "value", allow_duplicate=True),
        Output("config-ids-retrieval", "value", allow_duplicate=True),
        Output("config-ids-reranking", "value", allow_duplicate=True),
        Output("config-ids-prompting", "value", allow_duplicate=True),
        Output("config-ids-embedding", "value", allow_duplicate=True),
        Output("split-role", "value", allow_duplicate=True),
        Output("select-chunking", "value", allow_duplicate=True),
        Output("select-query", "value", allow_duplicate=True),
        Output("select-retrieval", "value", allow_duplicate=True),
        Output("select-reranking", "value", allow_duplicate=True),
        Output("studio-tabs", "value", allow_duplicate=True),
        Output("frozen-selection-load-status", "children"),
        Input("load-frozen-selection", "n_clicks"),
        State("selection-experiment-id", "value"),
        State("dataset", "value"),
        prevent_initial_call=True,
    )
    def load_frozen_test_selection(_click, selection_experiment_id, selected_dataset):
        if not selection_experiment_id:
            return (no_update,) * 13 + ("Inserisci l'ID dell'esperimento validation.",)
        try:
            from ragbench.experiments.protocol import load_validation_selection

            snapshot = load_validation_selection(root, str(selection_experiment_id).strip())
            if snapshot.get("dataset_subset") != str(selected_dataset or ""):
                raise ValueError(
                    "Il sotto-dataset selezionato non coincide con quello della validation congelata."
                )
            selected = {
                phase: list(ids)
                for phase, ids in (snapshot.get("selected_configurations") or {}).items()
            }
            phases = validate_phase_dependencies(tuple(selected))
            available_by_phase = {
                phase: {
                    str(row["configuration_id"])
                    for row in rows
                    if row.get("runnable", True)
                }
                for phase, rows in configuration_rows.items()
            }
            available_by_phase["embedding"] = {
                str(row["configuration_id"]) for row in embed_rows
            }
            for phase, config_ids in selected.items():
                if phase not in available_by_phase:
                    raise ValueError(f"Fase non supportata nello snapshot: {phase}.")
                missing_ids = set(config_ids) - available_by_phase[phase]
                if missing_ids:
                    raise ValueError(
                        f"Configurazioni {phase} non presenti nella griglia corrente: {sorted(missing_ids)}."
                    )
            retrieval_ids = selected.get("retrieval") or []
            retrieval_by_id = {
                str(row["configuration_id"]): row
                for row in generate_phase_configs(config, "retrieval")
            }
            dense_or_hybrid = any(
                retrieval_by_id.get(config_id, {}).get("strategy") in {"dense", "hybrid"}
                for config_id in retrieval_ids
            )
            if dense_or_hybrid and not selected.get("embedding"):
                raise ValueError(
                    "Lo snapshot contiene Dense/Hybrid ma non congela una configurazione embedding."
                )
            values = {
                phase: selected.get(phase, [])
                for phase in ("chunking", "query_processing", "retrieval", "reranking", "prompting")
            }
            embedding_ids = selected.get("embedding", [])
        except (ValueError, OSError) as exc:
            return (no_update,) * 13 + (f"Snapshot non caricato: {exc}",)
        total = sum(len(ids) for ids in selected.values())
        return (
            list(phases),
            values["chunking"],
            values["query_processing"],
            values["retrieval"],
            values["reranking"],
            values["prompting"],
            embedding_ids,
            "confirmation",
            "all",
            "all",
            "all",
            "all",
            "configuration",
            (
                f"Snapshot {snapshot['selection_id']} caricato · validation "
                f"{snapshot['experiment_id']} · {total} configurazioni congelate · "
                "nessun parametro può essere riottimizzato sul Test."
            ),
        )

    @app.callback(
        Output("phases", "value"),
        Output("config-ids-chunking", "value"),
        Output("config-ids-retrieval", "value"),
        Output("select-chunking", "value"),
        Output("split-role", "value"),
        Output("studio-tabs", "value", allow_duplicate=True),
        Output("chunking-panel-action-status", "children"),
        Input("prepare-chunking-panel", "n_clicks"),
        prevent_initial_call=True,
    )
    def prepare_chunking_panel(_click):
        if not panel_chunking_ids:
            return no_update, no_update, no_update, no_update, no_update, no_update, "La griglia non contiene configurazioni runnable delle quattro famiglie richieste."
        return (
            ["chunking", "retrieval"],
            panel_chunking_ids,
            list(panel_baseline_ids.values()),
            "all",
            "comparison",
            "configuration",
            (
                f"Panel preparato: {len(panel_chunking_ids)} configurazioni chunking · "
                "1 Dense + 1 BM25 + 1 Hybrid · selezione upstream = ALL."
            ),
        )

    @app.callback(
        Output("chunking-panel-score-graph", "figure"),
        Output("chunking-panel-score-table", "data"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
        Input("chunking-panel-metric", "value"),
    )
    def refresh_chunking_panel_scores(_tick, active, metric):
        if not active or not active.get("experiment_id"):
            return chunking_panel_score_figure([], metric or "recall"), []
        rows = retrieval_interaction_rows(root, str(active["experiment_id"]))
        scores = chunking_panel_scores(rows, metric or "recall")
        def format_ci(low, high):
            return f"[{low:.3f}, {high:.3f}]" if low is not None and high is not None else "n/a (n<2)"

        table = []
        for row in scores:
            table.append({
                "dataset": row.get("dataset"),
                "chunker": row.get("chunker"),
                "chunking_configuration_id": row.get("chunking_configuration_id"),
                "dense_score": round(row["dense_score"], 4) if row.get("dense_score") is not None else None,
                "dense_ci": format_ci(row.get("dense_ci_low"), row.get("dense_ci_high")),
                "bm25_score": round(row["bm25_score"], 4) if row.get("bm25_score") is not None else None,
                "bm25_ci": format_ci(row.get("bm25_ci_low"), row.get("bm25_ci_high")),
                "hybrid_score": round(row["hybrid_score"], 4) if row.get("hybrid_score") is not None else None,
                "hybrid_ci": format_ci(row.get("hybrid_ci_low"), row.get("hybrid_ci_high")),
                "macro_score": round(row["macro_score"], 4) if row.get("macro_score") is not None else None,
                "macro_ci": format_ci(row.get("macro_ci_low"), row.get("macro_ci_high")),
                "common_query_count": row.get("common_query_count"),
                "complete_panel": row.get("complete_panel"),
                "missing_retrievers": row.get("missing_retrievers"),
                "duplicate_retrievers": row.get("duplicate_retrievers"),
                "changed_baselines": row.get("changed_baselines"),
            })
        return chunking_panel_score_figure(rows, metric or "recall"), table

    @app.callback(
        Output("chunking-paired-comparison-table", "data"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
        Input("chunking-panel-metric", "value"),
    )
    def refresh_chunking_pairwise_comparisons(_tick, active, metric):
        if not active or not active.get("experiment_id"):
            return []
        rows = retrieval_interaction_rows(root, str(active["experiment_id"]))
        comparisons = chunking_panel_pairwise_comparisons(rows, metric or "recall")
        return [
            {
                **row,
                "delta_macro_score": (
                    round(row["delta_macro_score"], 4)
                    if row.get("delta_macro_score") is not None else None
                ),
                "delta_macro_ci": (
                    f"[{row['delta_ci_low']:.4f}, {row['delta_ci_high']:.4f}]"
                    if row.get("delta_ci_low") is not None and row.get("delta_ci_high") is not None
                    else "n/a"
                ),
                "paired_query_count_by_dataset": json.dumps(
                    row.get("paired_query_count_by_dataset") or {},
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
            for row in comparisons
        ]

    @app.callback(
        Output("chunking-panel-action-status", "children", allow_duplicate=True),
        Input("freeze-chunking-panel", "n_clicks"),
        State("active-experiment", "data"),
        State("chunking-panel-metric", "value"),
        prevent_initial_call=True,
    )
    def freeze_chunking_panel_winners(_click, active, metric):
        if not active or not active.get("experiment_id"):
            return "Avvia prima il benchmark validation con il panel fisso."
        experiment_id = str(active["experiment_id"])
        experiment_metadata = _metadata(root / experiment_id / "metadata.json")
        configuration_plan = experiment_metadata.get("configuration_plan") or {}
        rows = retrieval_interaction_rows(root, experiment_id)
        try:
            expected = validate_chunking_panel_coverage(
                configuration_plan,
                rows,
                panel_chunking_ids=panel_chunking_ids,
                panel_baseline_ids=panel_baseline_ids,
            )
        except ValueError as exc:
            return f"Snapshot non creato: {exc}."
        winners = chunking_panel_family_winners(rows, metric or "recall")
        expected_families = {"fixed", "recursive", "sentence", "semantic"}
        if set(winners) != expected_families:
            missing = sorted(expected_families - set(winners))
            return (
                "Snapshot non creato: panel incompleto o score non disponibile per "
                + ", ".join(missing)
                + ". Verifica le quattro famiglie e le tre baseline."
            )
        retrieval_ids = {
            str(value)
            for family_row in winners.values()
            for value in (family_row.get("retrieval_configuration_ids") or {}).values()
            if value
        }
        expected_retrieval_ids = expected["retrieval"]
        if retrieval_ids != expected_retrieval_ids:
            return (
                "Snapshot non creato: le configurazioni Dense/BM25/Hybrid osservate "
                "non corrispondono al panel baseline fissato nella griglia."
            )
        embedding_ids = expected["embedding"]
        selected = {
            "chunking": sorted(
                str(row["chunking_configuration_id"]) for row in winners.values()
            ),
            "retrieval": sorted(retrieval_ids),
            "embedding": sorted(embedding_ids),
        }
        try:
            from ragbench.experiments.protocol import freeze_experiment_selection

            snapshot = freeze_experiment_selection(
                root,
                experiment_id,
                selected_configurations=selected,
                primary_metric=f"chunking_panel.macro_retriever_{metric or 'recall'}",
                validation_run_ids=[experiment_id],
            )
        except (ValueError, OSError) as exc:
            return f"Snapshot non creato: {exc}"
        score = sum(float(row["macro_score"]) for row in winners.values()) / 4
        return (
            f"Vincitori congelati · selection {snapshot['selection_id']} · "
            f"macro-media famiglie={score:.4f} · "
            f"configurazioni: {sum(len(ids) for ids in selected.values())} · "
            "fonte validation immutabile."
        )

    @app.callback(
        Output("retrieval-interaction-matrix", "figure"),
        Output("retrieval-interaction-table", "data"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
        Input("retrieval-interaction-metric", "value"),
    )
    def refresh_retrieval_interactions(_tick, active, metric):
        if not active or not active.get("experiment_id"):
            return retrieval_matrix_figure([], metric or "recall"), []
        rows = retrieval_interaction_rows(root, str(active["experiment_id"]))
        def format_ci(low, high):
            return f"[{low:.3f}, {high:.3f}]" if low is not None and high is not None else "n/a (n<2)"

        table = [
            {
                "chunker": row.get("chunker"),
                "chunking_configuration_id": row.get("chunking_configuration_id"),
                "retriever": row.get("retriever"),
                "retrieval_configuration_id": row.get("retrieval_configuration_id"),
                "query_count": row.get("query_count"),
                "recall": round(row["recall"], 4) if row.get("recall") is not None else None,
                "recall_ci": format_ci(row.get("recall_ci_low"), row.get("recall_ci_high")),
                "recall_duplicate_query_count": row.get("recall_duplicate_query_count"),
                "ndcg": round(row["ndcg"], 4) if row.get("ndcg") is not None else None,
                "ndcg_ci": format_ci(row.get("ndcg_ci_low"), row.get("ndcg_ci_high")),
                "ndcg_duplicate_query_count": row.get("ndcg_duplicate_query_count"),
                "latency_s": round(row["latency_s"], 4) if row.get("latency_s") is not None else None,
            }
            for row in rows
        ]
        return retrieval_matrix_figure(rows, metric or "recall"), table

    @app.callback(
        Output("test-retrieval-matrix", "figure"),
        Output("test-validation-delta-table", "data"),
        Input("poll", "n_intervals"),
    )
    def refresh_test_comparisons(_tick):
        rows = validation_confirmation_comparison_rows(root)
        test_rows = [
            {
                "chunker": row.get("chunker"),
                "chunking_configuration_id": row.get("chunking_configuration_id"),
                "retriever": row.get("retriever"),
                "retrieval_configuration_id": row.get("retrieval_configuration_id"),
                "recall": row.get("test_recall"),
                "ndcg": row.get("test_ndcg"),
            }
            for row in rows
        ]
        def fmt_ci(low, high):
            return f"[{low:.3f}, {high:.3f}]" if low is not None and high is not None else "n/a"

        table = []
        for row in rows:
            table.append({
                "chunker": row.get("chunker"),
                "retriever": row.get("retriever"),
                "chunking_configuration_id": row.get("chunking_configuration_id"),
                "retrieval_configuration_id": row.get("retrieval_configuration_id"),
                "validation_recall": round(row["validation_recall"], 4) if row.get("validation_recall") is not None else None,
                "validation_recall_n": row.get("validation_recall_n"),
                "validation_recall_ci": fmt_ci(row.get("validation_recall_ci_low"), row.get("validation_recall_ci_high")),
                "test_recall": round(row["test_recall"], 4) if row.get("test_recall") is not None else None,
                "test_recall_n": row.get("test_recall_n"),
                "test_recall_ci": fmt_ci(row.get("test_recall_ci_low"), row.get("test_recall_ci_high")),
                "delta_recall": round(row["delta_recall"], 4) if row.get("delta_recall") is not None else None,
                "delta_recall_ci": fmt_ci(row.get("delta_recall_ci_low"), row.get("delta_recall_ci_high")),
                "recall_cohort_overlap_count": row.get("recall_cohort_overlap_count"),
                "recall_duplicate_query_count": row.get("recall_duplicate_query_count"),
                "validation_ndcg": round(row["validation_ndcg"], 4) if row.get("validation_ndcg") is not None else None,
                "validation_ndcg_ci": fmt_ci(row.get("validation_ndcg_ci_low"), row.get("validation_ndcg_ci_high")),
                "test_ndcg": round(row["test_ndcg"], 4) if row.get("test_ndcg") is not None else None,
                "test_ndcg_ci": fmt_ci(row.get("test_ndcg_ci_low"), row.get("test_ndcg_ci_high")),
                "delta_ndcg": round(row["delta_ndcg"], 4) if row.get("delta_ndcg") is not None else None,
                "delta_ndcg_ci": fmt_ci(row.get("delta_ndcg_ci_low"), row.get("delta_ndcg_ci_high")),
                "ndcg_cohort_overlap_count": row.get("ndcg_cohort_overlap_count"),
                "ndcg_duplicate_query_count": row.get("ndcg_duplicate_query_count"),
                "comparison_note": row.get("comparison_note"),
            })
        return retrieval_matrix_figure(test_rows, "recall"), table

    @app.callback(
        Output("test-results-summary", "children"),
        Output("test-results-kpis", "children"),
        Output("test-results-table", "data"),
        Input("poll", "n_intervals"),
    )
    def refresh_confirmation_results(_tick):
        rows = confirmation_run_rows(root)
        valid_runs = [
            row for row in rows
            if row.get("validation_experiment_id") and row.get("selection_id")
        ]
        artifact_total = sum(int(row.get("artifact_count") or 0) for row in rows)
        kpis = [
            ("Run Test", len(rows), "Run confirmation registrate"),
            ("Snapshot validati", len(valid_runs), "Riferimento a una selezione Validation"),
            ("Artefatti", artifact_total, "Voci nei manifest delle run Test"),
        ]
        cards = [
            html.Div([
                html.Div(label, className="bench-kpi-label"),
                html.Div(str(value), className="bench-kpi-value"),
                html.Div(foot, className="bench-kpi-foot"),
            ], className="bench-kpi-card")
            for label, value, foot in kpis
        ]
        return (
            f"{len(valid_runs)} di {len(rows)} run Test hanno uno snapshot Validation congelato.",
            cards,
            rows,
        )

    @app.callback(
        Output("progress-run-context", "children"),
        Output("progress-summary", "children"),
        Output("progress-activity", "children"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
    )
    def refresh_progress_overview(_tick, active):
        labels = [
            ("running", "In corso"),
            ("pending", "In coda"),
            ("completed", "Completate"),
            ("failed", "Errori"),
        ]
        if not active or not active.get("experiment_id"):
            return (
                "Nessuna esecuzione selezionata.",
                [
                    html.Div([
                        html.Div(label, className="bench-kpi-label"),
                        html.Div("—", className="bench-kpi-value"),
                        html.Div("In attesa di dati reali", className="bench-kpi-foot"),
                    ], className="bench-kpi-card")
                    for _, label in labels
                ],
                html.Div(
                    "Le attività compariranno quando saranno disponibili nodi persistiti.",
                    className="bench-empty-state",
                ),
            )
        experiment_id = str(active["experiment_id"])
        snapshot = progress_snapshot(root, experiment_id)
        nodes = snapshot.get("nodes") or []
        metadata = snapshot.get("metadata") or {}
        counts = {
            key: sum(1 for node in nodes if str(node.get("status") or "pending") == key)
            for key, _ in labels
        }
        run_context = (
            f"{experiment_id}  ·  {metadata.get('subset', 'dataset non specificato')}  ·  "
            f"{metadata.get('split_role', 'split non specificato')}  ·  "
            f"seed {metadata.get('seed', '—')}  ·  {snapshot.get('stores', 0)} store/branch"
        )
        cards = [
            html.Div([
                html.Div(label, className="bench-kpi-label"),
                html.Div(str(counts[key]), className="bench-kpi-value"),
                html.Div("Nodi nel lineage", className="bench-kpi-foot"),
            ], className="bench-kpi-card")
            for key, label in labels
        ]
        def node_timestamp(node):
            timestamps = node.get("timestamps") or {}
            return str(timestamps.get("completed_at") or timestamps.get("started_at") or "")
        recent = sorted(nodes, key=node_timestamp, reverse=True)[:8]
        activity = [
            html.Div([
                html.Div([
                    html.Div(
                        f"{node.get('phase', 'Fase')}  ·  "
                        f"{node.get('configuration_id') or node.get('node_id')}",
                        className="bench-activity-main",
                    ),
                    html.Div(
                        f"{node.get('branch') or node.get('experiment') or experiment_id}"
                        + (f"  ·  {node_timestamp(node)}" if node_timestamp(node) else ""),
                        className="bench-activity-meta",
                    ),
                ]),
                html.Span(
                    str(node.get("status") or "pending").replace("_", " ").title(),
                    className=f"bench-status-pill {node.get('status') or 'pending'}",
                ),
            ], className="bench-activity-row")
            for node in recent
        ] or [html.Div("Nessuna attività persistita.", className="bench-empty-state")]
        return run_context, cards, activity

    @app.callback(
        Output("artifact-catalog-table", "data"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
        Input("artifact-search", "value"),
    )
    def refresh_artifact_catalog(_tick, active, search):
        if not active:
            return []
        rows = artifact_catalog_rows(root, str(active.get("experiment_id") or ""))
        query = str(search or "").strip().casefold()
        if not query:
            return rows
        return [
            row for row in rows
            if query in " ".join(
                str(row.get(key) or "")
                for key in ("experiment_id", "phase", "artifact", "artifact_id", "configuration_id", "format")
            ).casefold()
        ]

    @app.callback(
        Output("artifact-detail-summary", "children"),
        Output("artifact-detail", "children"),
        Input("artifact-catalog-table", "active_cell"),
        Input("artifact-catalog-table", "derived_viewport_data"),
    )
    def show_artifact_detail(active_cell, rows):
        if not active_cell or not rows:
            return (
                "Seleziona un artefatto per visualizzare i metadati del manifest.",
                "Nessun artefatto selezionato.",
            )
        index = int(active_cell.get("row", -1))
        if not 0 <= index < len(rows):
            return "Artefatto non disponibile.", "Riga selezionata non presente nel catalogo."
        row = rows[index]
        detail = json.dumps(row, ensure_ascii=False, indent=2, default=str)
        return (
            f"{row.get('artifact_id') or row.get('artifact')}  ·  "
            f"{row.get('phase')}  ·  {row.get('status')}",
            detail,
        )

    @app.callback(
        Output("freeze-selection-result", "children"),
        Input("freeze-selection", "n_clicks"),
        State("active-experiment", "data"),
        State("freeze-config-chunking", "value"),
        State("freeze-config-embedding", "value"),
        State("freeze-config-query_processing", "value"),
        State("freeze-config-retrieval", "value"),
        State("freeze-config-reranking", "value"),
        State("freeze-config-prompting", "value"),
        State("freeze-primary-metric", "value"),
        prevent_initial_call=True,
    )
    def freeze_selection(
        _click, active, chunking, embedding, query_processing,
        retrieval, reranking, prompting, primary_metric,
    ):
        if not active or not active.get("experiment_id"):
            return "Avvia o seleziona un esperimento validation completato."
        selected = {
            phase: list(values or [])
            for phase, values in {
                "chunking": chunking,
                "embedding": embedding,
                "query_processing": query_processing,
                "retrieval": retrieval,
                "reranking": reranking,
                "prompting": prompting,
            }.items()
            if values
        }
        if not selected:
            return "Seleziona almeno una configurazione da congelare."
        try:
            from ragbench.experiments.protocol import freeze_experiment_selection

            snapshot = freeze_experiment_selection(
                root,
                str(active["experiment_id"]),
                selected_configurations=selected,
                primary_metric=str(primary_metric or "").strip(),
                validation_run_ids=[str(active["experiment_id"])],
            )
        except (ValueError, OSError) as exc:
            return f"Snapshot non creato: {exc}"
        return (
            f"Selection congelata · {snapshot['selection_id']} · "
            f"{sum(len(ids) for ids in snapshot['selected_configurations'].values())} configurazioni · "
            f"fonte validation {snapshot['experiment_id']}"
        )

    @app.callback(
        Output("studio-preview-dataset", "children"),
        Output("studio-preview-split", "children"),
        Output("studio-preview-phases", "children"),
        Output("studio-preview-configs", "children"),
        Output("studio-preview-samples", "children"),
        Input("dataset", "value"),
        Input("split-role", "value"),
        Input("samples", "value"),
        Input("phases", "value"),
        *[Input(f"config-ids-{phase}", "value") for phase in configurable_phases],
        Input("config-ids-embedding", "value"),
    )
    def refresh_studio_preview(dataset, split_role, samples, phases, *selected_values):
        selected_by_phase = dict(zip(configurable_phases, selected_values[:-1]))
        embedding_ids = selected_values[-1] or []
        active_phases = set(phases or [])
        phase_names = [
            phase_labels.get(phase, phase.replace("_", " ").title())
            for phase in PHASES if phase in active_phases
        ]
        configuration_count = 0
        for phase in configurable_phases:
            if phase not in active_phases:
                continue
            selected = selected_by_phase.get(phase) or []
            configuration_count += len(selected)
        selected_retrieval_ids = selected_by_phase.get("retrieval") or []
        retrieval_candidates = [
            row for row in configuration_rows["retrieval"]
            if row["configuration_id"] in set(selected_retrieval_ids)
        ]
        embedding_required = any(
            row.get("strategy") in {"dense", "hybrid"}
            for row in retrieval_candidates
        )
        if "embedding" in active_phases or embedding_required:
            configuration_count += len(embedding_ids)
        return (
            str(dataset or config.settings.dataset_id),
            str(split_role or "comparison").title(),
            ", ".join(phase_names) if phase_names else "Nessuna fase selezionata",
            str(configuration_count),
            "Tutti" if samples in (None, 0) else str(max(0, int(samples))),
        )

    @app.callback(
        Output("config-selection-summary", "children"),
        Input("phases", "value"),
        *[Input(f"config-ids-{phase}", "value") for phase in configurable_phases],
    )
    def update_configuration_selection_summary(phases, *selected_by_phase):
        active_phases = set(phases or [])
        parts = []
        for phase, selected_ids in zip(configurable_phases, selected_by_phase):
            if phase not in active_phases:
                description = "fase non selezionata"
            elif selected_ids:
                description = f"{len(selected_ids)} selezionate"
            else:
                description = "nessuna · selezione richiesta"
            parts.append(f"{phase_labels[phase]}: {description}")
        if "embedding" in active_phases:
            parts.append("Embedding: 1 configurazione fissa")
        return "Configurazioni previste · " + " | ".join(parts)

    @app.callback(
        Output("launch-message", "children"),
        Output("active-experiment", "data"),
        Input("start-run", "n_clicks"),
        State("dataset", "value"),
        State("split-role", "value"),
        State("samples", "value"),
        State("phases", "value"),
        State("config-ids-chunking", "value"),
        State("config-ids-query_processing", "value"),
        State("config-ids-retrieval", "value"),
        State("config-ids-reranking", "value"),
        State("config-ids-prompting", "value"),
        State("select-chunking", "value"),
        State("select-query", "value"),
        State("select-retrieval", "value"),
        State("select-reranking", "value"),
        State("selection-k", "value"),
        State("chunking-weights", "value"),
        State("chunking-pareto", "value"),
        State("disable-ragas", "value"),
        State("config-ids-embedding", "value"),
        State("selection-experiment-id", "value"),
        prevent_initial_call=True,
    )
    def start_run(
        _click, dataset, split_role, samples, phases,
        chunking_ids, query_ids, retrieval_ids, reranking_ids, prompting_ids,
        chunking, query, retrieval, reranking, k, chunking_weights,
        chunking_pareto, disable_ragas, embedding_ids, selection_experiment_id,
    ):
        try:
            ordered = validate_phase_dependencies(phases or [])
            selected_by_phase = {"chunking": chunking_ids, "query_processing": query_ids, "retrieval": retrieval_ids, "reranking": reranking_ids, "prompting": prompting_ids}
            missing = [phase for phase in ordered if phase != "embedding" and not selected_by_phase.get(phase)]
            if missing:
                raise ValueError("Seleziona almeno una configurazione runnable per: " + ", ".join(phase_labels.get(phase, phase) for phase in missing) + ". Una selezione vuota non significa tutte le configurazioni.")
            metric_weights = json.loads(chunking_weights or "{}")
            if not isinstance(metric_weights, dict):
                raise ValueError("I pesi chunking devono essere un oggetto JSON.")
            SelectionPolicy(metric_weights=metric_weights)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return str(exc), no_update
        with _LOCK:
            if any(not state.get("finished") for state in _ACTIVE.values()):
                return "È già attivo un benchmark in questo processo.", no_update
        experiment_id = ExperimentStore.new_experiment_id()
        requested_configurations = {
            "chunking": chunking_ids,
            "query_processing": query_ids,
            "retrieval": retrieval_ids,
            "reranking": reranking_ids,
            "prompting": prompting_ids,
        }
        requested_configurations["embedding"] = embedding_ids
        run_phases = list(ordered)
        if "retrieval" in run_phases:
            selected_retrieval = [
                row for row in configuration_rows["retrieval"]
                if not retrieval_ids or row["configuration_id"] in set(retrieval_ids)
            ]
            if any(row["strategy"] in {"dense", "hybrid"} for row in selected_retrieval) and "embedding" not in run_phases:
                run_phases = list(validate_phase_dependencies([*run_phases, "embedding"]))
        configuration_ids = {
            phase: list(selected_ids)
            for phase, selected_ids in requested_configurations.items()
            if selected_ids and phase in run_phases
        }
        if split_role == "confirmation":
            if not selection_experiment_id:
                return "Per eseguire il Test indica l'ID dell'esperimento validation congelato.", no_update
            if set(run_phases) != set(configuration_ids):
                return "Per il Test seleziona esplicitamente gli ID congelati per ogni fase, incluso Embedding se richiesto.", no_update
        elif selection_experiment_id:
            return "L'ID dello snapshot validation va compilato soltanto per lo split Test.", no_update
        args = {
            "experiment_id": experiment_id, "output_root": str(root),
            "config_dir": str(config_dir) if config_dir else None, "dataset": dataset,
            "split_role": split_role, "samples": max(0, int(samples or 0)), "phases": run_phases,
            "configuration_ids": configuration_ids,
            "selection_experiment_id": selection_experiment_id or None,
            "selection_modes": {"chunking": chunking, "query_processing": query,
                                "retrieval": retrieval, "reranking": reranking},
            "selection_k": max(1, int(k or 1)),
            "chunking_metric_weights": metric_weights,
            "chunking_pareto": "yes" in (chunking_pareto or []),
            "disable_ragas": "yes" in (disable_ragas or []),
        }
        with _LOCK:
            _ACTIVE[experiment_id] = {"finished": False, "error": None}
        threading.Thread(target=_worker, args=(args,), daemon=True, name=f"ragbench-{experiment_id}").start()
        return f"Benchmark avviato: {experiment_id}", {"experiment_id": experiment_id}

    @app.callback(
        Output("overview", "children"),
        Output("progress-table", "data"),
        Output("dag-table", "data"),
        Output("lineage-graph", "figure"),
        Output("phase-progress-graph", "figure"),
        Output("dag-status-summary", "children"),
        Output("chunking-rank-graph", "figure"),
        Output("chunking-fragmentation-graph", "figure"),
        Output("chunking-preservation-graph", "figure"),
        Output("chunking-boundary-graph", "figure"),
        Output("chunking-runtime-graph", "figure"),
        Output("chunking-structure-graph", "figure"),
        Output("chunking-redundancy-graph", "figure"),
        Output("chunking-config-table", "data"),
        Output("phase-primary-graph", "figure"),
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
        Input("phase-analytics", "value"),
    )
    def refresh(_tick, active, selected_phase):
        if not active:
            empty_chunks = chunking_figures([])
            return (
                "Nessun benchmark avviato da questa dashboard.",
                [], [], lineage_figure([]), phase_progress_figure([]),
                "In attesa di un esperimento.",
                empty_chunks["rank"], empty_chunks["fragmentation"],
                empty_chunks["preservation"], empty_chunks["boundary"],
                empty_chunks["runtime"], empty_chunks["structure"],
                empty_chunks["redundancy"], [],
                phase_primary_figure([], selected_phase or "retrieval"),
            )
        experiment_id = active["experiment_id"]
        stores = _stores(root, experiment_id)
        snapshot = progress_snapshot(root, experiment_id)
        analytics = build_live_analytics(root, experiment_id, stores)
        figures = chunking_figures(analytics["chunking"])
        chunking_by_node = {
            str(row.get("node_id")): row for row in analytics["chunking"]
        }
        visual_nodes = []
        for original_node in snapshot["nodes"]:
            node = dict(original_node)
            analytics_row = chunking_by_node.get(str(node.get("node_id")))
            if analytics_row:
                node.setdefault("skip_reason", analytics_row.get("skip_reason"))
                node["minimum_chunks_per_question"] = analytics_row.get(
                    "minimum_chunks_per_question"
                )
                node["required_minimum"] = analytics_row.get("required_minimum")
                node["under_minimum_task_count"] = analytics_row.get(
                    "under_minimum_task_count"
                )
            visual_nodes.append(node)
        with _LOCK:
            runtime = dict(_ACTIVE.get(experiment_id) or {})
        status = snapshot["metadata"].get("status", "starting")
        message = f"{experiment_id} · {status} · {snapshot['stores']} store/branch"
        if runtime.get("error"):
            message += " · " + runtime["error"]
        elif runtime.get("finished"):
            message += " · worker terminato"

        counts = {
            status: sum(1 for node in visual_nodes if node.get("status") == status)
            for status in ("completed", "running", "skipped", "failed", "pending")
        }
        status_cards = [
            html.Div([
                html.Div(label, style={"fontSize": "12px", "color": "#475569"}),
                html.Div(str(counts[key]), style={"fontSize": "26px", "fontWeight": "700"}),
            ], style={
                "padding": "12px", "border": "1px solid #e2e8f0",
                "borderRadius": "8px", "background": "white",
            })
            for key, label in [
                ("completed", "Completate"), ("running", "In esecuzione"),
                ("skipped", "Non idonee / skipped"), ("failed", "Fallite"),
                ("pending", "In attesa"),
            ]
        ]
        dag_rows = []
        for node in visual_nodes:
            timestamps = node.get("timestamps") or {}
            configuration = node.get("configuration") or {}
            dag_rows.append({
                "node_id": node.get("node_id"),
                "branch": node.get("branch") or node.get("experiment"),
                "phase": node.get("phase"),
                "configuration": json.dumps(configuration, ensure_ascii=False, default=str),
                "configuration_id": node.get("configuration_id"),
                "status": node.get("status"),
                "skip_reason": node.get("skip_reason") or node.get("failure_reason"),
                "min_chunks_per_task": node.get("minimum_chunks_per_question"),
                "required_minimum": node.get("required_minimum"),
                "under_minimum_tasks": node.get("under_minimum_task_count"),
                "parents": ", ".join(node.get("parent_node_ids") or []),
                "parent_node_ids": list(node.get("parent_node_ids") or []),
                "input_artifacts": len(node.get("input_artifact_ids") or []),
                "input_artifact_ids": list(node.get("input_artifact_ids") or []),
                "output_artifacts": len(node.get("output_artifact_ids") or []),
                "output_artifact_ids": list(node.get("output_artifact_ids") or []),
                "metrics_artifact": node.get("metrics_artifact_id"),
                "started_at": timestamps.get("started_at"),
                "completed_at": timestamps.get("completed_at"),
                "timestamps": dict(timestamps),
            })
        return (
            message,
            snapshot["rows"],
            dag_rows,
            lineage_figure(visual_nodes),
            phase_progress_figure(snapshot["rows"]),
            status_cards,
            figures["rank"],
            figures["fragmentation"],
            figures["preservation"],
            figures["boundary"],
            figures["runtime"],
            figures["structure"],
            figures["redundancy"],
            chunking_table_rows(analytics["chunking"]),
            phase_primary_figure(analytics["phases"], selected_phase or "retrieval"),
        )

    @app.callback(
        Output("dag-node-detail", "children"),
        Output("dag-task-table", "data"),
        Output("pipeline-node-detail", "children"),
        Input("dag-table", "active_cell"),
        State("dag-table", "derived_viewport_data"),
        State("active-experiment", "data"),
    )
    def show_dag_node(active_cell, rows, active):
        if not active_cell or not rows or not active:
            message = "Seleziona un nodo nella tabella DAG / Lineage per ispezionare input, output e dipendenze."
            return message, [], html.Div(message, className="bench-empty-state")
        index = int(active_cell.get("row", -1))
        if not 0 <= index < len(rows):
            message = "Nodo non disponibile."
            return message, [], html.Div(message, className="bench-empty-state")
        node = rows[index]
        tasks = load_node_task_records(root, active["experiment_id"], str(node["node_id"]))
        detail = json.dumps(node, ensure_ascii=False, indent=2, default=str)
        status = str(node.get("status") or "unknown")
        key_values = [
            ("Node ID", node.get("node_id")),
            ("Fase", node.get("phase")),
            ("Branch", node.get("branch")),
            ("Stato", status.replace("_", " ").title()),
            ("Artefatti input", node.get("input_artifacts")),
            ("Artefatti output", node.get("output_artifacts")),
            ("Artefatto metriche", node.get("metrics_artifact")),
            ("Avvio", node.get("started_at")),
            ("Completamento", node.get("completed_at")),
        ]
        try:
            configuration_detail = json.loads(node.get("configuration") or "{}")
        except (TypeError, ValueError):
            configuration_detail = node.get("configuration") or "Configurazione non disponibile"
        node_detail = html.Div([
            html.Div([
                html.Div([
                    html.Div("CONFIGURAZIONE", className="bench-node-title"),
                    html.Div(
                        str(node.get("configuration_id") or node.get("node_id")),
                        className="bench-node-id",
                    ),
                    html.Span(
                        status.replace("_", " ").title(),
                        className=f"bench-status-pill {status}",
                    ),
                ], className=f"bench-node-card {'is-running' if status == 'running' else 'is-failed' if status in {'failed', 'skipped'} else ''}"),
                html.Div([
                    html.Div([
                        html.Div(label, className="bench-resource-label"),
                        html.Div(str(value) if value not in (None, "") else "—", className="bench-resource-value"),
                    ], className="bench-resource-card")
                    for label, value in key_values
                ], className="bench-three-column"),
            ], className="bench-two-column"),
            html.Div([
                html.Div([
                    html.H4("Dipendenze upstream"),
                    html.Pre(
                        json.dumps(node.get("parent_node_ids") or [], ensure_ascii=False, indent=2),
                        className="bench-code-inline",
                    ),
                ], className="bench-resource-card"),
                html.Div([
                    html.H4("Artefatti di input"),
                    html.Pre(
                        json.dumps(node.get("input_artifact_ids") or [], ensure_ascii=False, indent=2),
                        className="bench-code-inline",
                    ),
                ], className="bench-resource-card"),
                html.Div([
                    html.H4("Artefatti di output"),
                    html.Pre(
                        json.dumps(node.get("output_artifact_ids") or [], ensure_ascii=False, indent=2),
                        className="bench-code-inline",
                    ),
                ], className="bench-resource-card"),
            ], className="bench-three-column"),
            html.Div([
                html.H4("Configurazione effettiva"),
                html.Pre(
                    json.dumps(configuration_detail, ensure_ascii=False, indent=2, default=str)
                    if isinstance(configuration_detail, (dict, list))
                    else str(configuration_detail),
                    className="bench-code-panel",
                ),
            ], className="bench-panel"),
            html.Div([
                html.Strong("Motivo / errore"),
                html.P(str(node.get("skip_reason") or "Nessun motivo di skip o errore registrato.")),
            ], className="bench-callout-danger" if node.get("skip_reason") else "bench-callout"),
            html.P(
                f"{len(tasks)} task leggibili dagli artefatti metriche collegati.",
                className="bench-panel-subtitle",
            ),
        ], className="bench-query-detail")
        return (
            detail,
            [
                {key: value for key, value in task.items() if key != "_record"}
                for task in tasks
            ],
            node_detail,
        )

    @app.callback(
        Output("dag-task-detail", "children"),
        Output("pipeline-task-detail", "children"),
        Input("dag-task-table", "active_cell"),
        State("dag-task-table", "derived_viewport_data"),
        State("dag-table", "active_cell"),
        State("dag-table", "derived_viewport_data"),
        State("active-experiment", "data"),
    )
    def show_dag_task(task_cell, task_rows, node_cell, node_rows, active):
        if (
            not task_cell or not task_rows or not node_cell or not node_rows or not active
        ):
            message = "Seleziona un task per visualizzare le metriche e gli artefatti collegati."
            return message, html.Div(message, className="bench-empty-state")
        task_index = int(task_cell.get("row", -1))
        node_index = int(node_cell.get("row", -1))
        if not 0 <= task_index < len(task_rows) or not 0 <= node_index < len(node_rows):
            message = "Task o nodo non disponibile."
            return message, html.Div(message, className="bench-empty-state")
        node_id = str(node_rows[node_index]["node_id"])
        tasks = load_node_task_records(root, active["experiment_id"], node_id)
        selected_id = task_rows[task_index].get("task_id")
        selected = next(
            (task for task in tasks if task.get("task_id") == selected_id),
            None,
        )
        if selected is None:
            message = "Task non presente negli artefatti metriche del nodo selezionato."
            return message, html.Div(message, className="bench-empty-state")
        record = selected.get("_record") or {}
        detail = json.dumps(record, ensure_ascii=False, indent=2, default=str)
        metrics = record.get("metrics") or {}
        artifacts = (record or {}).get("task_artifacts") or {}
        task_detail = html.Div([
            html.Div([
                html.Div([
                    html.Div("TASK ID", className="bench-resource-label"),
                    html.Div(str(selected.get("task_id") or selected_id), className="bench-resource-value"),
                ], className="bench-resource-card"),
                html.Div([
                    html.Div("STATO", className="bench-resource-label"),
                    html.Div(str(selected.get("status") or "unknown").title(), className="bench-resource-value"),
                ], className="bench-resource-card"),
                html.Div([
                    html.Div("TEMPO ESECUZIONE", className="bench-resource-label"),
                    html.Div(
                        f"{selected.get('execution_time_s')} s" if selected.get("execution_time_s") is not None else "—",
                        className="bench-resource-value",
                    ),
                ], className="bench-resource-card"),
            ], className="bench-three-column"),
            html.Div([
                html.H4("Metriche del task"),
                html.Pre(
                    json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
                    className="bench-code-panel",
                ),
            ], className="bench-panel"),
            html.Div([
                html.H4("Artefatti collegati"),
                html.Pre(
                    json.dumps(artifacts, ensure_ascii=False, indent=2, default=str),
                    className="bench-code-panel",
                ),
            ], className="bench-panel"),
        ], className="bench-query-detail")
        return detail, task_detail

    @app.callback(
        Output("dataset-profile-status", "children"),
        Output("dataset-profile-kpis", "children"),
        Output("dataset-profile-doc-length-graph", "figure"),
        Output("dataset-profile-task-structure-graph", "figure"),
        Output("dataset-profile-coverage-graph", "figure"),
        Output("dataset-profile-table", "data"),
        Input("dataset-profile-analyze", "n_clicks"),
        State("dataset-profile-subset", "value"),
        State("dataset-profile-split", "value"),
        State("dataset-profile-sample-limit", "value"),
        prevent_initial_call=True,
    )
    def analyze_dataset_profile(_click, subset, split, sample_limit):
        import plotly.graph_objects as go

        empty = go.Figure()
        empty.update_layout(template="plotly_white", margin={"l": 35, "r": 20, "t": 25, "b": 35})
        try:
            from ragbench.datasets.profile import load_dataset_profile

            allowed_profile_splits = {
                value for role, value in config.settings.split_roles.items()
                if role != "confirmation"
            }
            if str(split) not in allowed_profile_splits:
                raise ValueError("Lo split Test è riservato alla valutazione finale e non viene caricato nel profilo esplorativo.")
            profile = load_dataset_profile(
                str(subset),
                str(split),
                sample_limit=max(0, int(sample_limit or 0)),
                seed=config.settings.seed,
                dataset_id=config.settings.dataset_id,
                revision=config.settings.revision,
            )
        except Exception as exc:
            return (
                f"Analisi non riuscita: {type(exc).__name__}: {exc}",
                [],
                empty,
                empty,
                empty,
                [],
            )

        summary = profile["summary"]
        distributions = profile["distributions"]
        total = max(1, int(summary.get("tasks") or 0))
        cards = [
            ("Task", summary.get("tasks", 0), "Unità canoniche"),
            ("Documenti", summary.get("documents", 0), "Fonti nel corpus"),
            ("Frasi", summary.get("sentences", 0), "Frasi originali"),
            (
                "Task con gold",
                f"{summary.get('tasks_with_relevant_annotations', 0)} / {summary.get('tasks', 0)}",
                f"{summary.get('relevant_annotation_coverage', 0.0):.1%} di copertura",
            ),
        ]
        kpis = [
            html.Div([
                html.Div(label, className="bench-kpi-label"),
                html.Div(str(value), className="bench-kpi-value"),
                html.Div(foot, className="bench-kpi-foot"),
            ], className="bench-kpi-card")
            for label, value, foot in cards
        ]

        doc_lengths = distributions.get("document_words") or []
        length_figure = go.Figure()
        if doc_lengths:
            length_figure.add_trace(go.Histogram(x=doc_lengths, nbinsx=30, name="Documenti"))
        length_figure.update_layout(
            title="Distribuzione delle parole per documento",
            xaxis_title="Parole", yaxis_title="Numero documenti",
            template="plotly_white", margin={"l": 35, "r": 20, "t": 45, "b": 40},
        )

        structure_figure = go.Figure()
        structure_figure.add_trace(go.Histogram(
            x=distributions.get("documents_per_task") or [], name="Documenti / task", opacity=0.75
        ))
        structure_figure.add_trace(go.Histogram(
            x=distributions.get("sentences_per_task") or [], name="Frasi / task", opacity=0.65
        ))
        structure_figure.update_layout(
            title="Distribuzione della struttura per task",
            xaxis_title="Elementi per task", yaxis_title="Numero task",
            barmode="overlay", template="plotly_white",
            margin={"l": 35, "r": 20, "t": 45, "b": 40},
        )

        coverage_labels = ["Gold rilevante", "Gold utilizzato", "Reference verificata"]
        coverage_values = [
            int(summary.get("tasks_with_relevant_annotations") or 0),
            int(summary.get("tasks_with_utilized_annotations") or 0),
            int(summary.get("tasks_with_verified_reference") or 0),
        ]
        coverage_figure = go.Figure(go.Bar(
            x=coverage_labels, y=coverage_values,
            text=[f"{value}/{total} ({value / total:.1%})" for value in coverage_values],
            textposition="auto",
        ))
        coverage_figure.update_layout(
            title="Task con annotazioni disponibili",
            yaxis_title="Numero task", yaxis={"rangemode": "tozero"},
            template="plotly_white", margin={"l": 35, "r": 20, "t": 45, "b": 60},
        )
        status = (
            f"{profile['dataset'].upper()} · split {profile['split']} · "
            f"{summary.get('tasks', 0)} task analizzati · "
            f"dataset {profile.get('dataset_id')} · revision {profile.get('revision')}. "
            "Conteggi e distribuzioni sono descrittivi; le varianti gold non vengono fuse."
        )
        return status, kpis, length_figure, structure_figure, coverage_figure, profile["tasks"]

    return app


__all__ = ["create_app", "progress_snapshot", "validate_phase_dependencies"]
