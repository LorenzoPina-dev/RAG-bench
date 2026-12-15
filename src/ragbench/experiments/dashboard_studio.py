"""Interactive launcher and live progress monitor for staged RAGBench runs."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import PHASES, generate_phase_configs, load_benchmark_config
from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS, SelectionPolicy
from ragbench.storage.manager import ExperimentStore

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
        )
    except Exception as exc:
        with _LOCK:
            _ACTIVE[experiment_id]["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _LOCK:
            _ACTIVE[experiment_id]["finished"] = True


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
    app = Dash(__name__, title="RAGBench · Experiment Studio")

    app.layout = html.Div([
        html.H2("RAGBench · Experiment Studio"),
        html.P("Configura gli sweep e monitora i risultati appena gli artefatti vengono salvati."),
        html.Div([
            html.Div([html.Label("Dataset"), dcc.Dropdown(
                id="dataset", options=[{"label": x.upper(), "value": x} for x in config.settings.subsets],
                value=config.settings.subsets[0], clearable=False)]),
            html.Div([html.Label("Split"), dcc.Dropdown(
                id="split-role", options=[{"label": x.title(), "value": x} for x in config.settings.split_roles],
                value="comparison", clearable=False)]),
            html.Div([html.Label("Task (0 = tutti)"), dcc.Input(id="samples", type="number", min=0, value=20)]),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit,minmax(180px,1fr))", "gap": "12px"}),
        html.H3("Fasi"), dcc.Checklist(id="phases", options=phase_options,
            value=list(config.default_phases), inline=True),
        html.P("Le dipendenze upstream sono obbligatorie: il lancio viene bloccato se mancano gli artefatti richiesti."),
        html.H3("Configurazioni da eseguire per fase"),
        html.P(
            "Ogni fase ha il proprio selettore indipendente. Seleziona una o più "
            "configurazioni per eseguire solo quelle; lascia il menu vuoto per "
            "eseguire tutte le configurazioni runnable della fase. Il numero di "
            "elementi selezionati corrisponde al numero di configurazioni eseguite."
        ),
        html.Div([
            html.Div([
                html.Label(
                    f"{phase_labels[phase]} · "
                    f"{sum(bool(row['runnable']) for row in configuration_rows[phase])} configurazioni runnable"
                ),
                dcc.Dropdown(
                    id=f"config-ids-{phase}",
                    options=[{
                        "label": configuration_label(row),
                        "value": row["configuration_id"],
                        "disabled": not row["runnable"],
                    } for row in configuration_rows[phase]],
                    value=[],
                    multi=True,
                    placeholder="Vuoto = tutte le configurazioni runnable",
                    searchable=True,
                ),
            ])
            for phase in configurable_phases
        ], style={
            "display": "grid",
            "gridTemplateColumns": "repeat(auto-fit,minmax(320px,1fr))",
            "gap": "14px",
        }),
        html.P(
            f"Embedding: configurazione unica e fissa ({embed_model}); "
            "non esiste uno sweep multi-modello. La fase viene aggiunta automaticamente "
            "quando una configurazione Dense/Hybrid di Retrieval richiede i vettori."
        ),
        html.Div(id="config-selection-summary"),
        html.H3("Selezione upstream"),
        html.P("Chunking: ranking multi-metrica con fronti Pareto e pesi configurabili tramite SelectionPolicy. Query Processing: tutte le configurazioni proseguono sempre verso Retrieval."),
        html.Div([
            html.Div([html.Label(label), dcc.Dropdown(id=component, options=[
                {"label": "Top", "value": "top"}, {"label": "Best K", "value": "best_k"},
                {"label": "Tutte", "value": "all"}], value=default, clearable=False,
                disabled=(component == "select-query"))])
            for label, component, default in [
                ("Dopo chunking", "select-chunking", "best_k"),
                ("Dopo query processing (tutte)", "select-query", "all"),
                ("Dopo retrieval", "select-retrieval", "top"),
                ("Dopo reranking", "select-reranking", "top"),
            ]
        ] + [html.Div([html.Label("K"), dcc.Input(id="selection-k", type="number", min=1, value=3)])],
        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit,minmax(150px,1fr))", "gap": "10px"}),
        html.Label("Pesi delle metriche chunking (JSON)"),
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
        dcc.Checklist(id="disable-ragas", options=[{"label": "Disabilita RAGAS", "value": "yes"}], value=["yes"]),
        html.Button("Avvia benchmark", id="start-run"),
        html.Div(id="launch-message"), dcc.Store(id="active-experiment"),
        dcc.Interval(id="poll", interval=2000, n_intervals=0),
        html.H3("Progressione"),
        html.Div(id="overview"),
        dash_table.DataTable(id="progress-table", columns=[
            {"name": label, "id": key} for label, key in [
                ("Esperimento", "experiment"), ("Branch", "branch"), ("Fase", "phase"),
                ("Stato", "status"), ("Completate", "completed"), ("Totali", "total"),
                ("Avanzamento %", "percent"), ("Configurazioni completate", "configurations"),
            ]
        ], data=[], page_size=20, sort_action="native", style_table={"overflowX": "auto"}),
        html.H3("DAG / lineage"),
        dcc.Graph(id="lineage-graph"),
        dash_table.DataTable(id="dag-table", columns=[
            {"name": label, "id": key} for label, key in [
                ("Nodo", "node_id"), ("Branch", "experiment"), ("Fase", "phase"),
                ("Configurazione", "configuration_id"), ("Stato", "status"),
                ("Padri", "parent_node_ids"), ("Input", "input_artifact_ids"),
                ("Output", "output_artifact_ids"), ("Metriche", "metrics_artifact_id"),
                ("Config hash", "config_hash"),
            ]
        ], data=[], page_size=15, sort_action="native",
           style_table={"overflowX": "auto"}),
        html.Pre(id="dag-node-detail", style={"whiteSpace": "pre-wrap", "overflowX": "auto"}),
        html.H4("Task della configurazione selezionata"),
        dash_table.DataTable(id="dag-task-table", columns=[
            {"name": "Task ID", "id": "task_id"},
            {"name": "Stato", "id": "status"},
            {"name": "Tempo esecuzione (s)", "id": "execution_time_s"},
            {"name": "Metriche (JSON)", "id": "metrics"},
        ], data=[], page_size=10, sort_action="native",
           style_table={"overflowX": "auto"}),
        html.Pre(id="dag-task-detail", style={"whiteSpace": "pre-wrap", "overflowX": "auto"}),
    ], style={"fontFamily": "system-ui,sans-serif", "maxWidth": "1400px", "margin": "auto", "padding": "24px"})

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
                runnable_count = sum(
                    bool(row["runnable"]) for row in configuration_rows[phase]
                )
                description = f"tutte ({runnable_count})"
            parts.append(f"{phase_labels[phase]}: {description}")
        if "embedding" in active_phases:
            parts.append("Embedding: 1 configurazione fissa")
        return "Configurazioni previste · " + " | ".join(parts)

    @app.callback(Output("launch-message", "children"), Output("active-experiment", "data"),
                  Input("start-run", "n_clicks"), State("dataset", "value"),
                  State("split-role", "value"), State("samples", "value"), State("phases", "value"),
                  State("config-ids-chunking", "value"),
                  State("config-ids-query_processing", "value"),
                  State("config-ids-retrieval", "value"),
                  State("config-ids-reranking", "value"),
                  State("config-ids-prompting", "value"),
                  State("select-chunking", "value"),
                  State("select-query", "value"), State("select-retrieval", "value"),
                  State("select-reranking", "value"), State("selection-k", "value"),
                  State("chunking-weights", "value"), State("chunking-pareto", "value"),
                  State("disable-ragas", "value"), prevent_initial_call=True)
    def start_run(_click, dataset, split_role, samples, phases,
                  chunking_ids, query_ids, retrieval_ids, reranking_ids, prompting_ids,
                  chunking, query, retrieval, reranking, k, chunking_weights,
                  chunking_pareto, disable_ragas):
        try:
            ordered = validate_phase_dependencies(phases or [])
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
        configuration_ids = {
            phase: list(selected_ids)
            for phase, selected_ids in requested_configurations.items()
            if selected_ids and phase in ordered
        }
        args = {
            "experiment_id": experiment_id, "output_root": str(root),
            "config_dir": str(config_dir) if config_dir else None, "dataset": dataset,
            "split_role": split_role, "samples": max(0, int(samples or 0)), "phases": list(ordered),
            "configuration_ids": configuration_ids,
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
        Input("poll", "n_intervals"),
        Input("active-experiment", "data"),
    )
    def refresh(_tick, active):
        if not active:
            return "Nessun benchmark avviato da questa dashboard.", [], [], _lineage_figure([])
        experiment_id = active["experiment_id"]
        snapshot = progress_snapshot(root, experiment_id)
        with _LOCK:
            runtime = dict(_ACTIVE.get(experiment_id) or {})
        status = snapshot["metadata"].get("status", "starting")
        message = f"{experiment_id} · {status} · {snapshot['stores']} store/branch"
        if runtime.get("error"):
            message += " · " + runtime["error"]
        elif runtime.get("finished"):
            message += " · worker terminato"
        return message, snapshot["rows"], snapshot["nodes"], _lineage_figure(snapshot["nodes"])

    @app.callback(
        Output("dag-node-detail", "children"),
        Output("dag-task-table", "data"),
        Input("dag-table", "active_cell"),
        State("dag-table", "data"),
        State("active-experiment", "data"),
    )
    def show_dag_node(active_cell, rows, active):
        if not active_cell or not rows or not active:
            return (
                "Seleziona un nodo nella tabella per ispezionare gli artefatti e le dipendenze.",
                [],
            )
        index = int(active_cell.get("row", -1))
        if not 0 <= index < len(rows):
            return "Nodo non disponibile.", []
        node = rows[index]
        tasks = load_node_task_records(root, active["experiment_id"], str(node["node_id"]))
        return (
            json.dumps(node, ensure_ascii=False, indent=2, default=str),
            [
                {key: value for key, value in task.items() if key != "_record"}
                for task in tasks
            ],
        )

    @app.callback(
        Output("dag-task-detail", "children"),
        Input("dag-task-table", "active_cell"),
        State("dag-task-table", "data"),
        State("dag-table", "active_cell"),
        State("dag-table", "data"),
        State("active-experiment", "data"),
    )
    def show_dag_task(task_cell, task_rows, node_cell, node_rows, active):
        if (
            not task_cell or not task_rows or not node_cell or not node_rows or not active
        ):
            return "Seleziona un task per visualizzare le metriche complete."
        task_index = int(task_cell.get("row", -1))
        node_index = int(node_cell.get("row", -1))
        if not 0 <= task_index < len(task_rows) or not 0 <= node_index < len(node_rows):
            return "Task o nodo non disponibile."
        node_id = str(node_rows[node_index]["node_id"])
        tasks = load_node_task_records(root, active["experiment_id"], node_id)
        selected_id = task_rows[task_index].get("task_id")
        selected = next(
            (task for task in tasks if task.get("task_id") == selected_id),
            None,
        )
        return json.dumps(
            selected.get("_record") if selected else {},
            ensure_ascii=False, indent=2, default=str,
        )

    return app


__all__ = ["create_app", "progress_snapshot", "validate_phase_dependencies"]
