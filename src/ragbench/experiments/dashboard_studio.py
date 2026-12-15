"""Interactive launcher and live progress monitor for staged RAGBench runs."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

from ragbench.core.configuration import PHASES, generate_phase_configs, load_benchmark_config
from ragbench.experiments.upstream_selection import SelectionPolicy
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
        "retrieval": {"chunking", "embedding"},
        "reranking": {"chunking", "embedding", "retrieval"},
        "prompting": {"chunking", "embedding", "retrieval", "reranking"},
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
        pending.extend(
            child for child in root.glob(f"{experiment_id}__*")
            if _metadata(child / "metadata.json").get("parent_experiment_id") == experiment_id
        )
    return list(found.values())


def progress_snapshot(root: str | Path, experiment_id: str) -> dict[str, Any]:
    """Read the progress persisted by the phase engines and ExperimentStore."""
    stores = _stores(Path(root), experiment_id)
    rows: list[dict[str, Any]] = []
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
    return {"rows": rows, "metadata": root_meta, "stores": len(stores)}


def _worker(args: dict[str, Any]) -> None:
    experiment_id = args["experiment_id"]
    try:
        from ragbench.experiments.multiphase import run_benchmark_candidates
        policies = {
            phase: SelectionPolicy(mode=args["selection_modes"][phase], k=args["selection_k"])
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
        html.H3("Configurazioni"),
        html.Div([
            html.Div([html.Label("Fase"), dcc.Dropdown(id="config-phase", options=phase_options, value="chunking", clearable=False)]),
            html.Div([html.Label("Configurazioni runnable (vuoto = tutte)"), dcc.Dropdown(
                id="config-ids", options=[], value=[], multi=True)]),
            html.Button("Applica", id="apply-config"),
        ], style={"display": "grid", "gridTemplateColumns": "1fr 2fr auto", "gap": "10px"}),
        html.P(f"Embedding: configurazione unica, modello {embed_model}. Lo sweep multi-modello resta disattivato."),
        dcc.Store(id="config-selections", data={}), html.Pre(id="config-summary"),
        html.H3("Selezione upstream"),
        html.Div([
            html.Div([html.Label(label), dcc.Dropdown(id=component, options=[
                {"label": "Top", "value": "top"}, {"label": "Best K", "value": "best_k"},
                {"label": "Tutte", "value": "all"}], value=default, clearable=False)])
            for label, component, default in [
                ("Dopo chunking", "select-chunking", "best_k"),
                ("Dopo query processing", "select-query", "top"),
                ("Dopo retrieval", "select-retrieval", "top"),
                ("Dopo reranking", "select-reranking", "top"),
            ]
        ] + [html.Div([html.Label("K"), dcc.Input(id="selection-k", type="number", min=1, value=3)])],
        style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit,minmax(150px,1fr))", "gap": "10px"}),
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
    ], style={"fontFamily": "system-ui,sans-serif", "maxWidth": "1400px", "margin": "auto", "padding": "24px"})

    @app.callback(Output("config-ids", "options"), Output("config-ids", "value"),
                  Input("config-phase", "value"))
    def update_configurations(phase):
        rows = generate_phase_configs(config, phase)
        options = [{
            "label": f"{r['strategy']} · {r['configuration_id']}" +
                     ("" if r["runnable"] else f" · esclusa: {r['reason']}"),
            "value": r["configuration_id"], "disabled": not r["runnable"],
        } for r in rows]
        return options, []

    @app.callback(Output("config-selections", "data"), Output("config-summary", "children"),
                  Input("apply-config", "n_clicks"), State("config-phase", "value"),
                  State("config-ids", "value"), State("config-selections", "data"),
                  prevent_initial_call=True)
    def apply_config(_click, phase, selected, current):
        result = dict(current or {})
        if selected:
            result[phase] = list(selected)
        else:
            result.pop(phase, None)
        return result, json.dumps(result or {"default": "tutte le configurazioni runnable"}, ensure_ascii=False, indent=2)

    @app.callback(Output("launch-message", "children"), Output("active-experiment", "data"),
                  Input("start-run", "n_clicks"), State("dataset", "value"),
                  State("split-role", "value"), State("samples", "value"), State("phases", "value"),
                  State("config-selections", "data"), State("select-chunking", "value"),
                  State("select-query", "value"), State("select-retrieval", "value"),
                  State("select-reranking", "value"), State("selection-k", "value"),
                  State("disable-ragas", "value"), prevent_initial_call=True)
    def start_run(_click, dataset, split_role, samples, phases, selections,
                  chunking, query, retrieval, reranking, k, disable_ragas):
        try:
            ordered = validate_phase_dependencies(phases or [])
        except ValueError as exc:
            return str(exc), no_update
        with _LOCK:
            if any(not state.get("finished") for state in _ACTIVE.values()):
                return "È già attivo un benchmark in questo processo.", no_update
        experiment_id = ExperimentStore.new_experiment_id()
        args = {
            "experiment_id": experiment_id, "output_root": str(root),
            "config_dir": str(config_dir) if config_dir else None, "dataset": dataset,
            "split_role": split_role, "samples": max(0, int(samples or 0)), "phases": list(ordered),
            "configuration_ids": {p: ids for p, ids in (selections or {}).items() if p in ordered},
            "selection_modes": {"chunking": chunking, "query_processing": query,
                                "retrieval": retrieval, "reranking": reranking},
            "selection_k": max(1, int(k or 1)), "disable_ragas": "yes" in (disable_ragas or []),
        }
        with _LOCK:
            _ACTIVE[experiment_id] = {"finished": False, "error": None}
        threading.Thread(target=_worker, args=(args,), daemon=True, name=f"ragbench-{experiment_id}").start()
        return f"Benchmark avviato: {experiment_id}", {"experiment_id": experiment_id}

    @app.callback(Output("overview", "children"), Output("progress-table", "data"),
                  Input("poll", "n_intervals"), Input("active-experiment", "data"))
    def refresh(_tick, active):
        if not active:
            return "Nessun benchmark avviato da questa dashboard.", []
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
        return message, snapshot["rows"]

    return app


__all__ = ["create_app", "progress_snapshot", "validate_phase_dependencies"]
