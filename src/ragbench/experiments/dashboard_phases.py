"""Interactive dashboard for staged multi-phase ExperimentStore artifacts."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any
import pandas as pd
import yaml
from ragbench.reporting.experiment_report import flatten_result_record
from ragbench.experiments.upstream_selection import rank_upstream_configurations

def _load_dashboard_settings(config_path: str | Path | None = None) -> dict[str, Any]:
    if config_path is None:
        candidates = [
            Path(__file__).resolve().parents[3] / "configs" / "dashboard" / "phases.yaml",
            Path(sys.prefix) / "share" / "ragbench" / "configs" / "dashboard" / "phases.yaml",
        ]
        path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    else:
        path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dashboard configuration not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    settings = payload.get("dashboard")
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain a 'dashboard' mapping.")
    return settings


def _experiment_dirs(root: Path, experiment_id: str) -> list[Path]:
    base = root / experiment_id
    if not (base / "metadata.json").is_file():
        raise FileNotFoundError(f"Experiment not found: {base}")
    found, pending, seen = [], [base], set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        found.append(current)
        metadata = json.loads((current / "metadata.json").read_text(encoding="utf-8"))
        for child_id in metadata.get("branch_experiments") or []:
            child = root / str(child_id)
            if (child / "metadata.json").is_file():
                pending.append(child)
    return found

def load_experiment_frame(root: str | Path, experiment_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = Path(root)
    frames, manifests = [], []
    for directory in _experiment_dirs(root, experiment_id):
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        manifests.append(metadata)
        for stage_key, stage in (metadata.get("stages") or {}).items():
            if not stage_key.endswith("/metrics") or stage.get("status") != "completed":
                continue
            phase = stage_key.split("/", 1)[0]
            # A child store copies its branching phase as provenance. Show that
            # source phase only in the parent store to avoid duplicate rows.
            if metadata.get("branch_from_phase") == phase:
                continue
            frame = pd.read_parquet(directory / stage["artifact"])
            if frame.empty:
                continue
            raw_records = frame.to_dict(orient="records")
            flat = pd.DataFrame([flatten_result_record(row) for row in raw_records])
            flat["metrics"] = [row.get("metrics") or {} for row in raw_records]
            flat["phase"] = phase
            flat["store_experiment_id"] = metadata.get("experiment_id")
            flat["branch_from_phase"] = metadata.get("branch_from_phase")
            flat["branch_configuration_id"] = metadata.get("branch_configuration_id")
            flat["parent_experiment_id"] = metadata.get("parent_experiment_id")
            flat["pipeline_branch"] = (
                f"{metadata.get('parent_experiment_id')}::{metadata.get('branch_from_phase')}::{metadata.get('branch_configuration_id')}"
                if metadata.get("branch_from_phase") else "root"
            )
            flat["dataset"] = metadata.get("subset")
            flat["split"] = metadata.get("split")
            frames.append(flat)
    if not frames:
        raise ValueError(f"No phase metrics artifacts found for experiment {experiment_id}.")
    return pd.concat(frames, ignore_index=True, sort=False), {
        "experiment_id": experiment_id, "stores": manifests,
    }

def _label_lookup(subset: pd.DataFrame) -> dict[str, str]:
    if "configuration_label" not in subset.columns or "configuration" not in subset.columns:
        return {}
    labels: dict[str, str] = {}
    for configuration, label in zip(subset["configuration"], subset["configuration_label"]):
        if pd.isna(configuration):
            continue
        text = "" if pd.isna(label) else str(label).strip()
        if text:
            labels[str(configuration)] = text
    return labels


def _configuration_options(subset: pd.DataFrame) -> list[dict[str, str]]:
    if "configuration" not in subset.columns:
        return []
    labels = _label_lookup(subset)
    configurations = sorted(subset["configuration"].dropna().astype(str).unique())
    return [
        {"label": labels.get(configuration, configuration), "value": configuration}
        for configuration in configurations
    ]


def best_configuration_per_strategy(
    frame: pd.DataFrame,
    phase: str,
    metric: str,
    *,
    aggregation: str = "mean",
) -> pd.DataFrame:
    """Choose the best configuration for each strategy by maximum value.

    Each configuration is first aggregated across its tasks; then, within a
    strategy, the configuration with the highest value is selected (not the
    average across configurations).
    """
    columns = [
        "phase", "strategy", "configuration", "configuration_label",
        "value", "n_configurations", "n_tasks",
    ]
    if frame is None or frame.empty or "phase" not in frame.columns or metric not in frame.columns:
        return pd.DataFrame(columns=columns)
    subset = frame[frame["phase"] == phase].copy()
    if subset.empty:
        return pd.DataFrame(columns=columns)
    subset["_value"] = pd.to_numeric(subset[metric], errors="coerce")
    subset = subset.dropna(subset=["_value"])
    if subset.empty:
        return pd.DataFrame(columns=columns)
    labels = _label_lookup(subset)
    subset["_label"] = [labels.get(str(c), str(c)) for c in subset["configuration"]]
    if "strategy" in subset.columns:
        subset["_strategy"] = (
            subset["strategy"].fillna("").astype(str).str.strip().replace("", "n/d")
        )
    else:
        subset["_strategy"] = "n/d"
    scores = (
        subset.groupby(["_strategy", "configuration", "_label"], sort=False)["_value"]
        .agg(aggregation)
        .reset_index()
    )
    task_counts = (
        subset.groupby("configuration")["task_id"].nunique().to_dict()
        if "task_id" in subset.columns else {}
    )
    rows = []
    for strategy, group in scores.groupby("_strategy", sort=True):
        candidates = group.dropna(subset=["_value"]).to_dict("records")
        if not candidates:
            continue
        winner = sorted(
            candidates,
            key=lambda row: (-float(row["_value"]), str(row["configuration"])),
        )[0]
        configuration = str(winner["configuration"])
        rows.append({
            "phase": phase,
            "strategy": str(strategy),
            "configuration": configuration,
            "configuration_label": str(winner["_label"]),
            "value": float(winner["_value"]),
            "n_configurations": int(len(group)),
            "n_tasks": int(task_counts.get(configuration, 0)),
        })
    return pd.DataFrame(rows, columns=columns)


def create_app(root: str | Path, experiment_id: str, config_path: str | Path | None = None):
    try:
        from dash import Dash, Input, Output, dcc, html, dash_table
        import plotly.express as px
    except ImportError as exc:
        raise RuntimeError(
            "Dashboard dependencies are missing. Install with `uv sync --extra plotly` and `uv pip install dash`."
        ) from exc
    frame, manifest = load_experiment_frame(root, experiment_id)
    settings = _load_dashboard_settings(config_path)
    phases = sorted(frame["phase"].dropna().unique().tolist())
    default_phase = settings.get("default_phase", phases[0])
    if default_phase not in phases:
        default_phase = phases[0]
    initial = frame[frame.phase == default_phase]
    numeric = [c for c in initial.select_dtypes(include="number").columns if initial[c].notna().any()]
    phase_settings = (settings.get("phases") or {}).get(default_phase, {})
    preferred = [name for name in phase_settings.get("default_metrics", []) if name in numeric]
    default_x = preferred[0] if preferred else (numeric[0] if numeric else "execution_time")
    default_y = preferred[1] if len(preferred) > 1 else (numeric[1] if len(numeric) > 1 else default_x)
    configurations = sorted(initial["configuration"].dropna().astype(str).unique())
    configuration_options = _configuration_options(initial)
    default_color = "configuration_label" if "configuration_label" in initial.columns else "configuration"
    app = Dash(__name__, title=str(settings.get("title") or f"RAGBench · {experiment_id}"))
    app.layout = html.Div([
        html.H2("RAGBench · Multi-phase experiment"),
        html.P(f"Experiment {experiment_id} · {len(manifest['stores'])} store/branch · {len(phases)} fasi · {len(frame)} risultati"),
        html.Div([
            html.Div([html.Label("Fase"), dcc.Dropdown(id="phase", options=[{"label": p, "value": p} for p in phases], value=default_phase, clearable=False)]),
            html.Div([html.Label("Metrica X"), dcc.Dropdown(id="metric-x", value=default_x)]),
            html.Div([html.Label("Metrica Y"), dcc.Dropdown(id="metric-y", value=default_y)]),
            html.Div([html.Label("Colore"), dcc.Dropdown(id="color", value=default_color)]),
            html.Div([html.Label("Configurazioni"), dcc.Dropdown(id="configs", multi=True, options=configuration_options, value=configurations)]),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(auto-fit,minmax(210px,1fr))", "gap": "12px"}),
        dcc.Tabs([
            dcc.Tab(label="Esplora", children=[
                dcc.Graph(id="scatter"),
                dash_table.DataTable(id="task-table", page_size=int(settings.get('page_size', 20)), sort_action="native", filter_action="native", style_table={"overflowX": "auto"}),
            ]),
            dcc.Tab(label="Confronta", children=[
                dcc.Dropdown(id="aggregation", options=[{"label": x, "value": x} for x in ["mean", "median", "min", "max", "std"]], value="mean", clearable=False),
                dcc.Graph(id="comparison"),
                dash_table.DataTable(id="comparison-table", page_size=int(settings.get('page_size', 20)), sort_action="native", style_table={"overflowX": "auto"}),
            ]),
            dcc.Tab(label="Miglior configurazione", children=[
                html.P("Per ogni strategia della fase selezionata sceglie la configurazione con il valore massimo della metrica Y (non la media tra configurazioni)."),
                dash_table.DataTable(id="best-table", page_size=int(settings.get('page_size', 20)), sort_action="native", style_table={"overflowX": "auto"}),
            ]),
            dcc.Tab(label="Selezione upstream", children=[
                html.P("Seleziona le configurazioni da passare alla fase successiva. Il ranking usa la metrica primaria dichiarata per la fase."),
                dcc.Dropdown(id="selection-mode", options=[{"label": "Top", "value": "top"}, {"label": "Best K", "value": "best_k"}, {"label": "Tutte", "value": "all"}], value=(settings.get("selection") or {}).get("default_mode", "top"), clearable=False),
                dcc.Input(id="selection-k", type="number", min=1, step=1, value=(settings.get("selection") or {}).get("default_k", 3)),
                html.Pre(id="selection-output", style={"whiteSpace": "pre-wrap"}),
            ]),
        ]),
    ], style={"fontFamily": "system-ui,sans-serif", "padding": "18px", "background": "#f6f7f9"})

    @app.callback(
        Output("metric-x", "options"), Output("metric-x", "value"),
        Output("metric-y", "options"), Output("metric-y", "value"),
        Output("color", "options"), Output("color", "value"),
        Output("configs", "options"), Output("configs", "value"), Input("phase", "value"),
    )
    def update_phase_controls(phase):
        subset = frame[frame.phase == phase]
        metrics = [c for c in subset.select_dtypes(include="number").columns if subset[c].notna().any()]
        options = [{"label": c, "value": c} for c in metrics]
        colors = [c for c in ["configuration_label", "configuration", "strategy", "pipeline_branch", "branch_configuration_id", "branch_from_phase"] if c in subset]
        config_values = sorted(subset.configuration.dropna().astype(str).unique())
        default_color = "configuration_label" if "configuration_label" in colors else ("configuration" if "configuration" in colors else (colors[0] if colors else None))
        return (options, metrics[0] if metrics else None, options,
                metrics[1] if len(metrics) > 1 else (metrics[0] if metrics else None),
                [{"label": c, "value": c} for c in colors], default_color,
                _configuration_options(subset), config_values)

    @app.callback(
        Output("scatter", "figure"), Output("task-table", "data"), Output("task-table", "columns"),
        Input("phase", "value"), Input("metric-x", "value"), Input("metric-y", "value"),
        Input("color", "value"), Input("configs", "value"),
    )
    def explore(phase, x, y, color, selected):
        subset = frame[frame.phase == phase].copy()
        if selected:
            subset = subset[subset.configuration.astype(str).isin(selected)]
        if not x or not y or x not in subset or y not in subset:
            return px.scatter(title="Metriche non disponibili per questa fase"), [], []
        if color in subset:
            subset[color] = subset[color].fillna("n/a").astype(str)
        hover_data = [c for c in ["task_id", "configuration_label", "configuration", "store_experiment_id"] if c in subset]
        fig = px.scatter(subset, x=x, y=y, color=color if color in subset else None,
                         hover_data=hover_data,
                         template="plotly_white", opacity=0.7)
        cols = [c for c in ["task_id", "configuration_label", "strategy", "pipeline_branch", "branch_configuration_id", x, y, "execution_time"] if c in subset]
        data = subset[cols].where(pd.notna(subset[cols]), None).to_dict("records")
        return fig, data, [{"name": c, "id": c} for c in cols]

    @app.callback(
        Output("comparison", "figure"), Output("comparison-table", "data"), Output("comparison-table", "columns"),
        Input("phase", "value"), Input("metric-y", "value"), Input("configs", "value"), Input("aggregation", "value"),
    )
    def compare(phase, metric, selected, aggregation):
        subset = frame[frame.phase == phase].copy()
        if selected:
            subset = subset[subset.configuration.astype(str).isin(selected)]
        if not metric or metric not in subset:
            return px.bar(title="Metrica non disponibile"), [], []
        group_columns = ([c for c in ["pipeline_branch"] if c in subset.columns]
                         + ["configuration"]
                         + ([c for c in ["configuration_label"] if c in subset.columns]))
        summary = subset.groupby(group_columns, sort=False)[metric].agg(aggregation).reset_index()
        x_column = "configuration_label" if "configuration_label" in summary.columns else "configuration"
        fig = px.bar(summary, x=x_column, y=metric, color="pipeline_branch" if "pipeline_branch" in summary else None,
                     barmode="group", template="plotly_white")
        display = summary.drop(columns=["configuration"]) if "configuration_label" in summary.columns else summary
        return fig, display.where(pd.notna(display), None).to_dict("records"), [{"name": c, "id": c} for c in display.columns]

    @app.callback(
        Output("best-table", "data"), Output("best-table", "columns"),
        Input("phase", "value"), Input("metric-y", "value"),
    )
    def best_per_strategy(phase, metric):
        table = best_configuration_per_strategy(frame, phase, metric)
        if table.empty:
            return [], []
        headers = {
            "phase": "Fase", "strategy": "Strategia", "configuration": "ID configurazione",
            "configuration_label": "Configurazione", "value": "Valore",
            "n_configurations": "Configurazioni nella strategia", "n_tasks": "N task",
        }
        return (
            table.where(pd.notna(table), None).to_dict("records"),
            [{"name": headers.get(c, c), "id": c} for c in table.columns],
        )

    @app.callback(
        Output("selection-output", "children"),
        Input("phase", "value"), Input("selection-mode", "value"), Input("selection-k", "value"),
    )
    def upstream_selection(phase, mode, k):
        subset = frame[(frame.phase == phase) & (frame.branch_from_phase != phase)]
        selections = {}
        labels = _label_lookup(subset)
        for store_id, store_rows in subset.groupby("store_experiment_id", sort=False):
            try:
                ranked = rank_upstream_configurations(store_rows.to_dict("records"), phase)
            except (ValueError, KeyError):
                continue
            chosen = ranked[:1] if mode == "top" else ranked[:max(1, int(k or 1))] if mode == "best_k" else ranked
            selections[str(store_id)] = {
                "selected_configuration_ids": [row["configuration_id"] for row in chosen],
                "ranking": [
                    {
                        **row,
                        "configuration_label": labels.get(
                            str(row.get("configuration_id")),
                            row.get("configuration_id"),
                        ),
                    }
                    for row in chosen
                ],
            }
        if not selections:
            return f"Selezione non disponibile: nessun risultato valutabile per {phase}."
        return json.dumps({
            "source_phase": phase, "mode": mode,
            "k": int(k or 1) if mode == "best_k" else None,
            "selection_by_branch": selections,
        }, ensure_ascii=False, indent=2)
    return app

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--results-dir", default="results/experiments")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args(argv)
    app = create_app(args.results_dir, args.experiment_id)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
