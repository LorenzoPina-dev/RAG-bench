"""Dashboard interattiva per i risultati di chunking_study.py.

Uso:  python dashboard_chunking.py [cartella_run] [--port 8050]
Senza argomenti apre la run più recente in results/techqa/chunking_study.
"""
import argparse
import base64
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

REPO_ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?")
ap.add_argument("--port", type=int, default=8050)
args = ap.parse_args()
if args.run:
    RUN = Path(args.run)
else:
    runs = sorted(p for p in (REPO_ROOT / "results/techqa/chunking_study").iterdir()
                  if (p / "task_metrics.jsonl").exists())
    RUN = runs[-1]

# ---------------- dati ----------------
print("Carico", RUN)
with open(RUN / "task_metrics.jsonl", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
# se lo studio è stato ripreso, tiene l'ultima riga per (config, task)
rows = list({(r["config"], r["task_id"]): r for r in rows}.values())
VARIANTS = {(r["config"], r["task_id"]): r.get("gold_variants") or [] for r in rows}
df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows])
df["row_id"] = range(len(df))
df["task"] = df["sample_id"].astype(str) + " · " + df["task_id"].str[:8]

ID_COLS = {"row_id", "chunk_size"}
for c in df.columns:  # colonne numeriche con valori mancanti lette come object
    if df[c].dtype == object:
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum() and df[c].notna().any():
            df[c] = conv
METRICS = [c for c in df.columns if c not in ID_COLS
           and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
           and df[c].notna().any()]
CONFIGS = list(dict.fromkeys(df["config"]))
METHODS = list(dict.fromkeys(df["method"]))
TASKS = df.drop_duplicates("task_id").sort_values("task")[["task_id", "task"]].values.tolist()
DEFAULT = [m for m in ["gold_span_integrity_single_chunk", "gold_span_coverage", "token_duplication_rate",
                       "n_chunks", "average_chunk_length"] if m in METRICS] or METRICS[:4]

CHUNKS = defaultdict(list)
if (RUN / "chunks.jsonl.gz").exists():
    with gzip.open(RUN / "chunks.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            CHUNKS[(c["config"], c["task_id"])].append(c)
# rimuove duplicati da esecuzioni riprese (il file è scritto in append)
for key, lst in CHUNKS.items():
    CHUNKS[key] = list({c.get("chunk_id") or i: c for i, c in enumerate(lst)}.values())

# Testi originali, domande e frasi gold dal dataset (opzionale)
SAMPLES = {}
try:
    from ragbench.data import carica_ragbench, normalizza_campione

    for row in carica_ragbench(config="techqa", split="validation", num_samples=0,
                               strategy="all", dedup_questions=False):
        s = normalizza_campione(dict(row), dataset="techqa", split="validation")
        SAMPLES.setdefault(s.task_id, []).append(s)
    print("Dataset caricato: domande e frasi gold disponibili")
except Exception as exc:
    print("Dataset non disponibile, ricostruisco i documenti dai chunk:", exc)


def documents_for(task_id):
    """{doc_idx: testo}. Dal dataset, altrimenti ricostruito dagli offset di tutte le config."""
    if task_id in SAMPLES:
        docs = [d for d in SAMPLES[task_id][0].documents if str(d).strip()]
        return dict(enumerate(docs))
    parts = defaultdict(dict)
    for cfg in CONFIGS:
        for c in CHUNKS.get((cfg, task_id), []):
            if c.get("start_offset") is not None and c.get("text"):
                for i, ch in enumerate(c["text"]):
                    parts[c["doc_idx"]][c["start_offset"] + i] = ch
    return {d: "".join(chars.get(i, " ") for i in range(max(chars) + 1))
            for d, chars in sorted(parts.items()) if chars}


def gold_spans(task_id, doc_idx, text):
    spans = []
    variants = SAMPLES.get(task_id, [])
    keys = {k for s in variants for k in s.relevant_sentence_ids}
    for sent in (variants[0].metadata["sentences"] if variants else []):
        words = sent["sentence_text"].split()
        if sent["doc_idx"] == doc_idx and sent["sentence_id"] in keys and words:
            m = re.search(r"\s+".join(map(re.escape, words)), text)
            if m:
                spans.append(m.span())
    return spans


# ---------------- componenti ----------------
PALETTE = ["#ffd6a5", "#caffbf", "#9bf6ff", "#bdb2ff", "#ffc6ff", "#fdffb6"]
CARD = {"background": "white", "border": "1px solid #ddd", "borderRadius": "8px", "padding": "12px",
        "marginBottom": "12px"}
ROW = {"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "end"}


def dd(id_, options, value, label, multi=False, width=260, clearable=False):
    return html.Div([html.Label(label, style={"fontSize": "12px", "color": "#555"}),
                     dcc.Dropdown(id=id_, options=options, value=value, multi=multi, clearable=clearable)],
                    style={"minWidth": f"{width}px", "flex": "1" if multi else "0 0 auto"})


def table(id_=None, data=None, columns=None, **kw):
    data = data if data is not None else []
    columns = columns if columns is not None else (list(data[0]) if data else [])
    props = dict(data=data, columns=[{"name": c, "id": c} for c in columns], page_size=15,
                 sort_action="native", filter_action="native",
                 style_table={"overflowX": "auto"},
                 style_cell={"fontSize": "12px", "textAlign": "left", "maxWidth": "320px",
                             "overflow": "hidden", "textOverflow": "ellipsis"})
    props.update(kw)
    if id_:
        props["id"] = id_
    return dash_table.DataTable(**props)


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=4))


def run_files():
    return sorted(str(p.relative_to(RUN).as_posix()) for p in RUN.rglob("*")
                  if p.suffix in {".csv", ".json", ".jsonl", ".md", ".png"})


# ---------------- layout ----------------
app = Dash(__name__, title="Chunking study TechQA")

tab_explore = html.Div([
    html.Div([
        dd("x", METRICS, "average_chunk_length" if "average_chunk_length" in METRICS else METRICS[0], "Asse X"),
        dd("y", METRICS, DEFAULT[0], "Asse Y"),
        dd("color", ["config", "method", "chunk_size", "gold_evaluable"], "method", "Colore", width=160),
        dd("f-config", CONFIGS, [], "Configurazioni (vuoto = tutte)", multi=True),
    ], style={**ROW, **CARD}),
    html.Div([
        dcc.Graph(id="scatter", style={"height": "560px"}, config={"displaylogo": False}),
        html.Small("Un punto = un task in una configurazione. Trascina per il lazo (Shift per sommare "
                   "selezioni), doppio clic per azzerare. Clic su un punto per vederne i chunk."),
    ], style=CARD),
    html.Div([dd("sel-metrics", METRICS, DEFAULT, "Metriche da analizzare sulla selezione", multi=True)],
             style={**ROW, **CARD}),
    html.Div(id="selection", style=CARD),
    html.Div([html.H4("Esempi selezionati (clic su una riga per aprirne i chunk)"),
              table("sel-table", columns=["task", "config"], page_action="native")], style=CARD),
])

tab_compare = html.Div([
    html.Div([
        dd("cmp-metrics", METRICS, DEFAULT, "Metriche", multi=True),
        dd("cmp-config", CONFIGS, CONFIGS, "Configurazioni", multi=True),
        dd("agg", ["mean", "median", "min", "max", "std"], "mean", "Aggregazione", width=140),
        dd("kind", ["barre", "distribuzione", "heatmap"], "barre", "Vista", width=160),
    ], style={**ROW, **CARD}),
    html.Div(dcc.Graph(id="cmp-graph", config={"displaylogo": False}), style=CARD),
    html.Div(id="cmp-table", style=CARD),
])

tab_examples = html.Div([
    html.Div([
        dd("task", [{"label": t, "value": i} for i, t in TASKS], TASKS[0][0], "Task", width=320),
        dd("cfg-a", CONFIGS, CONFIGS[0], "Configurazione A"),
        dd("cfg-b", CONFIGS, CONFIGS[min(4, len(CONFIGS) - 1)], "Confronta con B", clearable=True),
        dd("doc", [], None, "Documento", width=140),
        html.Div([html.Label("Evidenzia solo il chunk n.", style={"fontSize": "12px", "color": "#555", "display": "block"}),
                  dcc.Input(id="only", type="number", min=0, step=1, placeholder="tutti",
                            style={"height": "32px", "width": "140px"})]),
    ], style={**ROW, **CARD}),
    html.Div(id="example"),
])

tab_data = html.Div([
    html.Div([dd("file", run_files(), "config_summary.csv", "File della run", width=520)], style={**ROW, **CARD}),
    html.Div(id="file-view", style=CARD),
])

app.layout = html.Div([
    html.H2("Chunking study · TechQA"),
    html.P(f"Run {RUN.name} · {df.task_id.nunique()} task · {len(CONFIGS)} configurazioni · {len(df)} risultati"),
    dcc.Tabs(id="tabs", value="explore", children=[
        dcc.Tab(tab_explore, label="Esplora e lazo", value="explore"),
        dcc.Tab(tab_compare, label="Confronta configurazioni", value="compare"),
        dcc.Tab(tab_examples, label="Esempi di chunking", value="examples"),
        dcc.Tab(tab_data, label="Tutti i dati", value="data"),
    ]),
], style={"fontFamily": "system-ui, sans-serif", "background": "#f6f7f9", "padding": "16px"})


# ---------------- callback ----------------
def filtered(configs):
    return df[df.config.isin(configs)] if configs else df


@app.callback(Output("scatter", "figure"), Output("scatter", "selectedData"), Input("x", "value"), Input("y", "value"),
              Input("color", "value"), Input("f-config", "value"))
def scatter(x, y, color, configs):
    data = filtered(configs).copy()
    data[color] = data[color].astype(str)
    fig = px.scatter(data, x=x, y=y, color=color, custom_data=["row_id"], hover_name="task",
                     hover_data={"config": True}, render_mode="webgl", opacity=0.65)
    fig.update_layout(dragmode="lasso", template="plotly_white", margin=dict(t=20))
    return fig, None  # cambiando assi o filtri la selezione si azzera


@app.callback(Output("selection", "children"), Output("sel-table", "data"), Output("sel-table", "columns"),
              Output("sel-table", "page_current"),
              Input("scatter", "selectedData"), Input("sel-metrics", "value"), Input("f-config", "value"),
              State("x", "value"), State("y", "value"))
def selection(selected, metrics, configs, x, y):
    base = filtered(configs)
    ids = [p["customdata"][0] for p in (selected or {}).get("points", []) if "customdata" in p]
    sel = base[base.row_id.isin(ids)] if ids else base
    metrics = metrics or DEFAULT
    stats = pd.DataFrame([{
        "metrica": m, "media selezione": sel[m].mean(), "media totale": base[m].mean(),
        "differenza": sel[m].mean() - base[m].mean(), "mediana": sel[m].median(), "dev.std": sel[m].std(),
        "min": sel[m].min(), "max": sel[m].max(), "valori": int(sel[m].count())} for m in metrics])
    by_cfg = sel.groupby("config", sort=False)[metrics].mean()
    by_cfg.insert(0, "punti", sel.groupby("config", sort=False).size())
    counts = sel.config.value_counts().rename_axis("config").reset_index(name="punti")
    title = (f"Selezione: {len(sel)} punti, {sel.task_id.nunique()} task distinti" if ids
             else f"Nessuna selezione: statistiche su tutti i {len(sel)} punti")
    children = [html.H4(title), table(data=records(stats)),
                dcc.Graph(figure=px.bar(counts, x="config", y="punti", template="plotly_white", height=300,
                                        title="Configurazioni presenti nella selezione")),
                html.H5("Medie della selezione per configurazione"),
                table(data=records(by_cfg.reset_index()))]
    cols = list(dict.fromkeys(["row_id", "task", "config", x, y, *metrics]))
    return children, records(sel[cols]), [{"name": c, "id": c} for c in cols], 0


@app.callback(Output("task", "value"), Output("cfg-a", "value"), Output("tabs", "value"),
              Output("sel-table", "active_cell"), Output("scatter", "clickData"),
              Input("sel-table", "active_cell"), Input("scatter", "clickData"),
              State("sel-table", "derived_viewport_data"), prevent_initial_call=True)
def open_example(cell, click, viewport):
    row_id = None
    if ctx.triggered_id == "sel-table" and cell and viewport:
        row_id = viewport[cell["row"]]["row_id"]
    elif ctx.triggered_id == "scatter" and click:
        row_id = click["points"][0]["customdata"][0]
    if row_id is None:
        return (no_update,) * 5
    r = df.iloc[int(row_id)]
    return r.task_id, r.config, "examples", None, None


@app.callback(Output("cmp-graph", "figure"), Output("cmp-table", "children"),
              Input("cmp-metrics", "value"), Input("cmp-config", "value"),
              Input("agg", "value"), Input("kind", "value"))
def compare(metrics, configs, agg, kind):
    metrics, configs = metrics or DEFAULT, configs or CONFIGS
    data = filtered(configs)
    wide = data.groupby("config", sort=False)[metrics].agg(agg)
    wrap = 2 if len(metrics) > 1 else 1
    n_rows = (len(metrics) + wrap - 1) // wrap
    height = max(500, 420 * n_rows)
    if kind == "heatmap":
        norm = (wide - wide.min()) / (wide.max() - wide.min()).replace(0, 1)
        fig = px.imshow(norm.T, aspect="auto", color_continuous_scale="Viridis",
                        labels={"color": "0-1 per riga"})
        fig.update_traces(customdata=wide.T.values, hovertemplate="%{x}<br>%{y}: %{customdata:.4f}<extra></extra>")
        height = max(450, 40 * len(metrics) + 200)
    else:
        source = data if kind == "distribuzione" else wide.reset_index()
        long = source.melt(id_vars="config", value_vars=metrics, var_name="metrica", value_name="valore")
        plot = px.box if kind == "distribuzione" else px.bar
        fig = plot(long, x="config", y="valore", color="config", facet_col="metrica", facet_col_wrap=wrap,
                   facet_row_spacing=min(0.3, 150 / height), facet_col_spacing=0.07)
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(showticklabels=True, tickangle=45, title_text="")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(showlegend=False)
    fig.update_layout(height=height, template="plotly_white")
    return fig, table(data=records(wide.reset_index()))


@app.callback(Output("doc", "options"), Output("doc", "value"), Input("task", "value"))
def doc_options(task_id):
    docs = list(documents_for(task_id))
    return [{"label": f"doc {d}", "value": d} for d in docs], docs[0] if docs else None


def highlight(text, chunks, gold, only=None):
    """Colora il testo per chunk; rosso = overlap, sottolineato = frase gold."""
    spans = [(c["start_offset"], c["end_offset"], i) for i, c in enumerate(chunks)
             if c.get("start_offset") is not None and only in (None, i)]
    cuts = sorted({0, len(text), *[p for s in spans for p in s[:2]], *[p for g in gold for p in g]})
    out, seen = [], set()
    for a, b in zip(cuts, cuts[1:]):
        inside = [i for s, e, i in spans if s <= a and b <= e]
        for i in inside:
            if i not in seen:
                seen.add(i)
                out.append(html.Sup(f"[{i}]", style={"color": "#555", "fontWeight": "bold"}))
        style = {}
        if len(inside) > 1:
            style["background"] = "#ff9e9e"
        elif inside:
            style["background"] = PALETTE[inside[0] % len(PALETTE)]
        if any(s <= a and b <= e for s, e in gold):
            style.update(textDecoration="underline", textDecorationThickness="3px", fontWeight="600")
        out.append(html.Span(text[a:b], style=style, title=", ".join(f"chunk {i}" for i in inside)))
    return out


@app.callback(Output("example", "children"), Input("task", "value"), Input("cfg-a", "value"),
              Input("cfg-b", "value"), Input("doc", "value"), Input("sel-metrics", "value"), Input("only", "value"))
def example(task_id, cfg_a, cfg_b, doc_idx, metrics, only):
    docs = documents_for(task_id)
    if doc_idx not in docs:
        return "Nessun testo disponibile per questo task."
    text, gold = docs[doc_idx], gold_spans(task_id, doc_idx, docs[doc_idx])
    head = []
    if task_id in SAMPLES:
        head.append(html.Div([html.B("Domanda: "), SAMPLES[task_id][0].question], style=CARD))
    columns = []
    for cfg in [c for c in (cfg_a, cfg_b) if c]:
        chunks = sorted((c for c in CHUNKS.get((cfg, task_id), []) if c.get("doc_idx") == doc_idx),
                        key=lambda c: (c.get("start_offset") is None, c.get("start_offset") or 0))
        match = df[(df.config == cfg) & (df.task_id == task_id)]
        info = []
        if len(match):
            info = [{"metrica": m, "valore": records(match[[m]])[0][m]} for m in (metrics or DEFAULT)]
        variants = [{k: v for k, v in item.items() if k != "reason"}
                    for item in VARIANTS.get((cfg, task_id), [])]
        columns.append(html.Div([
            html.H4(f"{cfg} · {len(chunks)} chunk in questo documento"),
            table(data=info),
            html.Details([html.Summary("Metriche gold per variante di annotazione"), table(data=records(pd.DataFrame(variants)))]),
            html.H5("Documento"),
            html.Div(highlight(text, chunks, gold, only), style={"whiteSpace": "pre-wrap", "lineHeight": "1.7",
                     "maxHeight": "600px", "overflowY": "auto", "fontSize": "13px"}),
            html.H5("Chunk"),
            html.Div([html.Details([
                html.Summary(f"[{i}] {c.get('n_tokens')} token · offset {c.get('start_offset')}–{c.get('end_offset')}"),
                html.Pre(c.get("text", ""), style={"whiteSpace": "pre-wrap",
                         "background": PALETTE[i % len(PALETTE)], "padding": "8px"})])
                for i, c in enumerate(chunks)], style={"maxHeight": "400px", "overflowY": "auto"}),
        ], style={**CARD, "flex": "1", "minWidth": "420px"}))
    legend = html.P("Colori = chunk · rosso = overlap tra chunk · sottolineato = frase gold (di almeno una variante di annotazione)"
                    + ("" if task_id in SAMPLES else " (non disponibile: dataset non caricato)"))
    return head + [legend, html.Div(columns, style={**ROW, "alignItems": "stretch"})]


@app.callback(Output("file-view", "children"), Input("file", "value"))
def file_view(name):
    if not name:
        return ""
    path = RUN / name
    if path.suffix == ".png":
        uri = base64.b64encode(path.read_bytes()).decode()
        return html.Img(src=f"data:image/png;base64,{uri}", style={"maxWidth": "100%"})
    if path.suffix == ".md":
        return dcc.Markdown(path.read_text(encoding="utf-8"))
    if path.suffix == ".csv":
        frame = pd.read_csv(path)
    elif path.suffix == ".jsonl":
        frame = pd.read_json(path, lines=True)
    else:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not (isinstance(obj, list) and obj and isinstance(obj[0], dict)):
            text = json.dumps(obj, indent=2, ensure_ascii=False)
            note = "\n… (troncato a 200.000 caratteri)" if len(text) > 200_000 else ""
            return html.Pre(text[:200_000] + note)
        frame = pd.DataFrame(obj)
    for c in frame.columns:
        if frame[c].dtype == object:
            frame[c] = frame[c].map(lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
    return [html.P(f"{len(frame)} righe × {len(frame.columns)} colonne"),
            table(data=records(frame), columns=list(frame.columns), export_format="csv", page_size=25)]


if __name__ == "__main__":
    print(f"Apri http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
