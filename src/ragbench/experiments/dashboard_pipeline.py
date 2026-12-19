"""Dashboard interattiva per ispezionare i log della pipeline RAG.

Legge i risultati JSON salvati in ``results/`` (e opzionalmente gli artifact
Parquet di un ExperimentStore) e mostra, per ogni run/task:
- chunking: come il testo viene diviso;
- embedding: PCA 3D di chunk+domanda (vettori ricalcolati e messi in cache);
- retrieval: top-k recuperati e perché (score, rank, match gold);
- rerank: lista prima/dopo;
- generation: prompt ricostruito, risposta ottenuta e riferimento atteso;
- metriche: ranking delle tecniche per classe/fase.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = RESULTS_DIR / ".dashboard_cache"

PHASE_ORDER = ["chunking", "query_processing", "retrieval", "reranking", "prompting", "context_budget", "baseline", "other"]


# ----------------------------- loading ---------------------------------

def _safe_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _infer_phase(name: str, payload: dict[str, Any]) -> str:
    cfg = payload.get("config") or {}
    exp = str(payload.get("esperimento") or name.split("__")[0] or "").lower()
    for phase in PHASE_ORDER:
        if phase == exp or exp.startswith(phase):
            return phase
    # heuristic from config
    if cfg.get("query_transform") and not cfg.get("retrieval_only", True):
        # could be query processing or prompting; trust experiment name first
        pass
    if "chunking" in name:
        return "chunking"
    if "retrieval" in name:
        return "retrieval"
    if "rerank" in name:
        return "reranking"
    if "prompt" in name:
        return "prompting"
    if "query" in name:
        return "query_processing"
    return exp or "other"


def discover_runs(results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    results_dir = Path(results_dir)
    runs: list[dict[str, Any]] = []
    seen: set[str] = set()
    candidates = list(results_dir.glob("*__*.json")) + list((results_dir / "runs").glob("*/results.json"))
    for path in sorted(candidates):
        data = _safe_json(path)
        if not isinstance(data, dict) or "config" not in data:
            continue
        run_id = str(data.get("run_id") or path.stem)
        if run_id in seen:
            continue
        seen.add(run_id)
        cfg = data.get("config") or {}
        phase = _infer_phase(path.name, data)
        label = f"[{phase}] {cfg.get('nome') or path.stem}  ({run_id[:18]})"
        runs.append({
            "run_id": run_id,
            "label": label,
            "path": str(path),
            "phase": phase,
            "config_name": str(cfg.get("nome") or path.stem),
            "experiment": str(data.get("esperimento") or phase),
            "dataset": str((data.get("manifest") or {}).get("dataset_subset") or (data.get("manifest") or {}).get("config", {}).get("nome") or ""),
            "num_samples": data.get("num_campioni"),
        })
    # newest-ish first by filename/path
    runs.sort(key=lambda r: (PHASE_ORDER.index(r["phase"]) if r["phase"] in PHASE_ORDER else 99, r["config_name"], r["run_id"]))
    return runs


def load_run(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = _safe_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Run non leggibile: {path}")
    data["_path"] = str(path)
    data["_phase"] = _infer_phase(path.name, data)
    return data


def load_phase_parquet_metrics(experiments_root: Path) -> pd.DataFrame:
    frames = []
    if not experiments_root.exists():
        return pd.DataFrame()
    for meta_path in experiments_root.glob("*/metadata.json"):
        meta = _safe_json(meta_path)
        if not meta:
            continue
        exp_dir = meta_path.parent
        for stage_key, stage in (meta.get("stages") or {}).items():
            if not stage_key.endswith("/metrics") or stage.get("status") != "completed":
                continue
            p = exp_dir / str(stage.get("artifact", ""))
            if not p.exists():
                continue
            try:
                frame = pd.read_parquet(p)
            except Exception:
                continue
            if frame.empty:
                continue
            frame["phase"] = stage_key.split("/", 1)[0]
            frame["experiment_id"] = meta.get("experiment_id")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()


# ----------------------------- metrics ---------------------------------

def _flatten_numeric(prefix: str, obj: Any, out: dict[str, float]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten_numeric(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if np.isfinite(float(obj)):
            out[prefix] = float(obj)


def flatten_metrics(payload: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ["retrieval", "chunking", "embedding", "query_processing", "reranking", "generation_metrics", "performance"]:
        val = payload.get(key)
        if isinstance(val, dict):
            _flatten_numeric(key, val, out)
    # common convenient aliases (support both naming styles)
    aliases = {
        "s_ndcg": ["retrieval.sentence_strict.metriche.ndcg.mean", "retrieval.sentence.metriche.ndcg.mean", "retrieval.sentence_strict.metrics.ndcg"],
        "s_recall": ["retrieval.sentence_strict.metriche.recall.mean", "retrieval.sentence.metriche.recall.mean", "retrieval.sentence_strict.metrics.recall"],
        "s_precision": ["retrieval.sentence_strict.metriche.precision.mean", "retrieval.sentence.metriche.precision.mean", "retrieval.sentence_strict.metrics.precision"],
        "s_f1": ["retrieval.sentence_strict.metriche.f1.mean", "retrieval.sentence.metriche.f1.mean", "retrieval.sentence_strict.metrics.f1"],
        "s_mrr": ["retrieval.sentence_strict.metriche.mrr.mean", "retrieval.sentence.metriche.mrr.mean", "retrieval.sentence_strict.metrics.mrr"],
        "s_map": ["retrieval.sentence_strict.metriche.map.mean", "retrieval.sentence.metriche.map.mean", "retrieval.sentence_strict.metrics.map"],
        "s_hit": ["retrieval.sentence_strict.metriche.hit_rate.mean", "retrieval.sentence.metriche.hit_rate.mean", "retrieval.sentence_strict.metrics.hit_rate"],
        "c_ndcg": ["retrieval.chunk_strict.metriche.ndcg.mean", "retrieval.chunk.metriche.ndcg.mean", "retrieval.chunk_strict.metrics.ndcg"],
        "c_recall": ["retrieval.chunk_strict.metriche.recall.mean", "retrieval.chunk.metriche.recall.mean", "retrieval.chunk_strict.metrics.recall"],
        "gen_f1": ["generation_metrics.token_f1.mean", "generation_metrics.token_f1"],
        "gen_precision": ["generation_metrics.token_precision.mean", "generation_metrics.token_precision"],
        "gen_recall": ["generation_metrics.token_recall.mean", "generation_metrics.token_recall"],
        "latency_s": ["performance.total_observed_mean_s", "performance.total_mean_s", "performance.full_pipeline_observed_mean_s"],
    }
    for alias, candidates in aliases.items():
        for src in candidates:
            if src in out:
                out[alias] = out[src]
                break
    return out


def collect_metric_rows(runs: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for meta in runs:
        data = load_run(meta["path"])
        flat = flatten_metrics(data)
        row = {
            "phase": meta["phase"],
            "config": meta["config_name"],
            "run_id": meta["run_id"],
            "experiment": meta["experiment"],
            "n": data.get("num_campioni"),
        }
        row.update(flat)
        rows.append(row)
    return pd.DataFrame(rows)


PHASE_PRIMARY = {
    "chunking": [
        "chunking.gold_integrity.gold_sentence_integrity.mean", "chunking.gold_integrity.complete_gold_sentence_preservation.mean",
        "chunking.dimensional.size_compliance_rate.mean", "chunking.gold_coverage.gold_span_coverage.mean",
        "s_ndcg", "s_recall",
    ],
    "retrieval": ["s_ndcg", "s_map", "s_mrr", "s_f1", "s_recall", "s_precision", "s_hit", "c_ndcg", "c_recall"],
    "reranking": ["s_ndcg", "s_map", "s_mrr", "s_f1", "s_recall", "s_precision", "s_hit", "retrieval.reranking_deltas.sentence_strict.metriche.ndcg.mean"],
    "query_processing": ["s_ndcg", "s_recall", "query_processing.jaccard_original_vs_transformed.mean"],
    "prompting": ["gen_f1", "gen_recall", "gen_precision", "generation_metrics.answer_token_count.mean"],
    "context_budget": ["s_ndcg", "s_recall", "gen_f1"],
}


# ------------------------- dataset / chunking --------------------------

_SAMPLE_CACHE: dict[tuple[str, str, int], list[Any]] = {}


def load_samples(subset: str, split: str = "validation", num_samples: int = 0):
    key = (subset, split, int(num_samples))
    if key in _SAMPLE_CACHE:
        return _SAMPLE_CACHE[key]
    from ragbench.api import load_samples as _load

    samples = _load(subset, split=split, num_samples=num_samples, seed=42, sampling="seeded", unique=False)
    _SAMPLE_CACHE[key] = samples
    return samples


def _sample_by_id(samples: list[Any], sample_id: str | None, task_id: str | None):
    for s in samples:
        sid = str(getattr(s, "sample_id", "") or "")
        tid = str(getattr(s, "task_id", "") or "")
        if sample_id and sid == sample_id:
            return s
        if task_id and tid == task_id:
            return s
    return samples[0] if samples else None


def chunk_sample(sample: Any, chunker: str, chunker_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    from ragbench.framework.indexing import chunk_text

    docs = [d for d in getattr(sample, "documents", []) if str(d).strip()]
    chunks: list[dict[str, Any]] = []
    for doc_idx, doc in enumerate(docs):
        parts = chunk_text(doc, chunker=chunker, chunker_kwargs=chunker_kwargs)
        for local_idx, text in enumerate(parts):
            chunks.append({
                "chunk_id": f"doc{doc_idx}_c{local_idx}",
                "doc_idx": doc_idx,
                "local_idx": local_idx,
                "text": text,
                "start": _find_offset(doc, text),
            })
    return chunks


def _find_offset(doc: str, chunk: str) -> int | None:
    if not chunk:
        return None
    idx = doc.find(chunk)
    return idx if idx >= 0 else None


def gold_spans_for_doc(sample: Any, doc_idx: int, doc_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    meta = getattr(sample, "metadata", None) or {}
    sentences = meta.get("sentences") or []
    gold_ids = set(getattr(sample, "relevant_sentence_ids", None) or [])
    for sent in sentences:
        if int(sent.get("doc_idx", -1)) != int(doc_idx):
            continue
        sid = sent.get("sentence_id")
        if sid not in gold_ids:
            continue
        words = str(sent.get("sentence_text", "")).split()
        if not words:
            continue
        m = re.search(r"\s+".join(map(re.escape, words)), doc_text)
        if m:
            spans.append((m.start(), m.end()))
    return spans


# ------------------------- embeddings / PCA ----------------------------

def _cache_path(kind: str, payload: dict[str, Any]) -> Path:
    h = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    p = CACHE_DIR / kind
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{h}.json"


def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    key = {"kind": "embeddings", "model": model_name, "texts": texts}
    path = _cache_path("embeddings", key)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return np.array(data["vectors"], dtype=np.float32)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    arr = np.asarray(vectors, dtype=np.float32)
    path.write_text(json.dumps({"model": model_name, "vectors": arr.tolist()}), encoding="utf-8")
    return arr


def pca_3d(vectors: np.ndarray) -> np.ndarray:
    # simple PCA via SVD, no sklearn dependency required
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        return np.zeros((len(x), 3))
    x = x - x.mean(axis=0, keepdims=True)
    # SVD
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:3]
    proj = x @ comps.T
    if proj.shape[1] < 3:
        proj = np.pad(proj, ((0, 0), (0, 3 - proj.shape[1])))
    return proj[:, :3]


def build_embedding_figure(detail: dict[str, Any], run: dict[str, Any], question_text: str, retrieved: list[dict[str, Any]]):
    import plotly.graph_objects as go

    cfg = run.get("config") or {}
    manifest = run.get("manifest") or {}
    model_name = manifest.get("embedding_model") or run.get("embedding_model") or "BAAI/bge-small-en-v1.5"
    # Use retrieved chunks (have text) + question. This matches what pipeline saw.
    items = []
    for item in retrieved:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        items.append({
            "label": str(item.get("chunk_id")),
            "text": text,
            "kind": "gold_chunk" if str(item.get("chunk_id")) in set(detail.get("gold_chunk_ids") or []) else "chunk",
            "rank": item.get("rank"),
            "score": item.get("score"),
        })
    # include question
    items = [{"label": "QUESTION", "text": question_text, "kind": "question", "rank": None, "score": None}] + items
    if len(items) < 3:
        # pad to make PCA stable
        while len(items) < 3:
            items.append({"label": f"pad{len(items)}", "text": "padding", "kind": "padding", "rank": None, "score": None})

    texts = [it["text"] for it in items]
    try:
        vecs = embed_texts(texts, model_name)
        proj = pca_3d(vecs)
    except Exception as exc:
        fig = go.Figure()
        fig.update_layout(title=f"Embedding PCA non disponibile: {exc}", template="plotly_white")
        return fig, str(exc)

    color_map = {"question": "#d62728", "gold_chunk": "#2ca02c", "chunk": "#1f77b4", "padding": "#bbbbbb"}
    symbol_map = {"question": "diamond", "gold_chunk": "circle", "chunk": "circle-open", "padding": "x"}
    fig = go.Figure()
    for kind in ["chunk", "gold_chunk", "question"]:
        idxs = [i for i, it in enumerate(items) if it["kind"] == kind]
        if not idxs:
            continue
        fig.add_trace(go.Scatter3d(
            x=proj[idxs, 0], y=proj[idxs, 1], z=proj[idxs, 2],
            mode="markers+text",
            name=kind,
            text=[items[i]["label"] if kind != "chunk" else str(items[i].get("rank") or "") for i in idxs],
            textposition="top center",
            customdata=[[items[i]["label"], items[i].get("rank"), items[i].get("score"), items[i]["text"][:300]] for i in idxs],
            hovertemplate="<b>%{customdata[0]}</b><br>rank=%{customdata[1]} score=%{customdata[2]}<br>%{customdata[3]}<extra>" + kind + "</extra>",
            marker=dict(size=10 if kind == "question" else 7, color=color_map[kind], symbol=symbol_map[kind], opacity=0.9),
        ))
    fig.update_layout(
        title=f"PCA 3D embedding ({model_name}) — domanda vs chunk recuperati",
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
        legend=dict(orientation="h"),
        scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"),
    )
    return fig, None
# -------------------------- prompt reconstruction ----------------------

def _format_context(items: list[dict[str, Any]]) -> str:
    parts = []
    for i, item in enumerate(items, start=1):
        text = str(item.get("text") or "").strip()
        cid = item.get("chunk_id") or item.get("document_id") or i
        parts.append(f"[{i}] (chunk_id={cid})\n{text}")
    return "\n\n".join(parts)


def build_prompt_preview(detail: dict[str, Any], run: dict[str, Any]) -> str:
    cfg = run.get("config") or {}
    prompting = cfg.get("prompting") or "zero_shot"
    prompt_kwargs = cfg.get("prompting_kwargs") or {}
    question = detail.get("transformed_query") or detail.get("question") or ""
    retrieved = detail.get("pre_budget_retrieved") or detail.get("retrieved") or []
    context = _format_context(retrieved)
    try:
        from ragbench.prompting.generation import build_generation_prompt

        template = prompt_kwargs.get("template")
        examples_count = int(prompt_kwargs.get("examples_count", 2))
        prompt = build_generation_prompt(prompting, template=template, examples_count=examples_count)
        text = prompt.get_template() if hasattr(prompt, "get_template") else getattr(prompt, "template", str(prompt))
        # LlamaIndex templates use {context_str} and {query_str}
        return text.replace("{context_str}", context).replace("{query_str}", str(question))
    except Exception:
        # fallback approximation
        return (
            f"[prompting={prompting} template non ricostruibile in questo ambiente]\n\n"
            f"DOMANDA:\n{question}\n\nCONTESTO:\n{context}"
        )


# ---------------------------- UI helpers -------------------------------

def _metric_options(df: pd.DataFrame, phase: str | None = None) -> list[dict[str, str]]:
    if df.empty:
        return []
    cols = [c for c in df.columns if c not in {"phase", "config", "run_id", "experiment", "n"} and pd.api.types.is_numeric_dtype(df[c])]
    preferred = PHASE_PRIMARY.get(phase or "", [])
    ordered = [c for c in preferred if c in cols] + [c for c in cols if c not in preferred]
    return [{"label": c, "value": c} for c in ordered[:120]]


def _phase_runs(runs: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    return [r for r in runs if r["phase"] == phase]


def _detail_label(detail: dict[str, Any]) -> str:
    sid = detail.get("sample_id") or detail.get("task_id") or detail.get("question_id")
    q = str(detail.get("question") or "").replace("\n", " ")
    q = (q[:90] + "…") if len(q) > 90 else q
    return f"{sid} | {q}"


def _safe_df(records: list[dict[str, Any]], cols: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if cols:
        for c in cols:
            if c not in df.columns:
                df[c] = None
        df = df[cols]
    return df


# ------------------------------- app -----------------------------------

def create_app(results_dir: str | Path = RESULTS_DIR):
    from dash import Dash, Input, Output, State, dcc, html, dash_table, no_update
    import plotly.express as px
    import plotly.graph_objects as go

    results_dir = Path(results_dir)
    runs = discover_runs(results_dir)
    if not runs:
        raise FileNotFoundError(f"Nessun run JSON trovato in {results_dir}")
    metric_df = collect_metric_rows(runs)

    phases = [p for p in PHASE_ORDER if any(r["phase"] == p for r in runs)]
    default_phase = "retrieval" if "retrieval" in phases else phases[0]

    app = Dash(__name__, title="RAGBench · Pipeline inspector")
    app.config.suppress_callback_exceptions = True
    app.layout = html.Div([
        html.H2("RAGBench — Ispezione pipeline", style={"marginBottom": "4px"}),
        html.Div("Visualizza chunking, embedding (PCA 3D), retrieval, rerank, generation e metriche dai log salvati.",
                 style={"color": "#555", "marginBottom": "14px"}),
        html.Div([
            html.Div([html.Label("Fase"), dcc.Dropdown(id="phase", options=[{"label": p, "value": p} for p in phases], value=default_phase, clearable=False)], style={"minWidth": "220px"}),
            html.Div([html.Label("Run/configurazione"), dcc.Dropdown(id="run", clearable=False)], style={"flex": "1", "minWidth": "420px"}),
            html.Div([html.Label("Task/domanda"), dcc.Dropdown(id="task", clearable=False)], style={"flex": "2", "minWidth": "420px"}),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        dcc.Store(id="run-data"),
        dcc.Tabs(id="tabs", value="tab-chunking", children=[
            dcc.Tab(label="Chunking", value="tab-chunking"),
            dcc.Tab(label="Embedding 3D (PCA)", value="tab-embedding"),
            dcc.Tab(label="Retrieval", value="tab-retrieval"),
            dcc.Tab(label="Rerank", value="tab-rerank"),
            dcc.Tab(label="Generation", value="tab-generation"),
            dcc.Tab(label="Metriche", value="tab-metrics"),
        ]),
        html.Div(id="tab-content", style={"marginTop": "12px"}),
    ], style={"fontFamily": "system-ui, sans-serif", "padding": "16px", "background": "#f7f8fa", "minHeight": "100vh"})

    def _runs_for_phase(phase):
        rs = _phase_runs(runs, phase)
        return [{"label": r["label"], "value": r["path"]} for r in rs]

    @app.callback(Output("run", "options"), Output("run", "value"), Input("phase", "value"))
    def on_phase(phase):
        opts = _runs_for_phase(phase)
        return opts, (opts[0]["value"] if opts else None)

    @app.callback(Output("run-data", "data"), Output("task", "options"), Output("task", "value"), Input("run", "value"))
    def on_run(path):
        if not path:
            return None, [], None
        data = load_run(path)
        details = data.get("dettagli") or []
        options = [{"label": _detail_label(d), "value": str(i)} for i, d in enumerate(details)]
        return {"path": path}, options, (options[0]["value"] if options else None)

    def get_detail(run_data, task_idx):
        if not run_data or task_idx is None:
            return None, None
        run = load_run(run_data["path"])
        details = run.get("dettagli") or []
        i = int(task_idx)
        if i < 0 or i >= len(details):
            return run, None
        return run, details[i]

    # -------- chunking tab --------
    @app.callback(Output("tab-content", "children"), Input("tabs", "value"), Input("run-data", "data"), Input("task", "value"))
    def render_tab(tab, run_data, task_idx):
        run, detail = get_detail(run_data, task_idx)
        if run is None or detail is None:
            return html.Div("Nessun dato selezionato.")

        if tab == "tab-chunking":
            return render_chunking(run, detail)
        if tab == "tab-embedding":
            return render_embedding(run, detail)
        if tab == "tab-retrieval":
            return render_retrieval(run, detail)
        if tab == "tab-rerank":
            return render_rerank(run, detail)
        if tab == "tab-generation":
            return render_generation(run, detail)
        if tab == "tab-metrics":
            return render_metrics(metric_df, run)
        return html.Div("Tab sconosciuta.")

    def render_chunking(run, detail):
        cfg = run.get("config") or {}
        chunker = cfg.get("chunker") or "recursive"
        chunker_kwargs = cfg.get("chunker_kwargs") or {}
        question = detail.get("question") or ""
        # try to reconstruct chunks from source sample
        manifest = run.get("manifest") or {}
        subset = manifest.get("dataset_subset") or manifest.get("dataset") or "techqa"
        if subset not in {"techqa", "cuad", "covidqa", "cuadqa", "emanual", "expertqa", "pubmedqa"}:
            # common case in this repo
            subset = "techqa"
        info = html.Div([
            html.Div([html.B("Chunker: "), f"{chunker}  {json.dumps(chunker_kwargs, ensure_ascii=False)}"]),
            html.Div([html.B("n_chunks_question: "), str(detail.get("n_chunks_question"))]),
            html.Div([html.B("Domanda: "), question]),
        ], style={"marginBottom": "10px"})
        chunks_view = html.Div()
        try:
            split = (run.get("manifest") or {}).get("split") or "validation"
            samples = load_samples(subset, split=split, num_samples=0)
            sample = _sample_by_id(samples, detail.get("sample_id"), detail.get("task_id"))
            if sample is None:
                raise ValueError("Sample non trovato nel dataset")
            chunks = chunk_sample(sample, chunker, chunker_kwargs)
            gold_ids = set(detail.get("gold_chunk_ids") or [])
            # match by text overlap against retrieved gold chunks when ids differ
            retrieved = detail.get("retrieved") or []
            retrieved_by_id = {str(r.get("chunk_id")): r for r in retrieved}
            gold_texts = {str(retrieved_by_id[cid].get("text") or "") for cid in gold_ids if cid in retrieved_by_id}
            rows = []
            for c in chunks:
                is_gold = c["chunk_id"] in gold_ids or (c["text"] in gold_texts and gold_texts)
                rows.append({
                    "doc": c["doc_idx"], "chunk": c["chunk_id"], "chars": len(c["text"]),
                    "gold?": "★" if is_gold else "", "text": c["text"][:260] + ("…" if len(c["text"]) > 260 else "")
                })
            chunks_view = dash_table.DataTable(
                data=rows,
                columns=[{"name": k, "id": k} for k in ["doc", "chunk", "chars", "gold?", "text"]],
                page_size=20,
                style_cell={"textAlign": "left", "fontSize": "12px", "whiteSpace": "normal", "height": "auto"},
                style_data_conditional=[{"if": {"filter_query": '{gold?} = "★"'}, "backgroundColor": "#eaf7ea"}],
                style_table={"overflowX": "auto"},
            )
            # doc preview with separators
            doc_blocks = []
            docs = [d for d in getattr(sample, "documents", []) if str(d).strip()]
            for doc_idx, doc in enumerate(docs):
                doc_chunks = [c for c in chunks if c["doc_idx"] == doc_idx]
                parts = []
                cursor = 0
                for c in doc_chunks:
                    start = c.get("start")
                    if start is None or start < cursor:
                        # fallback: just append separator
                        parts.append(html.Mark(f"[{c['chunk_id']}] "))
                        parts.append(c["text"])
                        parts.append(html.Hr())
                        continue
                    if start > cursor:
                        parts.append(html.Span(doc[cursor:start], style={"color": "#888"}))
                    parts.append(html.Span(f" [{c['chunk_id']}] ", style={"color": "#b45309", "fontWeight": "bold"}))
                    end = start + len(c["text"])
                    style = {"backgroundColor": "#fef3c7", "borderBottom": "2px solid #f59e0b"}
                    if c["text"] in gold_texts and gold_texts:
                        style = {"backgroundColor": "#dcfce7", "borderBottom": "2px solid #16a34a"}
                    parts.append(html.Span(doc[start:end], style=style))
                    cursor = end
                if cursor < len(doc):
                    parts.append(html.Span(doc[cursor:], style={"color": "#888"}))
                doc_blocks.append(html.Div([html.H5(f"Documento {doc_idx}", style={"marginBottom": "4px"}),
                                            html.Div(parts, style={"whiteSpace": "pre-wrap", "fontSize": "13px", "lineHeight": "1.5", "background": "white", "padding": "10px", "border": "1px solid #ddd", "borderRadius": "6px"})],
                                           style={"marginBottom": "12px"}))
            chunks_view = html.Div([chunks_view, html.H4("Testo con confini chunk", style={"marginTop": "14px"}), *doc_blocks])
        except Exception as exc:
            # fallback: show retrieved chunks only
            retrieved = detail.get("retrieved") or []
            rows = [{"rank": r.get("rank"), "chunk_id": r.get("chunk_id"), "gold": str(r.get("chunk_id")) in set(detail.get("gold_chunk_ids") or []), "text": (r.get("text") or "")[:260]} for r in retrieved]
            chunks_view = html.Div([
                html.Div(f"Ricostruzione chunk dal dataset non disponibile ({exc}). Mostro i chunk recuperati dal log.", style={"color": "#92400e", "marginBottom": "8px"}),
                dash_table.DataTable(data=rows, columns=[{"name": k, "id": k} for k in ["rank", "chunk_id", "gold", "text"]], page_size=20,
                                     style_cell={"textAlign": "left", "fontSize": "12px", "whiteSpace": "normal", "height": "auto"})
            ])
        return html.Div([info, chunks_view])
    def render_embedding(run, detail):
        retrieved = detail.get("pre_budget_retrieved") or detail.get("retrieved") or []
        question = detail.get("transformed_query") or detail.get("question") or ""
        if not retrieved:
            return html.Div("Nessun chunk recuperato disponibile per questo task (serve un run retrieval/rerank/generation con dettagli). ")
        fig, err = build_embedding_figure(detail, run, question, retrieved)
        note = html.Div([
            html.B("Come leggerlo: "),
            "ogni punto è un chunk recuperato nello spazio embedding proiettato con PCA 3D; ",
            "il punto rosso è la domanda. I verdi sono chunk gold (risposta presente). ",
            "Se la domanda è vicina ai chunk verdi, l'embedding sta posizionando bene query e evidence."
        ], style={"marginBottom": "8px", "color": "#444"})
        warn = html.Div(f"Errore calcolo embedding: {err}", style={"color": "#b91c1c"}) if err else None
        table = dash_table.DataTable(
            data=[{
                "rank": r.get("rank"), "chunk_id": r.get("chunk_id"),
                "gold": str(r.get("chunk_id")) in set(detail.get("gold_chunk_ids") or []),
                "score": r.get("score"),
                "text": (r.get("text") or "")[:220]
            } for r in retrieved],
            columns=[{"name": c, "id": c} for c in ["rank", "chunk_id", "gold", "score", "text"]],
            page_size=10,
            style_cell={"textAlign": "left", "fontSize": "12px", "whiteSpace": "normal", "height": "auto"},
            style_data_conditional=[{"if": {"filter_query": "{gold} = true"}, "backgroundColor": "#eaf7ea"}],
        )
        return html.Div([note, warn, dcc.Graph(figure=fig, style={"height": "620px"}), html.H4("Chunk rappresentati"), table])

    def render_retrieval(run, detail):
        retrieved = detail.get("retrieved") or []
        gold = set(detail.get("gold_chunk_ids") or [])
        gold_sent = set(detail.get("gold_sentence_ids") or [])
        diag = detail.get("evidence_diagnostics") or {}
        rows = []
        for r in retrieved:
            sids = set(r.get("sentence_ids") or [])
            rows.append({
                "rank": r.get("rank"),
                "chunk_id": r.get("chunk_id"),
                "score": r.get("score"),
                "gold_chunk": str(r.get("chunk_id")) in gold,
                "gold_sentence_overlap": len(sids & gold_sent),
                "n_sentences": len(sids),
                "doc": (r.get("metadata") or {}).get("doc_idx"),
                "perché": f"score={r.get('score')} (rank {r.get('rank')})" + ("; contiene gold" if str(r.get("chunk_id")) in gold else ""),
                "text": (r.get("text") or "")[:320],
            })
        summary = html.Div([
            html.Div([html.B("Domanda: "), detail.get("question") or ""]),
            html.Div([html.B("Transformed query: "), str(detail.get("transformed_query") or "")]),
            html.Div([html.B("Gold chunk IDs: "), ", ".join(detail.get("gold_chunk_ids") or []) or "(n/d)"]),
            html.Div([html.B("Evidence coverage@k: "), str(diag.get("evidence_coverage_at_k")), " | ",
                      html.B("Gold sentence recovery@k: "), str(diag.get("gold_sentence_recovery_rate_at_k")), " | ",
                      html.B("MRR evidence: "), str(diag.get("evidence_mrr"))]),
        ], style={"marginBottom": "10px"})
        table = dash_table.DataTable(
            data=rows,
            columns=[{"name": c, "id": c} for c in ["rank", "chunk_id", "score", "gold_chunk", "gold_sentence_overlap", "n_sentences", "doc", "perché", "text"]],
            page_size=15,
            style_cell={"textAlign": "left", "fontSize": "12px", "whiteSpace": "normal", "height": "auto"},
            style_data_conditional=[{"if": {"filter_query": "{gold_chunk} = true"}, "backgroundColor": "#dcfce7"}],
            style_table={"overflowX": "auto"},
        )
        # score chart
        fig = px.bar(pd.DataFrame(rows), x="chunk_id", y="score", color="gold_chunk",
                     title="Score dei chunk recuperati (verde = gold)", template="plotly_white") if rows else go.Figure()
        return html.Div([summary, dcc.Graph(figure=fig), html.H4("Top-k recuperati"), table])

    def render_rerank(run, detail):
        gold = set(detail.get("gold_chunk_ids") or [])
        before = (detail.get("retrieval_before_reranking") or {}).get("chunk", {})
        before_ids = before.get("retrieved_ids") or detail.get("candidate_ids") or []
        # scores/ranks for before from candidate_pool_retrieval? not per-item scores; use order
        after = detail.get("retrieved") or []
        after_ids = [r.get("chunk_id") for r in after]
        # build lookup from retrieved items (have text/score)
        after_map = {str(r.get("chunk_id")): r for r in after}
        # also use pre_budget_retrieved which may include more
        for r in (detail.get("pre_budget_retrieved") or []):
            after_map.setdefault(str(r.get("chunk_id")), r)

        # try to get candidate scores/text from candidate_pool_retrieval-level? not stored per item; use retrieved/pre_budget/candidate_ids
        # for before order use candidate_ids (full pool) or before_ids
        pool = detail.get("candidate_ids") or before_ids
        max_n = max(len(pool), len(after_ids), 1)
        rows = []
        for i in range(max_n):
            bid = pool[i] if i < len(pool) else None
            aid = after_ids[i] if i < len(after_ids) else None
            aitem = after_map.get(str(aid), {}) if aid else {}
            bitem = after_map.get(str(bid), {}) if bid else {}
            rows.append({
                "pos": i + 1,
                "before_chunk": bid,
                "before_gold": (str(bid) in gold) if bid else None,
                "after_chunk": aid,
                "after_gold": (str(aid) in gold) if aid else None,
                "after_score": aitem.get("score"),
                "moved": ("=" if bid == aid else ("↑" if aid in pool[:i] else "↕")) if bid and aid else "",
                "after_text": (aitem.get("text") or bitem.get("text") or "")[:220],
            })

        deltas = detail.get("retrieval_deltas") or {}
        summary = html.Div([
            html.Div([html.B("Domanda: "), detail.get("question") or ""]),
            html.Div([html.B("Reranker: "), str((run.get("config") or {}).get("reranker")), " | ",
                      html.B("candidate_k: "), str((run.get("config") or {}).get("candidate_k")), " | ",
                      html.B("top_n: "), str((run.get("config") or {}).get("rerank_top_n"))]),
            html.Div([html.B("Delta metriche (after-before): "), json.dumps(deltas.get("sentence") or deltas, ensure_ascii=False)[:500]]),
        ], style={"marginBottom": "10px"})
        table = dash_table.DataTable(
            data=rows,
            columns=[{"name": c, "id": c} for c in ["pos", "before_chunk", "before_gold", "after_chunk", "after_gold", "after_score", "moved", "after_text"]],
            page_size=20,
            style_cell={"textAlign": "left", "fontSize": "12px", "whiteSpace": "normal", "height": "auto"},
            style_data_conditional=[
                {"if": {"filter_query": "{before_gold} = true"}, "backgroundColor": "#fef9c3"},
                {"if": {"filter_query": "{after_gold} = true"}, "backgroundColor": "#dcfce7"},
            ],
            style_table={"overflowX": "auto"},
        )
        # simple movement viz
        fig = go.Figure()
        before_set = list(pool)
        after_set = list(after_ids)
        pos_before = {cid: i + 1 for i, cid in enumerate(before_set)}
        pos_after = {cid: i + 1 for i, cid in enumerate(after_set)}
        all_ids = list(dict.fromkeys(before_set + after_set))
        for cid in all_ids:
            y0 = pos_before.get(cid)
            y1 = pos_after.get(cid)
            if y0 is None or y1 is None:
                continue
            color = "#16a34a" if cid in gold else "#64748b"
            fig.add_trace(go.Scatter(x=[0, 1], y=[-y0, -y1], mode="lines+markers+text",
                                     text=[f"{cid}", f"{cid}"], textposition="middle right",
                                     line=dict(color=color, width=2 + (1 if cid in gold else 0)),
                                     marker=dict(size=8), showlegend=False,
                                     hovertemplate=f"{cid}<br>before={y0} after={y1}<extra></extra>"))
        fig.update_layout(title="Movimento rank (prima → dopo rerank). Verde = gold. Asse Y invertito = rank migliore in alto.",
                          xaxis=dict(tickmode="array", tickvals=[0, 1], ticktext=["Prima", "Dopo"], range=[-0.2, 1.8]),
                          yaxis=dict(title="rank (alto=migliore)", autorange="reversed"),
                          template="plotly_white", height=max(320, 40 * len(all_ids[:30])))
        return html.Div([summary, dcc.Graph(figure=fig), html.H4("Confronto prima/dopo"), table])
    def render_generation(run, detail):
        question = detail.get("question") or ""
        transformed = detail.get("transformed_query")
        answer = detail.get("answer") or ""
        reference = detail.get("verified_reference_answer") or detail.get("reference") or ""
        gen = detail.get("generation_metrics") or {}
        prompt_preview = build_prompt_preview(detail, run)
        meta = html.Div([
            html.Div([html.B("Prompting: "), str((run.get("config") or {}).get("prompting")), " | ",
                      html.B("template: "), json.dumps((run.get("config") or {}).get("prompting_kwargs"), ensure_ascii=False)]),
            html.Div([html.B("generation_executed: "), str(gen.get("generation_executed")), " | ",
                      html.B("F1: "), str(gen.get("token_f1")), " | ",
                      html.B("precision: "), str(gen.get("token_precision")), " | ",
                      html.B("recall: "), str(gen.get("token_recall"))]),
            html.Div([html.B("reason: "), str(gen.get("generation_metrics_reason"))]),
        ], style={"marginBottom": "10px"})

        box = {"whiteSpace": "pre-wrap", "background": "white", "border": "1px solid #ddd", "borderRadius": "6px", "padding": "10px", "fontSize": "13px", "lineHeight": "1.5"}
        return html.Div([
            meta,
            html.Div([html.B("Domanda originale")], style={"marginTop": "8px"}),
            html.Div(question, style=box),
            html.Div([html.B("Query trasformata (se presente)")], style={"marginTop": "8px"}),
            html.Div(str(transformed or "(nessuna)"), style=box),
            html.Div([html.B("Prompt ricostruito (template + contesto recuperato)")], style={"marginTop": "8px"}),
            html.Details([html.Summary("Mostra prompt completo"), html.Div(prompt_preview, style={**box, "maxHeight": "420px", "overflowY": "auto"})], open=False),
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "marginTop": "10px"}, children=[
                html.Div([html.B("Risposta ottenuta"), html.Div(answer or "(vuota)", style={**box, "background": "#f8fafc"})]),
                html.Div([html.B("Risposta/riferimento atteso"), html.Div(reference or "(non disponibile nel log)", style={**box, "background": "#f8fafc"})]),
            ]),
        ])

    def render_metrics(metric_df: pd.DataFrame, run: dict[str, Any]):
        if metric_df.empty:
            return html.Div("Nessuna metrica disponibile.")
        phase = run.get("_phase") or "retrieval"
        phase_df = metric_df[metric_df["phase"] == phase].copy() if phase in set(metric_df["phase"]) else metric_df.copy()
        metric_options = _metric_options(phase_df, phase)
        default_metric = metric_options[0]["value"] if metric_options else None
        return html.Div([
            html.Div([html.B("Fase: "), phase, " — ranking delle configurazioni per la metrica selezionata (media sui run della fase)."]),
            dcc.Dropdown(id="metric-pick", options=metric_options, value=default_metric, clearable=False, style={"maxWidth": "700px", "marginTop": "8px"}),
            dcc.Graph(id="metric-rank-fig"),
            html.H4("Tabella metriche (run caricati)"),
            dash_table.DataTable(
                id="metric-table",
                page_size=20,
                sort_action="native",
                filter_action="native",
                style_table={"overflowX": "auto"},
                style_cell={"fontSize": "12px", "textAlign": "left"},
            ),
        ])

    # metrics callbacks (need access to metric_df)
    @app.callback(Output("metric-rank-fig", "figure"), Output("metric-table", "data"), Output("metric-table", "columns"),
                  Input("metric-pick", "value"), Input("phase", "value"))
    def update_metrics(metric, phase):
        d = metric_df[metric_df["phase"] == phase].copy() if phase else metric_df.copy()
        if d.empty or not metric or metric not in d.columns:
            fig = go.Figure()
            fig.update_layout(title="Metrica non disponibile", template="plotly_white")
            return fig, [], []
        agg = d.groupby(["config"], dropna=False)[metric].mean().reset_index().sort_values(metric, ascending=False)
        fig = px.bar(agg, x="config", y=metric, color="config", title=f"Ranking configurazioni — {phase} — {metric}",
                     template="plotly_white")
        fig.update_layout(showlegend=False, xaxis_tickangle=-25)
        show_cols = ["phase", "config", "run_id", "n"] + [c for c in PHASE_PRIMARY.get(phase, []) if c in d.columns]
        if metric not in show_cols:
            show_cols.append(metric)
        show_cols = [c for c in show_cols if c in d.columns]
        t = d[show_cols].copy().round(6)
        return fig, t.to_dict("records"), [{"name": c, "id": c} for c in show_cols]

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Cartella results/ con i log JSON")
    parser.add_argument("--port", type=int, default=8051)
    args = parser.parse_args(argv)
    app = create_app(args.results_dir)
    print(f"Dashboard pipeline: http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
