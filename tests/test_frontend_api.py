"""Smoke test del frontend standalone e delle API FastAPI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from frontend import server as frontend_server
from frontend.server import REPO_ROOT, create_app

RESULTS_DIR = REPO_ROOT / "results" / "experiments"
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not CONFIG_DIR.exists() or not RESULTS_DIR.exists():
        pytest.skip("configs/ o results/experiments non disponibili")
    return TestClient(create_app(str(RESULTS_DIR), str(CONFIG_DIR)))


def test_static_shell_and_assets(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    assert "js/app.js" in index.text

    for path in (
        "css/bench-theme.css",
        "css/app.css",
        "js/dom.js",
        "js/api.js",
        "js/pages/dataset.js",
        "js/charts.js",
        "js/app.js",
        "js/pages/overview.js",
        "js/pages/phase-results.js",
        "js/pages/studio.js",
        "js/pages/validation.js",
        "js/pages/test-results.js",
        "js/pages/explorer.js",
        "js/pages/flow.js",
        "js/pages/lineage.js",
        "js/pages/comparison.js",
        "js/pages/runs.js",
        "js/pages/artifacts.js",
        "js/pages/settings.js",
        "vendor/plotly.min.js",
    ):
        response = client.get(f"/{path}")
        assert response.status_code == 200, path


def test_context_and_json_endpoints(client: TestClient) -> None:
    context = client.get("/api/context").json()
    assert context["app"] == "RAGBench"
    assert isinstance(context["experiments"], list)
    assert "selected_experiment" in context

    experiments = context["experiments"]
    if experiments:
        # The shell experiment switcher renders these fields in every option.
        for item in experiments:
            assert {"experiment_id", "status", "subset", "created_at"}.issubset(item.keys()), item

    expected_keys = {
        "/api/overview": {"experiment_id", "metadata", "banner", "kpis", "pipeline_cards", "recent_activity", "diagnostics"},
        "/api/studio": {"settings", "phases", "phase_labels", "rows_by_phase", "metrics_by_phase"},
        "/api/validation": {"rows", "panel_scores", "pairwise", "has_data"},
        "/api/test-results": {"runs", "comparisons", "n_runs", "n_frozen", "n_artifacts"},
        "/api/lineage": {"experiment_id", "nodes", "has_data"},
        "/api/explorer": {"experiment_id", "nodes", "selected_node_id", "node_detail", "tasks", "has_data"},
        "/api/runs": {"experiment_id", "runs", "progress_rows", "task_shards", "logs", "has_data"},
        "/api/artifacts": {"experiment_id", "rows", "total", "has_data"},
        "/api/settings": {"settings", "preflight", "models", "split_table", "expected_gold", "metric_registry"},
    }
    for path, keys in expected_keys.items():
        response = client.get(path)
        assert response.status_code == 200, path
        payload = response.json()
        assert keys.issubset(payload.keys()), path

    overview = client.get("/api/overview").json()
    assert {
        "chunking", "phases", "embedding_chunker_coverage",
        "branch_failures", "analytics_error", "generated_at",
    }.issubset(overview["live_results"].keys())
    assert isinstance(overview["live_results"]["embedding_chunker_coverage"], dict)
    assert isinstance(overview["live_results"]["chunking"], list)
    assert isinstance(overview["live_results"]["phases"], list)
    assert isinstance(overview["live_results"].get("task_shards"), list)
    assert isinstance(overview["metadata"].get("task_shards"), list)
    runs_payload = client.get("/api/runs").json()
    assert isinstance(runs_payload["task_shards"], list)


def test_artifacts_are_unique_and_previewable(client: TestClient) -> None:
    payload = client.get("/api/artifacts").json()
    rows = payload["rows"]
    ids = [row["artifact_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert payload["total"] == len(rows)
    assert all(
        {"task_id", "task_shard_phase", "store_kind", "manifest_experiment_id"}.issubset(row)
        for row in rows
    )
    if not rows:
        pytest.skip("nessun artefatto nello snapshot")
    row = rows[0]
    detail = client.get(
        "/api/artifact",
        params={"experiment": row["experiment_id"], "artifact_id": row["artifact_id"]},
    )
    assert detail.status_code == 200
    body = detail.json()
    assert {"artifact", "size_bytes", "preview_text", "preview_records"}.issubset(body.keys())
    assert body["artifact"]["artifact_id"] == row["artifact_id"]


def test_task_shard_artifact_reference_is_visible_and_previewable(tmp_path) -> None:
    from ragbench.storage.manager import ExperimentStore

    experiment_id = "task-shard-ui"
    shard_id = f"{experiment_id}__task_retrieval_question-1"
    source_id = "upstream-source"

    source = ExperimentStore(tmp_path, source_id)
    artifact_id = source.write_parquet(
        "chunking",
        "chunks",
        [{"task_id": "question-1", "chunk_id": "chunk-1", "text": "Upstream chunk"}],
        configuration_id="chunker-fixed",
    )

    parent = ExperimentStore(tmp_path, experiment_id)
    parent.metadata.setdefault("task_shard_experiments", {}).setdefault(
        "retrieval", {}
    )["question-1"] = shard_id
    parent.metadata.setdefault("task_shard_status", {}).setdefault(
        "retrieval", {}
    )["question-1"] = "completed"
    parent._save_metadata()

    shard = ExperimentStore(
        tmp_path,
        shard_id,
        metadata={
            "task_shard": True,
            "task_shard_phase": "retrieval",
            "task_shard_task_id": "question-1",
            "task_shard_parent_experiment_id": experiment_id,
        },
    )
    assert shard.register_artifact_reference(
        source, "chunking", "chunks"
    ) == artifact_id
    shard.write_parquet(
        "retrieval",
        "metrics",
        [{"configuration_id": "sparse", "example_id": "question-1"}],
        configuration_id="sparse",
    )

    client = TestClient(create_app(str(tmp_path), str(CONFIG_DIR)))
    catalog = client.get(
        "/api/artifacts", params={"experiment": experiment_id}
    )
    assert catalog.status_code == 200
    rows = catalog.json()["rows"]
    upstream_row = next(row for row in rows if row["artifact_id"] == artifact_id)
    assert upstream_row["experiment_id"] == source_id
    assert upstream_row["manifest_experiment_id"] == shard_id
    assert upstream_row["task_id"] == "question-1"
    assert upstream_row["store_kind"] == "task_shard"

    detail = client.get(
        "/api/artifact",
        params={"experiment": experiment_id, "artifact_id": artifact_id},
    )
    assert detail.status_code == 200
    body = detail.json()
    assert body["artifact"]["artifact_id"] == artifact_id
    assert body["size_bytes"] > 0
    assert body["preview_records"] is not None

    download = client.get(
        "/api/artifact",
        params={
            "experiment": experiment_id,
            "artifact_id": artifact_id,
            "download": "true",
        },
    )
    assert download.status_code == 200
    assert download.content


def test_shell_wayfinding_assets(client: TestClient) -> None:
    """The shell keeps the usability affordances the workspace depends on."""
    app_js = client.get("/js/app.js").text
    assert "data-skip-link" in app_js
    assert "route-announcer" in app_js
    assert "refresh-context" in app_js
    assert "noExperimentMarkup" in app_js
    assert "phase-results" in app_js

    css = client.get("/css/app.css").text
    assert ".skip-link" in css
    assert ".sr-only" in css
    assert ".topbar-refresh" in css


def test_run_endpoint_rejects_invalid_payload(client: TestClient) -> None:
    bad_role = client.post(
        "/api/run",
        json={"dataset": "techqa", "split_role": "bogus", "phases": ["chunking"], "configuration_ids": {}},
    )
    assert bad_role.status_code == 400

    bad_dataset = client.post(
        "/api/run",
        json={"dataset": "sconosciuto", "split_role": "comparison", "phases": ["chunking"], "configuration_ids": {}},
    )
    assert bad_dataset.status_code == 400

    empty_phases = client.post(
        "/api/run",
        json={"dataset": "techqa", "split_role": "comparison", "phases": [], "custom_configs": {}},
    )
    assert empty_phases.status_code == 400

    missing_selection = client.post(
        "/api/run",
        json={"dataset": "techqa", "split_role": "comparison", "phases": ["chunking"]},
    )
    assert missing_selection.status_code == 400

    unfrozen_test = client.post(
        "/api/run",
        json={
            "dataset": "techqa",
            "split_role": "confirmation",
            "phases": ["chunking"],
            "configuration_ids": {"chunking": ["chunking-fixed"]},
        },
    )
    assert unfrozen_test.status_code == 400
    assert "snapshot Validation congelato" in unfrozen_test.json()["detail"]

    empty_metric_weights = client.post(
        "/api/run",
        json={
            "dataset": "techqa",
            "split_role": "comparison",
            "phases": ["chunking"],
            "custom_configs": {
                "chunking": [{"strategy": "recursive", "configuration": {"chunk_size": 128, "chunk_overlap": 26}}]
            },
            "chunking_metric_weights": {},
        },
    )
    assert empty_metric_weights.status_code == 400
    assert "At least one chunking metric weight" in empty_metric_weights.json()["detail"]


def test_studio_uses_the_exported_run_and_refresh_methods() -> None:
    """Catch frontend method-name drift between the SPA and its shared APIs."""
    from frontend.server import FRONTEND_DIR

    api_js = (FRONTEND_DIR / "js" / "api.js").read_text(encoding="utf-8")
    studio_js = (FRONTEND_DIR / "js" / "pages" / "studio.js").read_text(encoding="utf-8")
    app_js = (FRONTEND_DIR / "js" / "app.js").read_text(encoding="utf-8")

    assert "startRun: (payload) =>" in api_js
    assert "RB.api.startRun({" in studio_js
    assert "RB.api.runExperiment(" not in studio_js
    assert "setExperiment," in app_js
    assert "reload: async () =>" in app_js
    assert "RB.app.setExperiment(res.experiment_id);" in studio_js
    assert "await RB.app.reload();" in studio_js
    assert "RB.app.refreshContext(" not in studio_js




def test_live_worker_builds_policies_only_for_branching_phases(tmp_path, monkeypatch):
    """Run Live must not send independent Query Processing as an upstream selector."""
    from ragbench.experiments import multiphase, runtime
    from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS

    captured = {}
    experiment_id = "live-selection-phase-regression"

    def fake_run_benchmark_candidates(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(
        multiphase, "run_benchmark_candidates", fake_run_benchmark_candidates
    )
    with runtime._LOCK:
        runtime._ACTIVE[experiment_id] = {}

    runtime._worker({
        "experiment_id": experiment_id,
        "dataset": "techqa",
        "split_role": "comparison",
        "phases": ["query_processing", "chunking"],
        "samples": 1,
        "selection_k": 1,
        "selection_modes": {},
        "chunking_metric_weights": DEFAULT_CHUNKING_WEIGHTS,
        "chunking_pareto": False,
        "configuration_ids": {},
        "config_dir": str(tmp_path),
        "output_root": str(tmp_path),
        "disable_ragas": True,
    })

    try:
        assert "error" not in runtime._ACTIVE[experiment_id]
        assert set(captured["selection"]) == set(multiphase._SELECTABLE_PHASES)
        assert "query_processing" not in captured["selection"]
        assert "embedding" in captured["selection"]
    finally:
        with runtime._LOCK:
            runtime._ACTIVE.pop(experiment_id, None)


def test_run_endpoint_translates_studio_custom_configs_into_runner_grid(tmp_path, monkeypatch):
    """The Studio POST must persist the selected variants in the format the runner reads."""
    import shutil
    import yaml
    from pathlib import Path

    from ragbench.experiments import runtime

    results_dir = tmp_path / "results"
    captured = []

    with runtime._LOCK:
        runtime._ACTIVE.clear()

    def fake_worker(args):
        # The API must not create the experiment root before ExperimentStore.
        assert not (results_dir / args["experiment_id"]).exists()
        captured.append(args)
        with runtime._LOCK:
            runtime._ACTIVE[args["experiment_id"]]["finished"] = True

    monkeypatch.setattr(runtime, "_worker", fake_worker)
    app = create_app(str(results_dir), str(CONFIG_DIR))

    payload = {
        "dataset": "techqa",
        "split_role": "comparison",
        "samples": 3,
        "phases": ["chunking"],
        "custom_configs": {
            "chunking": [
                {
                    "strategy": "recursive",
                    "configuration": {
                        "chunk_size": 128,
                        "chunk_overlap": 26,
                    },
                },
                {
                    "strategy": "recursive",
                    "configuration": {
                        "chunk_size": 64,
                        "chunk_overlap": 13,
                    },
                },
            ]
        },
        "disable_ragas": True,
    }

    with TestClient(app) as isolated_client:
        response = isolated_client.post("/api/run", json=payload)

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["dataset"] == "techqa"
    assert result["split_role"] == "comparison"
    assert len(captured) == 1

    run_dir = results_dir / result["experiment_id"]
    worker_args = captured[0]
    config_dir = Path(worker_args["config_dir"])
    config_workspace = Path(worker_args["cleanup_config_dir"])
    assert config_dir == config_workspace / ".config"
    assert config_workspace.is_dir()
    assert not run_dir.exists()  # fake_worker does not create the ExperimentStore
    grid_path = config_dir / "chunking" / "default.yaml"
    grid = yaml.safe_load(grid_path.read_text(encoding="utf-8"))
    assert grid == {
        "chunking": {
            "recursive": {
                "variants": [
                    {"chunk_size": 128, "chunk_overlap": 26},
                    {"chunk_size": 64, "chunk_overlap": 13},
                ]
            }
        }
    }

    from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS, SelectionPolicy

    assert worker_args["chunking_metric_weights"] == DEFAULT_CHUNKING_WEIGHTS
    # The worker builds a SelectionPolicy for every selectable phase; an empty
    # map here would reproduce "At least one chunking metric weight is required".
    SelectionPolicy(metric_weights=worker_args["chunking_metric_weights"])
    assert worker_args["config_dir"] == str(config_dir)
    assert worker_args["phases"] == ["chunking"]
    assert worker_args["configuration_ids"] == {}
    assert worker_args["disable_ragas"] is True

    shutil.rmtree(config_workspace, ignore_errors=True)
    with runtime._LOCK:
        runtime._ACTIVE.pop(result["experiment_id"], None)



def test_worker_persists_custom_config_after_store_initialization(tmp_path, monkeypatch):
    """The worker snapshots custom YAML only after ExperimentStore owns the root."""
    import yaml

    from ragbench.experiments import runtime, multiphase
    from ragbench.experiments.upstream_selection import DEFAULT_CHUNKING_WEIGHTS
    from ragbench.storage.manager import ExperimentStore

    experiment_id = "experiment-worker-config"
    output_root = tmp_path / "experiments"
    workspace = tmp_path / ".ragbench-run-configs" / experiment_id
    config_dir = workspace / ".config"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "chunking" / "default.yaml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(
        yaml.safe_dump({"chunking": {"recursive": {"variants": [{"chunk_size": 128}]}}}),
        encoding="utf-8",
    )

    def fake_run_benchmark_candidates(**kwargs):
        # Mirrors the root creation performed by the real multiphase runner.
        assert not (output_root / experiment_id).exists()
        ExperimentStore(kwargs["output_root"], kwargs["experiment_id"])

    monkeypatch.setattr(multiphase, "run_benchmark_candidates", fake_run_benchmark_candidates)
    with runtime._LOCK:
        runtime._ACTIVE[experiment_id] = {"finished": False, "error": None}

    runtime._worker({
        "experiment_id": experiment_id,
        "dataset": "techqa",
        "split_role": "comparison",
        "phases": ["chunking"],
        "samples": 1,
        "selection_modes": {
            "chunking": "all", "query_processing": "all",
            "retrieval": "all", "reranking": "all",
        },
        "selection_k": 1,
        "chunking_metric_weights": DEFAULT_CHUNKING_WEIGHTS,
        "chunking_pareto": False,
        "configuration_ids": {},
        "config_dir": str(config_dir),
        "output_root": str(output_root),
        "disable_ragas": True,
        "cleanup_config_dir": str(workspace),
    })

    assert (output_root / experiment_id / "metadata.json").is_file()
    snapshot = output_root / experiment_id / ".config" / "chunking" / "default.yaml"
    assert yaml.safe_load(snapshot.read_text(encoding="utf-8")) == {
        "chunking": {"recursive": {"variants": [{"chunk_size": 128}]}}
    }
    assert not workspace.exists()
    with runtime._LOCK:
        state = runtime._ACTIVE.pop(experiment_id)
    assert state["finished"] is True
    assert state["error"] is None



@pytest.mark.parametrize(
    ("retrieval_strategy", "retrieval_configuration", "expected_phases"),
    [
        ("sparse", {"top_k": 5, "candidate_k": 20, "algorithm": "BM25"}, ["chunking", "retrieval"]),
        ("dense", {"top_k": 5, "candidate_k": 20, "similarity": "cosine"}, ["chunking", "embedding", "retrieval"]),
    ],
)
def test_run_endpoint_adds_embeddings_only_for_selected_vector_retrievers(
    tmp_path, monkeypatch, retrieval_strategy, retrieval_configuration, expected_phases
):
    from ragbench.experiments import runtime

    results_dir = tmp_path / "results"
    captured = []
    with runtime._LOCK:
        runtime._ACTIVE.clear()

    def fake_worker(args):
        captured.append(args)
        with runtime._LOCK:
            runtime._ACTIVE[args["experiment_id"]]["finished"] = True

    monkeypatch.setattr(runtime, "_worker", fake_worker)
    app = create_app(str(results_dir), str(CONFIG_DIR))
    payload = {
        "dataset": "techqa",
        "split_role": "comparison",
        "samples": 1,
        "phases": ["chunking", "retrieval"],
        "custom_configs": {
            "chunking": [
                {"strategy": "recursive", "configuration": {"chunk_size": 128, "chunk_overlap": 26}}
            ],
            "retrieval": [
                {"strategy": retrieval_strategy, "configuration": retrieval_configuration}
            ],
        },
    }

    with TestClient(app) as isolated_client:
        response = isolated_client.post("/api/run", json=payload)

    assert response.status_code == 200, response.text
    assert len(captured) == 1
    assert captured[0]["phases"] == expected_phases
    with runtime._LOCK:
        runtime._ACTIVE.pop(response.json()["experiment_id"], None)


def test_dataset_analysis_rejects_mismatched_split_role(tmp_path) -> None:
    from ragbench.datasets.snapshot import write_dataset_snapshot
    from ragbench.storage.manager import ExperimentStore

    output_root = tmp_path / "experiments"
    experiment_id = "dataset-role-snapshot"
    store = ExperimentStore(output_root, experiment_id, metadata={})
    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 42,
            "sample_limit": 0,
        },
        tasks=[],
        profile={"summary": {}, "tasks": []},
    )
    with TestClient(create_app(str(output_root), str(CONFIG_DIR))) as isolated_client:
        response = isolated_client.get(
            "/api/dataset-analysis",
            params={"experiment": experiment_id, "role": "unknown"},
        )
    assert response.status_code == 409
    assert "partizione selezionata" in response.json()["detail"]


def test_dataset_analysis_returns_a_capped_task_preview(tmp_path) -> None:
    from ragbench.datasets.snapshot import write_dataset_snapshot
    from ragbench.storage.manager import ExperimentStore

    output_root = tmp_path / "experiments"
    experiment_id = "dataset-profile-preview"
    store = ExperimentStore(output_root, experiment_id, metadata={})
    tasks = [
        {
            "task_id": str(index),
            "question": f"Question {index}",
            "gold_models": ["GPT"],
            "gold_variant_count": 1,
            "documents": [],
            "response_variants": [],
            "gold_source_spans": {},
            "task_detail": {},
        }
        for index in range(205)
    ]
    profile_tasks = [
        {"task_id": str(index), "question": f"Question {index}"}
        for index in range(205)
    ]
    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 42,
            "sample_limit": 205,
        },
        tasks=tasks,
        profile={
            "dataset": "techqa",
            "split": "validation",
            "summary": {"tasks": 205, "unique_tasks": 205},
            "distributions": {},
            "tokenizers": {},
            "token_cache": {},
            "response_chunk_configs": [],
            "tasks": profile_tasks,
        },
    )
    with TestClient(create_app(str(output_root), str(CONFIG_DIR))) as isolated_client:
        response = isolated_client.get(
            "/api/dataset-analysis", params={"experiment": experiment_id}
        )
    assert response.status_code == 200
    profile = response.json()["profile"]
    assert profile["tasks_total"] == 205
    assert profile["tasks_truncated"] is True
    assert len(profile["tasks"]) == 200


def test_dataset_page_exposes_token_gold_inspection_contract():
    from frontend.server import FRONTEND_DIR

    api_js = (FRONTEND_DIR / "js" / "api.js").read_text(encoding="utf-8")
    page_js = (FRONTEND_DIR / "js" / "pages" / "dataset.js").read_text(encoding="utf-8")
    assert "getDatasetTask:" in api_js
    assert "/api/dataset-task" in api_js
    assert "dataset-gold-sentence" in page_js
    assert "Qwen3-Embedding-0.6B" in page_js
    assert "Qwen3.5-9B" in page_js


def test_dataset_task_endpoint_returns_exact_gold_sentence_mapping(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ragbench.datasets.profile import build_dataset_task_detail
    from ragbench.datasets.snapshot import write_dataset_snapshot
    from ragbench.storage.manager import ExperimentStore

    sample = SimpleNamespace(
        sample_id="source-row",
        task_id="task-42",
        question="Which sentence states the governing law?",
        original_data={
            "_ragbench_task": {
                "annotation_conflict": False,
                "annotation_conflict_fields": [],
                "response_variants": [
                    {"source_record_id": "source-row", "generation_model_name": "GPT"}
                ],
            }
        },
        gold_variants=[
            {
                "sample_id": "source-row",
                "annotating_model_name": "gpt-4-turbo",
                "generation_model_name": "GPT",
                "documents_sentences": [[
                    ["0a", "This agreement is governed by New York law."],
                    ["0b", "The parties submit to exclusive jurisdiction."],
                ]],
                "all_relevant_sentence_keys": ["0b", "0z"],
            }
        ],
    )
    output_root = tmp_path / "experiments"
    experiment_id = "dataset-task-snapshot"
    store = ExperimentStore(output_root, experiment_id, metadata={
        "subset": "techqa", "split": "validation", "split_role": "comparison",
        "dataset_id": "galileo-ai/ragbench", "dataset_revision": "test-revision",
        "seed": 42,
    })
    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 42,
            "sample_limit": 1,
        },
        tasks=[{
            "task_id": "task-42",
            "question": sample.question,
            "documents": ["This agreement is governed by New York law. The parties submit to exclusive jurisdiction."],
            "gold_models": ["GPT"],
            "gold_variant_count": 1,
            "response_variants": [],
            "gold_source_spans": {},
            "task_detail": build_dataset_task_detail(sample),
        }],
        profile={},
    )
    monkeypatch.setattr(
        "ragbench.api.load_samples",
        lambda *_args, **_kwargs: pytest.fail("The Dataset UI must not load Hugging Face samples."),
    )

    with TestClient(create_app(str(output_root), str(CONFIG_DIR))) as snapshot_client:
        response = snapshot_client.get(
            "/api/dataset-task",
            params={"task_id": "task-42", "experiment": experiment_id},
        )
    assert response.status_code == 200
    detail = response.json()
    assert detail["question"] == "Which sentence states the governing law?"
    variant = detail["gold_variants"][0]
    assert variant["matched_gold_keys"] == ["0b"]
    assert variant["missing_gold_keys"] == ["0z"]
    assert variant["documents"][0]["sentences"][0]["is_gold"] is False
    assert variant["documents"][0]["sentences"][1]["is_gold"] is True


def test_dataset_analysis_endpoint_reads_profile_snapshot_without_huggingface(tmp_path, monkeypatch):
    from ragbench.datasets.snapshot import write_dataset_snapshot
    from ragbench.storage.manager import ExperimentStore

    output_root = tmp_path / "experiments"
    experiment_id = "dataset-profile-snapshot"
    store = ExperimentStore(output_root, experiment_id, metadata={
        "subset": "techqa", "split": "validation", "split_role": "comparison",
        "dataset_id": "galileo-ai/ragbench", "dataset_revision": "test-revision",
        "seed": 42,
    })
    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 42,
            "sample_limit": 1,
        },
        tasks=[{
            "task_id": "task-1", "question": "Question from file",
            "gold_models": ["GPT"], "gold_variant_count": 1,
            "documents": [], "response_variants": [],
            "gold_source_spans": {}, "task_detail": {},
        }],
        profile={
            "summary": {"tasks": 1},
            "distributions": {},
            "tokenizers": {},
            "token_cache": {},
            "response_chunk_configs": [],
            "tasks": [{"task_id": "task-1", "question": "Question from file"}],
        },
    )
    monkeypatch.setattr(
        "ragbench.api.load_samples",
        lambda *_args, **_kwargs: pytest.fail("The Dataset UI must not load Hugging Face samples."),
    )

    with TestClient(create_app(str(output_root), str(CONFIG_DIR))) as snapshot_client:
        response = snapshot_client.get(
            "/api/dataset-analysis", params={"experiment": experiment_id}
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["profile"]["tasks"][0]["question"] == "Question from file"
    assert payload["sample_count"] == 1
    assert payload["experiment_id"] == experiment_id


def test_studio_returns_one_default_configuration_per_technique(client: TestClient) -> None:
    response = client.get("/api/studio")
    assert response.status_code == 200
    payload = response.json()

    for phase in ("chunking", "query_processing", "retrieval", "reranking", "prompting"):
        rows = payload["rows_by_phase"][phase]
        strategies = [row["strategy"] for row in rows]
        assert len(strategies) == len(set(strategies)), phase
        assert rows, phase

    chunking = payload["rows_by_phase"]["chunking"]
    for row in chunking:
        configuration = row["configuration"]
        if "chunk_size" in configuration:
            assert configuration["chunk_size"] == 64, row
        if "max_chunk_size" in configuration:
            assert configuration["max_chunk_size"] == 64, row
    recursive = next(
        row for row in chunking if row["strategy"] == "recursive"
    )
    assert recursive["configuration"]["chunk_size"] == 64
    assert recursive["configuration"]["chunk_overlap"] == 13

    retrieval = payload["rows_by_phase"]["retrieval"]
    for row in retrieval:
        assert row["configuration"]["top_k"] == 5, row
        assert row["configuration"]["candidate_k"] == 20, row

    reranking = payload["rows_by_phase"]["reranking"]
    for row in reranking:
        assert row["configuration"]["final_k"] == 5, row
        if row["strategy"] != "none":
            assert row["configuration"]["candidate_k"] == 20, row


def test_studio_page_exposes_add_and_delete_configuration_controls() -> None:
    from frontend.server import FRONTEND_DIR

    studio = (FRONTEND_DIR / "js" / "pages" / "studio.js").read_text(encoding="utf-8")
    dom = (FRONTEND_DIR / "js" / "dom.js").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "css" / "app.css").read_text(encoding="utf-8")

    assert "strategyDefaultsByPhase" in studio
    assert "data-add-configuration" in studio
    assert "data-delete-configuration" in studio
    assert "cloneConfiguration(template)" in studio
    assert "dom.icon('trash')" in studio
    assert "trash:" in dom
    assert ".studio-technique-card" in css
    assert ".studio-delete-config" in css


def test_static_shell_exposes_end_to_end_flow_page():
    from frontend.server import FRONTEND_DIR

    index = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (FRONTEND_DIR / "js" / "app.js").read_text(encoding="utf-8")
    api_js = (FRONTEND_DIR / "js" / "api.js").read_text(encoding="utf-8")
    page_js = (FRONTEND_DIR / "js" / "pages" / "flow.js").read_text(encoding="utf-8")
    assert "js/pages/flow.js" in index
    assert "Flusso end-to-end" in app_js
    assert "'flow'" in app_js
    assert "getFlow:" in api_js
    assert "Distanza coseno" in page_js
    assert "rankings_before" not in page_js  # the page renders normalized API payloads
    assert "data-flow-selector" in page_js
    assert "Nessun confronto" in page_js
    assert "resolveBranches" in page_js
    assert "flow-branch-pair" in page_js


def test_flow_sequence_catalog_uses_only_real_lineage_ancestors():
    from frontend.server import _flow_sequence_catalog

    nodes = [
        {"node_id": "chunk", "phase": "chunking", "configuration_id": "cfg-fixed-64",
         "configuration": {"chunk_size": 64, "overlap_ratio": 0.2},
         "strategy": "fixed", "metrics_artifact_id": "m-chunk", "parent_node_ids": []},
        {"node_id": "embedding", "phase": "embedding", "configuration_id": "cfg-bge",
         "configuration": {"model": "BAAI/bge-small-en-v1.5"},
         "strategy": "dense", "metrics_artifact_id": "m-embedding",
         "parent_node_ids": ["chunk"]},
        {"node_id": "query", "phase": "query_processing", "configuration_id": "cfg-rewrite",
         "configuration": {"num_rewrites": 1},
         "strategy": "rewriting", "metrics_artifact_id": "m-query", "parent_node_ids": []},
        {"node_id": "retrieval", "phase": "retrieval", "configuration_id": "cfg-dense",
         "configuration": {"top_k": 5, "candidate_k": 20},
         "strategy": "dense", "metrics_artifact_id": "m-retrieval",
         "parent_node_ids": ["embedding", "query"]},
        {"node_id": "rerank", "phase": "reranking", "configuration_id": "cfg-cross",
         "configuration": {"candidate_k": 20, "final_k": 5},
         "strategy": "cross_encoder", "metrics_artifact_id": "m-rerank",
         "parent_node_ids": ["retrieval"]},
        {"node_id": "prompt", "phase": "prompting", "configuration_id": "cfg-zero",
         "configuration": {"prompt_template": "basic"},
         "strategy": "zero_shot", "metrics_artifact_id": "m-prompt",
         "parent_node_ids": ["rerank"]},
        # An unrelated branch must never be merged into the prompt sequence.
        {"node_id": "other-query", "phase": "query_processing", "configuration_id": "cfg-hyde",
         "configuration": {"hypothetical_document_count": 1},
         "strategy": "hyde", "metrics_artifact_id": "m-other-query", "parent_node_ids": []},
    ]

    sequences = _flow_sequence_catalog(nodes)
    assert len(sequences) == 1
    sequence = sequences[0]
    assert sequence["id"] == "prompt"
    assert sequence["complete"] is True
    assert sequence["label"] == "fixed-rewrite-dense-cross-encoder-zero-shot"
    assert sequence["node_ids"] == {
        "chunking": "chunk",
        "embedding": "embedding",
        "query_processing": "query",
        "retrieval": "retrieval",
        "reranking": "rerank",
        "prompting": "prompt",
    }
    assert sequence["configuration_ids"] == {
        "chunking": "cfg-fixed-64",
        "embedding": "cfg-bge",
        "query_processing": "cfg-rewrite",
        "retrieval": "cfg-dense",
        "reranking": "cfg-cross",
        "prompting": "cfg-zero",
    }
    assert sequence["configurations"]["chunking"] == {
        "chunk_size": 64, "overlap_ratio": 0.2,
    }
    assert sequence["strategies"]["retrieval"] == "dense"
    assert sequence["configuration_ids"]["query_processing"] != "cfg-hyde"


def test_flow_api_returns_real_chunks_and_exact_generator_gold_offsets(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ragbench.experiments.lineage import record_configuration_node
    from ragbench.storage.manager import ExperimentStore
    from ragbench.experiments import phase_engines

    experiment_id = "experiment-flow-inspector"
    root = tmp_path / "experiments"
    store = ExperimentStore(
        root,
        experiment_id,
        metadata={
            "subset": "techqa",
            "split": "validation",
            "seed": 7,
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
        },
    )
    source_text = "Alpha TARGET omega"
    chunk_artifact_id = store.write_parquet(
        "chunking",
        "chunks_cfg-fixed",
        [{
            "configuration_id": "cfg-fixed",
            "chunk_id": "chunk-1",
            "task_id": "task-1",
            "question_id": 0,
            "doc_idx": 0,
            "text": source_text,
            "start_offset": 0,
            "end_offset": len(source_text),
            "token_count": 3,
            "isGold": True,
            "isGoldByVariant": {"GPT|task-1": True},
            "metadata": {
                "doc_idx": 0,
                "start_offset": 0,
                "end_offset": len(source_text),
                "isGoldByVariant": {"GPT|task-1": True},
            },
        }],
        configuration_id="cfg-fixed",
        input_artifact_ids=["dataset-input"],
    )
    metrics_artifact_id = store.write_parquet(
        "chunking",
        "metrics_cfg-fixed",
        [{
            "configuration_id": "cfg-fixed",
            "example_id": "task-1",
            "metrics": {"chunking": {"gold": {"gold_span_coverage": 1.0}}},
        }],
        configuration_id="cfg-fixed",
        input_artifact_ids=["dataset-input"],
    )
    node = record_configuration_node(
        store,
        phase="chunking",
        configuration_id="cfg-fixed",
        configuration={"chunk_size": 64},
        strategy="fixed",
        input_artifact_ids=["dataset-input"],
        output_artifact_ids=[chunk_artifact_id],
        metrics_artifact_id=metrics_artifact_id,
        status="completed",
    )

    sample = SimpleNamespace(
        sample_id="source-row",
        task_id="task-1",
        question="Which word is highlighted?",
        documents=[source_text],
        original_data={
            "_ragbench_task": {
                "response_variants": [{
                    "source_record_id": "source-row",
                    "generation_model_name": "gpt-4.1",
                    "response": "TARGET",
                }]
            }
        },
        gold_variants=[{
            "sample_id": "source-row",
            "generation_model_name": "GPT",
            "annotating_model_name": "claude-3",
            "source_record_ids": ["source-row"],
            "documents_sentences": [[["s1", "TARGET"]]],
            "all_relevant_sentence_keys": ["s1"],
        }],
        metadata={},
    )
    from ragbench.datasets.snapshot import write_dataset_snapshot

    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 7,
            "sample_limit": 1,
        },
        tasks=[{
            "task_id": "task-1",
            "question": "Which word is highlighted?",
            "documents": [source_text],
            "gold_models": ["GPT"],
            "gold_variant_count": 1,
            "response_variants": [{
                "source_record_id": "source-row",
                "generation_model_name": "gpt-4.1",
                "response": "TARGET",
            }],
            "gold_source_spans": {"GPT|source-row": {"0": [[6, 12]]}},
            "task_detail": {
                "task_id": "task-1",
                "question": "Which word is highlighted?",
                "gold_variants": [],
            },
        }],
        profile={},
    )

    monkeypatch.setattr(
        "ragbench.api.load_samples",
        lambda *_args, **_kwargs: pytest.fail("The Flow UI must not load Hugging Face samples."),
    )

    with TestClient(create_app(str(root), str(CONFIG_DIR))) as flow_client:
        response = flow_client.get("/api/flow", params={"experiment": experiment_id})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["selected_sequence_id"] == node["node_id"]
    assert payload["selected_task_id"] == "task-1"
    assert payload["question"] == "Which word is highlighted?"
    chunk = payload["phases"]["chunking"]["chunks"][0]
    assert chunk["chunk_id"] == "chunk-1"
    assert chunk["gold_models"] == ["GPT"]
    assert chunk["gold_segments"] == [{"start": 6, "end": 12, "gold_models": ["GPT"]}]
    assert payload["phases"]["query_processing"]["is_passthrough"] is True
    assert payload["phases"]["embedding"]["status"] == "not_in_sequence"
    assert payload["phases"]["generation"]["available"] is False


def test_flow_api_reconstructs_all_stages_from_one_persisted_lineage_path(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ragbench.experiments.lineage import record_configuration_node
    from ragbench.storage.manager import ExperimentStore
    from ragbench.experiments import phase_engines

    experiment_id = "experiment-flow-full"
    task_id = "task-flow-1"
    output_root = tmp_path / "experiments"
    store = ExperimentStore(
        output_root,
        experiment_id,
        metadata={
            "subset": "techqa",
            "split": "validation",
            "seed": 11,
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "embedding_model": "test-embedding-model",
            "llm": "test-generator",
        },
    )
    source_text = "Gold evidence here. Unrelated material follows."
    chunk_a = "Gold evidence here."
    chunk_b = "Unrelated material follows."

    def write(phase, name, config_id, rows, inputs):
        return store.write_parquet(
            phase, f"{name}_{config_id}", rows,
            configuration_id=config_id, input_artifact_ids=inputs,
        )

    def metrics(phase, config_id, inputs):
        return write(
            phase, "metrics", config_id,
            [{
                "configuration_id": config_id,
                "example_id": task_id,
                "metrics": {},
                "status": "completed",
            }],
            inputs,
        )

    dataset_input = "dataset-input"
    chunk_config = "chunk-fixed"
    chunk_id = write(
        "chunking", "chunks", chunk_config,
        [
            {
                "configuration_id": chunk_config, "chunk_id": "chunk-a",
                "task_id": task_id, "question_id": 0, "doc_idx": 0,
                "text": chunk_a, "start_offset": 0, "end_offset": len(chunk_a),
                "token_count": 3, "isGoldByVariant": {"GPT|source-row": True},
                "metadata": {"doc_idx": 0, "start_offset": 0, "end_offset": len(chunk_a),
                             "isGoldByVariant": {"GPT|source-row": True}},
            },
            {
                "configuration_id": chunk_config, "chunk_id": "chunk-b",
                "task_id": task_id, "question_id": 0, "doc_idx": 0,
                "text": chunk_b, "start_offset": len(chunk_a) + 1,
                "end_offset": len(source_text), "token_count": 3,
                "isGoldByVariant": {"GPT|source-row": False},
                "metadata": {"doc_idx": 0, "start_offset": len(chunk_a) + 1,
                             "end_offset": len(source_text),
                             "isGoldByVariant": {"GPT|source-row": False}},
            },
        ],
        [dataset_input],
    )
    chunk_metrics = metrics("chunking", chunk_config, [dataset_input])
    chunk_node = record_configuration_node(
        store, phase="chunking", configuration_id=chunk_config,
        configuration={"chunk_size": 64}, strategy="fixed",
        input_artifact_ids=[dataset_input], output_artifact_ids=[chunk_id],
        metrics_artifact_id=chunk_metrics, status="completed",
    )

    embedding_config = "embedding-test"
    vectors_id = store.write_parquet(
        "embedding", "vectors",
        [
            {"configuration_id": embedding_config, "task_id": task_id, "chunk_id": "chunk-a",
             "vector": [1.0, 0.0], "embedding_model": "test-embedding-model"},
            {"configuration_id": embedding_config, "task_id": task_id, "chunk_id": "chunk-b",
             "vector": [0.8, 0.6], "embedding_model": "test-embedding-model"},
        ],
        configuration_id=embedding_config, input_artifact_ids=[chunk_id],
    )
    query_vectors_id = store.write_parquet(
        "embedding", "query_vectors",
        [{"configuration_id": embedding_config, "task_id": task_id,
          "query_text": "Where is the gold evidence?", "vector": [1.0, 0.0],
          "embedding_model": "test-embedding-model"}],
        configuration_id=embedding_config, input_artifact_ids=[chunk_id],
    )
    embedding_metrics = metrics(
        "embedding", embedding_config, [chunk_id]
    )
    embedding_node = record_configuration_node(
        store, phase="embedding", configuration_id=embedding_config,
        configuration={"model": "test-embedding-model"}, strategy="dense",
        input_artifact_ids=[chunk_id],
        output_artifact_ids=[vectors_id, query_vectors_id],
        metrics_artifact_id=embedding_metrics, status="completed",
    )

    query_config = "query-rewrite"
    transformed_id = write(
        "query_processing", "transformed_queries", query_config,
        [{
            "configuration_id": query_config, "example_id": task_id,
            "original_query": "Where is the gold evidence?",
            "transformed_query": "Find the sentence containing gold evidence.",
            "subquestions": ["Find the gold evidence sentence."],
            "transform_status": "completed", "transform_success": True,
        }],
        [dataset_input],
    )
    query_metrics = metrics("query_processing", query_config, [dataset_input])
    query_node = record_configuration_node(
        store, phase="query_processing", configuration_id=query_config,
        configuration={"num_rewrites": 1}, strategy="rewriting",
        input_artifact_ids=[dataset_input], output_artifact_ids=[transformed_id],
        metrics_artifact_id=query_metrics, status="completed",
    )

    retrieval_config = "retrieval-dense"
    retrieval_inputs = [chunk_id, vectors_id, query_vectors_id, transformed_id]
    candidate_pool_id = write(
        "retrieval", "candidate_pool", retrieval_config,
        [
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-b", "rank": 1, "score": 0.95},
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-a", "rank": 2, "score": 0.80},
        ],
        retrieval_inputs,
    )
    retrieved_id = write(
        "retrieval", "retrieved_chunks", retrieval_config,
        [
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-b", "rank": 1, "score": 0.95,
             "text": chunk_b, "transformed_query": "Find the sentence containing gold evidence."},
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-a", "rank": 2, "score": 0.80,
             "text": chunk_a, "transformed_query": "Find the sentence containing gold evidence."},
        ],
        retrieval_inputs,
    )
    rankings_id = write(
        "retrieval", "rankings", retrieval_config,
        [
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-b", "rank": 1, "score": 0.95},
            {"configuration_id": retrieval_config, "example_id": task_id,
             "chunk_id": "chunk-a", "rank": 2, "score": 0.80},
        ],
        retrieval_inputs,
    )
    retrieval_metrics = metrics("retrieval", retrieval_config, retrieval_inputs)
    retrieval_node = record_configuration_node(
        store, phase="retrieval", configuration_id=retrieval_config,
        configuration={"top_k": 2}, strategy="dense",
        input_artifact_ids=retrieval_inputs,
        output_artifact_ids=[candidate_pool_id, retrieved_id, rankings_id],
        metrics_artifact_id=retrieval_metrics, status="completed",
    )
    retrieval_trace_id = store.write_parquet(
        "retrieval", "question_trace",
        [{
            "phase": "retrieval",
            "task_id": task_id,
            "example_id": task_id,
            "configuration_id": retrieval_config,
            "strategy": "dense",
            "status": "completed",
            "execution_time_s": 0.42,
            "timings": {"retrieval_s": 0.12, "index_build_s": 0.30},
            "metrics": {"retrieval": {"ndcg": 0.9}},
            "input_artifact_ids": retrieval_inputs,
            "output_artifact_ids": [candidate_pool_id, retrieved_id, rankings_id],
            "metrics_artifact_id": retrieval_metrics,
            "upstream_configuration_ids": {
                "chunking": chunk_config,
                "embedding": embedding_config,
                "query_processing": query_config,
            },
        }],
        configuration_id=retrieval_config,
        input_artifact_ids=retrieval_inputs,
    )
    retrieval_node["output_artifact_ids"].append(retrieval_trace_id)
    store._save_metadata()

    rerank_config = "rerank-cross-encoder"
    rerank_inputs = [retrieved_id]
    before_id = write(
        "reranking", "rankings_before", rerank_config,
        [
            {"configuration_id": rerank_config, "example_id": task_id,
             "chunk_id": "chunk-b", "rank": 1},
            {"configuration_id": rerank_config, "example_id": task_id,
             "chunk_id": "chunk-a", "rank": 2},
        ],
        rerank_inputs,
    )
    after_id = write(
        "reranking", "rankings_after", rerank_config,
        [
            {"configuration_id": rerank_config, "example_id": task_id,
             "chunk_id": "chunk-a", "rank": 1},
            {"configuration_id": rerank_config, "example_id": task_id,
             "chunk_id": "chunk-b", "rank": 2},
        ],
        rerank_inputs,
    )
    rerank_metrics = metrics("reranking", rerank_config, rerank_inputs)
    rerank_node = record_configuration_node(
        store, phase="reranking", configuration_id=rerank_config,
        configuration={"candidate_k": 2}, strategy="cross_encoder",
        input_artifact_ids=rerank_inputs,
        output_artifact_ids=[before_id, after_id],
        metrics_artifact_id=rerank_metrics, status="completed",
    )

    generation_config = "generation-zero-shot"
    generation_inputs = [after_id]
    prompt_id = write(
        "prompting", "prompts", generation_config,
        [{
            "configuration_id": generation_config, "example_id": task_id,
            "question": "Where is the gold evidence?",
            "rendered_prompts": ["SYSTEM: Answer using the supplied context.\nUSER: Find gold evidence."],
            "prompt_capture_status": "captured", "llm_model": "test-generator",
        }],
        generation_inputs,
    )
    answer_id = write(
        "prompting", "generated_answers", generation_config,
        [{
            "configuration_id": generation_config, "example_id": task_id,
            "answer": "The gold evidence is in the first passage.",
            "reference_answer": "Gold evidence is stated in the first passage.",
        }],
        generation_inputs,
    )
    generation_metrics = metrics("prompting", generation_config, generation_inputs)
    prompt_node = record_configuration_node(
        store, phase="prompting", configuration_id=generation_config,
        configuration={"prompt_template": "zero_shot"}, strategy="zero_shot",
        input_artifact_ids=generation_inputs,
        output_artifact_ids=[prompt_id, answer_id],
        metrics_artifact_id=generation_metrics, status="completed",
    )

    assert embedding_node["node_id"] in retrieval_node["parent_node_ids"]
    assert query_node["node_id"] in retrieval_node["parent_node_ids"]
    assert chunk_node["node_id"] in retrieval_node["parent_node_ids"]
    assert rerank_node["node_id"] in prompt_node["parent_node_ids"]

    sample = SimpleNamespace(
        sample_id="source-row",
        task_id=task_id,
        question="Where is the gold evidence?",
        documents=[source_text],
        original_data={
            "_ragbench_task": {
                "response_variants": [{
                    "source_record_id": "source-row",
                    "generation_model_name": "gpt-4.1",
                    "response": "Original GPT reference answer.",
                }]
            }
        },
        gold_variants=[{
            "sample_id": "source-row",
            "generation_model_name": "GPT",
            "annotating_model_name": "claude-3",
            "source_record_ids": ["source-row"],
            "documents_sentences": [[["s1", "Gold evidence"]]],
            "all_relevant_sentence_keys": ["s1"],
        }],
        metadata={},
    )
    from ragbench.datasets.snapshot import write_dataset_snapshot

    write_dataset_snapshot(
        store.root,
        identity={
            "dataset_id": "galileo-ai/ragbench",
            "dataset_revision": "test-revision",
            "subset": "techqa",
            "split": "validation",
            "split_role": "comparison",
            "seed": 11,
            "sample_limit": 1,
        },
        tasks=[{
            "task_id": task_id,
            "question": "Where is the gold evidence?",
            "documents": [source_text],
            "gold_models": ["GPT"],
            "gold_variant_count": 1,
            "response_variants": [{
                "source_record_id": "source-row",
                "generation_model_name": "gpt-4.1",
                "response": "Original GPT reference answer.",
            }],
            "gold_source_spans": {"GPT|source-row": {
                "0": [[0, len("Gold evidence")]]
            }},
            "task_detail": {
                "task_id": task_id,
                "question": "Where is the gold evidence?",
                "gold_variants": [],
            },
        }],
        profile={},
    )

    monkeypatch.setattr(
        "ragbench.api.load_samples",
        lambda *_args, **_kwargs: pytest.fail("The Flow UI must not load Hugging Face samples."),
    )

    with TestClient(create_app(str(output_root), str(CONFIG_DIR))) as flow_client:
        response = flow_client.get("/api/flow", params={"experiment": experiment_id})

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["sequence"]["label"] == (
        "fixed-rewrite-dense-cross-encoder-zero-shot"
    )
    assert payload["sequence"]["complete"] is True
    assert payload["phases"]["embedding"]["points"][0]["cosine_distance"] == 0.0
    assert payload["phases"]["embedding"]["points"][0]["gold_models"] == ["GPT"]
    assert payload["phases"]["query_processing"]["transformed_query"] == (
        "Find the sentence containing gold evidence."
    )
    assert [item["chunk_id"] for item in payload["phases"]["retrieval"]["ranking"]] == [
        "chunk-b", "chunk-a"
    ]
    assert [item["chunk_id"] for item in payload["phases"]["reranking"]["before"]] == [
        "chunk-b", "chunk-a"
    ]
    assert [item["chunk_id"] for item in payload["phases"]["reranking"]["after"]] == [
        "chunk-a", "chunk-b"
    ]
    assert payload["phases"]["generation"]["prompt"].startswith("SYSTEM:")
    assert payload["phases"]["generation"]["answer"].startswith("The gold evidence")
    assert payload["phases"]["generation"]["reference_answer"].startswith("Gold evidence")
    assert payload["phases"]["generation"]["references"][0]["model"] == "gpt-4.1"
    assert payload["execution_trace"]["retrieval"]["task_id"] == task_id
    assert payload["execution_trace"]["retrieval"]["timings"]["index_build_s"] == 0.30
    assert payload["execution_trace"]["retrieval"]["upstream_configuration_ids"]["chunking"] == chunk_config
