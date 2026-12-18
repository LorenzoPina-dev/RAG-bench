"""Smoke test del frontend standalone e delle API FastAPI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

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
        "js/charts.js",
        "js/app.js",
        "js/pages/overview.js",
        "js/pages/studio.js",
        "js/pages/validation.js",
        "js/pages/test-results.js",
        "js/pages/explorer.js",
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
        "/api/runs": {"experiment_id", "runs", "progress_rows", "logs", "has_data"},
        "/api/artifacts": {"experiment_id", "rows", "total", "has_data"},
        "/api/settings": {"settings", "preflight", "models", "split_table", "expected_gold", "metric_registry"},
    }
    for path, keys in expected_keys.items():
        response = client.get(path)
        assert response.status_code == 200, path
        payload = response.json()
        assert keys.issubset(payload.keys()), path


def test_artifacts_are_unique_and_previewable(client: TestClient) -> None:
    payload = client.get("/api/artifacts").json()
    rows = payload["rows"]
    ids = [row["artifact_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert payload["total"] == len(rows)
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


def test_shell_wayfinding_assets(client: TestClient) -> None:
    """The shell keeps the usability affordances the workspace depends on."""
    app_js = client.get("/js/app.js").text
    assert "data-skip-link" in app_js
    assert "route-announcer" in app_js
    assert "refresh-context" in app_js
    assert "noExperimentMarkup" in app_js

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



def test_run_endpoint_translates_studio_custom_configs_into_runner_grid(tmp_path, monkeypatch):
    """The Studio POST must persist the selected variants in the format the runner reads."""
    import yaml
    from pathlib import Path
    from pathlib import Path

    from ragbench.experiments import dashboard_studio

    results_dir = tmp_path / "results"
    captured = []

    with dashboard_studio._LOCK:
        dashboard_studio._ACTIVE.clear()

    def fake_worker(args):
        # The API must not create the experiment root before ExperimentStore.
        assert not (results_dir / args["experiment_id"]).exists()
        captured.append(args)
        with dashboard_studio._LOCK:
            dashboard_studio._ACTIVE[args["experiment_id"]]["finished"] = True

    monkeypatch.setattr(dashboard_studio, "_worker", fake_worker)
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
                }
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
                "variants": [{"chunk_size": 128, "chunk_overlap": 26}]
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

    import shutil

    shutil.rmtree(config_workspace, ignore_errors=True)
    import shutil

    shutil.rmtree(config_workspace, ignore_errors=True)
    with dashboard_studio._LOCK:
        dashboard_studio._ACTIVE.pop(result["experiment_id"], None)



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
    from ragbench.experiments import dashboard_studio

    results_dir = tmp_path / "results"
    captured = []
    with dashboard_studio._LOCK:
        dashboard_studio._ACTIVE.clear()

    def fake_worker(args):
        captured.append(args)
        with dashboard_studio._LOCK:
            dashboard_studio._ACTIVE[args["experiment_id"]]["finished"] = True

    monkeypatch.setattr(dashboard_studio, "_worker", fake_worker)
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
    with dashboard_studio._LOCK:
        dashboard_studio._ACTIVE.pop(response.json()["experiment_id"], None)
