"""Static contract checks for the standalone browser application."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_JS = REPO_ROOT / "frontend" / "js"


def _exported_names(source: str, assignment: str) -> set[str]:
    start = source.index(assignment)
    opening = source.index("{", start)
    closing = source.index("\n  };", opening)
    block = source[opening + 1 : closing]
    return set(re.findall(r"^\s{2,}([A-Za-z_$][\w$]*)\s*(?::|,)", block, re.MULTILINE))


def test_every_spa_api_and_app_call_has_a_matching_export() -> None:
    api_source = (FRONTEND_JS / "api.js").read_text(encoding="utf-8")
    app_source = (FRONTEND_JS / "app.js").read_text(encoding="utf-8")

    api_exports = _exported_names(api_source, "RB.api =")
    app_exports = _exported_names(app_source, "RB.app =")

    api_calls: set[str] = set()
    app_calls: set[str] = set()
    for path in FRONTEND_JS.rglob("*.js"):
        source = path.read_text(encoding="utf-8")
        api_calls.update(re.findall(r"\bRB\.api\.([A-Za-z_$][\w$]*)\s*\(", source))
        app_calls.update(re.findall(r"\bRB\.app\.([A-Za-z_$][\w$]*)\s*\(", source))

    assert api_calls <= api_exports, f"Missing RB.api exports: {sorted(api_calls - api_exports)}"
    assert app_calls <= app_exports, f"Missing RB.app exports: {sorted(app_calls - app_exports)}"


def test_studio_run_flow_uses_the_current_shell_contract() -> None:
    studio = (FRONTEND_JS / "pages" / "studio.js").read_text(encoding="utf-8")
    dataset = (FRONTEND_JS / "pages" / "dataset.js").read_text(encoding="utf-8")
    api_source = (FRONTEND_JS / "api.js").read_text(encoding="utf-8")
    assert "getDatasetAnalysis" in api_source
    assert "RB.api.getDatasetAnalysis(" in dataset
    assert "RB.api.startRun(" in studio
    assert "RB.app.setExperiment(" in studio
    assert "RB.app.reload()" in studio
    assert "RB.api.runExperiment(" not in studio
    assert "RB.app.refreshContext(" not in studio
    assert '<option value="confirmation"' not in studio



def test_embedding_phase_results_are_grouped_by_chunker_and_show_metric_details() -> None:
    phase_results = (
        FRONTEND_JS / "pages" / "phase-results.js"
    ).read_text(encoding="utf-8")
    assert "embeddingCoverageHtml" in phase_results
    assert "embeddingMetricDetails" in phase_results
    assert "upstream_chunker_strategy" in phase_results
    assert "phase-results-group-row" in phase_results
    assert "Mediana" in phase_results
    assert "Copertura" in phase_results



def test_embedding_coverage_exposes_failed_branch_reasons() -> None:
    phase_results = (
        FRONTEND_JS / "pages" / "phase-results.js"
    ).read_text(encoding="utf-8")
    assert "embedding_status" in phase_results
    assert "failure_reason" in phase_results
    assert "failure_type" in phase_results
    assert "branch embedding non creato" in phase_results
