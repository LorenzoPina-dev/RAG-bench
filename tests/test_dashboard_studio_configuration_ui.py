from dash import dcc

from ragbench.experiments.dashboard_studio import create_app


def _walk_components(component):
    yield component
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            if child is not None:
                yield from _walk_components(child)
    elif children is not None and not isinstance(children, (str, bytes)):
        yield from _walk_components(children)


def test_experiment_studio_exposes_independent_multi_selects_for_each_phase(tmp_path):
    app = create_app(output_root=tmp_path)
    components = {
        component.id: component
        for component in _walk_components(app.layout)
        if getattr(component, "id", None)
    }

    phases = (
        "chunking",
        "query_processing",
        "retrieval",
        "reranking",
        "prompting",
    )
    for phase in phases:
        selector = components[f"config-ids-{phase}"]
        assert isinstance(selector, dcc.Dropdown)
        assert selector.multi is True
        assert selector.value == []
        assert selector.options
        assert all(option["value"].startswith(f"{phase}-") for option in selector.options)
        assert all(" · " in option["label"] for option in selector.options)

    assert "config-selection-summary" in components
    assert "config-phase" not in components
    assert "config-ids" not in components

    tabs = components["studio-tabs"]
    assert {tab.value for tab in tabs.children} == {
        "overview", "configuration", "metrics", "test-results",
        "pipeline-explorer", "lineage", "progress", "artifacts", "settings",
    }
    for component_id in (
        "overview-status",
        "overview-kpis",
        "overview-phase-table",
        "overview-recent-activity",
        "overview-open-lineage",
        "overview-open-runs",
        "overview-new-experiment",
        "workspace-page-actions",
        "overview-diagnostics",
        "workspace-page-description",
        "studio-preview-dataset",
        "studio-preview-split",
        "studio-preview-phases",
        "studio-preview-configs",
        "studio-preview-samples",
        "progress-run-context",
        "progress-summary",
        "progress-activity",
        "test-results-kpis",
        "test-open-validation",
        "pipeline-open-lineage",
        "artifact-open-lineage",
        "artifact-search",
        "artifact-detail-summary",
        "artifact-detail",
        "freeze-selection",
        "freeze-config-chunking",
        "freeze-config-retrieval",
        "freeze-selection-result",
        "test-results-table",
        "retrieval-interaction-metric",
        "retrieval-interaction-matrix",
        "retrieval-interaction-table",
        "chunking-panel-metric",
        "chunking-panel-score-graph",
        "chunking-panel-score-table",
        "chunking-paired-comparison-table",
        "prepare-chunking-panel",
        "freeze-chunking-panel",
        "chunking-panel-action-status",
        "test-retrieval-matrix",
        "test-validation-delta-table",
        "pipeline-node-detail",
        "pipeline-task-detail",
        "artifact-catalog-table",
        "selection-experiment-id",
        "load-frozen-selection",
        "frozen-selection-load-status",
        "config-ids-embedding",
    ):
        assert component_id in components
    navigation_ids = (
        "nav-overview",
        "nav-studio",
        "nav-runs",
        "nav-lineage",
        "nav-validation",
        "nav-test",
        "nav-explorer",
        "nav-artifacts",
        "nav-settings",
    )
    assert set(navigation_ids).issubset(components)
    assert components["nav-overview"].className == "bench-nav-button is-active"
    assert all(
        components[component_id].className == "bench-nav-button"
        for component_id in navigation_ids[1:]
    )
    assert [components[component_id].children for component_id in navigation_ids] == [
        "Overview",
        "Configurazione run",
        "Avanzamento",
        "DAG / Lineage",
        "Validation Lab",
        "Test Results",
        "Pipeline Explorer",
        "Artifacts",
        "Settings",
    ]
    tab_labels = {tab.value: tab.label for tab in tabs.children}
    assert tab_labels["configuration"] == "Configurazione run"
    assert tab_labels["progress"] == "Avanzamento"
    navigation_callback = next(
        callback
        for callback in app.callback_map.values()
        if any(item["id"] == "overview-new-experiment" for item in callback["inputs"])
    )
    assert navigation_callback is not None
    visible_component_text = " ".join(
        str(getattr(component, "children", ""))
        for component in _walk_components(app.layout)
    )
    assert "Confirmation / test runs" not in visible_component_text
    assert "Run di test registrate" in visible_component_text

    assert components["overview-phase-table"].className == "bench-pipeline-strip"
    assert components["progress-summary"].className == "bench-kpi-grid"
    assert components["studio-tabs"].className == "bench-tabs"
    assert "bench-studio-layout" in {
        component.className
        for component in _walk_components(app.layout)
        if getattr(component, "className", None)
    }
    assert {component_id for component_id in components if component_id.startswith("config-ids-")} >= {
        "config-ids-chunking",
        "config-ids-query_processing",
        "config-ids-retrieval",
        "config-ids-reranking",
        "config-ids-prompting",
        "config-ids-embedding",
    }

    retrieval_columns = {column["id"] for column in components["retrieval-interaction-table"].columns}
    assert {"recall_ci", "ndcg_ci"}.issubset(retrieval_columns)

    paired_columns = {column["id"] for column in components["chunking-paired-comparison-table"].columns}
    assert {"candidate_configuration_id", "reference_configuration_id", "delta_macro_ci", "multiple_comparison_adjustment", "paired_query_count_by_dataset"}.issubset(paired_columns)

    panel_columns = {column["id"] for column in components["chunking-panel-score-table"].columns}
    assert {"dense_ci", "bm25_ci", "hybrid_ci", "macro_ci", "common_query_count"}.issubset(panel_columns)

    test_comparison_columns = {column["id"] for column in components["test-validation-delta-table"].columns}
    assert {
        "validation_recall_ci", "test_recall_ci", "delta_recall_ci",
        "recall_cohort_overlap_count", "validation_ndcg_ci",
        "test_ndcg_ci", "delta_ndcg_ci", "comparison_note",
    }.issubset(test_comparison_columns)
    for component_id in (
        "phase-progress-graph",
        "lineage-graph",
        "chunking-rank-graph",
        "chunking-fragmentation-graph",
        "chunking-runtime-graph",
        "chunking-redundancy-graph",
        "phase-primary-graph",
    ):
        assert component_id in components

    frozen_loader_callback = next(
        callback
        for callback in app.callback_map.values()
        if any(item["id"] == "load-frozen-selection" for item in callback["inputs"])
    )
    frozen_loader_state_ids = {item["id"] for item in frozen_loader_callback["state"]}
    assert {"selection-experiment-id", "dataset"}.issubset(frozen_loader_state_ids)

    launch_callback = next(
        callback
        for callback in app.callback_map.values()
        if any(item["id"] == "start-run" for item in callback["inputs"])
    )
    launch_state_ids = {item["id"] for item in launch_callback["state"]}
    assert {f"config-ids-{phase}" for phase in phases}.issubset(launch_state_ids)



def test_chunking_panel_baselines_are_fixed_and_top_ten():
    from ragbench.core.configuration import generate_phase_configs, load_benchmark_config
    from ragbench.experiments.dashboard_studio import chunking_panel_baselines

    config = load_benchmark_config()
    baseline_ids = chunking_panel_baselines(config)
    assert set(baseline_ids) == {"dense", "sparse", "hybrid"}

    rows = {
        row["configuration_id"]: row
        for row in generate_phase_configs(config, "retrieval")
    }
    selected = [rows[config_id]["configuration"] for config_id in baseline_ids.values()]
    assert all(int(row["top_k"]) == 10 for row in selected)
    assert all(int(row["candidate_k"]) == 20 for row in selected)
    assert rows[baseline_ids["dense"]]["configuration"]["similarity"] == "cosine"
    assert rows[baseline_ids["sparse"]]["configuration"]["algorithm"] == "BM25"
    assert rows[baseline_ids["hybrid"]]["configuration"]["fusion"].upper() == "RRF"
