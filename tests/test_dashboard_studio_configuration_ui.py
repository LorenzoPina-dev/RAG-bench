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


def test_experiment_studio_is_compact_and_uses_explicit_baseline_selections(tmp_path):
    app = create_app(output_root=tmp_path)
    component_list = list(_walk_components(app.layout))
    components = {
        component.id: component
        for component in component_list
        if getattr(component, "id", None)
    }
    ids = [component.id for component in component_list if getattr(component, "id", None)]
    assert len(ids) == len(set(ids)), "Dashboard component IDs must be unique."

    phases = ("chunking", "query_processing", "retrieval", "reranking", "prompting")
    for phase in phases:
        selector = components[f"config-ids-{phase}"]
        assert isinstance(selector, dcc.Dropdown)
        assert selector.multi is True
        assert len(selector.value) == 1
        assert selector.options
        assert all(option["value"].startswith(f"{phase}-") for option in selector.options)
        assert all(option["label"].strip() for option in selector.options)

    tabs = components["studio-tabs"]
    assert {tab.value for tab in tabs.children} == {
        "overview", "configuration", "metrics", "test-results",
        "pipeline-explorer", "lineage", "progress", "artifacts", "settings",
    }

    navigation_ids = (
        "nav-overview", "nav-studio", "nav-runs",
        "nav-lineage", "nav-validation", "nav-test",
    )
    assert set(navigation_ids).issubset(components)
    assert components["nav-overview"].className == "bench-nav-button is-active"
    assert all(
        components[component_id].className == "bench-nav-button"
        for component_id in navigation_ids[1:]
    )
    assert [components[component_id].children for component_id in navigation_ids] == [
        "Overview", "Experiment Studio", "Run Monitor",
        "DAG / Lineage", "Validation Lab", "Test Results",
    ]

    tab_labels = {tab.value: tab.label for tab in tabs.children}
    assert tab_labels["configuration"] == "Experiment Studio"
    assert tab_labels["progress"] == "Run Monitor"

    essential_components = (
        "overview-status", "overview-kpis", "overview-phase-table",
        "overview-diagnostics", "studio-preview-configs", "start-run",
        "progress-summary", "phase-progress-graph", "freeze-selection",
        "chunking-panel-score-graph", "retrieval-interaction-matrix",
        "test-results-kpis", "test-retrieval-matrix",
        "test-validation-delta-table", "config-ids-embedding",
    )
    assert set(essential_components).issubset(components)

    assert components["overview-phase-table"].className == "bench-pipeline-strip"
    assert components["progress-summary"].className == "bench-kpi-grid"
    assert components["studio-tabs"].className == "bench-tabs"
    classes = {
        component.className
        for component in component_list
        if getattr(component, "className", None)
    }
    assert {"bench-shell", "bench-sidebar", "bench-content"}.issubset(classes)

    retrieval_columns = {
        column["id"] for column in components["retrieval-interaction-table"].columns
    }
    assert {"recall_ci", "ndcg_ci"}.issubset(retrieval_columns)

    paired_columns = {
        column["id"] for column in components["chunking-paired-comparison-table"].columns
    }
    assert {
        "candidate_configuration_id", "reference_configuration_id",
        "delta_macro_ci", "paired_query_count_by_dataset",
    }.issubset(paired_columns)

    test_comparison_columns = {
        column["id"] for column in components["test-validation-delta-table"].columns
    }
    assert {
        "validation_recall_ci", "test_recall_ci", "delta_recall_ci",
        "recall_cohort_overlap_count", "validation_ndcg_ci",
        "test_ndcg_ci", "delta_ndcg_ci", "comparison_note",
    }.issubset(test_comparison_columns)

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
