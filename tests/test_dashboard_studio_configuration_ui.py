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
        "configuration", "progress", "lineage", "metrics"
    }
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

    launch_callback = next(
        callback
        for callback in app.callback_map.values()
        if any(item["id"] == "start-run" for item in callback["inputs"])
    )
    launch_state_ids = {item["id"] for item in launch_callback["state"]}
    assert {f"config-ids-{phase}" for phase in phases}.issubset(launch_state_ids)
