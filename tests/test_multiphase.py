from ragbench.core.configuration import load_benchmark_config
from ragbench.experiments.multiphase import (
    _branch_id,
    _build_configuration_plan,
    _copy_completed_prefix,
)
from ragbench.storage.manager import ExperimentStore


def test_branch_copy_preserves_artifact_ids_and_does_not_copy_sibling_links(tmp_path):
    source = ExperimentStore(
        tmp_path, "parent", metadata={"subset": "techqa", "split": "validation"}
    )
    artifact_id = source.write_parquet(
        "chunking",
        "chunks",
        [{"configuration_id": "chunk-a", "text": "source chunk"}],
        configuration_id="chunking-grid",
        input_artifact_ids=["dataset-input"],
    )
    source.write_summary("chunking", {"phase": "chunking", "status": "completed"})
    source.metadata["branch_experiments"] = ["old-sibling"]
    source._save_metadata()

    child = _copy_completed_prefix(
        source,
        "child",
        str(tmp_path),
        branch_metadata={
            "parent_experiment_id": "parent",
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
        },
        resume=False,
    )

    assert child.metadata["stages"]["chunking/chunks"]["artifact_id"] == artifact_id
    assert child.read_parquet("chunking", "chunks") == [
        {"configuration_id": "chunk-a", "text": "source chunk"}
    ]
    assert child.metadata["stages"]["chunking/chunks"]["read_only_reference"] is True
    assert child.metadata["stages"]["chunking/chunks"]["artifact_ref"]["experiment_id"] == "parent"
    assert not child.artifact_path("chunking", "chunks").exists()
    assert child.metadata["parent_experiment_id"] == "parent"
    assert child.metadata["branch_configuration_id"] == "chunk-a"
    assert "branch_experiments" not in child.metadata


def test_branch_id_is_stable_and_separates_upstream_configurations():
    first = _branch_id("experiment", "chunking", "config-a")
    assert first == _branch_id("experiment", "chunking", "config-a")
    assert first != _branch_id("experiment", "chunking", "config-b")


def test_dashboard_phase_dependencies_are_validated():
    import pytest
    from ragbench.experiments.dashboard_studio import validate_phase_dependencies

    assert validate_phase_dependencies(["chunking", "retrieval"]) == (
        "chunking", "retrieval"
    )
    assert validate_phase_dependencies(["chunking", "embedding", "retrieval"]) == (
        "chunking", "embedding", "retrieval"
    )
    with pytest.raises(ValueError, match="embedding richiede chunking"):
        validate_phase_dependencies(["embedding"])
    with pytest.raises(ValueError, match="reranking richiede"):
        validate_phase_dependencies(["chunking", "reranking"])


def test_dashboard_progress_reads_incremental_chunk_artifacts(tmp_path):
    import json
    from ragbench.experiments.dashboard_studio import progress_snapshot

    experiment_id = "experiment-live"
    folder = tmp_path / experiment_id
    folder.mkdir()
    metadata = {
        "experiment_id": experiment_id,
        "status": "running",
        "phase_progress": {
            "chunking": {
                "status": "running", "total_configurations": 3,
                "completed_configurations": 1,
                "completed_configuration_ids": ["chunk-a"],
            }
        },
        "stages": {
            "chunking/chunks_chunk-a": {"status": "completed"},
            "chunking/metrics_chunk-a": {"status": "completed"},
            "chunking/chunks_chunk-b": {"status": "completed"},
        },
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    snapshot = progress_snapshot(tmp_path, experiment_id)
    row = next(item for item in snapshot["rows"] if item["phase"] == "chunking")
    assert row["completed"] == 2
    assert row["total"] == 3
    assert row["percent"] == 66.7



def test_dashboard_deduplicates_inherited_lineage_and_finds_nested_branches(tmp_path):
    import json
    from ragbench.experiments.dashboard_studio import progress_snapshot

    root_id = "dag-root"
    child_id = f"{root_id}__chunking-a"
    grandchild_id = f"{child_id}__query-b"
    root_node = {
        "node_id": "chunking:chunk-a:root",
        "phase": "chunking",
        "configuration_id": "chunk-a",
        "parent_node_ids": [],
        "status": "completed",
    }
    child_node = {
        "node_id": "query_processing:query-b:child",
        "phase": "query_processing",
        "configuration_id": "query-b",
        "parent_node_ids": [root_node["node_id"]],
        "status": "completed",
    }
    grandchild_node = {
        "node_id": "retrieval:retrieval-c:grandchild",
        "phase": "retrieval",
        "configuration_id": "retrieval-c",
        "parent_node_ids": [root_node["node_id"], child_node["node_id"]],
        "status": "completed",
    }

    def write_store(experiment_id, metadata):
        folder = tmp_path / experiment_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metadata.json").write_text(
            json.dumps({"experiment_id": experiment_id, **metadata}),
            encoding="utf-8",
        )

    write_store(root_id, {
        "branch_experiments": [child_id],
        "lineage_nodes": {root_node["node_id"]: root_node},
    })
    write_store(child_id, {
        "parent_experiment_id": root_id,
        "lineage_nodes": {
            root_node["node_id"]: root_node,
            child_node["node_id"]: child_node,
        },
    })
    write_store(grandchild_id, {
        "parent_experiment_id": child_id,
        "lineage_nodes": {
            root_node["node_id"]: root_node,
            child_node["node_id"]: child_node,
            grandchild_node["node_id"]: grandchild_node,
        },
    })

    snapshot = progress_snapshot(tmp_path, root_id)
    node_ids = [node["node_id"] for node in snapshot["nodes"]]
    assert set(node_ids) == {
        root_node["node_id"],
        child_node["node_id"],
        grandchild_node["node_id"],
    }
    assert len(node_ids) == len(set(node_ids))
    assert snapshot["stores"] == 3



def test_confirmation_run_catalog_aggregates_branch_artifacts_once(tmp_path):
    from ragbench.experiments.dashboard_studio import confirmation_run_rows

    root = ExperimentStore(
        tmp_path,
        "test-root",
        metadata={
            "split_role": "confirmation",
            "split": "test",
            "subset": "techqa",
            "validation_experiment_id": "validation-root",
            "validation_selection_id": "selection-frozen",
            "branch_experiments": ["test-root__chunk-a"],
        },
    )
    root.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-a", "status": "completed"}],
        configuration_id="chunking-root",
    )
    root.finish()

    branch = ExperimentStore(
        tmp_path,
        "test-root__chunk-a",
        metadata={
            "split_role": "confirmation",
            "split": "test",
            "subset": "techqa",
            "parent_experiment_id": "test-root",
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
            "validation_experiment_id": "validation-root",
            "validation_selection_id": "selection-frozen",
        },
    )
    branch.write_parquet(
        "retrieval",
        "metrics",
        [{"configuration_id": "retrieval-dense", "status": "completed"}],
        configuration_id="retrieval-root",
    )
    branch.finish()

    rows = confirmation_run_rows(tmp_path)

    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "test-root"
    assert rows[0]["validation_experiment_id"] == "validation-root"
    assert rows[0]["selection_id"] == "selection-frozen"
    assert rows[0]["branch_count"] == 1
    assert rows[0]["completed_phase_count"] == 2
    assert set(rows[0]["phases_completed"].split(", ")) == {"chunking", "retrieval"}
    assert rows[0]["artifact_count"] == 2



def test_configuration_plan_persists_exact_runnable_ids_and_rejects_stale_ids():
    import pytest

    config = load_benchmark_config()
    all_chunking_rows = [
        row for row in config and __import__(
            "ragbench.core.configuration",
            fromlist=["generate_phase_configs"],
        ).generate_phase_configs(config, "chunking")
        if row.get("runnable", True)
    ]
    all_ids = {str(row["configuration_id"]) for row in all_chunking_rows}
    assert all_ids

    full_plan = _build_configuration_plan(config, ["chunking"], {})
    assert set(full_plan["chunking"]) == all_ids

    selected = sorted(all_ids)[:2]
    selected_plan = _build_configuration_plan(
        config,
        ["chunking"],
        {"chunking": selected},
    )
    assert selected_plan["chunking"] == selected

    with pytest.raises(ValueError, match="absent or non-runnable"):
        _build_configuration_plan(
            config,
            ["chunking"],
            {"chunking": ["stale-configuration-id"]},
        )
