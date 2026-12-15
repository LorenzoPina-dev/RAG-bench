from ragbench.experiments.multiphase import _branch_id, _copy_completed_prefix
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
