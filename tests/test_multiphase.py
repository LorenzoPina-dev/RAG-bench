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
    assert child.metadata["parent_experiment_id"] == "parent"
    assert child.metadata["branch_configuration_id"] == "chunk-a"
    assert "branch_experiments" not in child.metadata


def test_branch_id_is_stable_and_separates_upstream_configurations():
    first = _branch_id("experiment", "chunking", "config-a")
    assert first == _branch_id("experiment", "chunking", "config-a")
    assert first != _branch_id("experiment", "chunking", "config-b")
