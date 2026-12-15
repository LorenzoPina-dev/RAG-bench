import json

import pytest

from ragbench.experiments.protocol import (
    assert_frozen_configuration_ids_available,
    assert_split_role_allowed,
    freeze_experiment_selection,
    freeze_validation_selection,
    load_validation_selection,
)
from ragbench.storage.manager import ExperimentStore
from ragbench.storage.parquet import write_records


ROLES = {
    "exploration": "train",
    "comparison": "validation",
    "confirmation": "test",
}


def snapshot():
    return freeze_validation_selection(
        experiment_id="exp-001",
        dataset_id="ragbench",
        dataset_revision="rev-1",
        dataset_subset="techqa",
        seed=42,
        selected_configurations={
            "chunking": ["chunking-fixed-abc"],
            "retrieval": ["retrieval-dense-def", "retrieval-hybrid-xyz"],
        },
        primary_metric="evidence_recall_at_fixed_budget",
        validation_run_ids=["run-10", "run-11"],
    )


def test_confirmation_is_locked_without_frozen_validation_selection():
    with pytest.raises(ValueError, match="freeze a validation selection"):
        assert_split_role_allowed(
            split_role="confirmation",
            split_roles=ROLES,
            selection_snapshot=None,
        )


def test_confirmation_accepts_only_exact_frozen_configuration_sets():
    frozen = snapshot()
    assert_split_role_allowed(
        split_role="confirmation",
        split_roles=ROLES,
        selection_snapshot=frozen,
        selected_configuration_ids={
            "chunking": ["chunking-fixed-abc"],
            "retrieval": ["retrieval-dense-def", "retrieval-hybrid-xyz"],
        },
        dataset_id="ragbench",
        dataset_revision="rev-1",
        dataset_subset="techqa",
        seed=42,
    )
    with pytest.raises(ValueError, match="cannot change retrieval"):
        assert_split_role_allowed(
            split_role="confirmation",
            split_roles=ROLES,
            selection_snapshot=frozen,
            selected_configuration_ids={"chunking": ["chunking-fixed-abc"], "retrieval": ["retrieval-dense-def"]},
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dataset_id": "other"}, "dataset_id"),
        ({"dataset_revision": "rev-2"}, "dataset_revision"),
        ({"dataset_subset": "cuad"}, "dataset subset"),
        ({"seed": 7}, "seed"),
    ],
)
def test_confirmation_rejects_snapshot_identity_mismatch(kwargs, message):
    with pytest.raises(ValueError, match=message):
        assert_split_role_allowed(
            split_role="confirmation",
            split_roles=ROLES,
            selection_snapshot=snapshot(),
            selected_configuration_ids={
                "chunking": ["chunking-fixed-abc"],
                "retrieval": ["retrieval-dense-def", "retrieval-hybrid-xyz"],
            },
            **kwargs,
        )


def test_validation_and_exploration_remain_available_for_search():
    for role in ("exploration", "comparison"):
        assert_split_role_allowed(
            split_role=role,
            split_roles=ROLES,
            selection_snapshot=None,
        )


def test_snapshot_requires_validation_provenance_and_has_stable_config_mapping():
    with pytest.raises(ValueError, match="validation run"):
        freeze_validation_selection(
            experiment_id="exp-001",
            dataset_id="ragbench",
            dataset_revision="rev-1",
            seed=42,
            selected_configurations={"chunking": "fixed"},
            primary_metric="recall",
            validation_run_ids=[],
        )
    result = snapshot()
    assert result["status"] == "frozen"
    assert result["selected_configurations"] == {
        "chunking": ["chunking-fixed-abc"],
        "retrieval": ["retrieval-dense-def", "retrieval-hybrid-xyz"],
    }
    assert result["selection_id"].startswith("selection-")


def test_freeze_validation_selection_reads_completed_comparison_artifacts(tmp_path):
    store = ExperimentStore(
        tmp_path,
        "validation-exp",
        metadata={
            "split_role": "comparison",
            "split": "validation",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "subset": "techqa",
            "seed": 42,
        },
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-fixed", "status": "completed"}],
        configuration_id="chunking-batch",
    )
    store.finish()
    branch = ExperimentStore(
        tmp_path,
        "validation-exp__retrieval",
        metadata={
            "split_role": "comparison",
            "split": "validation",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "subset": "techqa",
            "seed": 42,
            "parent_experiment_id": "validation-exp",
        },
    )
    branch.write_parquet(
        "retrieval",
        "metrics",
        [
            {"configuration_id": "retrieval-dense", "status": "completed"},
            {"configuration_id": "retrieval-hybrid", "status": "completed"},
        ],
        configuration_id="retrieval-batch",
    )
    branch.finish()
    store.metadata["branch_experiments"] = ["validation-exp__retrieval"]
    store._save_metadata()

    frozen = freeze_experiment_selection(
        tmp_path,
        "validation-exp",
        selected_configurations={
            "chunking": "chunk-fixed",
            "retrieval": ["retrieval-dense", "retrieval-hybrid"],
        },
        primary_metric="recall_at_10",
    )
    assert frozen["experiment_id"] == "validation-exp"
    assert frozen["dataset_subset"] == "techqa"
    assert frozen["validation_run_ids"] == ["validation-exp", "validation-exp__retrieval"]
    assert frozen["configuration_provenance"]["retrieval"]["retrieval-dense"][0]["experiment_id"] == "validation-exp__retrieval"
    assert load_validation_selection(tmp_path, "validation-exp") == frozen

    metadata_path = tmp_path / "validation-exp" / "metadata.json"
    persisted_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    persisted_metadata["validation_selection"]["configuration_provenance"]["retrieval"]["retrieval-dense"][0]["metrics_artifact_id"] = "tampered-artifact"
    metadata_path.write_text(json.dumps(persisted_metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="selection ID does not match"):
        load_validation_selection(tmp_path, "validation-exp")

    with pytest.raises(ValueError, match="already frozen"):
        freeze_experiment_selection(
            tmp_path,
            "validation-exp",
            selected_configurations={"chunking": "chunk-fixed"},
            primary_metric="recall_at_10",
        )


def test_freeze_selection_requires_completed_comparison_store(tmp_path):
    ExperimentStore(
        tmp_path,
        "training-exp",
        metadata={
            "split_role": "exploration",
            "split": "train",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "seed": 42,
        },
    )
    with pytest.raises(ValueError, match="comparison/validation"):
        freeze_experiment_selection(
            tmp_path,
            "training-exp",
            selected_configurations={"chunking": "chunk-fixed"},
            primary_metric="recall",
        )



def test_frozen_configuration_ids_must_remain_runnable_in_current_grid():
    selected = {
        "chunking": ["chunk-fixed", "chunk-recursive"],
        "retrieval": ["retrieval-dense"],
    }
    assert_frozen_configuration_ids_available(
        selected,
        {
            "chunking": ["chunk-fixed", "chunk-recursive", "chunk-semantic"],
            "retrieval": ["retrieval-dense"],
        },
    )
    with pytest.raises(ValueError, match="not runnable in the current grid"):
        assert_frozen_configuration_ids_available(
            selected,
            {
                "chunking": ["chunk-fixed"],
                "retrieval": ["retrieval-dense"],
            },
        )



def test_load_validation_selection_rejects_missing_source_metrics_artifact(tmp_path):
    store = ExperimentStore(
        tmp_path,
        "validation-artifact-check",
        metadata={
            "split_role": "comparison",
            "split": "validation",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "subset": "techqa",
            "seed": 42,
        },
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-fixed", "status": "completed"}],
        configuration_id="chunking-batch",
    )
    store.finish()
    freeze_experiment_selection(
        tmp_path,
        "validation-artifact-check",
        selected_configurations={"chunking": "chunk-fixed"},
        primary_metric="recall_at_10",
    )

    store.artifact_path("chunking", "metrics").unlink()
    with pytest.raises(ValueError, match="Cannot read source metrics artifact"):
        load_validation_selection(tmp_path, "validation-artifact-check")


def test_load_validation_selection_rejects_changed_source_artifact_id(tmp_path):
    store = ExperimentStore(
        tmp_path,
        "validation-artifact-id-check",
        metadata={
            "split_role": "comparison",
            "split": "validation",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "subset": "techqa",
            "seed": 42,
        },
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-fixed", "status": "completed"}],
        configuration_id="chunking-batch",
    )
    store.finish()
    freeze_experiment_selection(
        tmp_path,
        "validation-artifact-id-check",
        selected_configurations={"chunking": "chunk-fixed"},
        primary_metric="recall_at_10",
    )

    # freeze_experiment_selection opens and updates its own store instance.
    # Reload so this mutation does not overwrite the persisted snapshot with
    # stale in-memory metadata from the fixture setup.
    store = ExperimentStore(tmp_path, "validation-artifact-id-check", resume=True)
    stage = store.metadata["stages"]["chunking/metrics"]
    stage["artifact_id"] = "sha256:changed"
    store._save_metadata()
    with pytest.raises(ValueError, match="artifact is missing or has changed"):
        load_validation_selection(tmp_path, "validation-artifact-id-check")



def test_load_validation_selection_rejects_modified_parquet_content(tmp_path):
    store = ExperimentStore(
        tmp_path,
        "validation-parquet-content-check",
        metadata={
            "split_role": "comparison",
            "split": "validation",
            "dataset_id": "ragbench",
            "dataset_revision": "rev-1",
            "subset": "techqa",
            "seed": 42,
        },
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-fixed", "status": "completed", "recall": 0.8}],
        configuration_id="chunking-batch",
    )
    store.finish()
    freeze_experiment_selection(
        tmp_path,
        "validation-parquet-content-check",
        selected_configurations={"chunking": "chunk-fixed"},
        primary_metric="recall_at_10",
    )

    records = store.read_parquet("chunking", "metrics")
    records[0]["recall"] = 0.99
    write_records(store.artifact_path("chunking", "metrics"), records)
    with pytest.raises(ValueError, match="content hash does not match"):
        load_validation_selection(tmp_path, "validation-parquet-content-check")
