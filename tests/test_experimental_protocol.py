import pytest

from ragbench.experiments.protocol import (
    assert_split_role_allowed,
    freeze_validation_selection,
)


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
        seed=42,
        selected_configurations={
            "chunking": "chunking-fixed-abc",
            "retrieval": "retrieval-dense-def",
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


def test_confirmation_accepts_only_frozen_selected_configurations():
    frozen = snapshot()
    assert_split_role_allowed(
        split_role="confirmation",
        split_roles=ROLES,
        selection_snapshot=frozen,
        selected_configuration_ids={
            "chunking": ["chunking-fixed-abc"],
            "retrieval": ["retrieval-dense-def"],
        },
        dataset_id="ragbench",
        dataset_revision="rev-1",
        seed=42,
    )
    with pytest.raises(ValueError, match="cannot change retrieval"):
        assert_split_role_allowed(
            split_role="confirmation",
            split_roles=ROLES,
            selection_snapshot=frozen,
            selected_configuration_ids={"retrieval": ["retrieval-hybrid-xyz"]},
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dataset_id": "other"}, "dataset_id"),
        ({"dataset_revision": "rev-2"}, "dataset_revision"),
        ({"seed": 7}, "seed"),
    ],
)
def test_confirmation_rejects_snapshot_identity_mismatch(kwargs, message):
    with pytest.raises(ValueError, match=message):
        assert_split_role_allowed(
            split_role="confirmation",
            split_roles=ROLES,
            selection_snapshot=snapshot(),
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
        "chunking": "chunking-fixed-abc",
        "retrieval": "retrieval-dense-def",
    }
