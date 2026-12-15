"""Experimental protocol guards and immutable validation selections.

The comparison split is the only split that may be used for tuning.  A
confirmation run must reference a frozen selection snapshot in the same store.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Mapping


def freeze_validation_selection(
    *,
    experiment_id: str,
    dataset_id: str,
    dataset_revision: str,
    seed: int,
    selected_configurations: Mapping[str, str],
    primary_metric: str,
    validation_run_ids: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Build a deterministic, immutable-by-contract selection snapshot."""
    if not experiment_id or not dataset_id or not dataset_revision:
        raise ValueError("experiment and dataset identity are required")
    if not selected_configurations:
        raise ValueError("At least one selected configuration is required")
    if any(not phase or not config_id for phase, config_id in selected_configurations.items()):
        raise ValueError("Selected phase and configuration IDs must be non-empty")
    if not primary_metric:
        raise ValueError("primary_metric is required")
    if not validation_run_ids:
        raise ValueError("At least one validation run must support the selection")
    payload = {
        "schema_version": 1,
        "status": "frozen",
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "seed": int(seed),
        "selected_configurations": dict(sorted(selected_configurations.items())),
        "primary_metric": primary_metric,
        "validation_run_ids": sorted(set(map(str, validation_run_ids))),
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    # Deep copy ensures callers cannot mutate nested values through aliases.
    return deepcopy(payload)


def assert_split_role_allowed(
    *,
    split_role: str,
    split_roles: Mapping[str, str],
    selection_snapshot: Mapping[str, Any] | None,
    selected_configuration_ids: Mapping[str, list[str] | tuple[str, ...]] | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
    seed: int | None = None,
) -> None:
    """Prevent confirmation/test runs from tuning or bypassing frozen selection."""
    if split_role not in split_roles:
        raise ValueError(f"Unknown split role {split_role!r}.")
    if split_role != "confirmation":
        return
    snapshot = selection_snapshot
    if not isinstance(snapshot, Mapping) or snapshot.get("status") != "frozen":
        raise ValueError(
            "Confirmation/test split is locked: freeze a validation selection snapshot first."
        )
    if dataset_id and snapshot.get("dataset_id") != dataset_id:
        raise ValueError("Frozen selection dataset_id does not match this run.")
    if dataset_revision and snapshot.get("dataset_revision") != dataset_revision:
        raise ValueError("Frozen selection dataset_revision does not match this run.")
    if seed is not None and int(snapshot.get("seed", -1)) != int(seed):
        raise ValueError("Frozen selection seed does not match this run.")
    frozen = snapshot.get("selected_configurations")
    if not isinstance(frozen, Mapping) or not frozen:
        raise ValueError("Frozen selection snapshot has no selected configurations.")
    requested = selected_configuration_ids or {}
    if set(requested) != set(frozen):
        raise ValueError(
            "Confirmation/test must explicitly provide exactly the frozen phase selections; "
            "empty selectors cannot expand to the full search space."
        )
    for phase, ids in requested.items():
        allowed = str(frozen.get(phase, ""))
        if not ids or any(str(config_id) != allowed for config_id in ids):
            raise ValueError(
                f"Confirmation/test cannot change {phase} configuration; "
                "create a new experiment version and freeze a new validation selection."
            )
