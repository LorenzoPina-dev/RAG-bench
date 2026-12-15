"""Experimental protocol guards and immutable validation selections.

A confirmation/test run must reference a frozen selection stored with the
validation experiment. The final run is stored separately so validation and
confirmation never share mutable run metadata or overwrite each other's split.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _normalise_selection(
    selected_configurations: Mapping[str, str | Sequence[str]],
) -> dict[str, list[str]]:
    if not selected_configurations:
        raise ValueError("At least one selected configuration is required")
    normalised: dict[str, list[str]] = {}
    for phase, values in selected_configurations.items():
        if isinstance(values, str):
            ids = [values]
        elif isinstance(values, Sequence):
            ids = [str(value) for value in values]
        else:
            raise ValueError(f"Selected configuration IDs for {phase!r} must be a string or sequence")
        ids = sorted(set(value.strip() for value in ids if value and str(value).strip()))
        if not str(phase).strip() or not ids:
            raise ValueError("Selected phase and configuration IDs must be non-empty")
        normalised[str(phase)] = ids
    return dict(sorted(normalised.items()))


def freeze_validation_selection(
    *,
    experiment_id: str,
    dataset_id: str,
    dataset_revision: str,
    dataset_subset: str | None = None,
    seed: int,
    selected_configurations: Mapping[str, str | Sequence[str]],
    primary_metric: str,
    validation_run_ids: Sequence[str],
) -> dict[str, Any]:
    """Build a reproducible snapshot of selected validation configurations."""
    if not experiment_id or not dataset_id or not dataset_revision:
        raise ValueError("experiment and dataset identity are required")
    if not primary_metric or not primary_metric.strip():
        raise ValueError("primary_metric is required")
    if not validation_run_ids:
        raise ValueError("At least one validation run must support the selection")
    selected = _normalise_selection(selected_configurations)
    run_ids = sorted(set(str(value).strip() for value in validation_run_ids if str(value).strip()))
    if not run_ids:
        raise ValueError("At least one non-empty validation run ID is required")
    payload = {
        "schema_version": 1,
        "status": "frozen",
        "experiment_id": experiment_id,
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "dataset_subset": str(dataset_subset) if dataset_subset else None,
        "seed": int(seed),
        "selected_configurations": selected,
        "primary_metric": primary_metric.strip(),
        "validation_run_ids": run_ids,
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    identity = {key: value for key, value in payload.items() if key != "frozen_at"}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    payload["selection_id"] = "selection-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return deepcopy(payload)


def freeze_experiment_selection(
    output_root: str | Path,
    validation_experiment_id: str,
    *,
    selected_configurations: Mapping[str, str | Sequence[str]],
    primary_metric: str,
    validation_run_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate and persist an immutable selection in a completed validation store."""
    from ragbench.storage.manager import ExperimentStore

    store = ExperimentStore(output_root, validation_experiment_id, resume=True)
    metadata = store.metadata
    if metadata.get("split_role") != "comparison":
        raise ValueError("A selection can only be frozen from a comparison/validation experiment.")
    if metadata.get("status") not in {"completed", "completed_with_warnings"}:
        raise ValueError("The validation experiment must be completed before freezing a selection.")
    if metadata.get("validation_selection"):
        raise ValueError("A validation selection is already frozen; create a new experiment version to change it.")

    selected = _normalise_selection(selected_configurations)

    # In staged validation, downstream phases may live in child branches.
    # Inspect the experiment family so a winner stored in a branch remains
    # selectable without copying or recomputing its Parquet artifacts.
    family: dict[str, Any] = {validation_experiment_id: store}
    pending = list(metadata.get("branch_experiments") or [])
    while pending:
        branch_id = str(pending.pop())
        if branch_id in family:
            continue
        if not branch_id or Path(branch_id).name != branch_id:
            raise ValueError("Invalid validation branch reference in experiment metadata.")
        branch_store = ExperimentStore(output_root, branch_id, resume=True)
        branch_metadata = branch_store.metadata
        if (
            branch_metadata.get("split_role") != "comparison"
            or branch_metadata.get("dataset_id") != metadata.get("dataset_id")
            or branch_metadata.get("dataset_revision") != metadata.get("dataset_revision")
            or branch_metadata.get("subset") != metadata.get("subset")
            or int(branch_metadata.get("seed", -1)) != int(metadata.get("seed", 0))
        ):
            raise ValueError(f"Validation branch {branch_id!r} has a different dataset or protocol identity.")
        family[branch_id] = branch_store
        pending.extend(branch_metadata.get("branch_experiments") or [])

    configuration_provenance: dict[str, dict[str, list[dict[str, str]]]] = {}
    contributing_run_ids = set(map(str, validation_run_ids or [validation_experiment_id]))
    for phase, configuration_ids in selected.items():
        provenance: dict[str, list[dict[str, str]]] = {}
        for source_id, source_store in family.items():
            stage = (source_store.metadata.get("stages") or {}).get(f"{phase}/metrics")
            if not isinstance(stage, Mapping) or stage.get("status") != "completed":
                continue
            records = source_store.read_parquet(phase, "metrics")
            available = {
                str(row.get("configuration_id"))
                for row in records
                if row.get("configuration_id") and row.get("status", "completed") == "completed"
            }
            for configuration_id in configuration_ids:
                if configuration_id in available:
                    provenance.setdefault(configuration_id, []).append({
                        "experiment_id": source_id,
                        "metrics_artifact_id": str(stage.get("artifact_id") or ""),
                    })
                    contributing_run_ids.add(source_id)
        missing = set(configuration_ids) - set(provenance)
        if missing:
            raise ValueError(
                f"Selected {phase} configurations are not present in completed validation artifacts: {sorted(missing)}"
            )
        configuration_provenance[phase] = provenance

    snapshot = freeze_validation_selection(
        experiment_id=validation_experiment_id,
        dataset_id=str(metadata.get("dataset_id") or ""),
        dataset_revision=str(metadata.get("dataset_revision") or ""),
        dataset_subset=str(metadata.get("subset") or "") or None,
        seed=int(metadata.get("seed", 0)),
        selected_configurations=selected,
        primary_metric=primary_metric,
        validation_run_ids=sorted(contributing_run_ids),
    )
    snapshot["configuration_provenance"] = configuration_provenance
    snapshot["schema_version"] = 2
    selection_identity = {
        key: value
        for key, value in snapshot.items()
        if key not in {"selection_id", "frozen_at"}
    }
    canonical = json.dumps(
        selection_identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    snapshot["selection_id"] = (
        "selection-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    )
    store.metadata["validation_selection"] = snapshot
    store._save_metadata()
    return deepcopy(snapshot)


def load_validation_selection(
    output_root: str | Path,
    validation_experiment_id: str,
) -> dict[str, Any]:
    """Read the frozen selection snapshot from its source validation experiment."""
    if not validation_experiment_id or Path(validation_experiment_id).name != validation_experiment_id:
        raise ValueError("A valid validation_experiment_id is required.")
    metadata_path = Path(output_root) / validation_experiment_id / "metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Cannot load validation experiment metadata for {validation_experiment_id!r}."
        ) from exc
    snapshot = metadata.get("validation_selection")
    if (
        metadata.get("experiment_id") != validation_experiment_id
        or metadata.get("split_role") != "comparison"
        or not isinstance(snapshot, dict)
        or snapshot.get("status") != "frozen"
        or snapshot.get("schema_version") != 2
        or snapshot.get("experiment_id") != validation_experiment_id
    ):
        raise ValueError("The referenced validation experiment has no valid frozen selection.")

    selected = snapshot.get("selected_configurations")
    provenance = snapshot.get("configuration_provenance")
    if not isinstance(selected, Mapping) or not selected or not isinstance(provenance, Mapping):
        raise ValueError("The frozen selection is missing configuration artifact provenance.")
    for phase, configuration_ids in selected.items():
        phase_provenance = provenance.get(phase)
        if not isinstance(phase_provenance, Mapping):
            raise ValueError(f"The frozen selection has no provenance for phase {phase!r}.")
        for configuration_id in configuration_ids:
            sources = phase_provenance.get(configuration_id)
            if not isinstance(sources, list) or not sources:
                raise ValueError(
                    f"The frozen selection has no source artifact for {phase}/{configuration_id}."
                )
            if any(
                not isinstance(source, Mapping)
                or not source.get("experiment_id")
                or not source.get("metrics_artifact_id")
                for source in sources
            ):
                raise ValueError(
                    f"The frozen selection contains incomplete artifact provenance for {phase}/{configuration_id}."
                )

    identity = {
        key: value
        for key, value in snapshot.items()
        if key not in {"selection_id", "frozen_at"}
    }
    canonical = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    expected_selection_id = (
        "selection-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    )
    if snapshot.get("selection_id") != expected_selection_id:
        raise ValueError("The frozen selection ID does not match its stored artifact provenance.")

    # A stored artifact ID is not sufficient if its source file has been deleted,
    # its manifest has changed, or its Parquet content has been altered. Re-open
    # every source experiment and verify the referenced metrics stage and bytes.
    from ragbench.storage.manager import ExperimentStore, _hash as artifact_hash

    validation_runs = set(map(str, snapshot.get("validation_run_ids") or []))
    expected_source_identity = {
        "dataset_id": snapshot.get("dataset_id"),
        "dataset_revision": snapshot.get("dataset_revision"),
        "subset": snapshot.get("dataset_subset"),
        "seed": int(snapshot.get("seed", -1)),
    }
    if metadata.get("status") not in {"completed", "completed_with_warnings"}:
        raise ValueError("The source validation experiment is no longer completed.")
    root_identity = {
        "dataset_id": metadata.get("dataset_id"),
        "dataset_revision": metadata.get("dataset_revision"),
        "subset": metadata.get("subset") or None,
        "seed": int(metadata.get("seed", -1)),
    }
    if root_identity != expected_source_identity:
        raise ValueError("The source validation experiment identity no longer matches the frozen selection.")

    for phase, configuration_ids in selected.items():
        phase_provenance = provenance.get(phase) or {}
        if set(map(str, phase_provenance)) != set(map(str, configuration_ids)):
            raise ValueError(f"The frozen selection provenance does not match selected IDs for phase {phase!r}.")
        for configuration_id in configuration_ids:
            sources = phase_provenance[configuration_id]
            source_ids = [str(source.get("experiment_id") or "") for source in sources]
            if len(source_ids) != len(set(source_ids)):
                raise ValueError(f"Duplicate source experiment provenance for {phase}/{configuration_id}.")
            for source in sources:
                source_id = str(source["experiment_id"])
                if Path(source_id).name != source_id or source_id not in validation_runs:
                    raise ValueError(f"Invalid validation source experiment reference for {phase}/{configuration_id}.")
                try:
                    source_store = ExperimentStore(output_root, source_id, resume=True)
                except (OSError, ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Cannot reopen source validation experiment {source_id!r} for {phase}/{configuration_id}."
                    ) from exc
                source_metadata = source_store.metadata
                source_identity = {
                    "dataset_id": source_metadata.get("dataset_id"),
                    "dataset_revision": source_metadata.get("dataset_revision"),
                    "subset": source_metadata.get("subset") or None,
                    "seed": int(source_metadata.get("seed", -1)),
                }
                if (
                    source_metadata.get("split_role") != "comparison"
                    or source_metadata.get("status") not in {"completed", "completed_with_warnings"}
                    or source_identity != expected_source_identity
                ):
                    raise ValueError(
                        f"Source validation experiment {source_id!r} no longer matches the frozen protocol identity."
                    )
                stage = (source_metadata.get("stages") or {}).get(f"{phase}/metrics")
                if (
                    not isinstance(stage, Mapping)
                    or stage.get("status") != "completed"
                    or stage.get("artifact_id") != source.get("metrics_artifact_id")
                ):
                    raise ValueError(
                        f"Source metrics artifact for {phase}/{configuration_id} is missing or has changed."
                    )
                try:
                    records = source_store.read_parquet(phase, "metrics")
                except Exception as exc:
                    raise ValueError(
                        f"Cannot read source metrics artifact for {phase}/{configuration_id} from {source_id!r}."
                    ) from exc
                actual_artifact_id = "sha256:" + artifact_hash({
                    "phase": phase,
                    "name": "metrics",
                    "configuration_id": stage.get("configuration_id"),
                    "input_artifact_ids": list(stage.get("input_artifact_ids") or []),
                    "records": records,
                })
                if actual_artifact_id != source.get("metrics_artifact_id"):
                    raise ValueError(
                        f"Source metrics artifact content hash does not match for {phase}/{configuration_id}."
                    )
                if not any(
                    str(record.get("configuration_id")) == str(configuration_id)
                    and record.get("status", "completed") == "completed"
                    for record in records
                ):
                    raise ValueError(
                        f"Source metrics artifact for {phase}/{configuration_id} no longer contains a completed result."
                    )
    return deepcopy(snapshot)


def assert_frozen_configuration_ids_available(
    selected_configuration_ids: Mapping[str, Sequence[str]],
    available_configuration_ids: Mapping[str, Sequence[str]],
) -> None:
    """Reject frozen IDs removed from, or no longer runnable in, the current grid."""
    for phase, ids in selected_configuration_ids.items():
        available = set(map(str, available_configuration_ids.get(phase) or []))
        missing = sorted(set(map(str, ids or [])) - available)
        if missing:
            raise ValueError(
                f"Frozen {phase} configurations are not runnable in the current grid: {missing}"
            )


def assert_split_role_allowed(
    *,
    split_role: str,
    split_roles: Mapping[str, str],
    selection_snapshot: Mapping[str, Any] | None,
    selected_configuration_ids: Mapping[str, Sequence[str]] | None = None,
    dataset_id: str | None = None,
    dataset_revision: str | None = None,
    dataset_subset: str | None = None,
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
    if dataset_subset and snapshot.get("dataset_subset") != dataset_subset:
        raise ValueError("Frozen selection dataset subset does not match this run.")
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
        expected = sorted(set(map(str, frozen.get(phase) or [])))
        actual = sorted(set(map(str, ids or [])))
        if not expected or actual != expected:
            raise ValueError(
                f"Confirmation/test cannot change {phase} configuration; "
                "create a new experiment version and freeze a new validation selection."
            )
