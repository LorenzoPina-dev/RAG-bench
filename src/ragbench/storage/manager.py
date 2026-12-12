"""Versioned, non-overwriting experiment storage with atomic Parquet writes."""

from __future__ import annotations

import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.core.configuration import PHASES
from .json import read_json, write_json_mapping
from .parquet import read_records, write_records
from .serializers import json_dumps

_PHASE_DIRECTORIES = {
    "chunking": "01_chunking",
    "query_processing": "02_query_processing",
    "retrieval": "03_retrieval",
    "reranking": "04_reranking",
    "prompting": "05_prompting",
}
_RESULT_FIELDS = (
    "experiment_id",
    "example_id",
    "phase",
    "strategy",
    "configuration_id",
    "configuration",
    "input_artifact_id",
    "output_artifact_id",
    "metrics",
    "execution_time",
    "timestamp",
    "model_name",
    "model_version",
    "status",
)


def _json(value: Any) -> str:
    return json_dumps(value)


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def make_result_record(
    *,
    experiment_id: str,
    example_id: str,
    phase: str,
    strategy: str,
    configuration_id: str,
    configuration: Mapping[str, Any],
    input_artifact_id: str | None,
    output_artifact_id: str | None,
    metrics: Mapping[str, Any],
    execution_time: float,
    model_name: str | None,
    model_version: str | None,
    status: str = "completed",
) -> dict[str, Any]:
    """Build the common result contract used by all experiment phases."""
    if phase not in PHASES:
        raise ValueError(f"Unknown result phase: {phase}")
    if execution_time < 0:
        raise ValueError("execution_time cannot be negative.")
    if status not in {"completed", "failed", "skipped"}:
        raise ValueError("status must be completed, failed, or skipped.")
    return {
        "experiment_id": experiment_id,
        "example_id": example_id,
        "phase": phase,
        "strategy": strategy,
        "configuration_id": configuration_id,
        "configuration": dict(configuration),
        "input_artifact_id": input_artifact_id,
        "output_artifact_id": output_artifact_id,
        "metrics": dict(metrics),
        "execution_time": float(execution_time),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_version": model_version,
        "status": status,
    }


class ExperimentStore:
    """Stores a single experiment, immutable artifact snapshots and a manifest."""

    schema_version = 1

    def __init__(
        self,
        output_root: os.PathLike[str] | str,
        experiment_id: str | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
        resume: bool = False,
    ):
        if resume and not experiment_id:
            raise ValueError("experiment_id is required when resuming an experiment.")
        self.experiment_id = experiment_id or self.new_experiment_id()
        if Path(self.experiment_id).name != self.experiment_id:
            raise ValueError("experiment_id must be a single path component.")
        self.root = Path(output_root) / self.experiment_id
        self.metadata_path = self.root / "metadata.json"
        if self.root.exists():
            if not resume:
                raise FileExistsError(f"Experiment already exists: {self.root}")
            if not self.metadata_path.is_file():
                raise FileNotFoundError(
                    f"Cannot resume experiment without metadata: {self.metadata_path}"
                )
            self.metadata = read_json(self.metadata_path)
            if (
                self.metadata.get("schema_version") != self.schema_version
                or self.metadata.get("experiment_id") != self.experiment_id
                or not isinstance(self.metadata.get("stages"), dict)
            ):
                raise ValueError(f"Invalid experiment metadata: {self.metadata_path}")
            mismatched = {
                key: value
                for key, value in (metadata or {}).items()
                if self.metadata.get(key) != value
            }
            if mismatched:
                raise ValueError(
                    f"Resume metadata does not match existing experiment: {mismatched}"
                )
            return
        self.root.mkdir(parents=True)
        self.metadata: dict[str, Any] = {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "created",
            "stages": {},
            **dict(metadata or {}),
        }
        self._save_metadata()

    @staticmethod
    def new_experiment_id() -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"experiment_{stamp}_{uuid.uuid4().hex[:8]}"

    def phase_dir(self, phase: str) -> Path:
        try:
            return self.root / _PHASE_DIRECTORIES[phase]
        except KeyError as exc:
            raise ValueError(f"Unknown experiment phase: {phase}") from exc

    def artifact_path(self, phase: str, name: str) -> Path:
        if not name or Path(name).name != name or name.endswith(".parquet"):
            raise ValueError("Artifact name must be a simple name without extension.")
        return self.phase_dir(phase) / f"{name}.parquet"

    def write_parquet(
        self,
        phase: str,
        name: str,
        records: Sequence[Mapping[str, Any]],
        *,
        configuration_id: str | None = None,
        input_artifact_ids: Sequence[str] = (),
    ) -> str:
        """Write one immutable Parquet artifact and register its content hash."""
        path = self.artifact_path(phase, name)
        payload_hash = _hash(
            {
                "phase": phase,
                "name": name,
                "configuration_id": configuration_id,
                "input_artifact_ids": list(input_artifact_ids),
                "records": list(records),
            }
        )
        artifact_id = f"sha256:{payload_hash}"
        stage_key = f"{phase}/{name}"
        previous = self.metadata["stages"].get(stage_key)
        if path.exists():
            if previous and previous.get("artifact_id") == artifact_id:
                return artifact_id
            raise FileExistsError(
                f"Refusing to overwrite {path}; start a new experiment for changed inputs."
            )

        write_records(path, records)

        self.metadata["stages"][stage_key] = {
            "phase": phase,
            "artifact": path.relative_to(self.root).as_posix(),
            "artifact_id": artifact_id,
            "configuration_id": configuration_id,
            "input_artifact_ids": list(input_artifact_ids),
            "records": len(records),
            "status": "completed",
        }
        self._save_metadata()
        return artifact_id

    def read_parquet(self, phase: str, name: str) -> list[dict[str, Any]]:
        path = self.artifact_path(phase, name)
        return read_records(path)

    def reusable_artifact(
        self,
        phase: str,
        name: str,
        *,
        configuration_id: str,
        input_artifact_ids: Sequence[str],
    ) -> str | None:
        """Return the existing artifact ID only when its inputs still match."""
        path = self.artifact_path(phase, name)
        stage = self.metadata["stages"].get(f"{phase}/{name}", {})
        if (
            path.is_file()
            and stage.get("status") == "completed"
            and stage.get("configuration_id") == configuration_id
            and stage.get("input_artifact_ids") == list(input_artifact_ids)
        ):
            return str(stage["artifact_id"])
        return None

    def write_summary(self, phase: str, summary: Mapping[str, Any]) -> None:
        path = self.phase_dir(phase) / "summary.json"
        write_json_mapping(path, summary)

    def record_result(self, result: Mapping[str, Any]) -> None:
        self.record_results([result])

    def record_results(self, results: Sequence[Mapping[str, Any]]) -> None:
        """Persist a completed batch of phase results in one Parquet artifact."""
        if not results:
            return
        phase = str(results[0].get("phase", ""))
        for result in results:
            missing = [field for field in _RESULT_FIELDS if field not in result]
            if missing:
                raise ValueError(
                    f"Result is missing required fields: {', '.join(missing)}"
                )
            if result["experiment_id"] != self.experiment_id:
                raise ValueError("Result experiment_id does not match this store.")
            if result["phase"] != phase:
                raise ValueError("A results artifact cannot mix experiment phases.")
        self.write_parquet(phase, "results", [dict(result) for result in results])

    def finish(self, status: str = "completed") -> None:
        if status not in {"completed", "failed"}:
            raise ValueError("Experiment status must be completed or failed.")
        self.metadata["status"] = status
        self.metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
        self._save_metadata()

    def _save_metadata(self) -> None:
        write_json_mapping(self.metadata_path, self.metadata)
