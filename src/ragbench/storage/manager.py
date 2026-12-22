"""Versioned, non-overwriting experiment storage with atomic Parquet writes."""

from __future__ import annotations

import copy
import hashlib
from contextlib import contextmanager
import os
import uuid
from collections import OrderedDict
from threading import RLock
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import shutil

from ragbench.core.configuration import PHASES
from .json import read_json, write_json, write_json_mapping
from .parquet import read_records, write_records
from .serializers import json_dumps

_PHASE_DIRECTORIES = {
    # Preserve the original on-disk locations so existing experiments remain readable.
    "chunking": "01_chunking",
    "query_processing": "02_query_processing",
    "retrieval": "03_retrieval",
    "reranking": "04_reranking",
    "prompting": "05_prompting",
    "embedding": "06_embedding",
}
_PARQUET_READ_CACHE_LIMIT = 48
_PARQUET_READ_CACHE_MAX_BYTES = 256 * 1024 * 1024
_PARQUET_READ_CACHE_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_PARQUET_READ_CACHE: OrderedDict[tuple[str, str, int, int], list[dict[str, Any]]] = OrderedDict()
_PARQUET_READ_CACHE_SIZES: dict[tuple[str, str, int, int], int] = {}
_PARQUET_READ_CACHE_BYTES = 0
_PARQUET_READ_CACHE_LOCK = RLock()


def _cache_parquet_records(path: Path, artifact_id: str, records: Sequence[Mapping[str, Any]]) -> None:
    global _PARQUET_READ_CACHE_BYTES
    try:
        stat = path.stat()
    except OSError:
        return
    if stat.st_size > _PARQUET_READ_CACHE_MAX_ARTIFACT_BYTES:
        return
    key = (str(path.resolve()), str(artifact_id), stat.st_mtime_ns, stat.st_size)
    with _PARQUET_READ_CACHE_LOCK:
        previous_size = _PARQUET_READ_CACHE_SIZES.pop(key, 0)
        if key in _PARQUET_READ_CACHE:
            _PARQUET_READ_CACHE.pop(key, None)
            _PARQUET_READ_CACHE_BYTES -= previous_size
        _PARQUET_READ_CACHE[key] = copy.deepcopy([dict(row) for row in records])
        _PARQUET_READ_CACHE_SIZES[key] = stat.st_size
        _PARQUET_READ_CACHE_BYTES += stat.st_size
        _PARQUET_READ_CACHE.move_to_end(key)
        while (
            len(_PARQUET_READ_CACHE) > _PARQUET_READ_CACHE_LIMIT
            or _PARQUET_READ_CACHE_BYTES > _PARQUET_READ_CACHE_MAX_BYTES
        ):
            evicted_key, _ = _PARQUET_READ_CACHE.popitem(last=False)
            _PARQUET_READ_CACHE_BYTES -= _PARQUET_READ_CACHE_SIZES.pop(evicted_key, 0)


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
        self._metadata_batch_depth = 0
        self._metadata_dirty = False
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

    def _referenced_artifact_path(self, stage: Mapping[str, Any]) -> Path:
        reference = stage.get("artifact_ref")
        if not isinstance(reference, Mapping):
            return self.root / str(stage.get("artifact") or "")
        experiment_id = str(reference.get("experiment_id") or "")
        relative = Path(str(reference.get("artifact") or ""))
        if (
            not experiment_id or Path(experiment_id).name != experiment_id
            or relative.is_absolute() or ".." in relative.parts or not relative.parts
        ):
            raise ValueError("Invalid artifact reference in experiment metadata.")
        base = (self.root.parent / experiment_id).resolve()
        target = (base / relative).resolve()
        if base not in target.parents:
            raise ValueError("Artifact reference escapes its source experiment.")
        return target

    def register_artifact_reference(
        self, source_store: "ExperimentStore", phase: str, name: str
    ) -> str:
        """Register a read-only reference to an immutable artifact in an ancestor store."""
        stage_key = f"{phase}/{name}"
        source_stage = source_store.metadata.get("stages", {}).get(stage_key)
        if not isinstance(source_stage, Mapping) or source_stage.get("status") != "completed":
            raise ValueError(f"Cannot reference incomplete or missing artifact {stage_key}.")
        source_path = source_store._referenced_artifact_path(source_stage)
        if not source_path.is_file():
            raise FileNotFoundError(f"Referenced artifact is missing: {source_path}")
        reference = source_stage.get("artifact_ref")
        artifact_ref = dict(reference) if isinstance(reference, Mapping) else {
            "experiment_id": source_store.experiment_id,
            "artifact": str(source_stage.get("artifact") or ""),
        }
        previous = self.metadata["stages"].get(stage_key)
        if previous:
            if previous.get("artifact_id") == source_stage.get("artifact_id") and previous.get("artifact_ref") == artifact_ref:
                return str(previous["artifact_id"])
            raise FileExistsError(f"Refusing to replace existing stage reference {stage_key}.")
        self.metadata["stages"][stage_key] = {
            **dict(source_stage), "artifact_ref": artifact_ref, "read_only_reference": True,
        }
        self._save_metadata()
        return str(source_stage["artifact_id"])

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
        if previous and previous.get("read_only_reference"):
            raise FileExistsError(f"Refusing to overwrite read-only referenced artifact {stage_key}.")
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
        _cache_parquet_records(path, artifact_id, records)
        return artifact_id

    def read_parquet(self, phase: str, name: str) -> list[dict[str, Any]]:
        stage = self.metadata.get("stages", {}).get(f"{phase}/{name}")
        path = (
            self._referenced_artifact_path(stage)
            if isinstance(stage, Mapping) and stage.get("artifact_ref")
            else self.artifact_path(phase, name)
        )
        try:
            stat = path.stat()
        except OSError:
            return read_records(path)
        artifact_id = str((stage or {}).get("artifact_id") or "")
        key = (str(path.resolve()), artifact_id, stat.st_mtime_ns, stat.st_size)
        with _PARQUET_READ_CACHE_LOCK:
            cached = _PARQUET_READ_CACHE.get(key)
            if cached is not None:
                _PARQUET_READ_CACHE.move_to_end(key)
                return copy.deepcopy(cached)
        records = read_records(path)
        _cache_parquet_records(path, artifact_id, records)
        return records

    def reusable_artifact(
        self,
        phase: str,
        name: str,
        *,
        configuration_id: str,
        input_artifact_ids: Sequence[str],
    ) -> str | None:
        """Return the existing artifact ID only when its inputs still match."""
        stage = self.metadata["stages"].get(f"{phase}/{name}", {})
        path = (
            self._referenced_artifact_path(stage)
            if stage.get("artifact_ref")
            else self.artifact_path(phase, name)
        )
        if (
            path.is_file()
            and stage.get("status") == "completed"
            and stage.get("configuration_id") == configuration_id
            and stage.get("input_artifact_ids") == list(input_artifact_ids)
        ):
            return str(stage["artifact_id"])
        return None

    def checkpoint_path(self, phase: str, configuration_id: str) -> Path:
        if phase not in _PHASE_DIRECTORIES:
            raise ValueError(f"Unknown checkpoint phase: {phase}")
        if not configuration_id:
            raise ValueError("configuration_id is required for a checkpoint.")
        digest = _hash({"configuration_id": configuration_id})[:32]
        return self.root / ".checkpoints" / phase / f"{digest}.json"

    def write_checkpoint(
        self,
        phase: str,
        configuration_id: str,
        input_fingerprint: str,
        payload: Mapping[str, Any],
    ) -> None:
        """Atomically persist one completed configuration before the phase ends."""
        if not input_fingerprint:
            raise ValueError("input_fingerprint is required.")
        path = self.checkpoint_path(phase, configuration_id)
        write_json(
            path,
            {
                "schema_version": 1,
                "experiment_id": self.experiment_id,
                "phase": phase,
                "configuration_id": configuration_id,
                "input_fingerprint": input_fingerprint,
                "payload": dict(payload),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def read_checkpoint(
        self,
        phase: str,
        configuration_id: str,
        input_fingerprint: str,
    ) -> dict[str, Any] | None:
        """Load a checkpoint only when its full input fingerprint still matches."""
        path = self.checkpoint_path(phase, configuration_id)
        if not path.is_file():
            return None
        try:
            checkpoint = read_json(path)
        except (OSError, ValueError, TypeError):
            return None
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("schema_version") != 1
            or checkpoint.get("experiment_id") != self.experiment_id
            or checkpoint.get("phase") != phase
            or checkpoint.get("configuration_id") != configuration_id
            or checkpoint.get("input_fingerprint") != input_fingerprint
            or not isinstance(checkpoint.get("payload"), dict)
        ):
            return None
        return dict(checkpoint["payload"])

    def update_phase_progress(
        self,
        phase: str,
        *,
        status: str,
        total_configurations: int,
        completed_configuration_ids: Sequence[str],
    ) -> None:
        if status not in {"running", "completed"}:
            raise ValueError("Phase progress status must be running or completed.")
        self.metadata.setdefault("phase_progress", {})[phase] = {
            "status": status,
            "total_configurations": int(total_configurations),
            "completed_configurations": len(set(completed_configuration_ids)),
            "completed_configuration_ids": sorted(set(completed_configuration_ids)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_metadata()

    def clear_checkpoints(self, phase: str) -> None:
        path = self.root / ".checkpoints" / phase
        if path.is_dir():
            shutil.rmtree(path)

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

    @contextmanager
    def batch_metadata_writes(self):
        """Defer manifest rewrites while a group of immutable artifacts is registered."""
        self._metadata_batch_depth += 1
        try:
            yield self
        finally:
            self._metadata_batch_depth -= 1
            if self._metadata_batch_depth == 0 and self._metadata_dirty:
                self._metadata_dirty = False
                write_json_mapping(self.metadata_path, self.metadata)

    def _save_metadata(self) -> None:
        if self._metadata_batch_depth > 0:
            self._metadata_dirty = True
            return
        write_json_mapping(self.metadata_path, self.metadata)
