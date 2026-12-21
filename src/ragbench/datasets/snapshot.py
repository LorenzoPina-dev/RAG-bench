"""Run-scoped dataset snapshots consumed by the UI without remote dataset access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ragbench.storage.json import read_json, write_json

DATASET_SNAPSHOT_VERSION = 1


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _task_filename(task_id: str) -> str:
    return hashlib.sha256(str(task_id).encode("utf-8")).hexdigest() + ".json"


def write_dataset_snapshot(
    experiment_root: str | Path,
    *,
    identity: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    profile: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Write the profile and one independently readable JSON record per task."""
    root = Path(experiment_root).resolve() / "dataset"
    task_dir = root / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_record in tasks:
        record = _jsonable(dict(raw_record))
        task_id = str(record.get("task_id") or "")
        if not task_id:
            raise ValueError("Dataset snapshot tasks require a non-empty task_id.")
        if task_id in seen:
            raise ValueError(f"Duplicate task_id in dataset snapshot: {task_id}")
        seen.add(task_id)
        filename = _task_filename(task_id)
        write_json(task_dir / filename, record)
        index.append({
            "task_id": task_id,
            "question": str(record.get("question") or ""),
            "gold_models": list(record.get("gold_models") or []),
            "gold_variant_count": int(record.get("gold_variant_count") or 0),
            "file": f"tasks/{filename}",
        })
    write_json(root / "task_index.json", {"tasks": index})
    write_json(root / "profile.json", _jsonable(dict(profile or {})))
    manifest = {
        "schema_version": DATASET_SNAPSHOT_VERSION,
        "identity": _jsonable(dict(identity)),
        "sample_count": len(index),
        "profile_path": "profile.json",
        "task_index_path": "task_index.json",
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def _safe_file(root: Path, relative_value: Any) -> Path | None:
    relative = Path(str(relative_value or ""))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        return None
    target = (root / relative).resolve()
    return target if root.resolve() in target.parents else None


def load_dataset_snapshot(
    results_root: str | Path,
    experiment_id: str,
    *,
    include_profile: bool = True,
) -> dict[str, Any] | None:
    """Read a snapshot, following a child branch's parent if needed."""
    if not experiment_id or Path(experiment_id).name != experiment_id:
        return None
    current = Path(results_root).resolve() / experiment_id
    visited: set[Path] = set()
    for _ in range(8):
        current = current.resolve()
        if current in visited:
            return None
        visited.add(current)
        metadata_path = current / "metadata.json"
        metadata = read_json(metadata_path) if metadata_path.is_file() else {}
        dataset_root = current / "dataset"
        manifest_path = dataset_root / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = read_json(manifest_path)
                if (
                    not isinstance(manifest, dict)
                    or manifest.get("schema_version") != DATASET_SNAPSHOT_VERSION
                ):
                    return None
                index_path = _safe_file(dataset_root, manifest.get("task_index_path"))
                profile_path = _safe_file(dataset_root, manifest.get("profile_path"))
                if index_path is None or not index_path.is_file():
                    return None
                index_payload = read_json(index_path)
                task_index = index_payload.get("tasks") if isinstance(index_payload, dict) else None
                if not isinstance(task_index, list):
                    return None
                profile: dict[str, Any] = {}
                if include_profile:
                    if profile_path is None or not profile_path.is_file():
                        return None
                    profile = read_json(profile_path)
                    if not isinstance(profile, dict):
                        return None
                return {
                    "experiment_id": experiment_id,
                    "source_experiment_id": current.name,
                    "root_path": dataset_root,
                    "manifest": manifest,
                    "identity": dict(manifest.get("identity") or {}),
                    "tasks": task_index,
                    "profile": profile,
                }
            except (OSError, ValueError, TypeError):
                return None
        parent_id = str(metadata.get("parent_experiment_id") or "")
        if not parent_id or Path(parent_id).name != parent_id:
            return None
        current = Path(results_root).resolve() / parent_id
    return None


def load_dataset_task(snapshot: Mapping[str, Any], task_id: str) -> dict[str, Any] | None:
    """Read only one task's source and annotation record."""
    task_row = next(
        (
            item for item in (snapshot.get("tasks") or [])
            if isinstance(item, Mapping)
            and str(item.get("task_id") or "") == str(task_id)
        ),
        None,
    )
    if task_row is None:
        return None
    root = Path(snapshot.get("root_path") or "").resolve()
    target = _safe_file(root, task_row.get("file"))
    if target is None or not target.is_file():
        return None
    try:
        record = read_json(target)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(record, dict) or str(record.get("task_id") or "") != str(task_id):
        return None
    return record


def persist_dataset_snapshot(
    experiment_root: str | Path,
    samples: Sequence[Any],
    *,
    identity: Mapping[str, Any],
    token_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Materialize UI inputs once during a run, reusing the snapshot on resume."""
    from ragbench.datasets.profile import build_dataset_task_detail, load_dataset_profile
    from ragbench.experiments.phase_engines import _gold_source_spans

    experiment_root = Path(experiment_root).resolve()
    dataset_root = experiment_root / "dataset"
    manifest_path = dataset_root / "manifest.json"
    normalized_identity = _jsonable(dict(identity))
    if manifest_path.is_file():
        try:
            previous = read_json(manifest_path)
            index_path = dataset_root / "task_index.json"
            index_payload = read_json(index_path) if index_path.is_file() else {}
            index = index_payload.get("tasks") if isinstance(index_payload, dict) else None
            if (
                isinstance(previous, dict)
                and previous.get("schema_version") == DATASET_SNAPSHOT_VERSION
                and previous.get("identity") == normalized_identity
                and (dataset_root / "profile.json").is_file()
                and isinstance(index, list)
                and len(index) == len(samples)
            ):
                return previous
        except (OSError, ValueError, TypeError):
            pass

    profile = load_dataset_profile(
        str(normalized_identity.get("subset") or ""),
        str(normalized_identity.get("split") or ""),
        sample_limit=int(normalized_identity.get("sample_limit") or 0),
        seed=int(normalized_identity.get("seed") or 42),
        dataset_id=str(normalized_identity.get("dataset_id") or ""),
        revision=str(normalized_identity.get("dataset_revision") or ""),
        samples=samples,
        token_cache_dir=token_cache_dir,
    )
    records: list[dict[str, Any]] = []
    for sample in samples:
        task_id = str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        if not task_id:
            raise ValueError("Loaded dataset contains a sample without task_id/sample_id.")
        documents = [
            str(value or "") for value in (getattr(sample, "documents", None) or [])
        ]
        original_data = dict(getattr(sample, "original_data", {}) or {})
        task_metadata = original_data.get("_ragbench_task") or {}
        if not isinstance(task_metadata, Mapping):
            task_metadata = {}
        response_variants = []
        for item in task_metadata.get("response_variants") or []:
            if not isinstance(item, Mapping):
                continue
            response = str(item.get("response") or "").strip()
            if response:
                response_variants.append({
                    "generation_model_name": str(item.get("generation_model_name") or "unknown"),
                    "response": response,
                    "source_record_id": item.get("source_record_id"),
                })
        spans: dict[str, dict[str, list[list[int]]]] = {}
        for variant_key, per_document in _gold_source_spans(sample).items():
            spans[str(variant_key)] = {
                str(int(doc_index)): [
                    [int(start), int(end)] for start, end in ranges
                ]
                for doc_index, ranges in per_document.items()
            }
        variants = list(
            getattr(sample, "gold_variants", None)
            or (getattr(sample, "metadata", None) or {}).get("gold_variants")
            or []
        )
        span_models = {
            str(key).split("|", 1)[0] or "Gold" for key in spans
        }
        if not span_models:
            span_models = {
                str(variant.get("generation_model_name")
                    or variant.get("annotating_model_name") or "").strip()
                for variant in variants
            } - {""}
        records.append({
            "task_id": task_id,
            "question": str(getattr(sample, "question", "") or ""),
            "documents": documents,
            "gold_models": sorted(span_models),
            "gold_variant_count": len(variants),
            "response_variants": response_variants,
            "gold_source_spans": spans,
            "task_detail": build_dataset_task_detail(sample),
        })
    profile["snapshot_cache"] = {"persisted": True}
    return write_dataset_snapshot(
        experiment_root,
        identity=normalized_identity,
        tasks=records,
        profile=profile,
    )
