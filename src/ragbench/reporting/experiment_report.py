"""Adapter from staged ExperimentStore Parquet records to scientific phase reports."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping
import pandas as pd
import yaml
from ragbench.core.configuration import format_configuration_label
from ragbench.reporting.phase_report import PHASE_SPEC, genera_relazione_fase
from ragbench.evaluation.metric_contract import STAGED_TO_LEGACY_SECTION

SECTION_ALIASES = dict(STAGED_TO_LEGACY_SECTION)

def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    result: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(child, name))
    elif isinstance(value, (int, float, bool)) or value is None:
        result[prefix] = value
    return result

def flatten_result_record(record: Mapping[str, Any]) -> dict[str, Any]:
    metrics = record.get("metrics") or {}
    flat: dict[str, Any] = {
        "task_id": str(record.get("example_id") or ""),
        "configuration": str(record.get("configuration_id") or ""),
        "configuration_id": str(record.get("configuration_id") or ""),
        "strategy": record.get("strategy"), "execution_time": record.get("execution_time"),
        "model_name": record.get("model_name"), "model_version": record.get("model_version"),
        "status": record.get("status"),
    }
    configuration = record.get("configuration") or {}
    if isinstance(configuration, Mapping):
        flat.update(configuration)
    flat["configuration_label"] = format_configuration_label(
        record.get("strategy"),
        configuration if isinstance(configuration, Mapping) else None,
        fallback=flat["configuration"],
    )
    for section, payload in metrics.items():
        name = SECTION_ALIASES.get(str(section), str(section))
        flat.update(_flatten(payload, name))
    task_metadata = metrics.get("task_metadata") or {}
    if isinstance(task_metadata, Mapping):
        flat["contract_id"] = task_metadata.get("contract_id")
        flat["question_template_id"] = task_metadata.get("question_template_id")
    return flat

def _load_report_settings(config_path: str | Path | None) -> dict[str, Any]:
    """Load optional report overrides, defaulting to the Python metric catalog.

    The phase report catalog is the source of truth for metric definitions;
    the YAML file was removed to avoid maintaining a duplicate registry.
    """
    if config_path is None:
        return {
            "n_boot": 2000,
            "seed": 42,
            "phases": {
                phase: {
                    "primary_metric": spec["primary"],
                    "secondary_metrics": list(spec.get("secondary") or []),
                }
                for phase, spec in PHASE_SPEC.items()
            },
        }

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Report configuration not found: {path}")
    with path.open(encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    settings = payload.get("reporting")
    if not isinstance(settings, Mapping):
        raise ValueError(f"{path} must contain a 'reporting' mapping.")
    return dict(settings)

def generate_experiment_phase_report(
    experiment_dir: str | Path, phase: str, *, output_dir: str | Path | None = None,
    config_path: str | Path | None = None, n_boot: int | None = None, seed: int | None = None,
) -> dict[str, Any]:
    experiment_dir = Path(experiment_dir).resolve()
    metadata_path = experiment_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Experiment metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if phase not in PHASE_SPEC:
        raise ValueError(f"No phase report specification exists for {phase!r}.")
    stage = (metadata.get("stages") or {}).get(f"{phase}/metrics")
    if not stage or stage.get("status") != "completed":
        raise FileNotFoundError(f"No completed {phase}/metrics artifact in {experiment_dir}.")
    records = pd.read_parquet(experiment_dir / stage["artifact"]).to_dict(orient="records")
    if not records:
        raise ValueError(f"The {phase} metrics artifact is empty.")
    settings = _load_report_settings(config_path)
    phase_settings = (settings.get("phases") or {}).get(phase, {})
    declared_primary = phase_settings.get("primary_metric")
    actual_primary = PHASE_SPEC[phase]["primary"]
    if declared_primary and declared_primary != actual_primary:
        raise ValueError(
            f"Report config primary metric for {phase} is {declared_primary!r}, "
            f"but phase_report declares {actual_primary!r}."
        )
    declared_secondary = phase_settings.get("secondary_metrics")
    actual_secondary = PHASE_SPEC[phase].get("secondary", [])
    if declared_secondary is not None and list(declared_secondary) != list(actual_secondary):
        raise ValueError(
            f"Report config secondary metrics for {phase} do not match "
            "the phase_report catalog."
        )
    task_frame = pd.DataFrame([flatten_result_record(row) for row in records])
    task_frame = task_frame[task_frame["status"].eq("completed")].copy()
    if task_frame.empty:
        raise ValueError(f"No completed task records are available for {phase}.")
    excluded = {"task_id", "configuration", "configuration_id", "strategy", "status",
                "model_name", "model_version", "contract_id", "question_template_id"}
    numeric = [c for c in task_frame.columns if c not in excluded
               and pd.api.types.is_numeric_dtype(task_frame[c])]
    grouped = task_frame.groupby("configuration", sort=False)
    comparison = grouped[numeric].mean(numeric_only=True).reset_index()
    first_values = grouped.first().reset_index()
    for column in ("strategy", "configuration_label", "chunk_size", "chunk_overlap", "top_k", "candidate_k",
                   "final_k", "similarity", "fusion", "num_rewrites", "examples_count",
                   "templates", "context_budget_tokens"):
        if column in first_values.columns and column not in comparison.columns:
            comparison = comparison.merge(
                first_values[["configuration", column]], on="configuration", how="left"
            )
    report_dir = Path(output_dir) if output_dir else experiment_dir / "reports" / phase
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = genera_relazione_fase(
        fase=phase, dataset=str(metadata.get("subset") or metadata.get("dataset_subset") or "unknown"),
        split=str(metadata.get("split") or "unknown"), comparison=comparison,
        task_frame=task_frame, results=[{"manifest": metadata}], report_dir=report_dir,
        latency_column="execution_time" if "execution_time" in comparison else None,
        latency_label="Tempo di esecuzione per task (s)",
        n_boot=int(n_boot if n_boot is not None else settings.get("n_boot", 2000)),
        seed=int(seed if seed is not None else settings.get("seed", 42)),
    )
    summary.update({"experiment_id": metadata.get("experiment_id"), "phase": phase,
                    "report_dir": str(report_dir), "n_records": len(task_frame),
                    "n_configurations": int(task_frame["configuration"].nunique())})
    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    return summary

__all__ = ["flatten_result_record", "generate_experiment_phase_report"]
