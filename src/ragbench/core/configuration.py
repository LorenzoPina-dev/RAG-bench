"""Validated experiment configuration and deterministic phase-grid expansion."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

PHASES = (
    "chunking",
    "embedding",
    "query_processing",
    "retrieval",
    "reranking",
    "prompting",
)

_REQUIRED_CONFIGS = {
    "experiment": "default.yaml",
    "dataset": "datasets/ragbench.yaml",
    "single_factor": "experiments/single_factor.yaml",
    "full_pipeline": "experiments/full_pipeline.yaml",
    "chunking": "chunking/default.yaml",
    "embedding": "embedding/default.yaml",
    "retrieval": "retrieval/default.yaml",
    "reranking": "reranking/default.yaml",
    "query_processing": "query_processing/default.yaml",
    "prompting": "prompting/default.yaml",
}


@dataclass(frozen=True)
class ExperimentSettings:
    name: str
    output_dir: str
    seed: int
    mode: str
    dataset_id: str
    revision: str
    subsets: tuple[str, ...]
    split_roles: Mapping[str, str]
    minimum_chunks_per_question: int
    expected_sentence_gold_counts: Mapping[str, Mapping[str, int]]
    embedding_model: str
    llm: str


@dataclass(frozen=True)
class BenchmarkConfig:
    settings: ExperimentSettings
    grids: Mapping[str, Mapping[str, Any]]
    config_dir: Path
    default_phases: tuple[str, ...]


def format_configuration_label(
    strategy: Any,
    configuration: Mapping[str, Any] | None = None,
    *,
    fallback: str = "configurazione",
) -> str:
    """Human-readable configuration label: strategy · key=value · ..."""
    strategy_text = str(strategy or "").strip()
    values = configuration if isinstance(configuration, Mapping) else {}
    if not values:
        return strategy_text or str(fallback)
    settings = " · ".join(
        f"{key}="
        + (
            str(value)
            if isinstance(value, str)
            else "[" + ",".join(str(item) for item in value) + "]"
            if isinstance(value, (list, tuple))
            else json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
        )
        for key, value in values.items()
    )
    return f"{strategy_text} · {settings}" if strategy_text else settings


def _default_config_dir() -> Path:
    checkout = Path(__file__).resolve().parents[3] / "configs"
    if checkout.is_dir():
        return checkout
    installed = Path(sys.prefix) / "share" / "ragbench" / "configs"
    if installed.is_dir():
        return installed
    raise FileNotFoundError(
        "Directory configs/ not found. Pass config_dir or install package data."
    )


def _load_yaml(path: Path, section: str) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict) or not isinstance(content.get(section), dict):
        raise ValueError(f"{path} must contain a mapping named '{section}'.")
    return content[section]


def load_benchmark_config(
    config_dir: os.PathLike[str] | str | None = None,
) -> BenchmarkConfig:
    """Load all experiment YAML files and validate stable run settings."""
    root = Path(config_dir) if config_dir is not None else _default_config_dir()
    values = {
        section: _load_yaml(root / filename, section)
        for section, filename in _REQUIRED_CONFIGS.items()
    }
    experiment = values.pop("experiment")
    dataset = values.pop("dataset")
    models = experiment.get("models")
    if not isinstance(dataset, dict) or not isinstance(models, dict):
        raise ValueError("default.yaml and datasets/ragbench.yaml are invalid.")
    single_factor = values.pop("single_factor")
    full_pipeline = values.pop("full_pipeline")
    split_roles = dataset.get("split_roles")
    if not isinstance(split_roles, dict) or set(split_roles) != {
        "exploration",
        "comparison",
        "confirmation",
    }:
        raise ValueError(
            "split_roles must define exploration, comparison, and confirmation."
        )
    if len(set(split_roles.values())) != 3:
        raise ValueError("Exploration, comparison, and confirmation splits must differ.")
    mode = str(single_factor.get("mode", "staged"))
    if mode not in {"staged", "full_factorial"}:
        raise ValueError("mode must be 'staged' or 'full_factorial'.")
    settings = ExperimentSettings(
        name=str(experiment["name"]),
        output_dir=str(experiment["output_dir"]),
        seed=int(experiment["seed"]),
        mode=mode,
        dataset_id=str(dataset["id"]),
        revision=str(dataset["revision"]),
        subsets=tuple(str(value).lower() for value in dataset["subsets"]),
        split_roles=dict(split_roles),
        minimum_chunks_per_question=int(dataset["minimum_chunks_per_question"]),
        expected_sentence_gold_counts=dict(
            dataset.get("expected_sentence_gold_counts", {})
        ),
        embedding_model=str(models["embedding"]),
        llm=str(models["llm"]),
    )
    phases = full_pipeline.get("phases")
    if (
        not isinstance(phases, list)
        or not phases
        or any(phase not in PHASES for phase in phases)
        or len(set(phases)) != len(phases)
    ):
        raise ValueError("full_pipeline.phases must contain unique known phases.")
    grids = {phase: values[phase] for phase in PHASES}
    return BenchmarkConfig(
        settings=settings,
        grids=grids,
        config_dir=root,
        default_phases=tuple(phases),
    )


def _config_id(phase: str, values: Mapping[str, Any]) -> str:
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(f"{phase}:{canonical}".encode("utf-8")).hexdigest()[:12]
    return f"{phase}-{digest}"


def _products(params: Mapping[str, Any]):
    """Expand a compact grid without forcing a Cartesian product."""
    if "cases" in params:
        cases = params["cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("'cases' must be a non-empty list of mappings.")
        for case in cases:
            if not isinstance(case, Mapping):
                raise ValueError("Every explicit configuration case must be a mapping.")
            yield dict(case)
        return

    keys = [
        key
        for key, value in params.items()
        if isinstance(value, list) and key != "separators"
    ]
    fixed = {key: value for key, value in params.items() if key not in keys}
    choices = [params[key] for key in keys]
    for combination in itertools.product(*choices) if choices else [()]:
        yield {**fixed, **dict(zip(keys, combination))}


def generate_phase_configs(
    config: BenchmarkConfig,
    phase: str,
) -> list[dict[str, Any]]:
    """Expand one phase grid to stable, auditable configuration records.

    Invalid chunk overlaps are retained with ``runnable=False`` so preflight
    output explains why they were not executed.
    """
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {PHASES}.")
    grid = config.grids[phase]
    rows: list[dict[str, Any]] = []
    for strategy, params in grid.items():
        if not isinstance(params, dict):
            raise ValueError(f"{phase}.{strategy} must be a mapping.")
        if phase == "query_processing" and "methods" in params and "method" not in params:
            params = {**params, "method": params["methods"]}
            params.pop("methods", None)
        if phase == "embedding":
            values = {
                "model": config.settings.embedding_model,
                **params,
            }
            row = {
                "phase": phase,
                "strategy": strategy,
                "configuration": values,
                "runnable": True,
                "reason": None,
            }
            row["configuration_id"] = _config_id(
                phase, {"strategy": strategy, **values}
            )
            rows.append(row)
            continue
        if "variants" in params:
            variants = params["variants"]
            if not isinstance(variants, list) or not variants:
                raise ValueError(f"{phase}.{strategy}.variants must be a non-empty list.")
            for raw_variant in variants:
                if not isinstance(raw_variant, dict):
                    raise ValueError(f"{phase}.{strategy}.variants entries must be mappings.")
                values = dict(raw_variant)
                if phase == "chunking" and "overlap_ratio" in values and "chunk_size" in values:
                    size = int(values["chunk_size"])
                    ratio = float(values.pop("overlap_ratio"))
                    if not 0.0 <= ratio < 1.0:
                        raise ValueError("overlap_ratio must be in [0, 1).")
                    values["chunk_size"] = size
                    values["chunk_overlap"] = int(round(size * ratio))
                if phase == "chunking" and strategy == "recursive" and "separators" in params:
                    values.setdefault("separators", list(params["separators"]))
                row = {
                    "phase": phase,
                    "strategy": strategy,
                    "configuration": values,
                    "runnable": True,
                    "reason": None,
                }
                row["configuration_id"] = _config_id(
                    phase, {"strategy": strategy, **values}
                )
                rows.append(row)
            continue
        if (
            phase == "chunking"
            and strategy in {"fixed", "recursive", "sentence"}
            and "chunk_sizes" in params
            and "overlap_ratio" in params
        ):
            sizes = params["chunk_sizes"]
            if not isinstance(sizes, list) or not sizes:
                raise ValueError("chunk_sizes must be a non-empty list.")
            ratio = float(params["overlap_ratio"])
            if not 0.0 <= ratio < 1.0:
                raise ValueError("overlap_ratio must be in [0, 1).")
            for raw_size in sizes:
                size = int(raw_size)
                if size < 1:
                    raise ValueError("chunk_sizes must be positive integers.")
                overlap = int(round(size * ratio))
                values = {"chunk_size": size, "chunk_overlap": overlap}
                if strategy == "recursive" and "separators" in params:
                    values["separators"] = list(params["separators"])
                row = {
                    "phase": phase,
                    "strategy": strategy,
                    "configuration": values,
                    "runnable": True,
                    "reason": None,
                }
                row["configuration_id"] = _config_id(
                    phase, {"strategy": strategy, **values}
                )
                rows.append(row)
            continue
        products = list(_products(params))
        if phase == "reranking" and strategy != "llm":
            products = [
                {key: value for key, value in values.items() if key != "scoring_methods"}
                for values in products
            ]
            products = list({json.dumps(x, sort_keys=True): x for x in products}.values())
        for values in products:
            row: dict[str, Any] = {
                "phase": phase,
                "strategy": strategy,
                "configuration": values,
                "runnable": True,
                "reason": None,
            }
            if phase == "chunking":
                if strategy in {"fixed", "recursive"}:
                    size = values["chunk_sizes"]
                    overlap = values["overlaps"]
                    row["configuration"] = {
                        "chunk_size": size,
                        "chunk_overlap": overlap,
                        **({"separators": values["separators"]} if strategy == "recursive" else {}),
                    }
                    if overlap >= size:
                        row["runnable"] = False
                        row["reason"] = "chunk_overlap_must_be_less_than_chunk_size"
                elif strategy == "sentence":
                    size = values["sentences_per_chunk"]
                    overlap = values["overlap_sentences"]
                    row["configuration"] = {
                        "sentences_per_chunk": size,
                        "overlap_sentences": overlap,
                    }
                    if overlap >= size:
                        row["runnable"] = False
                        row["reason"] = "overlap_sentences_must_be_less_than_chunk_size"
                elif strategy == "semantic":
                    threshold = float(values["similarity_thresholds"])
                    row["configuration"] = {
                        "similarity_threshold": threshold,
                        "buffer_size": int(values["buffer_sizes"]),
                    }
                    if "max_chunk_sizes" in values:
                        row["configuration"]["max_chunk_size"] = int(
                            values["max_chunk_sizes"]
                        )
                    elif "max_chunk_size" in values:
                        row["configuration"]["max_chunk_size"] = int(
                            values["max_chunk_size"]
                        )
                    if not -1.0 <= threshold <= 1.0:
                        row["runnable"] = False
                        row["reason"] = "cosine_threshold_out_of_range"
                elif strategy == "sentence_window":
                    row["configuration"] = {"window_size": int(values["window_sizes"])}
                    if int(values["window_sizes"]) < 1:
                        row["runnable"] = False
                        row["reason"] = "window_size_must_be_positive"
                elif strategy == "hierarchical":
                    sizes = [int(value) for value in values["chunk_sizes"]]
                    overlap = int(values["chunk_overlaps"])
                    row["configuration"] = {
                        "chunk_sizes": sizes,
                        "chunk_overlap": overlap,
                    }
                    if not sizes or any(value < 1 for value in sizes):
                        row["runnable"] = False
                        row["reason"] = "hierarchical_chunk_sizes_must_be_positive"
                    elif overlap < 0 or overlap >= min(sizes):
                        row["runnable"] = False
                        row["reason"] = "hierarchical_overlap_must_be_less_than_min_chunk_size"
            row["configuration_id"] = _config_id(
                phase, {"strategy": strategy, **row["configuration"]}
            )
            rows.append(row)
    return rows


def preflight(config: BenchmarkConfig) -> dict[str, Any]:
    """Summarize runnable/invalid configuration counts without loading models."""
    counts = {}
    for phase in PHASES:
        rows = generate_phase_configs(config, phase)
        counts[phase] = {
            "total": len(rows),
            "runnable": sum(row["runnable"] for row in rows),
            "invalid": sum(not row["runnable"] for row in rows),
        }
    return {
        "experiment": config.settings.name,
        "mode": config.settings.mode,
        "phases": counts,
        "total_configurations": sum(v["total"] for v in counts.values()),
        "total_runnable": sum(v["runnable"] for v in counts.values()),
    }
