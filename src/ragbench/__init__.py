"""Public entry points for the RAGBench library."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_API_EXPORTS = {
    "benchmark_preflight",
    "build_documents",
    "build_index",
    "build_index_from_chunks",
    "build_postprocessors",
    "build_prompt",
    "build_query_transform",
    "build_retriever",
    "create_experiment_store",
    "generate_phase_configs",
    "load_benchmark_config",
    "load_rows",
    "load_samples",
    "run_phase",
    "run_benchmark",
    "run_benchmark_phase",
}
_DIRECT_EXPORTS = {
    "BenchmarkConfig": (".core.configuration", "BenchmarkConfig"),
    "ConfigEsperimento": (".pipeline.types", "ConfigEsperimento"),
    "DatasetSample": (".datasets.schemas", "DatasetSample"),
    "ExperimentSettings": (".core.configuration", "ExperimentSettings"),
    "ExperimentStore": (".storage", "ExperimentStore"),
    "IndiceRAG": (".framework", "IndiceRAG"),
    "PipelineRAG": (".pipeline.executor", "PipelineRAG"),
}


def __getattr__(name: str) -> Any:
    direct_export = _DIRECT_EXPORTS.get(name)
    if direct_export:
        module, symbol = direct_export
        return getattr(import_module(module, __name__), symbol)
    if name in _API_EXPORTS:
        return getattr(import_module(".api", __name__), name)
    if name == "main":
        return import_module(".cli", __name__).main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run() -> None:
    from .cli import main

    raise SystemExit(main())


__all__ = sorted(_API_EXPORTS | set(_DIRECT_EXPORTS) | {"main", "run"})
