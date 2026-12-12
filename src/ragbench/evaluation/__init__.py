"""Evaluation metrics and lazy dataset-level evaluators."""

from importlib import import_module
from typing import Any

from . import metrics

__all__ = ["config_dict_run", "metrics", "valuta_su_dataset"]


def __getattr__(name: str) -> Any:
    if name in {"config_dict_run", "valuta_su_dataset"}:
        return getattr(import_module("ragbench.pipeline.evaluation"), name)
    raise AttributeError(name)
