"""Context shared by stages of one benchmark experiment."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ragbench.core.configuration import BenchmarkConfig
    from ragbench.storage.manager import ExperimentStore


@dataclass(frozen=True)
class ExperimentContext:
    config: "BenchmarkConfig"
    store: "ExperimentStore"
    subset: str
    split: str
    input_artifact_id: Optional[str] = None


_CURRENT_CONTEXT: ContextVar[Optional[ExperimentContext]] = ContextVar(
    "ragbench_experiment_context", default=None
)


def current_experiment() -> Optional[ExperimentContext]:
    """Return the experiment context active in this execution context."""
    return _CURRENT_CONTEXT.get()


def use_experiment(context: ExperimentContext):
    """Activate a context for the duration of a ``with`` block."""
    return _CURRENT_CONTEXT.set(context)


def reset_experiment(token) -> None:
    """Restore the previous context token returned by :func:`use_experiment`."""
    _CURRENT_CONTEXT.reset(token)
