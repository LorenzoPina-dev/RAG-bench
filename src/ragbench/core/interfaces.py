"""Runtime-checkable interfaces for components that need validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Sequence


class ConfigurableComponent(ABC):
    @abstractmethod
    def validate_config(self, config: Mapping[str, Any]) -> None:
        """Raise a clear error when the supplied component config is invalid."""


class BatchEvaluator(ABC):
    @abstractmethod
    def evaluate(self, records: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
        """Evaluate input records and return one result per input record."""
