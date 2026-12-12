from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: Any
    evaluable: bool = True
    reason: str | None = None
