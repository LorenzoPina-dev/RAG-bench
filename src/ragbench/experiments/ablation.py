"""One-factor-at-a-time ablation configurations."""

from collections.abc import Mapping, Sequence
from typing import Any


def ablation_configs(
    baseline: Mapping[str, Any],
    alternatives: Mapping[str, Sequence[Any]],
) -> list[dict[str, Any]]:
    if not baseline:
        raise ValueError("baseline must contain at least one parameter.")
    rows = [dict(baseline)]
    for name, values in alternatives.items():
        if name not in baseline:
            raise ValueError(f"Ablation factor {name!r} is missing from baseline.")
        if isinstance(values, (str, bytes)):
            raise TypeError(f"Ablation alternatives for {name!r} must be a sequence.")
        for value in values:
            if value == baseline[name]:
                continue
            row = dict(baseline)
            row[name] = value
            rows.append(row)
    return rows


__all__ = ["ablation_configs"]
