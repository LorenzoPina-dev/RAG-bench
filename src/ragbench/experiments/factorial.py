"""Full factorial configuration expansion for explicitly selected factors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from typing import Any


def full_factorial(
    factors: Mapping[str, Sequence[Any]],
) -> Iterator[dict[str, Any]]:
    if not factors:
        raise ValueError("At least one factor is required.")
    names = tuple(factors)
    choices = []
    for name in names:
        values = factors[name]
        if isinstance(values, (str, bytes)) or not values:
            raise ValueError(f"Factor {name!r} must have at least one choice.")
        choices.append(tuple(values))
    for values in product(*choices):
        yield dict(zip(names, values))


__all__ = ["full_factorial"]
