"""Seeded, without-replacement sampling from a finite parameter grid."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from math import prod
from typing import Any


def random_search(
    parameters: Mapping[str, Sequence[Any]],
    n_iter: int,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if not parameters:
        raise ValueError("At least one parameter is required.")
    names = tuple(parameters)
    choices = []
    for name in names:
        values = parameters[name]
        if isinstance(values, (str, bytes)) or not values:
            raise ValueError(f"Parameter {name!r} must have at least one choice.")
        choices.append(tuple(values))
    total = prod(len(values) for values in choices)
    if not 1 <= n_iter <= total:
        raise ValueError(f"n_iter must be between 1 and the grid size ({total}).")
    selected = random.Random(seed).sample(range(total), n_iter)
    output = []
    for index in selected:
        combination = [None] * len(names)
        for position in range(len(names) - 1, -1, -1):
            index, choice_index = divmod(index, len(choices[position]))
            combination[position] = choices[position][choice_index]
        output.append(dict(zip(names, combination)))
    return output


__all__ = ["random_search"]
