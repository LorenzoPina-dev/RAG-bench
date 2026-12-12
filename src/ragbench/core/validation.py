"""Validation shared by configuration, API and stage boundaries."""

from ragbench.constants import PHASES, PRIMARY_SUBSETS, SPLITS


def validate_phase(phase: str) -> str:
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}; expected one of {PHASES}.")
    return phase


def validate_subset(subset: str) -> str:
    normalized = str(subset).strip().lower()
    if normalized not in PRIMARY_SUBSETS:
        raise ValueError(f"subset must be one of {PRIMARY_SUBSETS}.")
    return normalized


def validate_split(split: str) -> str:
    normalized = str(split).strip().lower()
    if normalized not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}.")
    return normalized


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    return top_k
