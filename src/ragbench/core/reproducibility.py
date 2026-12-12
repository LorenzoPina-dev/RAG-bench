"""Deterministic seed setup and run-environment metadata."""

from __future__ import annotations

import os
import platform
import random
import sys
from typing import Any


def set_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    random.seed(seed)


def runtime_metadata() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "python_implementation": platform.python_implementation(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }
