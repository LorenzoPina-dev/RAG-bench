"""Stable serialization helpers shared by storage backends."""

import json
from typing import Any


def json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def json_loads(value: str) -> Any:
    return json.loads(value)
