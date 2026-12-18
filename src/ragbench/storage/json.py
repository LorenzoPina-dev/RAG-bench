"""Atomic JSON persistence helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping


def write_json(path: Path | str, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        last_error: Exception | None = None
        for attempt in range(10):
            try:
                os.replace(temporary, destination)
                last_error = None
                break
            except PermissionError as exc:
                # Windows: readers/indexers can briefly lock metadata.json.
                last_error = exc
                import time
                time.sleep(0.05 * (attempt + 1))
        if last_error is not None:
            raise last_error
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path | str) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json_mapping(path: Path | str, payload: Mapping[str, Any]) -> None:
    write_json(path, payload)


__all__ = ["read_json", "write_json", "write_json_mapping"]
