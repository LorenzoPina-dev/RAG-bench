"""Atomic Parquet read/write helpers for experiment artifacts."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .serializers import json_dumps, json_loads


def scalar_columns(records: Sequence[Mapping[str, Any]]) -> dict[str, list[Any]]:
    columns: dict[str, list[Any]] = {
        "record_json": [json_dumps(row) for row in records]
    }
    if not records:
        return columns
    names = set.intersection(*(set(row) for row in records))
    for name in sorted(names):
        values = [row[name] for row in records]
        non_null = [value for value in values if value is not None]
        if all(isinstance(value, (str, int, float, bool)) for value in non_null):
            if not any(isinstance(value, bool) for value in non_null) or all(
                isinstance(value, bool) for value in non_null
            ):
                columns[name] = values
    return columns


def write_records(
    path: Path | str,
    records: Sequence[Mapping[str, Any]],
    *,
    compression: str = "zstd",
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pydict(scalar_columns(records))
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=".parquet",
        dir=destination.parent,
    )
    os.close(fd)
    try:
        pq.write_table(table, temporary, compression=compression)
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def read_records(path: Path | str) -> list[dict[str, Any]]:
    table = pq.read_table(Path(path), columns=["record_json"])
    return [json_loads(row["record_json"]) for row in table.to_pylist()]


__all__ = ["read_records", "scalar_columns", "write_records"]
