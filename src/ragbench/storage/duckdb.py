"""Optional DuckDB record store with a clear missing-dependency error."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .serializers import json_dumps, json_loads

_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class DuckDBRecordStore:
    def __init__(self, path: Path | str = ":memory:"):
        try:
            import duckdb
        except ImportError as exc:
            raise ImportError(
                "DuckDB storage requires the optional 'duckdb' package."
            ) from exc
        self._connection = duckdb.connect(str(path))

    @staticmethod
    def _table(table: str) -> str:
        if not _TABLE_NAME.fullmatch(table):
            raise ValueError("table must be a simple SQL identifier.")
        return table

    def write_records(
        self, table: str, records: Sequence[Mapping[str, Any]]
    ) -> None:
        name = self._table(table)
        self._connection.execute(
            f'CREATE TABLE IF NOT EXISTS "{name}" (record_json VARCHAR)'
        )
        self._connection.executemany(
            f'INSERT INTO "{name}" VALUES (?)',
            [(json_dumps(record),) for record in records],
        )

    def read_records(self, table: str) -> list[dict[str, Any]]:
        name = self._table(table)
        rows = self._connection.execute(
            f'SELECT record_json FROM "{name}"'
        ).fetchall()
        return [json_loads(row[0]) for row in rows]

    def close(self) -> None:
        self._connection.close()


__all__ = ["DuckDBRecordStore"]
