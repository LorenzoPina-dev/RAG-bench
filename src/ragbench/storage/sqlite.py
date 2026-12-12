"""Small SQLite record store using the standard library."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .serializers import json_dumps, json_loads

_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SQLiteRecordStore:
    def __init__(self, path: Path | str):
        self.path = str(path)

    @staticmethod
    def _table(table: str) -> str:
        if not _TABLE_NAME.fullmatch(table):
            raise ValueError("table must be a simple SQL identifier.")
        return table

    def write_records(
        self, table: str, records: Sequence[Mapping[str, Any]]
    ) -> None:
        name = self._table(table)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                f'CREATE TABLE IF NOT EXISTS "{name}" '
                "(record_json TEXT NOT NULL)"
            )
            connection.executemany(
                f'INSERT INTO "{name}" (record_json) VALUES (?)',
                [(json_dumps(record),) for record in records],
            )

    def read_records(self, table: str) -> list[dict[str, Any]]:
        name = self._table(table)
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                f'SELECT record_json FROM "{name}" ORDER BY rowid'
            ).fetchall()
        return [json_loads(row[0]) for row in rows]


__all__ = ["SQLiteRecordStore"]
