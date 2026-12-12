import pytest

from ragbench.storage.json import read_json, write_json
from ragbench.storage.parquet import read_records, write_records
from ragbench.storage.sqlite import SQLiteRecordStore


def test_json_and_parquet_round_trip_records(tmp_path):
    records = [{"id": 1, "metrics": {"recall": 0.5}}, {"id": 2, "metrics": {}}]

    json_path = tmp_path / "summary.json"
    write_json(json_path, {"records": records})
    assert read_json(json_path) == {"records": records}

    parquet_path = tmp_path / "records.parquet"
    write_records(parquet_path, records)
    assert read_records(parquet_path) == records


def test_sqlite_record_store_round_trip_and_rejects_unsafe_table_name(tmp_path):
    store = SQLiteRecordStore(tmp_path / "records.sqlite")
    records = [{"id": "sample-1", "score": 0.75}]

    store.write_records("retrieval_results", records)

    assert store.read_records("retrieval_results") == records
    with pytest.raises(ValueError, match="simple SQL identifier"):
        store.read_records("results; DROP TABLE retrieval_results")
