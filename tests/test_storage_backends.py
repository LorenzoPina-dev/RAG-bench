import pytest

from ragbench.storage.json import read_json, write_json
from ragbench.storage.parquet import read_records, write_records
from ragbench.storage.sqlite import SQLiteRecordStore
from ragbench.storage.manager import ExperimentStore
import ragbench.storage.manager as manager_module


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



def test_experiment_store_caches_immutable_parquet_reads_and_returns_copies(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path, "read-cache")
    expected = [{"task_id": "task-1", "metrics": {"recall": 0.75}}]
    store.write_parquet("retrieval", "metrics", expected, configuration_id="dense")

    original_read = manager_module.read_records
    calls = []

    def counted_read(path):
        calls.append(str(path))
        return original_read(path)

    monkeypatch.setattr(manager_module, "read_records", counted_read)
    first = store.read_parquet("retrieval", "metrics")
    first[0]["metrics"]["recall"] = 0.0
    second = store.read_parquet("retrieval", "metrics")

    assert len(calls) == 0  # write_parquet seeded the immutable read cache
    assert second == expected
    assert first is not second
    assert second[0] is not first[0]


def test_experiment_store_read_cache_uses_artifact_identity(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path, "read-cache-identity")
    store.write_parquet("retrieval", "metrics", [{"task_id": "task-1"}])
    manager_module._PARQUET_READ_CACHE.clear()
    manager_module._PARQUET_READ_CACHE_SIZES.clear()
    manager_module._PARQUET_READ_CACHE_BYTES = 0
    original_read = manager_module.read_records
    calls = []

    def counted_read(path):
        calls.append(str(path))
        return original_read(path)

    monkeypatch.setattr(manager_module, "read_records", counted_read)
    store.read_parquet("retrieval", "metrics")
    store.read_parquet("retrieval", "metrics")

    assert len(calls) == 1



def test_experiment_store_batches_manifest_writes(tmp_path, monkeypatch):
    store = ExperimentStore(tmp_path, "manifest-batch")
    original_write = manager_module.write_json_mapping
    writes = []

    def counted_write(path, payload):
        writes.append(str(path))
        return original_write(path, payload)

    monkeypatch.setattr(manager_module, "write_json_mapping", counted_write)
    with store.batch_metadata_writes():
        store.write_parquet("chunking", "chunks", [{"task_id": "task-1"}])
        store.write_parquet("embedding", "vectors", [{"task_id": "task-1"}])

    assert len(writes) == 1
    assert "chunking/chunks" in store.metadata["stages"]
    assert "embedding/vectors" in store.metadata["stages"]
