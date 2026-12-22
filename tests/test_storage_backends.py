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



def test_task_shard_progress_and_catalog_are_separate_from_configuration_lineage(tmp_path):
    from ragbench.experiments import runtime

    parent_id = "question-grid"
    shard_id = f"{parent_id}__task_retrieval_question-1"
    parent = ExperimentStore(tmp_path, parent_id)
    parent.metadata.setdefault("task_shard_experiments", {}).setdefault(
        "retrieval", {}
    )["question-1"] = shard_id
    parent.metadata.setdefault("task_shard_status", {}).setdefault(
        "retrieval", {}
    )["question-1"] = "completed"
    parent._save_metadata()

    shard = ExperimentStore(
        tmp_path,
        shard_id,
        metadata={
            "task_shard": True,
            "task_shard_phase": "retrieval",
            "task_shard_task_id": "question-1",
            "task_shard_parent_experiment_id": parent_id,
        },
    )
    shard.write_parquet(
        "retrieval",
        "metrics",
        [{
            "configuration_id": "sparse-top-5",
            "example_id": "question-1",
            "metrics": {"retrieval": {"sentence": {"ndcg": 0.75}}},
        }],
        configuration_id="sparse-top-5",
    )
    shard.finish()

    snapshot = runtime.progress_snapshot(tmp_path, parent_id)
    assert snapshot["stores"] == 1
    assert snapshot["nodes"] == []
    assert snapshot["task_shards"] == [{
        "experiment": parent_id,
        "branch": "root",
        "phase": "retrieval",
        "total": 1,
        "completed": 1,
        "aggregated": 0,
        "failed": 0,
        "skipped": 0,
        "running": 0,
        "pending": 0,
        "percent": 100.0,
        "status": "completed",
    }]

    catalog = runtime.artifact_catalog_rows(tmp_path, parent_id)
    shard_rows = [
        row for row in catalog
        if row.get("experiment_id") == shard_id
        and row.get("task_id") == "question-1"
    ]
    assert len(shard_rows) == 1
    assert shard_rows[0]["artifact"] == "metrics"
    assert shard_rows[0]["store_kind"] == "task_shard"
    assert shard_rows[0]["task_shard_phase"] == "retrieval"

    stores = runtime._stores(
        tmp_path, parent_id, include_task_shards=True
    )
    assert {metadata["experiment_id"] for _, metadata in stores} == {
        parent_id, shard_id
    }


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
