import json

import pytest

from ragbench_rag.storage import ExperimentStore, make_result_record


def test_experiment_store_writes_atomic_parquet_and_versioned_metadata(tmp_path):
    store = ExperimentStore(
        tmp_path,
        "exp-1",
        metadata={"dataset": "ragbench", "split": "validation"},
    )
    records = [
        {"example_id": "q1", "metrics": {"recall@5": 0.5}, "rank": 1},
        {"example_id": "q2", "metrics": {"recall@5": None}, "rank": 2},
    ]

    artifact_id = store.write_parquet(
        "retrieval",
        "rankings",
        records,
        configuration_id="retrieval-config",
        input_artifact_ids=["chunks-1"],
    )
    path = store.artifact_path("retrieval", "rankings")

    assert path.exists()
    assert store.read_parquet("retrieval", "rankings") == records
    metadata = json.loads(store.metadata_path.read_text(encoding="utf-8"))
    assert metadata["schema_version"] == 1
    assert metadata["stages"]["retrieval/rankings"]["artifact_id"] == artifact_id
    assert metadata["stages"]["retrieval/rankings"]["input_artifact_ids"] == [
        "chunks-1"
    ]
    assert store.write_parquet(
        "retrieval",
        "rankings",
        records,
        configuration_id="retrieval-config",
        input_artifact_ids=["chunks-1"],
    ) == artifact_id

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        store.write_parquet("retrieval", "rankings", [{"example_id": "changed"}])


def test_result_record_enforces_common_schema_and_store_identity(tmp_path):
    store = ExperimentStore(tmp_path, "exp-2")
    result = make_result_record(
        experiment_id="exp-2",
        example_id="task-1",
        phase="chunking",
        strategy="recursive",
        configuration_id="chunking-a",
        configuration={"chunk_size": 128},
        input_artifact_id="dataset-a",
        output_artifact_id="chunks-a",
        metrics={"recall@5": None, "recall@5_reason": "no_gold"},
        execution_time=0.25,
        model_name="embedding",
        model_version="fixed",
    )
    store.record_result(result)

    assert store.read_parquet("chunking", "results") == [result]
    with pytest.raises(FileExistsError):
        ExperimentStore(tmp_path, "exp-2")
    with pytest.raises(ValueError, match="cannot be negative"):
        make_result_record(
            experiment_id="exp-2",
            example_id="task-1",
            phase="chunking",
            strategy="fixed",
            configuration_id="fixed-a",
            configuration={},
            input_artifact_id=None,
            output_artifact_id=None,
            metrics={},
            execution_time=-1,
            model_name=None,
            model_version=None,
        )


def test_experiment_store_resumes_only_with_matching_metadata(tmp_path):
    store = ExperimentStore(
        tmp_path, "resumable", metadata={"dataset": "ragbench"}
    )
    store.write_parquet(
        "chunking",
        "metrics",
        [{"example_id": "task-1"}],
        configuration_id="config-a",
        input_artifact_ids=["dataset-a"],
    )

    resumed = ExperimentStore(
        tmp_path,
        "resumable",
        metadata={"dataset": "ragbench"},
        resume=True,
    )
    assert resumed.reusable_artifact(
        "chunking",
        "metrics",
        configuration_id="config-a",
        input_artifact_ids=["dataset-a"],
    )
    assert resumed.reusable_artifact(
        "chunking",
        "metrics",
        configuration_id="config-b",
        input_artifact_ids=["dataset-a"],
    ) is None

    with pytest.raises(ValueError, match="does not match"):
        ExperimentStore(
            tmp_path,
            "resumable",
            metadata={"dataset": "other"},
            resume=True,
        )
