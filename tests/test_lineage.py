from ragbench.experiments.lineage import record_configuration_node
from ragbench.storage.manager import ExperimentStore


def test_lineage_node_contract_and_parent_relationships(tmp_path):
    store = ExperimentStore(tmp_path, "dag-test")

    chunk = record_configuration_node(
        store,
        phase="chunking",
        configuration_id="chunk-a",
        configuration={"strategy": "recursive", "chunk_size": 256},
        input_artifact_ids=["dataset-input"],
        output_artifact_ids=["chunk-artifact"],
        metrics_artifact_id="chunk-metrics",
    )
    store.metadata["upstream_configuration_ids"] = {"chunking": "chunk-a"}
    store._save_metadata()

    embedding = record_configuration_node(
        store,
        phase="embedding",
        configuration_id="embedding-fixed",
        configuration={"model": "one-local-model"},
        input_artifact_ids=["chunk-artifact"],
        output_artifact_ids=["embedding-artifact"],
        metrics_artifact_id="embedding-metrics",
    )
    store.metadata["upstream_configuration_ids"] = {
        "chunking": "chunk-a",
        "embedding": "embedding-fixed",
    }
    store._save_metadata()

    retrieval = record_configuration_node(
        store,
        phase="retrieval",
        configuration_id="dense-top20",
        configuration={"strategy": "dense", "top_k": 20},
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
        output_artifact_ids=["retrieval-artifact"],
        metrics_artifact_id="retrieval-metrics",
    )

    assert set(retrieval["parent_node_ids"]) == {
        chunk["node_id"],
        embedding["node_id"],
    }
    assert set(retrieval) >= {
        "node_id", "phase", "configuration_id", "parent_node_ids",
        "input_artifact_ids", "output_artifact_ids", "metrics_artifact_id",
        "status", "config_hash", "timestamps",
    }
    assert retrieval["status"] == "completed"
    assert chunk["strategy"] == "recursive"
    assert embedding["strategy"] == ""
    assert retrieval["strategy"] == "dense"
    assert retrieval["timestamps"]["started_at"]
    assert retrieval["timestamps"]["completed_at"]
    assert store.metadata["lineage_nodes"][retrieval["node_id"]] == retrieval



def test_single_model_embedding_nodes_reference_aggregate_vector_artifact(tmp_path):
    from ragbench.experiments.lineage import record_phase_configuration_nodes

    store = ExperimentStore(tmp_path, "embedding-dag")
    configuration_id = "embedding-fixed"
    row = {
        "configuration_id": configuration_id,
        "configuration": {"model": "one-local-model"},
    }
    vectors = [
        {"configuration_id": configuration_id, "chunk_id": "chunk-1", "vector": [0.1, 0.2]}
    ]
    summaries = [{"configuration_id": configuration_id, "vector_count": 1}]
    metrics = [{"configuration_id": configuration_id, "metrics": {"invalid_vector_rate": 0.0}}]
    vectors_id = store.write_parquet(
        "embedding", "vectors", vectors,
        configuration_id="single-config-grid", input_artifact_ids=["chunk-input"],
    )
    store.write_parquet(
        "embedding", "configuration_summary", summaries,
        configuration_id="single-config-grid", input_artifact_ids=["chunk-input"],
    )
    metrics_id = store.write_parquet(
        "embedding", "metrics", metrics,
        configuration_id="single-config-grid", input_artifact_ids=["chunk-input"],
    )

    nodes = record_phase_configuration_nodes(
        store,
        phase="embedding",
        rows=[row],
        input_artifact_ids=["chunk-input"],
        artifact_records={"vectors": vectors, "configuration_summary": summaries},
        metrics_records=metrics,
    )

    assert len(nodes) == 1
    assert vectors_id in nodes[0]["output_artifact_ids"]
    assert metrics_id in nodes[0]["output_artifact_ids"]
    assert "embedding/vectors_embedding-fixed" not in store.metadata["stages"]
    assert "embedding/metrics_embedding-fixed" not in store.metadata["stages"]



def test_copy_completed_prefix_keeps_lineage_nodes_isolated_between_siblings(tmp_path):
    from ragbench.experiments.lineage import record_configuration_node
    from ragbench.experiments.multiphase import _copy_completed_prefix

    source = ExperimentStore(tmp_path, "branch-parent")
    record_configuration_node(
        source,
        phase="chunking",
        configuration_id="chunk-a",
        configuration={"strategy": "fixed", "chunk_size": 64},
        input_artifact_ids=["dataset-input"],
        status="completed",
    )

    child_a = _copy_completed_prefix(
        source,
        "branch-a",
        str(tmp_path),
        branch_metadata={
            "parent_experiment_id": source.experiment_id,
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
        },
        resume=False,
    )
    child_b = _copy_completed_prefix(
        source,
        "branch-b",
        str(tmp_path),
        branch_metadata={
            "parent_experiment_id": source.experiment_id,
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
        },
        resume=False,
    )

    sibling_node = record_configuration_node(
        child_a,
        phase="retrieval",
        configuration_id="retrieval-a",
        configuration={"strategy": "dense", "top_k": 5},
        input_artifact_ids=["chunk-artifact"],
        status="completed",
    )

    assert sibling_node["node_id"] in child_a.metadata["lineage_nodes"]
    assert sibling_node["node_id"] not in child_b.metadata["lineage_nodes"]
    assert sibling_node["node_id"] not in source.metadata["lineage_nodes"]



def test_grid_search_lineage_keeps_executable_below_threshold_chunker_completed(tmp_path):
    from ragbench.experiments.lineage import record_phase_configuration_nodes

    store = ExperimentStore(tmp_path, "grid-chunker-lineage")
    row = {
        "configuration_id": "chunk-small",
        "strategy": "fixed",
        "configuration": {"chunk_size": 64, "chunk_overlap": 12},
    }
    eligibility = [{
        "configuration_id": "chunk-small",
        "eligible": False,
        "execution_eligible": True,
        "minimum_chunks_per_question": 8,
        "required_minimum": 20,
        "reason": "minimum_chunks_per_question_not_met",
    }]
    chunks = [{
        "configuration_id": "chunk-small",
        "chunk_id": "chunk-1",
        "task_id": "task-1",
        "text": "source chunk",
    }]
    metrics = [{
        "configuration_id": "chunk-small",
        "example_id": "task-1",
        "status": "completed",
        "metrics": {
            "chunking_eligibility": {
                "eligible": False,
                "execution_eligible": True,
                "included_below_threshold_for_grid_search": True,
            }
        },
    }]

    nodes = record_phase_configuration_nodes(
        store,
        phase="chunking",
        rows=[row],
        input_artifact_ids=["dataset-input"],
        artifact_records={"eligibility": eligibility, "chunks": chunks},
        metrics_records=metrics,
    )

    assert nodes[0]["status"] == "completed"
    assert nodes[0].get("skip_reason") is None


def test_non_grid_lineage_still_skips_below_threshold_chunker(tmp_path):
    from ragbench.experiments.lineage import record_phase_configuration_nodes

    store = ExperimentStore(tmp_path, "ordinary-chunker-lineage")
    row = {
        "configuration_id": "chunk-small",
        "strategy": "fixed",
        "configuration": {"chunk_size": 64, "chunk_overlap": 12},
    }
    eligibility = [{
        "configuration_id": "chunk-small",
        "eligible": False,
        "execution_eligible": True,
        "minimum_chunks_per_question": 8,
        "required_minimum": 20,
        "reason": "minimum_chunks_per_question_not_met",
    }]
    metrics = [{
        "configuration_id": "chunk-small",
        "example_id": "task-1",
        "status": "skipped",
        "metrics": {
            "chunking_eligibility": {
                "eligible": False,
                "execution_eligible": True,
                "included_below_threshold_for_grid_search": False,
            }
        },
    }]

    nodes = record_phase_configuration_nodes(
        store,
        phase="chunking",
        rows=[row],
        input_artifact_ids=["dataset-input"],
        artifact_records={"eligibility": eligibility},
        metrics_records=metrics,
    )

    assert nodes[0]["status"] == "skipped"
    assert "minimum observed=8, required=20" in nodes[0]["skip_reason"]
