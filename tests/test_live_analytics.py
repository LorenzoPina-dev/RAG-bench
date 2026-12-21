from ragbench.experiments.live_analytics import (
    _phase_primary,
    build_live_analytics,
    chunking_figures,
    chunking_table_rows,
    lineage_figure,
    phase_primary_figure,
    phase_progress_figure,
)
from ragbench.experiments.lineage import record_configuration_node
from ragbench.experiments.multiphase import _copy_completed_prefix
from ragbench.storage.manager import ExperimentStore


def _add_chunking_node(store, configuration_id, *, eligible, strategy, metrics):
    configuration = {"chunk_size": metrics["chunk_size"], "chunk_overlap": 0}
    input_ids = ["dataset-artifact"]
    summary = {
        "configuration_id": configuration_id,
        "strategy": strategy,
        "eligible": eligible,
        "tasks": 1,
        "total_chunks": 24 if eligible else 17,
        "mean_chunks_per_task": 24 if eligible else 17,
        "mean_gold_span_coverage": 0.9,
        "mean_gold_span_integrity_single_chunk": metrics["primary"],
        "chunking_elapsed_s": metrics["runtime"],
    }
    eligibility = {
        "configuration_id": configuration_id,
        "eligible": eligible,
        "minimum_chunks_per_question": 24 if eligible else 17,
        "required_minimum": 20,
        "under_minimum_task_count": 0 if eligible else 1,
        "under_minimum_tasks": [] if eligible else [{
            "task_id": "task-1",
            "question_index": 0,
            "n_chunks": 17,
            "required_minimum": 20,
        }],
        "reason": None if eligible else "minimum_chunks_per_question_not_met",
    }
    task_record = {
        "experiment_id": store.experiment_id,
        "example_id": "task-1",
        "phase": "chunking",
        "strategy": strategy,
        "configuration_id": configuration_id,
        "configuration": configuration,
        "execution_time": metrics["runtime"],
        "status": "completed" if eligible else "skipped",
        "metrics": {
            "chunking": {
                "gold": {
                    "gold_span_integrity_single_chunk": metrics["primary"],
                    "gold_span_coverage": 0.9,
                    "gold_span_integrity": 0.95,
                    "gold_sentence_fragmentation_rate": 0.2,
                    "gold_boundary_break_rate": 0.1,
                    "gold_duplicate_rate": 0.05,
                },
                "dimensional": {"average_chunk_length": 64.0},
                "overlap_redundancy": {"token_duplication_rate": 0.08},
            },
            "by_annotator": {
                "GPT": {"gold": {
                    "gold_sentence_fragmentation_rate": 0.2,
                    "gold_boundary_break_rate": 0.1,
                    "gold_span_coverage": 0.9,
                    "gold_span_integrity_single_chunk": metrics["primary"],
                    "gold_span_integrity": 0.95,
                    "gold_duplicate_rate": 0.04,
                }},
                "Claude": {"gold": {
                    "gold_sentence_fragmentation_rate": 0.4,
                    "gold_boundary_break_rate": 0.2,
                    "gold_span_coverage": 0.8,
                    "gold_span_integrity_single_chunk": 0.7,
                    "gold_span_integrity": 0.9,
                    "gold_duplicate_rate": 0.06,
                }},
            },
            "n_chunks": summary["total_chunks"],
        },
    }
    eligibility_id = store.write_parquet(
        "chunking", f"eligibility_{configuration_id}", [eligibility],
        configuration_id=configuration_id, input_artifact_ids=input_ids,
    )
    chunks_id = store.write_parquet(
        "chunking", f"chunks_{configuration_id}", [],
        configuration_id=configuration_id, input_artifact_ids=input_ids,
    )
    summary_id = store.write_parquet(
        "chunking", f"summary_{configuration_id}", [summary],
        configuration_id=configuration_id, input_artifact_ids=input_ids,
    )
    metrics_id = store.write_parquet(
        "chunking", f"metrics_{configuration_id}", [task_record],
        configuration_id=configuration_id, input_artifact_ids=input_ids,
    )
    record_configuration_node(
        store,
        phase="chunking",
        configuration_id=configuration_id,
        configuration=configuration,
        input_artifact_ids=input_ids,
        output_artifact_ids=[eligibility_id, chunks_id, summary_id, metrics_id],
        metrics_artifact_id=metrics_id,
        status="completed" if eligible else "skipped",
        skip_reason=(
            None if eligible else
            "minimum_chunks_per_question_not_met: observed minimum 17, required 20"
        ),
    )


def _add_embedding_branch(root, configuration_id, *, invalid_rate):
    branch_id = f"{root.experiment_id}__chunking__{configuration_id}"
    branch = _copy_completed_prefix(
        root,
        branch_id,
        str(root.root.parent),
        branch_metadata={
            "parent_experiment_id": root.experiment_id,
            "branch_from_phase": "chunking",
            "branch_configuration_id": configuration_id,
        },
        resume=False,
    )
    chunk_stage = root.metadata["stages"][f"chunking/chunks_{configuration_id}"]
    chunk_artifact_id = str(chunk_stage["artifact_id"])
    embedding_configuration_id = "embedding-bge-small"
    embedding_configuration = {
        "model": "BAAI/bge-small-en-v1.5",
        "batch_size": 64,
    }
    metrics = [{
        "configuration_id": embedding_configuration_id,
        "example_id": "task-1",
        "phase": "embedding",
        "strategy": "embedding",
        "status": "completed",
        "execution_time": 0.0,
        "metrics": {
            "embedding": {
                "invalid_vector_rate": invalid_rate,
                "embedding_dimension": 384,
                "valid_embedding_coverage_rate": 1.0 - invalid_rate,
                "n_valid_vectors": 24,
                "n_invalid_vectors": 0,
                "n_vectors": 24,
                "zero_vector_rate": 0.0,
                "n_zero_vectors": 0,
            }
        },
    }]
    metrics_id = branch.write_parquet(
        "embedding",
        "metrics",
        metrics,
        configuration_id=embedding_configuration_id,
        input_artifact_ids=[chunk_artifact_id],
    )
    summary_id = branch.write_parquet(
        "embedding",
        "configuration_summary",
        [{
            "configuration_id": embedding_configuration_id,
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "chunks": 24,
            "unique_texts": 24,
            "computed_unique_texts": 0,
            "cache_hits": 24,
            "document_embedding_cache_hits": 1,
            "query_embedding_cache_hits": 1,
            "query_embeddings": 1,
            "batch_count": 0,
            "resource_measurement_status": "no_embedding_batches_executed_cache_only",
        }],
        configuration_id=embedding_configuration_id,
        input_artifact_ids=[chunk_artifact_id],
    )
    record_configuration_node(
        branch,
        phase="embedding",
        configuration_id=embedding_configuration_id,
        configuration=embedding_configuration,
        strategy="embedding",
        input_artifact_ids=[chunk_artifact_id],
        output_artifact_ids=[metrics_id, summary_id],
        metrics_artifact_id=metrics_id,
        status="completed",
    )
    branch.finish()
    root.metadata["branch_experiments"] = list(
        dict.fromkeys([
            *(root.metadata.get("branch_experiments") or []),
            branch_id,
        ])
    )
    root._save_metadata()
    return branch_id


def test_live_analytics_explains_skipped_chunking_and_keeps_gold_variants_separate(tmp_path):
    store = ExperimentStore(tmp_path, "live-chunking")
    _add_chunking_node(
        store, "fixed-64", eligible=True, strategy="fixed",
        metrics={"chunk_size": 64, "primary": 0.85, "runtime": 1.2},
    )
    _add_chunking_node(
        store, "fixed-256", eligible=False, strategy="fixed",
        metrics={"chunk_size": 256, "primary": 0.6, "runtime": 0.4},
    )

    analytics = build_live_analytics(
        tmp_path, store.experiment_id, [(store.root, store.metadata)]
    )
    rows = analytics["chunking"]

    assert [row["configuration_id"] for row in rows] == ["fixed-64", "fixed-256"]
    skipped = next(row for row in rows if row["configuration_id"] == "fixed-256")
    assert skipped["status"] == "skipped"
    assert skipped["eligible"] is False
    assert "observed minimum 17, required 20" in skipped["skip_reason"]
    assert skipped["minimum_chunks_per_question"] == 17
    assert skipped["under_minimum_task_count"] == 1
    assert skipped["primary_metric"] is None
    assert skipped["primary_metric_by_annotator"]["GPT"]["value"] == 0.6
    assert skipped["primary_metric_by_annotator"]["Claude"]["value"] == 0.7
    assert skipped["metrics_summary"]["gold_span_integrity_single_chunk__annotator__GPT"]["count"] == 1
    assert skipped["metrics_summary"]["gold_span_integrity_single_chunk__annotator__Claude"]["count"] == 1
    assert skipped["annotator_metrics"]["GPT"]["gold_sentence_fragmentation_rate"] == 0.2
    assert skipped["annotator_metrics"]["Claude"]["gold_sentence_fragmentation_rate"] == 0.4

    table = chunking_table_rows(rows)
    skipped_table_row = next(row for row in table if row["idonea"] is False)
    assert skipped_table_row["motivo"]


def test_live_dashboard_figures_include_rank_fragmentation_runtime_and_lineage(tmp_path):
    store = ExperimentStore(tmp_path, "live-figures")
    _add_chunking_node(
        store, "fixed-64", eligible=True, strategy="fixed",
        metrics={"chunk_size": 64, "primary": 0.85, "runtime": 1.2},
    )
    _add_chunking_node(
        store, "fixed-256", eligible=False, strategy="fixed",
        metrics={"chunk_size": 256, "primary": 0.6, "runtime": 0.4},
    )
    analytics = build_live_analytics(
        tmp_path, store.experiment_id, [(store.root, store.metadata)]
    )

    figures = chunking_figures(analytics["chunking"])
    assert len(figures["rank"].data) == 2
    assert len(figures["fragmentation"].data) == 2
    assert len(figures["runtime"].data) == 1
    assert len(figures["preservation"].data) >= 2
    assert len(figures["redundancy"].data) >= 1

    snapshot_nodes = list(store.metadata["lineage_nodes"].values())
    dag = lineage_figure(snapshot_nodes)
    assert any(trace.name == "skipped" for trace in dag.data)
    progress = phase_progress_figure([{
        "phase": "chunking", "branch": "root", "percent": 50,
        "completed": 1, "total": 2, "status": "running",
    }])
    assert len(progress.data) == 1


def test_phase_primary_chart_uses_boolean_query_success_as_zero_one():
    label, direction, value = _phase_primary(
        "query_processing",
        {"query_processing_metrics": {"transform_success": True}},
    )
    assert label == "Transform success rate"
    assert direction == "max"
    assert value == 1.0

    figure = phase_primary_figure([
        {
            "phase": "query_processing",
            "label": "rewriting · num_rewrites=2",
            "status": "completed",
            "primary_metric": value,
            "primary_metric_label": label,
            "primary_metric_direction": direction,
        }
    ], "query_processing")
    assert len(figure.data) == 1
    assert list(figure.data[0].y) == [1.0]



def test_phase_metric_summary_exposes_per_task_distribution_and_coverage():
    import pytest
    from ragbench.experiments.live_analytics import _phase_metric_summary

    records = [
        {
            "example_id": "question-1",
            "metrics": {
                "query_processing_metrics": {
                    "transform_success": 1.0,
                    "query_expansion_ratio": 2.0,
                    "transform_latency_s": 0.10,
                }
            },
        },
        {
            "example_id": "question-2",
            "metrics": {
                "query_processing_metrics": {
                    "transform_success": 0.0,
                    "query_expansion_ratio": 1.0,
                    "transform_latency_s": 0.30,
                }
            },
        },
        {
            "example_id": "question-3",
            "metrics": {
                "query_processing_metrics": {
                    "transform_success": 1.0,
                    "query_expansion_ratio": 3.0,
                    "transform_latency_s": 0.20,
                }
            },
        },
    ]

    summary = _phase_metric_summary("query_processing", records)

    success = summary["transform_success"]
    assert success["mean"] == pytest.approx(2 / 3)
    assert success["count"] == 3
    assert success["total"] == 3
    assert success["values"] == [1.0, 0.0, 1.0]
    assert success["task_ids"] == ["question-1", "question-2", "question-3"]

    latency = summary["transform_latency_s"]
    assert latency["mean"] == pytest.approx(0.20)
    assert latency["median"] == pytest.approx(0.20)
    assert latency["min"] == pytest.approx(0.10)
    assert latency["max"] == pytest.approx(0.30)
    assert latency["std"] > 0



def test_query_processing_diagnostics_recovers_legacy_transform_failures():
    from ragbench.experiments.live_analytics import _query_processing_diagnostics

    diagnostics = _query_processing_diagnostics([
        {
            "strategy": "rewriting",
            "example_id": "legacy-failed-task",
            "status": "completed",
            "metrics": {
                "query_processing": {
                    "transform_success": 0.0,
                    "transform_error": "ValueError: LLM returned no query rewrites.",
                }
            },
        },
        {
            "strategy": "none",
            "example_id": "legacy-baseline-task",
            "status": "completed",
            "metrics": {
                "query_processing": {"transform_success": 1.0}
            },
        },
    ])

    assert diagnostics["transform_attempts"] == 1
    assert diagnostics["successful_transforms"] == 0
    assert diagnostics["failed_transforms"] == 1
    assert diagnostics["fallback_tasks"] == 1
    assert diagnostics["passthrough_tasks"] == 1
    assert "legacy-failed-task" in diagnostics["error_summary"]



def test_live_analytics_recovers_metrics_from_configuration_output_artifact(tmp_path):
    store = ExperimentStore(tmp_path, "metric-recovery")
    configuration_id = "retrieval-top-k-5"
    task_record = {
        "experiment_id": store.experiment_id,
        "example_id": "question-1",
        "phase": "retrieval",
        "strategy": "dense",
        "configuration_id": configuration_id,
        "configuration": {"top_k": 5},
        "execution_time": 1.25,
        "status": "completed",
        "metrics": {
            "retrieval": {
                "sentence_strict": {
                    "evaluable": True,
                    "metrics": {"ndcg": 0.75},
                }
            }
        },
    }
    metrics_artifact_id = store.write_parquet(
        "retrieval",
        f"metrics_{configuration_id}",
        [task_record],
        configuration_id=configuration_id,
        input_artifact_ids=["chunk-artifact"],
    )
    record_configuration_node(
        store,
        phase="retrieval",
        configuration_id=configuration_id,
        configuration={"top_k": 5},
        input_artifact_ids=["chunk-artifact"],
        output_artifact_ids=[metrics_artifact_id],
        metrics_artifact_id="sha256:missing-or-stale-metrics-reference",
        status="completed",
    )

    analytics = build_live_analytics(
        tmp_path, store.experiment_id, [(store.root, store.metadata)]
    )
    row = next(
        item for item in analytics["phases"]
        if item["configuration_id"] == configuration_id
    )

    assert row["status"] == "completed"
    assert row["task_count"] == 1
    assert row["primary_metric"] == 0.75
    assert row["execution_time_mean_s"] == 1.25
    assert row["metrics_artifact"] == f"retrieval/metrics_{configuration_id}"
    assert "recuperate" in row["metrics_diagnostic"]


def test_live_analytics_ignores_sibling_nodes_before_deduplicating_lineage(tmp_path):
    owner = ExperimentStore(tmp_path, "retrieval-owner")
    configuration_id = "retrieval-top-k-5"
    task_record = {
        "experiment_id": owner.experiment_id,
        "example_id": "question-1",
        "phase": "retrieval",
        "strategy": "dense",
        "configuration_id": configuration_id,
        "configuration": {"top_k": 5},
        "execution_time": 1.25,
        "status": "completed",
        "metrics": {
            "retrieval": {
                "sentence_strict": {
                    "evaluable": True,
                    "metrics": {"ndcg": 0.75},
                }
            }
        },
    }
    metrics_artifact_id = owner.write_parquet(
        "retrieval",
        f"metrics_{configuration_id}",
        [task_record],
        configuration_id=configuration_id,
        input_artifact_ids=["chunk-artifact"],
    )
    record_configuration_node(
        owner,
        phase="retrieval",
        configuration_id=configuration_id,
        configuration={"top_k": 5},
        input_artifact_ids=["chunk-artifact"],
        output_artifact_ids=[metrics_artifact_id],
        metrics_artifact_id=metrics_artifact_id,
        status="completed",
    )

    # Reproduce an old sibling manifest containing a copied node that it does
    # not own and for which it has no local metric stage.
    sibling = ExperimentStore(
        tmp_path,
        "retrieval-sibling",
        metadata={"lineage_nodes": dict(owner.metadata["lineage_nodes"])},
    )
    analytics = build_live_analytics(
        tmp_path,
        owner.experiment_id,
        [(sibling.root, sibling.metadata), (owner.root, owner.metadata)],
    )
    row = next(
        item for item in analytics["phases"]
        if item["configuration_id"] == configuration_id
    )

    assert row["experiment_id"] == owner.experiment_id
    assert row["task_count"] == 1
    assert row["primary_metric"] == 0.75


def test_embedding_analytics_groups_metrics_by_upstream_chunker_and_reports_gaps(tmp_path):
    from ragbench.experiments.runtime import _stores

    root = ExperimentStore(tmp_path, "embedding-chunker-breakdown")
    _add_chunking_node(
        root, "fixed-64", eligible=True, strategy="fixed",
        metrics={"chunk_size": 64, "primary": 0.85, "runtime": 1.2},
    )
    _add_chunking_node(
        root, "recursive-128", eligible=True, strategy="recursive",
        metrics={"chunk_size": 128, "primary": 0.82, "runtime": 1.4},
    )
    _add_chunking_node(
        root, "sentence-2", eligible=True, strategy="sentence",
        metrics={"chunk_size": 2, "primary": 0.78, "runtime": 1.1},
    )
    _add_embedding_branch(root, "fixed-64", invalid_rate=0.0)
    _add_embedding_branch(root, "recursive-128", invalid_rate=0.01)

    analytics = build_live_analytics(
        tmp_path,
        root.experiment_id,
        _stores(tmp_path, root.experiment_id),
    )
    rows = [
        row for row in analytics["phases"]
        if row["phase"] == "embedding"
    ]
    coverage = analytics["embedding_chunker_coverage"]

    assert len(rows) == 2
    assert {
        row["upstream_chunker_strategy"] for row in rows
    } == {"fixed", "recursive"}
    assert {
        row["upstream_chunker_configuration_id"] for row in rows
    } == {"fixed-64", "recursive-128"}
    assert all(row["primary_metric"] is not None for row in rows)
    assert all("Cache-only" in row["metrics_diagnostic"] for row in rows)
    assert all(row["embedding_unique_texts"] == 24 for row in rows)
    assert coverage["expected"] == 3
    assert coverage["embedded"] == 2
    assert [item["configuration_id"] for item in coverage["missing"]] == ["sentence-2"]
    assert coverage["missing"][0]["embedding_status"] == "not_created"


def test_live_analytics_explains_completed_node_without_metric_artifacts(tmp_path):
    store = ExperimentStore(tmp_path, "metric-artifact-missing")
    configuration_id = "retrieval-top-k-10"
    record_configuration_node(
        store,
        phase="retrieval",
        configuration_id=configuration_id,
        configuration={"top_k": 10},
        input_artifact_ids=["chunk-artifact"],
        output_artifact_ids=[],
        metrics_artifact_id=None,
        status="completed",
    )

    analytics = build_live_analytics(
        tmp_path, store.experiment_id, [(store.root, store.metadata)]
    )
    row = next(
        item for item in analytics["phases"]
        if item["configuration_id"] == configuration_id
    )

    assert row["status"] == "completed"
    assert row["task_count"] == 0
    assert row["primary_metric"] is None
    assert "Nessun artifact metrico" in row["metrics_diagnostic"]


def test_phase_chart_labels_show_technique_pipeline_without_parameters():
    from ragbench.experiments.live_analytics import _phase_chart_label

    nodes = {
        "chunk": {
            "node_id": "chunk", "phase": "chunking", "strategy": "fixed",
            "configuration": {"chunk_size": 64, "chunk_overlap": 13},
            "parent_node_ids": [],
        },
        "query": {
            "node_id": "query", "phase": "query_processing", "strategy": "rewriting",
            "configuration": {"num_rewrites": 2}, "parent_node_ids": [],
        },
        "retrieval": {
            "node_id": "retrieval", "phase": "retrieval", "strategy": "dense",
            "configuration": {"top_k": 10},
            "parent_node_ids": ["chunk", "query"],
        },
        "reranking": {
            "node_id": "reranking", "phase": "reranking", "strategy": "cross_encoder",
            "configuration": {"candidate_k": 20},
            "parent_node_ids": ["retrieval"],
        },
        "generation": {
            "node_id": "generation", "phase": "prompting", "strategy": "zero_shot",
            "configuration": {"template": "basic"},
            "parent_node_ids": ["reranking"],
        },
    }

    assert _phase_chart_label(nodes["chunk"], nodes) == "fixed"
    assert _phase_chart_label(nodes["query"], nodes) == "rewrite"
    assert _phase_chart_label(nodes["retrieval"], nodes) == "fixed-rewrite-dense"
    assert _phase_chart_label(nodes["reranking"], nodes) == (
        "fixed-rewrite-dense-cross-encoder"
    )
    assert _phase_chart_label(nodes["generation"], nodes) == (
        "fixed-rewrite-dense-cross-encoder-zero-shot"
    )
