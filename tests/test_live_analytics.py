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
