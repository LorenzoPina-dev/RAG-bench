from ragbench.core.configuration import generate_phase_configs, load_benchmark_config
from ragbench.experiments.multiphase import (
    _branch_id,
    _build_configuration_plan,
    _copy_completed_prefix,
    _select_explicit_single_configuration,
)
from ragbench.storage.manager import ExperimentStore


def test_branch_copy_preserves_artifact_ids_and_does_not_copy_sibling_links(tmp_path):
    source = ExperimentStore(
        tmp_path, "parent", metadata={"subset": "techqa", "split": "validation"}
    )
    artifact_id = source.write_parquet(
        "chunking",
        "chunks",
        [{"configuration_id": "chunk-a", "text": "source chunk"}],
        configuration_id="chunking-grid",
        input_artifact_ids=["dataset-input"],
    )
    source.write_summary("chunking", {"phase": "chunking", "status": "completed"})
    source.metadata["branch_experiments"] = ["old-sibling"]
    source._save_metadata()

    child = _copy_completed_prefix(
        source,
        "child",
        str(tmp_path),
        branch_metadata={
            "parent_experiment_id": "parent",
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
        },
        resume=False,
    )

    assert child.metadata["stages"]["chunking/chunks"]["artifact_id"] == artifact_id
    assert child.read_parquet("chunking", "chunks") == [
        {"configuration_id": "chunk-a", "text": "source chunk"}
    ]
    assert child.metadata["stages"]["chunking/chunks"]["read_only_reference"] is True
    assert child.metadata["stages"]["chunking/chunks"]["artifact_ref"]["experiment_id"] == "parent"
    assert not child.artifact_path("chunking", "chunks").exists()
    assert child.metadata["parent_experiment_id"] == "parent"
    assert child.metadata["branch_configuration_id"] == "chunk-a"
    assert "branch_experiments" not in child.metadata


def test_branch_id_is_stable_and_separates_upstream_configurations():
    first = _branch_id("experiment", "chunking", "config-a")
    assert first == _branch_id("experiment", "chunking", "config-a")
    assert first != _branch_id("experiment", "chunking", "config-b")


def test_explicit_single_chunking_baseline_does_not_require_ranking_metrics(tmp_path):
    store = ExperimentStore(tmp_path, "baseline-single-chunker")
    store.write_parquet("chunking", "eligibility", [{
        "configuration_id": "recursive-128",
        "eligible": True,
        "minimum_chunks_per_question": 22,
        "required_minimum": 20,
        "under_minimum_task_count": 0,
    }])
    store.write_parquet("chunking", "metrics", [{
        "configuration_id": "recursive-128",
        "example_id": "task-1",
        "strategy": "recursive",
        "status": "completed",
        "metrics": {},  # A fixed baseline need not win a metric-based ranking.
    }])

    selected = _select_explicit_single_configuration(
        store, "chunking", {"chunking": ["recursive-128"]}
    )

    assert selected is not None
    assert selected[0]["configuration_id"] == "recursive-128"
    assert selected[0]["selection_reason"] == "single_explicit_configuration"
    assert selected[0]["common_task_ids"] == ["task-1"]


def test_explicit_single_chunking_baseline_still_enforces_minimum_chunks(tmp_path):
    store = ExperimentStore(tmp_path, "baseline-ineligible-chunker")
    store.write_parquet("chunking", "eligibility", [{
        "configuration_id": "recursive-128",
        "eligible": False,
        "minimum_chunks_per_question": 8,
        "required_minimum": 20,
        "under_minimum_task_count": 3,
    }])

    import pytest

    with pytest.raises(ValueError, match="minimo osservato 8 chunk per task, requisito 20"):
        _select_explicit_single_configuration(
            store, "chunking", {"chunking": ["recursive-128"]}
        )


def test_dashboard_phase_dependencies_are_validated():
    import pytest
    from ragbench.experiments.runtime import validate_phase_dependencies

    assert validate_phase_dependencies(["chunking", "retrieval"]) == (
        "chunking", "retrieval"
    )
    assert validate_phase_dependencies(["chunking", "embedding", "retrieval"]) == (
        "chunking", "embedding", "retrieval"
    )
    with pytest.raises(ValueError, match="embedding richiede chunking"):
        validate_phase_dependencies(["embedding"])
    with pytest.raises(ValueError, match="reranking richiede"):
        validate_phase_dependencies(["chunking", "reranking"])


def test_dashboard_progress_reads_incremental_chunk_artifacts(tmp_path):
    import json
    from ragbench.experiments.runtime import progress_snapshot

    experiment_id = "experiment-live"
    folder = tmp_path / experiment_id
    folder.mkdir()
    metadata = {
        "experiment_id": experiment_id,
        "status": "running",
        "phase_progress": {
            "chunking": {
                "status": "running", "total_configurations": 3,
                "completed_configurations": 1,
                "completed_configuration_ids": ["chunk-a"],
            }
        },
        "stages": {
            "chunking/chunks_chunk-a": {"status": "completed"},
            "chunking/metrics_chunk-a": {"status": "completed"},
            "chunking/chunks_chunk-b": {"status": "completed"},
        },
    }
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    snapshot = progress_snapshot(tmp_path, experiment_id)
    row = next(item for item in snapshot["rows"] if item["phase"] == "chunking")
    assert row["completed"] == 2
    assert row["total"] == 3
    assert row["percent"] == 66.7



def test_dashboard_deduplicates_inherited_lineage_and_finds_nested_branches(tmp_path):
    import json
    from ragbench.experiments.runtime import progress_snapshot

    root_id = "dag-root"
    child_id = f"{root_id}__chunking-a"
    grandchild_id = f"{child_id}__query-b"
    root_node = {
        "node_id": "chunking:chunk-a:root",
        "phase": "chunking",
        "configuration_id": "chunk-a",
        "parent_node_ids": [],
        "status": "completed",
    }
    child_node = {
        "node_id": "query_processing:query-b:child",
        "phase": "query_processing",
        "configuration_id": "query-b",
        "parent_node_ids": [root_node["node_id"]],
        "status": "completed",
    }
    grandchild_node = {
        "node_id": "retrieval:retrieval-c:grandchild",
        "phase": "retrieval",
        "configuration_id": "retrieval-c",
        "parent_node_ids": [root_node["node_id"], child_node["node_id"]],
        "status": "completed",
    }

    def write_store(experiment_id, metadata):
        folder = tmp_path / experiment_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "metadata.json").write_text(
            json.dumps({"experiment_id": experiment_id, **metadata}),
            encoding="utf-8",
        )

    write_store(root_id, {
        "branch_experiments": [child_id],
        "lineage_nodes": {root_node["node_id"]: root_node},
    })
    write_store(child_id, {
        "parent_experiment_id": root_id,
        "lineage_nodes": {
            root_node["node_id"]: root_node,
            child_node["node_id"]: child_node,
        },
    })
    write_store(grandchild_id, {
        "parent_experiment_id": child_id,
        "lineage_nodes": {
            root_node["node_id"]: root_node,
            child_node["node_id"]: child_node,
            grandchild_node["node_id"]: grandchild_node,
        },
    })

    snapshot = progress_snapshot(tmp_path, root_id)
    node_ids = [node["node_id"] for node in snapshot["nodes"]]
    assert set(node_ids) == {
        root_node["node_id"],
        child_node["node_id"],
        grandchild_node["node_id"],
    }
    assert len(node_ids) == len(set(node_ids))
    assert snapshot["stores"] == 3



def test_confirmation_run_catalog_aggregates_branch_artifacts_once(tmp_path):
    from ragbench.experiments.runtime import confirmation_run_rows

    root = ExperimentStore(
        tmp_path,
        "test-root",
        metadata={
            "split_role": "confirmation",
            "split": "test",
            "subset": "techqa",
            "validation_experiment_id": "validation-root",
            "validation_selection_id": "selection-frozen",
            "branch_experiments": ["test-root__chunk-a"],
        },
    )
    root.write_parquet(
        "chunking",
        "metrics",
        [{"configuration_id": "chunk-a", "status": "completed"}],
        configuration_id="chunking-root",
    )
    root.finish()

    branch = ExperimentStore(
        tmp_path,
        "test-root__chunk-a",
        metadata={
            "split_role": "confirmation",
            "split": "test",
            "subset": "techqa",
            "parent_experiment_id": "test-root",
            "branch_from_phase": "chunking",
            "branch_configuration_id": "chunk-a",
            "validation_experiment_id": "validation-root",
            "validation_selection_id": "selection-frozen",
        },
    )
    branch.write_parquet(
        "retrieval",
        "metrics",
        [{"configuration_id": "retrieval-dense", "status": "completed"}],
        configuration_id="retrieval-root",
    )
    branch.finish()

    rows = confirmation_run_rows(tmp_path)

    assert len(rows) == 1
    assert rows[0]["experiment_id"] == "test-root"
    assert rows[0]["validation_experiment_id"] == "validation-root"
    assert rows[0]["selection_id"] == "selection-frozen"
    assert rows[0]["branch_count"] == 1
    assert rows[0]["completed_phase_count"] == 2
    assert set(rows[0]["phases_completed"].split(", ")) == {"chunking", "retrieval"}
    assert rows[0]["artifact_count"] == 2



def test_validation_freezes_per_strategy_winners_and_confirmation_uses_frozen_ids(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import ragbench.api as api
    import ragbench.experiments.multiphase as multiphase
    from ragbench.core.configuration import (
        BenchmarkConfig,
        ExperimentSettings,
    )
    from ragbench.experiments.phase_engines import _query_processing_input_id

    settings = ExperimentSettings(
        name="integration",
        output_dir=str(tmp_path),
        seed=7,
        mode="staged",
        dataset_id="ragbench",
        revision="rev-1",
        subsets=("techqa",),
        split_roles={
            "exploration": "train",
            "comparison": "validation",
            "confirmation": "test",
        },
        minimum_chunks_per_question=1,
        expected_sentence_gold_counts={},
        embedding_model="embedding-model",
        llm="llm-model",
    )
    benchmark = BenchmarkConfig(
        settings=settings,
        grids={
            "chunking": {},
            "embedding": {},
            "query_processing": {
                "rewriting": {"num_rewrites": [1, 2]},
                "hyde": {"hypothetical_document_count": [1]},
            },
            "retrieval": {"sparse": {"top_k": [1, 3], "algorithm": ["BM25"]}},
            "reranking": {},
            "prompting": {},
        },
        config_dir=tmp_path,
        default_phases=("query_processing", "retrieval"),
    )
    samples = [
        SimpleNamespace(
            task_id="task-1", sample_id="task-1", question="What is the answer?"
        )
    ]
    monkeypatch.setattr(multiphase, "load_benchmark_config", lambda config_dir=None: benchmark)
    monkeypatch.setattr(api, "load_samples", lambda *args, **kwargs: list(samples))

    qp_rows = {
        row["configuration_id"]: row
        for row in generate_phase_configs(benchmark, "query_processing")
    }
    retrieval_rows = {
        row["configuration_id"]: row
        for row in generate_phase_configs(benchmark, "retrieval")
    }
    rewriting_rows = sorted(
        (row for row in qp_rows.values() if row["strategy"] == "rewriting"),
        key=lambda row: row["configuration"]["num_rewrites"],
    )
    rewriting_weak = rewriting_rows[0]["configuration_id"]
    rewriting_strong = rewriting_rows[1]["configuration_id"]
    hyde_id = next(
        row["configuration_id"]
        for row in qp_rows.values()
        if row["strategy"] == "hyde"
    )
    sparse_small = next(
        row["configuration_id"]
        for row in retrieval_rows.values()
        if row["configuration"]["top_k"] == 1
    )
    sparse_large = next(
        row["configuration_id"]
        for row in retrieval_rows.values()
        if row["configuration"]["top_k"] == 3
    )
    validation_qp_scores = {
        rewriting_weak: 0.4,
        rewriting_strong: 0.9,
        hyde_id: 0.7,
    }
    # Cross-branch validation winners differ by upstream technique. The frozen
    # retrieval selection must still collapse to one best configuration per
    # technique (sparse) instead of testing both winners.
    validation_retrieval_scores = {
        rewriting_strong: {sparse_small: 0.98, sparse_large: 0.86},
        hyde_id: {sparse_small: 0.40, sparse_large: 0.99},
    }
    confirmation_qp_scores = {
        rewriting_weak: 0.99,
        rewriting_strong: 0.1,
        hyde_id: 0.8,
    }
    calls = []

    def fake_run_benchmark_phase(
        phase,
        phase_samples,
        *,
        subset="techqa",
        benchmark_config=None,
        configuration_ids=None,
        store=None,
        split=None,
        input_artifact_id=None,
        chunk_records=None,
        chunk_configuration_id=None,
        embedding_records=None,
        embedding_artifact_id=None,
        stage_inputs=None,
        stage_input_artifact_ids=(),
        upstream_configuration_id=None,
        resume=False,
        **kwargs,
    ):
        del (
            subset, input_artifact_id, chunk_records, chunk_configuration_id,
            embedding_records, embedding_artifact_id, resume, kwargs,
        )
        rows = [
            row for row in generate_phase_configs(benchmark_config, phase)
            if row.get("runnable", True)
            and (
                not configuration_ids
                or row["configuration_id"] in set(configuration_ids)
            )
        ]
        split_role = store.metadata.get("split_role")
        calls.append(
            {
                "split_role": split_role,
                "phase": phase,
                "configuration_ids": [row["configuration_id"] for row in rows],
                "upstream": upstream_configuration_id,
                "experiment_id": store.experiment_id,
            }
        )
        expected_examples = {
            str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
            for sample in phase_samples
        }
        if phase == "query_processing":
            input_id = _query_processing_input_id(
                phase_samples, benchmark_config
            )
            transformed_rows = []
            metrics = []
            for row in rows:
                config_id = row["configuration_id"]
                for sample in phase_samples:
                    example_id = str(
                        getattr(sample, "task_id", "")
                        or getattr(sample, "sample_id", "")
                    )
                    transformed_rows.append({
                        "configuration_id": config_id,
                        "example_id": example_id,
                        "original_query": sample.question,
                        "transformed_query": f"transformed-{config_id}",
                        "subquestions": None,
                    })
                    metrics.append({
                        "configuration_id": config_id,
                        "example_id": example_id,
                        "phase": "query_processing",
                        "strategy": row["strategy"],
                        "status": "completed",
                        "metrics": {"query_processing": {"transform_success": 1.0}},
                    })
            store.write_parquet(
                "query_processing", "transformed_queries", transformed_rows,
                configuration_id="qp-fingerprint", input_artifact_ids=[input_id],
            )
            artifact_id = store.write_parquet(
                "query_processing", "metrics", metrics,
                configuration_id="qp-fingerprint", input_artifact_ids=[input_id],
            )
            return {
                "experiment_id": store.experiment_id,
                "phase": phase,
                "results": [],
                "artifact_id": artifact_id,
                "directory": str(store.root),
            }

        assert phase == "retrieval"
        assert stage_inputs is not None
        assert set(stage_inputs) == {0}
        assert upstream_configuration_id in qp_rows
        scores = (
            confirmation_qp_scores
            if split_role == "confirmation"
            else validation_qp_scores
        )
        metrics = []
        for row in rows:
            config_id = row["configuration_id"]
            if split_role == "confirmation":
                score = scores[upstream_configuration_id] + (
                    0.05 if config_id == sparse_large else 0.0
                )
            else:
                score = validation_retrieval_scores.get(
                    upstream_configuration_id, {}
                ).get(config_id, scores[upstream_configuration_id])
            for sample in phase_samples:
                example_id = str(
                    getattr(sample, "task_id", "")
                    or getattr(sample, "sample_id", "")
                )
                assert example_id in expected_examples
                metrics.append({
                    "configuration_id": config_id,
                    "example_id": example_id,
                    "phase": "retrieval",
                    "strategy": row["strategy"],
                    "status": "completed",
                    "metrics": {
                        "retrieval": {
                            "sentence_strict": {"metrics": {"ndcg": score}}
                        }
                    },
                })
        artifact_id = store.write_parquet(
            "retrieval", "metrics", metrics,
            configuration_id="retrieval-fingerprint",
            input_artifact_ids=[str(value) for value in stage_input_artifact_ids],
        )
        return {
            "experiment_id": store.experiment_id,
            "phase": phase,
            "results": [],
            "artifact_id": artifact_id,
            "directory": str(store.root),
        }

    monkeypatch.setattr(
        multiphase, "run_benchmark_phase", fake_run_benchmark_phase
    )

    result = multiphase.run_validation_and_confirmation(
        subset="techqa",
        phases=["query_processing", "retrieval"],
        output_root=str(tmp_path),
        validation_experiment_id="validation-run",
        confirmation_experiment_id="confirmation-run",
        esegui_ragas=False,
    )

    selected = result["selected_configurations"]
    assert selected["query_processing"] == [rewriting_strong, hyde_id]
    assert selected["retrieval"] == [sparse_large]
    assert rewriting_weak not in selected["query_processing"]
    assert sparse_small not in selected["retrieval"]

    validation_calls = [
        call for call in calls if call["split_role"] == "comparison"
    ]
    confirmation_calls = [
        call for call in calls if call["split_role"] == "confirmation"
    ]
    assert sorted(
        call["upstream"] for call in validation_calls
        if call["phase"] == "retrieval"
    ) == sorted([rewriting_weak, rewriting_strong, hyde_id])
    assert sorted(
        call["upstream"] for call in confirmation_calls
        if call["phase"] == "retrieval"
    ) == sorted([rewriting_strong, hyde_id])
    confirmation_phase_ids = {
        call["phase"]: call["configuration_ids"]
        for call in confirmation_calls
        if call["phase"] == "query_processing"
    }
    assert sorted(confirmation_phase_ids["query_processing"]) == sorted(
        [rewriting_strong, hyde_id]
    )
    assert all(
        call["configuration_ids"] == [sparse_large]
        for call in confirmation_calls
        if call["phase"] == "retrieval"
    )

    validation_tree = result["validation"]["tree"]
    qp_selection = validation_tree["selection"]
    assert [row["configuration_id"] for row in qp_selection] == [
        rewriting_strong,
        hyde_id,
    ]
    assert all(row["primary_metric"] == "s_ndcg" for row in qp_selection)
    assert result["frozen_selection"]["selected_configurations"] == selected
    assert result["selection_id"] == result["frozen_selection"]["selection_id"]
    assert result["confirmation"]["experiment_id"] == "confirmation-run"
    confirmation_metadata = (
        tmp_path / "confirmation-run" / "metadata.json"
    ).read_text(encoding="utf-8")
    assert "validation-run" in confirmation_metadata
    assert "validation_selection_id" in confirmation_metadata


def test_collect_selected_configurations_keeps_best_per_phase_strategy():
    from ragbench.experiments.multiphase import collect_selected_configurations

    tree = {
        "phase": "retrieval",
        "final_selection": [
            {
                "configuration_id": "sparse-small",
                "strategy": "sparse",
                "direction": "max",
                "mean": 0.60,
            },
            {
                "configuration_id": "dense-small",
                "strategy": "dense",
                "direction": "max",
                "mean": 0.70,
            },
        ],
        "branches": [
            {
                "result": {
                    "phase": "retrieval",
                    "selection": [
                        {
                            "configuration_id": "sparse-large",
                            "strategy": "sparse",
                            "direction": "max",
                            "mean": 0.80,
                        },
                        {
                            "configuration_id": "dense-large",
                            "strategy": "dense",
                            "direction": "max",
                            "mean": 0.65,
                        },
                    ],
                }
            }
        ],
    }

    assert collect_selected_configurations(tree) == {
        "retrieval": ["sparse-large", "dense-small"]
    }


def test_collect_selected_configurations_respects_minimize_direction():
    from ragbench.experiments.multiphase import collect_selected_configurations

    tree = {
        "phase": "embedding",
        "branches": [
            {
                "result": {
                    "phase": "embedding",
                    "selection": [
                        {
                            "configuration_id": "invalid-vectors",
                            "strategy": "embedding",
                            "direction": "min",
                            "mean": 0.20,
                        }
                    ],
                }
            },
            {
                "result": {
                    "phase": "embedding",
                    "selection": [
                        {
                            "configuration_id": "valid-vectors",
                            "strategy": "embedding",
                            "direction": "min",
                            "mean": 0.00,
                        }
                    ],
                }
            },
        ],
    }

    assert collect_selected_configurations(tree) == {
        "embedding": ["valid-vectors"]
    }


def test_configuration_plan_persists_exact_runnable_ids_and_rejects_stale_ids():
    import pytest

    config = load_benchmark_config()
    all_chunking_rows = [
        row for row in generate_phase_configs(config, "chunking")
        if row.get("runnable", True)
    ]
    all_ids = {str(row["configuration_id"]) for row in all_chunking_rows}
    assert all_ids

    full_plan = _build_configuration_plan(config, ["chunking"], {})
    assert set(full_plan["chunking"]) == all_ids

    selected = [str(row["configuration_id"]) for row in all_chunking_rows[:2]]
    selected_plan = _build_configuration_plan(
        config,
        ["chunking"],
        {"chunking": selected},
    )
    assert selected_plan["chunking"] == selected

    with pytest.raises(ValueError, match="absent or non-runnable"):
        _build_configuration_plan(
            config,
            ["chunking"],
            {"chunking": ["stale-configuration-id"]},
        )




def test_grid_all_selection_keeps_completed_chunkers_without_rankable_metrics():
    from ragbench.experiments.upstream_selection import (
        SelectionPolicy,
        select_upstream_configurations,
    )

    configuration_ids = ["fixed", "recursive", "sentence", "semantic"]
    records = []
    for configuration_id in configuration_ids:
        for index in range(152):
            metrics = {
                "chunking_eligibility": {"eligible": True},
            }
            # Only one technique exposes the full scalar metric set required
            # by ranking. All four have 152 completed task records and are
            # eligible for downstream execution.
            if configuration_id == "fixed":
                metrics.update({
                    "by_annotator": {
                        "GPT": {
                            "gold": {
                                "gold_span_integrity_single_chunk": 0.8,
                                "gold_span_coverage": 0.9,
                            }
                        }
                    },
                    "chunking": {
                        "integrity": {
                            "sentence_boundary_preservation_rate": 0.8,
                        },
                        "gold": {
                            "gold_sentence_fragmentation_rate": 0.2,
                        },
                        "overlap_redundancy": {
                            "word_duplication_rate": 0.1,
                            "unique_source_word_coverage": 0.9,
                        },
                    },
                })
            records.append({
                "configuration_id": configuration_id,
                "example_id": f"task-{index}",
                "strategy": configuration_id,
                "status": "completed",
                "metrics": metrics,
            })

    selected = select_upstream_configurations(
        records,
        "chunking",
        SelectionPolicy(mode="all"),
    )

    assert {row["configuration_id"] for row in selected} == set(configuration_ids)
    assert all(row["n"] == 152 for row in selected)
    assert all(
        row["selection_reason"]
        == "all_completed_configurations_without_metric_ranking"
        for row in selected
    )


def test_explicit_query_processing_selection_rejects_partial_transform_failure(tmp_path):
    import pytest

    store = ExperimentStore(tmp_path, "explicit-query-processing-failure")
    store.write_parquet(
        "query_processing",
        "metrics",
        [
            {
                "configuration_id": "rewriting-1",
                "example_id": "task-1",
                "status": "completed",
                "metrics": {
                    "query_processing": {
                        "transform_attempted": 1.0,
                        "transform_success": 1.0,
                        "transform_status": "succeeded",
                    }
                },
            },
            {
                "configuration_id": "rewriting-1",
                "example_id": "task-2",
                "status": "failed",
                "metrics": {
                    "query_processing": {
                        "transform_attempted": 1.0,
                        "transform_success": 0.0,
                        "transform_status": "failed",
                        "transform_error": "LLM returned no answer text",
                    }
                },
            },
        ],
    )

    with pytest.raises(ValueError, match="1/2 trasformazioni fallite"):
        _select_explicit_single_configuration(
            store,
            "query_processing",
            {"query_processing": ["rewriting-1"]},
        )



def test_grid_search_can_select_chunkers_below_the_recommended_minimum():
    from ragbench.experiments.upstream_selection import (
        SelectionPolicy,
        select_upstream_configurations,
    )

    def metric_record(configuration_id, eligible, score):
        return {
            "configuration_id": configuration_id,
            "example_id": "task-1",
            "strategy": "fixed" if configuration_id == "chunk-small" else "recursive",
            "status": "completed",
            "metrics": {
                "chunking_eligibility": {"eligible": eligible},
                "by_annotator": {
                    "GPT": {
                        "gold": {
                            "gold_span_integrity_single_chunk": score,
                            "gold_span_coverage": score,
                        }
                    }
                },
                "chunking": {
                    "integrity": {
                        "sentence_boundary_preservation_rate": score,
                    },
                    "gold": {
                        "gold_sentence_fragmentation_rate": 1.0 - score,
                    },
                    "overlap_redundancy": {
                        "word_duplication_rate": 1.0 - score,
                        "unique_source_word_coverage": score,
                    },
                },
            },
        }

    records = [
        metric_record("chunk-small", False, 0.65),
        metric_record("chunk-valid", True, 0.90),
    ]

    ordinary_selection = select_upstream_configurations(
        records,
        "chunking",
        SelectionPolicy(mode="all"),
    )
    grid_selection = select_upstream_configurations(
        records,
        "chunking",
        SelectionPolicy(mode="all", include_ineligible=True),
    )

    assert [row["configuration_id"] for row in ordinary_selection] == ["chunk-valid"]
    assert {row["configuration_id"] for row in grid_selection} == {
        "chunk-small", "chunk-valid"
    }
