from types import SimpleNamespace

import pytest

from ragbench.core.configuration import BenchmarkConfig, ExperimentSettings
from ragbench.experiments.phase_engines import run_query_processing_phase
from ragbench.storage.manager import ExperimentStore


def make_benchmark(tmp_path, query_grid):
    settings = ExperimentSettings(
        name="query-processing-test",
        output_dir=str(tmp_path),
        seed=7,
        mode="staged",
        dataset_id="test-dataset",
        revision="fixed-revision",
        subsets=("techqa",),
        split_roles={
            "exploration": "train",
            "comparison": "validation",
            "confirmation": "test",
        },
        minimum_chunks_per_question=1,
        expected_sentence_gold_counts={},
        embedding_model="test-embedding",
        llm="test-llm",
    )
    return BenchmarkConfig(
        settings=settings,
        grids={"query_processing": query_grid},
        config_dir=tmp_path,
        default_phases=("query_processing",),
    )


def test_query_processing_phase_records_success_and_real_embedding_inputs(
    monkeypatch, tmp_path
):
    from ragbench.integrations.llamaindex import models

    class FakeLLM:
        def complete(self, prompt):
            return SimpleNamespace(text="first expanded query\nsecond expanded query")

    monkeypatch.setattr(models, "get_llm", lambda: FakeLLM())
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "cache"))

    benchmark = make_benchmark(
        tmp_path,
        {"expansion": {"num_expansions": [2], "method": "llm_expansion"}},
    )
    sample = SimpleNamespace(
        task_id="task-1", sample_id="task-1", question="Original question?"
    )
    store = ExperimentStore(tmp_path, "query-expansion-success")

    result = run_query_processing_phase(
        [sample], benchmark_config=benchmark, store=store
    )

    transformed = store.read_parquet("query_processing", "transformed_queries")
    metrics = store.read_parquet("query_processing", "metrics")
    summary = store.read_parquet("query_processing", "configuration_summary")

    assert result["phase"] == "query_processing"
    assert len(transformed) == len(metrics) == 1
    assert transformed[0]["transform_status"] == "succeeded"
    assert transformed[0]["transform_success"] is True
    assert transformed[0]["transformed_query"] == "Original question?"
    assert transformed[0]["subquestions"] == [
        "first expanded query",
        "second expanded query",
    ]
    query_metrics = metrics[0]["metrics"]["query_processing"]
    assert query_metrics["transform_success"] == 1.0
    assert query_metrics["generated_query_count"] == 2
    assert summary[0]["transform_success_rate"] == 1.0
    assert summary[0]["failed_transforms"] == 0
    assert metrics[0]["status"] == "completed"
    assert next(iter(store.metadata["lineage_nodes"].values()))["status"] == "completed"

    from ragbench.experiments.runner import prepare_stage_inputs

    configuration_id = transformed[0]["configuration_id"]
    stage_inputs = prepare_stage_inputs(
        store,
        "retrieval",
        [sample],
        benchmark,
        "techqa",
        None,
        {"query_processing": configuration_id},
    )
    assert stage_inputs["records"][0]["subquestions"] == [
        "first expanded query",
        "second expanded query",
    ]


def test_query_processing_phase_keeps_fallback_but_marks_transform_failed(
    monkeypatch, tmp_path
):
    from ragbench.integrations.llamaindex import models

    class EmptyAnswerLLM:
        def complete(self, prompt):
            return SimpleNamespace(text="", raw={"thinking": "not an answer"})

    monkeypatch.setattr(models, "get_llm", lambda: EmptyAnswerLLM())
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "cache"))

    benchmark = make_benchmark(
        tmp_path,
        {"rewriting": {"num_rewrites": [1]}},
    )
    sample = SimpleNamespace(
        task_id="task-1", sample_id="task-1", question="Original question?"
    )
    store = ExperimentStore(tmp_path, "query-rewrite-failure")

    run_query_processing_phase(
        [sample], benchmark_config=benchmark, store=store
    )

    transformed = store.read_parquet("query_processing", "transformed_queries")
    metrics = store.read_parquet("query_processing", "metrics")
    summary = store.read_parquet("query_processing", "configuration_summary")
    node = next(iter(store.metadata["lineage_nodes"].values()))

    assert transformed[0]["transformed_query"] == "Original question?"
    assert transformed[0]["subquestions"] == []
    assert transformed[0]["transform_success"] is False
    assert transformed[0]["transform_status"] == "failed"
    assert "no answer text" in transformed[0]["transform_error"]
    query_metrics = metrics[0]["metrics"]["query_processing"]
    assert query_metrics["transform_success"] == 0.0
    assert query_metrics["transform_fallback_used"] == 1.0
    assert summary[0]["failed_transforms"] == 1
    assert summary[0]["transform_success_rate"] == 0.0
    assert summary[0]["status"] == "failed"
    assert metrics[0]["status"] == "failed"
    assert node["status"] == "failed"
    assert "1/1 query transformations failed" in node["failure_reason"]

    from ragbench.experiments.runner import prepare_stage_inputs

    configuration_id = transformed[0]["configuration_id"]
    with pytest.raises(ValueError, match="cannot be used for retrieval"):
        prepare_stage_inputs(
            store,
            "retrieval",
            [sample],
            benchmark,
            "techqa",
            None,
            {"query_processing": configuration_id},
        )


def test_query_processing_none_is_passthrough_not_success(monkeypatch, tmp_path):
    from ragbench.integrations.llamaindex import models

    def unexpected_llm_call():
        raise AssertionError("The none baseline must not initialize an LLM.")

    monkeypatch.setattr(models, "get_llm", unexpected_llm_call)
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "cache"))

    benchmark = make_benchmark(tmp_path, {"none": {}})
    sample = SimpleNamespace(
        task_id="task-1", sample_id="task-1", question="Original question?"
    )
    store = ExperimentStore(tmp_path, "query-none-baseline")

    run_query_processing_phase(
        [sample], benchmark_config=benchmark, store=store
    )

    transformed = store.read_parquet("query_processing", "transformed_queries")
    metrics = store.read_parquet("query_processing", "metrics")
    summary = store.read_parquet("query_processing", "configuration_summary")

    assert transformed[0]["transform_status"] == "passthrough"
    assert transformed[0]["transform_success"] is None
    assert metrics[0]["metrics"]["query_processing"]["transform_success"] is None
    assert summary[0]["transform_attempts"] == 0
    assert summary[0]["transform_success_rate"] is None
    assert summary[0]["passthrough_tasks"] == 1



def test_query_processing_artifact_identity_tracks_llm_runtime(monkeypatch, tmp_path):
    from ragbench import config as runtime_config
    from ragbench.experiments.phase_engines import _query_processing_input_id

    benchmark = make_benchmark(tmp_path, {"none": {}})
    sample = SimpleNamespace(
        task_id="task-identity", sample_id="task-identity", question="Question?"
    )

    monkeypatch.setattr(runtime_config, "LLM_TEMPERATURE", 0.0)
    initial = _query_processing_input_id([sample], benchmark)
    monkeypatch.setattr(runtime_config, "LLM_TEMPERATURE", 0.3)
    changed = _query_processing_input_id([sample], benchmark)

    assert initial != changed



def test_query_processing_phase_accepts_atomic_decomposition(
    monkeypatch, tmp_path
):
    from ragbench.integrations.llamaindex import models

    class AtomicQuestionLLM:
        def complete(self, prompt):
            return SimpleNamespace(text="The original question is already atomic.")

    monkeypatch.setattr(models, "get_llm", lambda: AtomicQuestionLLM())
    monkeypatch.setenv("RAGBENCH_CONTENT_CACHE_DIR", str(tmp_path / "cache"))

    benchmark = make_benchmark(
        tmp_path,
        {"decomposition": {"max_subquestions": [3]}},
    )
    sample = SimpleNamespace(
        task_id="task-atomic", sample_id="task-atomic",
        question="The original question is already atomic.",
    )
    store = ExperimentStore(tmp_path, "query-decomposition-atomic")

    run_query_processing_phase(
        [sample], benchmark_config=benchmark, store=store
    )

    transformed = store.read_parquet("query_processing", "transformed_queries")
    metrics = store.read_parquet("query_processing", "metrics")
    summary = store.read_parquet("query_processing", "configuration_summary")

    assert transformed[0]["transform_status"] == "succeeded"
    assert transformed[0]["subquestions"] == [sample.question]
    assert transformed[0]["transform_success"] is True
    assert metrics[0]["status"] == "completed"
    assert metrics[0]["metrics"]["query_processing"]["generated_query_count"] == 1
    assert summary[0]["transform_success_rate"] == 1.0
