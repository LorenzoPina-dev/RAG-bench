from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ragbench.core.configuration import generate_phase_configs, load_benchmark_config
import ragbench.api as api
import ragbench.experiments.runner as runner
from ragbench.experiments.runner import (
    _prepare_chunk_input,
    _prepare_stage_inputs,
    run_benchmark,
    run_benchmark_phase,
)
from ragbench.storage import ExperimentStore
from ragbench.utils.hashing import stable_hash


def test_phase_runner_persists_results_and_skips_matching_completed_stage(
    tmp_path, monkeypatch
):
    benchmark = load_benchmark_config()
    configuration_id = next(
        row["configuration_id"]
        for row in generate_phase_configs(benchmark, "chunking")
        if row["runnable"]
    )
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    store = ExperimentStore(tmp_path, "resume-test")
    calls = []

    def fake_run(phase, samples, **kwargs):
        calls.append(phase)
        results = []
        for configuration in kwargs["configurations"]:
            kwargs["index_observer"](configuration, SimpleNamespace(nodes=[]))
            results.append(
                {
                    "config": asdict(configuration),
                    "dettagli": [
                        {
                            "task_id": "task-1",
                            "question": "Question?",
                            "n_chunks_question": 20,
                            "total_latency_s": 0.1,
                            "retrieved": [],
                            "retrieval": {
                                "sentence": {"evaluable": True},
                                "coverage": 0.5,
                            },
                        }
                    ],
                }
            )
        return results

    monkeypatch.setattr("ragbench.experiments.esegui_esperimento", fake_run)
    first = run_benchmark_phase(
        "chunking",
        [sample],
        benchmark_config=benchmark,
        configuration_ids=[configuration_id],
        store=store,
    )
    resumed_store = ExperimentStore(tmp_path, "resume-test", resume=True)
    second = run_benchmark_phase(
        "chunking",
        [sample],
        benchmark_config=benchmark,
        configuration_ids=[configuration_id],
        store=resumed_store,
    )

    assert first["artifact_id"] == second["artifact_id"]
    assert second["resumed"] is True
    assert calls == ["chunking"]
    assert (
        resumed_store.read_parquet("chunking", "metrics")[0]["example_id"] == "task-1"
    )
    assert (
        resumed_store.read_parquet("chunking", "configuration_summary")[0]["evaluable"]
        == 1
    )


def test_downstream_phase_uses_selected_persisted_chunks(tmp_path, monkeypatch):
    benchmark = load_benchmark_config()
    retrieval_id = next(
        row["configuration_id"]
        for row in generate_phase_configs(benchmark, "retrieval")
        if row["runnable"]
    )
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    node = SimpleNamespace(
        metadata={"chunk_id": "chunk-1", "task_id": "task-1", "question_id": 0},
        get_content=lambda: "Persisted chunk",
    )
    index = SimpleNamespace(nodes=[node])
    built = {}
    observed = {}

    def fake_build(chunks, samples, **kwargs):
        built.update(chunks=chunks, samples=samples, **kwargs)
        return index

    monkeypatch.setattr("ragbench.api.build_index_from_chunks", fake_build)

    def fake_run(phase, samples, **kwargs):
        observed["stage_inputs"] = kwargs["stage_inputs"]
        cfg = kwargs["configurations"][0]
        kwargs["index_observer"](cfg, kwargs["index_factory"](cfg))
        return [
            {
                "config": asdict(cfg),
                "dettagli": [
                    {
                        "task_id": "task-1",
                        "question": "Question?",
                        "retrieved": [],
                        "retrieval": {"sentence": {"evaluable": True}},
                        "total_latency_s": 0.1,
                    }
                ],
            }
        ]

    monkeypatch.setattr("ragbench.experiments.esegui_esperimento", fake_run)
    store = ExperimentStore(tmp_path, "saved-chunks")
    records = [
        {
            "configuration_id": "chunking-baseline",
            "chunk_id": "chunk-1",
            "task_id": "task-1",
            "question_id": 0,
            "text": "Persisted chunk",
            "metadata": {
                "chunker": "recursive",
                "chunker_params": {"chunk_size": 128, "chunk_overlap": 16},
                "question_id": 0,
                "task_id": "task-1",
            },
        }
    ]

    result = run_benchmark_phase(
        "retrieval",
        [sample],
        benchmark_config=benchmark,
        configuration_ids=[retrieval_id],
        store=store,
        input_artifact_id="sha256:selected-chunks",
        chunk_records=records,
        chunk_configuration_id="chunking-baseline",
        stage_inputs={0: {"transformed_query": "persisted question"}},
        stage_input_artifact_ids=["sha256:query-output"],
        upstream_configuration_id="query-config",
    )

    assert result["chunk_configuration_id"] == "chunking-baseline"
    assert built["chunks"] == records
    assert built["samples"] == [sample]
    assert built["chunker"] == "recursive"
    assert built["chunker_kwargs"] == {"chunk_size": 128, "chunk_overlap": 16}
    assert observed["stage_inputs"] == {0: {"transformed_query": "persisted question"}}
    assert store.read_parquet("retrieval", "metrics")[0]["input_artifact_id"] == (
        "sha256:selected-chunks"
    )
    assert store.metadata["stages"]["retrieval/metrics"]["input_artifact_ids"] == [
        "sha256:selected-chunks",
        "sha256:query-output",
    ]


def test_chunking_artifact_is_pinned_as_downstream_input(tmp_path):
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    sample_input_id = f"sha256:{stable_hash(['task-1'], 64)}"
    store = ExperimentStore(tmp_path, "stage-chain")
    records = [
        {
            "configuration_id": config_id,
            "chunk_id": f"{config_id}-chunk",
            "task_id": "task-1",
            "question_id": 0,
            "text": "Persisted chunk",
            "metadata": {
                "chunker": chunker,
                "chunker_params": {
                    "chunk_size": size,
                    "chunk_overlap": overlap,
                },
            },
        }
        for config_id, chunker, size, overlap in (
            ("fixed-config", "fixed", 128, 16),
            ("recursive-config", "recursive", 128, 32),
        )
    ]
    chunks_artifact_id = store.write_parquet(
        "chunking",
        "chunks",
        records,
        configuration_id="chunk-grid",
        input_artifact_ids=[sample_input_id],
    )

    selected = _prepare_chunk_input(store, [sample], "techqa", None)

    assert selected["configuration_id"] == "recursive-config"
    assert (
        selected["artifact_id"]
        == store.metadata["stages"]["chunking/selected_chunks_recursive-config"][
            "artifact_id"
        ]
    )
    assert store.metadata["stages"]["chunking/selected_chunks_recursive-config"][
        "input_artifact_ids"
    ] == [chunks_artifact_id]
    assert selected["records"] == [records[1]]


def test_saved_phase_artifacts_feed_retrieval_reranking_and_prompting(tmp_path):
    benchmark = load_benchmark_config()
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    store = ExperimentStore(tmp_path, "phase-inputs")
    input_id = f"sha256:{stable_hash(['task-1'], 64)}"
    chunk_records = [
        {
            "configuration_id": "recursive-base",
            "chunk_id": "chunk-1",
            "task_id": "task-1",
            "question_id": 0,
            "text": "Persisted chunk",
            "metadata": {
                "chunker": "recursive",
                "chunker_params": {"chunk_size": 128, "chunk_overlap": 32},
            },
        }
    ]
    store.write_parquet(
        "chunking",
        "chunks",
        chunk_records,
        configuration_id="chunk-grid",
        input_artifact_ids=[input_id],
    )
    chunk_input = _prepare_chunk_input(store, [sample], "techqa", None)
    chunk_artifact_id = chunk_input["artifact_id"]

    query_id = runner._default_upstream_configuration_id(
        "query_processing", benchmark, "techqa"
    )
    alternate_query_id = next(
        row["configuration_id"]
        for row in generate_phase_configs(benchmark, "query_processing")
        if row["runnable"] and row["configuration_id"] != query_id
    )
    query_artifacts = [
        {
            "configuration_id": query_id,
            "example_id": "task-1",
            "transformed_query": "rewritten question",
            "subquestions": None,
        },
        {
            "configuration_id": alternate_query_id,
            "example_id": "task-1",
            "transformed_query": "alternate rewritten question",
            "subquestions": None,
        },
    ]
    query_artifact_id = store.write_parquet(
        "query_processing",
        "transformed_queries",
        query_artifacts,
        configuration_id="query-grid",
        input_artifact_ids=[chunk_artifact_id],
    )
    store.write_parquet(
        "query_processing",
        "metrics",
        [
            {"configuration_id": config_id, "example_id": "task-1"}
            for config_id in (query_id, alternate_query_id)
        ],
        configuration_id="query-grid",
        input_artifact_ids=[chunk_artifact_id],
    )
    with pytest.raises(ValueError, match="different chunk artifact"):
        _prepare_stage_inputs(
            store,
            "retrieval",
            [sample],
            benchmark,
            "techqa",
            {**chunk_input, "artifact_id": "sha256:different-chunks"},
            {"query_processing": query_id},
        )
    retrieval_input = _prepare_stage_inputs(
        store,
        "retrieval",
        [sample],
        benchmark,
        "techqa",
        chunk_input,
        {"query_processing": query_id},
    )
    assert retrieval_input["records"][0]["transformed_query"] == "rewritten question"
    assert retrieval_input["artifact_ids"] != [query_artifact_id]
    alternate_retrieval_input = _prepare_stage_inputs(
        store,
        "retrieval",
        [sample],
        benchmark,
        "techqa",
        chunk_input,
        {"query_processing": alternate_query_id},
    )
    assert alternate_retrieval_input["artifact_ids"] != retrieval_input["artifact_ids"]
    assert (
        alternate_retrieval_input["records"][0]["transformed_query"]
        == "alternate rewritten question"
    )

    retrieval_id = runner._default_upstream_configuration_id(
        "retrieval", benchmark, "techqa"
    )
    rankings_artifact_id = store.write_parquet(
        "retrieval",
        "rankings",
        [
            {
                "configuration_id": retrieval_id,
                "example_id": "task-1",
                "chunk_id": "chunk-1",
                "score": 0.9,
                "rank": 1,
                "transformed_query": "rewritten question",
            }
        ],
        configuration_id="retrieval-grid",
        input_artifact_ids=[chunk_artifact_id, retrieval_input["artifact_ids"][0]],
    )
    store.write_parquet(
        "retrieval",
        "metrics",
        [{"configuration_id": retrieval_id, "example_id": "task-1"}],
        configuration_id="retrieval-grid",
        input_artifact_ids=[chunk_artifact_id, retrieval_input["artifact_ids"][0]],
    )
    reranking_input = _prepare_stage_inputs(
        store,
        "reranking",
        [sample],
        benchmark,
        "techqa",
        chunk_input,
        {"retrieval": retrieval_id},
    )
    assert reranking_input["records"][0]["candidate_ids"] == [
        {"chunk_id": "chunk-1", "score": 0.9}
    ]

    reranking_id = runner._default_upstream_configuration_id(
        "reranking", benchmark, "techqa"
    )
    reranking_inputs = [chunk_artifact_id, rankings_artifact_id]
    for name, stage in (("rankings_before", "before"), ("rankings_after", "after")):
        store.write_parquet(
            "reranking",
            name,
            [
                {
                    "configuration_id": reranking_id,
                    "example_id": "task-1",
                    "chunk_id": "chunk-1",
                    "rank": 1,
                    "stage": stage,
                    "transformed_query": "rewritten question",
                }
            ],
            configuration_id="reranking-grid",
            input_artifact_ids=reranking_inputs,
        )
    store.write_parquet(
        "reranking",
        "metrics",
        [{"configuration_id": reranking_id, "example_id": "task-1"}],
        configuration_id="reranking-grid",
        input_artifact_ids=reranking_inputs,
    )
    prompting_input = _prepare_stage_inputs(
        store,
        "prompting",
        [sample],
        benchmark,
        "techqa",
        chunk_input,
        {"reranking": reranking_id},
    )
    assert prompting_input["records"][0]["candidate_ids"] == [{"chunk_id": "chunk-1"}]
    assert prompting_input["records"][0]["selected_ids"] == [{"chunk_id": "chunk-1"}]


def test_benchmark_passes_selected_chunk_artifact_to_later_phases(
    tmp_path, monkeypatch
):
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    benchmark = load_benchmark_config()
    query_id = runner._default_upstream_configuration_id(
        "query_processing", benchmark, "techqa"
    )
    monkeypatch.setattr(api, "load_samples", lambda *args, **kwargs: [sample])
    observed = {}

    def fake_phase(phase, samples, **kwargs):
        observed[phase] = kwargs
        if phase == "chunking":
            input_id = f"sha256:{stable_hash(['task-1'], 64)}"
            kwargs["store"].write_parquet(
                "chunking",
                "chunks",
                [
                    {
                        "configuration_id": "recursive-base",
                        "chunk_id": "chunk-1",
                        "task_id": "task-1",
                        "question_id": 0,
                        "text": "Persisted chunk",
                        "metadata": {
                            "chunker": "recursive",
                            "chunker_params": {
                                "chunk_size": 128,
                                "chunk_overlap": 32,
                            },
                        },
                    }
                ],
                configuration_id="chunk-grid",
                input_artifact_ids=[input_id],
            )
        elif phase == "query_processing":
            store = kwargs["store"]
            chunk_artifact_id = kwargs["input_artifact_id"]
            records = [
                {
                    "configuration_id": query_id,
                    "example_id": "task-1",
                    "transformed_query": "rewritten query",
                }
            ]
            store.write_parquet(
                phase,
                "transformed_queries",
                records,
                configuration_id="query-grid",
                input_artifact_ids=[chunk_artifact_id],
            )
            store.write_parquet(
                phase,
                "metrics",
                [{"configuration_id": query_id, "example_id": "task-1"}],
                configuration_id="query-grid",
                input_artifact_ids=[chunk_artifact_id],
            )
        return {"phase": phase}

    monkeypatch.setattr(runner, "run_benchmark_phase", fake_phase)
    chunking_result = run_benchmark(
        subset="techqa",
        phases=("chunking",),
        output_root=str(tmp_path),
        configuration_ids={"chunking": ["recursive-base"]},
    )
    run_benchmark(
        subset="techqa",
        phases=("query_processing",),
        output_root=str(tmp_path),
        experiment_id=chunking_result["experiment_id"],
        resume=True,
        configuration_ids={"query_processing": [query_id]},
    )
    retrieval_result = run_benchmark(
        subset="techqa",
        phases=("retrieval",),
        output_root=str(tmp_path),
        experiment_id=chunking_result["experiment_id"],
        resume=True,
        upstream_configuration_ids={"query_processing": query_id},
    )

    retrieval_call = observed["retrieval"]
    assert retrieval_call["chunk_configuration_id"] == "recursive-base"
    assert retrieval_call["chunk_records"][0]["chunk_id"] == "chunk-1"
    assert retrieval_call["stage_inputs"][0]["transformed_query"] == "rewritten query"
    assert retrieval_call["upstream_configuration_id"] == query_id
    assert retrieval_call["stage_input_artifact_ids"] == [
        retrieval_call["store"].metadata["stages"][
            f"query_processing/selected_transformed_queries_{query_id}"
        ]["artifact_id"]
    ]
    assert (
        retrieval_call["input_artifact_id"]
        == chunking_result["phases"]["chunking"]["selected_chunks_artifact_id"]
    )
    assert retrieval_result["experiment_id"] == chunking_result["experiment_id"]
    assert retrieval_result["phases"]["retrieval"]["upstream_configuration_id"] == (
        query_id
    )


def test_benchmark_rejects_unused_upstream_configuration_ids():
    with pytest.raises(ValueError, match="unused"):
        run_benchmark(
            phases=("retrieval",),
            upstream_configuration_ids={"retrieval": "retrieval-config"},
        )
