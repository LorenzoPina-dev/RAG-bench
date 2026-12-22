from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ragbench.core.configuration import generate_phase_configs, load_benchmark_config
import ragbench.api as api
import ragbench.experiments.runner as runner
from ragbench.experiments.phase_engines import (
    _dataset_input_id,
    _query_processing_input_id,
)
from ragbench.experiments.runner import (
    _prepare_chunk_input,
    _prepare_stage_inputs,
    _write_stage,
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

    def fake_chunking(samples, *, benchmark_config, configuration_ids, store,
                      input_artifact_id=None, resume=False, include_ineligible=False):
        config_id = configuration_ids[0]
        fingerprint = stable_hash([config_id], 64)
        source_id = input_artifact_id or _dataset_input_id(
            samples,
            dataset_id=benchmark_config.settings.dataset_id,
            revision=benchmark_config.settings.revision,
            phase="chunking",
            model_name=benchmark_config.settings.embedding_model,
        )
        artifact_names = {
            "eligibility": f"eligibility_{config_id}",
            "chunks": f"chunks_{config_id}",
            "configuration_summary": f"summary_{config_id}",
            "metrics": f"metrics_{config_id}",
        }
        reusable = {
            key: store.reusable_artifact(
                "chunking", name,
                configuration_id=config_id,
                input_artifact_ids=[source_id],
            )
            for key, name in artifact_names.items()
        }
        if resume and all(reusable.values()):
            return {
                "artifact_id": reusable["metrics"], "resumed": True,
                "phase": "chunking", "directory": str(store.root), "results": [],
            }
        calls.append("chunking")
        records = {
            "eligibility": [{"configuration_id": config_id, "eligible": True}],
            "chunks": [{
                "configuration_id": config_id, "chunk_id": "chunk-1",
                "task_id": "task-1", "question_id": 0, "text": "source chunk",
                "metadata": {
                    "chunker": "recursive",
                    "chunker_params": {"chunk_size": 128, "chunk_overlap": 16},
                    "task_id": "task-1", "question_id": 0,
                },
            }],
            "configuration_summary": [{
                "configuration_id": config_id, "eligible": True,
                "mean_gold_span_integrity_single_chunk": 0.8,
            }],
            "metrics": [{
                "phase": "chunking", "configuration_id": config_id,
                "example_id": "task-1", "status": "completed",
                "metrics": {"chunking": {"gold": {
                    "gold_span_integrity_single_chunk": 0.8,
                }}},
            }],
        }
        artifact_ids = {}
        for name, rows in records.items():
            artifact_ids[name] = store.write_parquet(
                "chunking", artifact_names[name], rows,
                configuration_id=config_id, input_artifact_ids=[source_id],
            )
        store.write_summary("chunking", {
            "phase": "chunking", "artifact_ids": artifact_ids,
            "input_artifact_ids": [source_id],
        })
        return {
            "artifact_id": artifact_ids["metrics"], "resumed": False,
            "phase": "chunking", "directory": str(store.root), "results": [],
        }

    monkeypatch.setattr(
        "ragbench.experiments.phase_engines.run_chunking_phase", fake_chunking
    )
    first = run_benchmark_phase(
        "chunking", [sample], benchmark_config=benchmark,
        configuration_ids=[configuration_id], store=store,
    )
    resumed_store = ExperimentStore(tmp_path, "resume-test", resume=True)
    second = run_benchmark_phase(
        "chunking", [sample], benchmark_config=benchmark,
        configuration_ids=[configuration_id], store=resumed_store, resume=True,
    )

    assert first["artifact_id"] == second["artifact_id"]
    assert second["resumed"] is True
    assert calls == ["chunking"]
    assert resumed_store.read_parquet("chunking", f"metrics_{configuration_id}")[0]["example_id"] == "task-1"


def test_downstream_phase_uses_selected_persisted_chunks(tmp_path, monkeypatch):
    benchmark = load_benchmark_config()
    retrieval_id = next(
        row["configuration_id"]
        for row in generate_phase_configs(benchmark, "retrieval")
        if row["runnable"]
    )
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    observed = {}

    def fake_question_major(**kwargs):
        observed.update(kwargs)
        cfg = kwargs["configs"][0]
        result = {
            "config": asdict(cfg),
            "dettagli": [
                {
                    "question_id": 0,
                    "task_id": "task-1",
                    "sample_id": "task-1",
                    "question": "Question?",
                    "retrieved": [],
                    "candidate_pool": [],
                    "retrieval": {"sentence": {"evaluable": True}},
                    "total_latency_s": 0.1,
                    "timings": {"retrieval_s": 0.05},
                }
            ],
        }
        kwargs["on_result"](cfg, result)
        return [result]

    monkeypatch.setattr(runner, "_run_question_major_phase", fake_question_major)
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
    embeddings = [{
        "configuration_id": "embedding-config",
        "chunk_id": "chunk-1",
        "task_id": "task-1",
        "embedding_model": benchmark.settings.embedding_model,
        "embedding_dimension": 2,
        "vector": [0.1, 0.2],
    }]

    result = run_benchmark_phase(
        "retrieval",
        [sample],
        benchmark_config=benchmark,
        configuration_ids=[retrieval_id],
        store=store,
        input_artifact_id="sha256:selected-chunks",
        chunk_records=records,
        chunk_configuration_id="chunking-baseline",
        embedding_records=embeddings,
        embedding_artifact_id="sha256:embedding-artifact",
        stage_inputs={0: {"transformed_query": "persisted question"}},
        stage_input_artifact_ids=["sha256:query-output"],
        upstream_configuration_id="query-config",
    )

    assert result["chunk_configuration_id"] == "chunking-baseline"
    assert observed["samples"] == [sample]
    assert observed["selected_chunks"] == records
    assert observed["embedding_records"] == embeddings
    assert observed["chunker"] == "recursive"
    assert observed["chunker_kwargs"] == {"chunk_size": 128, "chunk_overlap": 16}
    assert observed["stage_inputs"] == {0: {"transformed_query": "persisted question"}}
    assert store.read_parquet("retrieval", "metrics")[0]["input_artifact_id"] == (
        "sha256:selected-chunks"
    )
    assert store.metadata["stages"]["retrieval/metrics"]["input_artifact_ids"] == [
        "sha256:selected-chunks",
        "sha256:embedding-artifact",
        "sha256:query-output",
    ]
    technique_summary = store.read_parquet(
        "retrieval", f"technique_summary_{retrieval_id}"
    )[0]
    assert technique_summary["task_count"] == 1
    assert technique_summary["execution_order"] == "question_then_technique_within_prerequisite_branch"
    detail_rows = store.read_parquet(
        "retrieval", f"technique_details_{retrieval_id}"
    )
    assert len(detail_rows) == 1
    assert detail_rows[0]["example_id"] == "task-1"
    assert '"question":"Question?"' in detail_rows[0]["detail_json"]
    node = next(
        item for item in store.metadata["lineage_nodes"].values()
        if item["phase"] == "retrieval"
        and item["configuration_id"] == retrieval_id
    )
    assert store.metadata["stages"][
        f"retrieval/technique_details_{retrieval_id}"
    ]["artifact_id"] in node["output_artifact_ids"]


def test_chunking_artifact_is_pinned_as_downstream_input(tmp_path):
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    sample_input_id = _dataset_input_id([sample])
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
    input_id = _dataset_input_id([sample])
    query_input_id = _query_processing_input_id([sample], benchmark)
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
        input_artifact_ids=[query_input_id],
    )
    store.write_parquet(
        "query_processing",
        "metrics",
        [
            {"configuration_id": config_id, "example_id": "task-1"}
            for config_id in (query_id, alternate_query_id)
        ],
        configuration_id="query-grid",
        input_artifact_ids=[query_input_id],
    )
    independent_query_input = _prepare_stage_inputs(
        store, "retrieval", [sample], benchmark, "techqa", None,
        {"query_processing": query_id},
    )
    assert independent_query_input["records"][0]["transformed_query"] == "rewritten question"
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

    embedding_id = generate_phase_configs(benchmark, "embedding")[0]["configuration_id"]
    store.write_parquet(
        "embedding", "vectors",
        [{
            "configuration_id": embedding_id, "chunk_id": "chunk-1",
            "task_id": "task-1", "embedding_model": benchmark.settings.embedding_model,
            "vector": [0.1, 0.2], "embedding_dimension": 2,
        }],
        configuration_id=embedding_id, input_artifact_ids=[chunk_artifact_id],
    )
    store.write_parquet(
        "embedding", "metrics",
        [{"configuration_id": embedding_id, "example_id": "task-1"}],
        configuration_id=embedding_id, input_artifact_ids=[chunk_artifact_id],
    )
    from ragbench.experiments.phase_engines import prepare_embedding_input
    embedding_input = prepare_embedding_input(
        store, [sample], chunk_input, configuration_id=embedding_id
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
        input_artifact_ids=[
            chunk_artifact_id, embedding_input["artifact_id"],
            retrieval_input["artifact_ids"][0],
        ],
    )
    store.write_parquet(
        "retrieval",
        "metrics",
        [{"configuration_id": retrieval_id, "example_id": "task-1"}],
        configuration_id="retrieval-grid",
        input_artifact_ids=[
            chunk_artifact_id, embedding_input["artifact_id"],
            retrieval_input["artifact_ids"][0],
        ],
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
    reranking_inputs = [
        chunk_artifact_id, embedding_input["artifact_id"], rankings_artifact_id
    ]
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


def test_benchmark_passes_chunk_embedding_and_query_artifacts_to_retrieval(
    tmp_path, monkeypatch
):
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    benchmark = load_benchmark_config()
    query_id = runner._default_upstream_configuration_id(
        "query_processing", benchmark, "techqa"
    )
    embedding_id = generate_phase_configs(benchmark, "embedding")[0]["configuration_id"]
    monkeypatch.setattr(api, "load_samples", lambda *args, **kwargs: [sample])
    observed = {}

    def fake_phase(phase, samples, **kwargs):
        observed[phase] = kwargs
        store = kwargs["store"]
        chunking_input_id = _dataset_input_id(
            samples,
            dataset_id=benchmark.settings.dataset_id,
            revision=benchmark.settings.revision,
            phase="chunking",
            model_name=benchmark.settings.embedding_model,
        )
        query_input_id = _query_processing_input_id(samples, benchmark)
        if phase == "chunking":
            store.write_parquet(
                "chunking", "chunks",
                [{
                    "configuration_id": "recursive-base", "chunk_id": "chunk-1",
                    "task_id": "task-1", "question_id": 0, "text": "Persisted chunk",
                    "metadata": {
                        "chunker": "recursive",
                        "chunker_params": {"chunk_size": 128, "chunk_overlap": 32},
                        "question_id": 0, "task_id": "task-1",
                    },
                }],
                configuration_id="chunk-grid", input_artifact_ids=[chunking_input_id],
            )
        elif phase == "embedding":
            vectors = [{
                "configuration_id": embedding_id, "chunk_id": "chunk-1",
                "task_id": "task-1", "question_id": 0,
                "embedding_model": benchmark.settings.embedding_model,
                "vector": [0.1, 0.2], "embedding_dimension": 2,
            }]
            for name, records in (
                ("vectors", vectors),
                ("configuration_summary", [{"configuration_id": embedding_id, "chunks": 1}]),
                ("metrics", [{
                    "configuration_id": embedding_id, "example_id": "task-1",
                    "status": "completed",
                    "metrics": {"embedding": {"invalid_vector_rate": 0.0}},
                }]),
            ):
                store.write_parquet(
                    "embedding", name, records, configuration_id=embedding_id,
                    input_artifact_ids=[kwargs["input_artifact_id"]],
                )
        elif phase == "query_processing":
            query_records = [{
                "configuration_id": query_id, "example_id": "task-1",
                "original_query": "original query", "transformed_query": "rewritten query",
                "subquestions": None, "transform_success": True,
            }]
            store.write_parquet(
                "query_processing", "transformed_queries", query_records,
                configuration_id="query-grid", input_artifact_ids=[query_input_id],
            )
            store.write_parquet(
                "query_processing", "metrics",
                [{
                    "configuration_id": query_id, "example_id": "task-1",
                    "status": "completed",
                    "metrics": {"query_processing": {"transform_success": 1.0}},
                }],
                configuration_id="query-grid", input_artifact_ids=[query_input_id],
            )
        return {"phase": phase}

    monkeypatch.setattr(runner, "run_benchmark_phase", fake_phase)
    chunking_result = run_benchmark(
        subset="techqa", phases=("chunking",), output_root=str(tmp_path),
        configuration_ids={"chunking": ["recursive-base"]},
    )
    run_benchmark(
        subset="techqa", phases=("embedding",), output_root=str(tmp_path),
        experiment_id=chunking_result["experiment_id"], resume=True,
        configuration_ids={"embedding": [embedding_id]},
    )
    run_benchmark(
        subset="techqa", phases=("query_processing",), output_root=str(tmp_path),
        experiment_id=chunking_result["experiment_id"], resume=True,
        configuration_ids={"query_processing": [query_id]},
    )
    retrieval_result = run_benchmark(
        subset="techqa", phases=("retrieval",), output_root=str(tmp_path),
        experiment_id=chunking_result["experiment_id"], resume=True,
        upstream_configuration_ids={"query_processing": query_id},
    )

    retrieval_call = observed["retrieval"]
    assert retrieval_call["chunk_configuration_id"] == "recursive-base"
    assert retrieval_call["chunk_records"][0]["chunk_id"] == "chunk-1"
    assert retrieval_call["embedding_records"][0]["vector"] == [0.1, 0.2]
    assert retrieval_call["embedding_artifact_id"] == retrieval_call["store"].metadata["stages"][
        f"embedding/selected_vectors_{embedding_id}"
    ]["artifact_id"]
    assert retrieval_call["stage_inputs"][0]["transformed_query"] == "rewritten query"
    assert retrieval_call["upstream_configuration_id"] == query_id
    assert retrieval_result["experiment_id"] == chunking_result["experiment_id"]
    assert retrieval_result["phases"]["retrieval"]["upstream_configuration_id"] == query_id


def test_retrieval_persists_full_candidate_pool_separately_from_top_k(tmp_path):
    benchmark = load_benchmark_config()
    row = next(
        item for item in generate_phase_configs(benchmark, "retrieval")
        if item["runnable"]
    )
    store = ExperimentStore(tmp_path, "candidate-pool")
    candidate_pool = [
        {
            "chunk_id": "chunk-1", "document_id": "doc-1", "score": 0.9,
            "rank": 1, "task_id": "task-1", "text": "first candidate",
        },
        {
            "chunk_id": "chunk-2", "document_id": "doc-1", "score": 0.8,
            "rank": 2, "task_id": "task-1", "text": "second candidate",
        },
    ]
    selected = [candidate_pool[0]]
    result = {
        "config": {"nome": row["configuration_id"]},
        "dettagli": [{
            "task_id": "task-1",
            "candidate_pool": candidate_pool,
            "retrieved": selected,
            "retrieval": {"sentence": {"evaluable": True}},
            "candidate_pool_retrieval": {"sentence": {"evaluable": True}},
            "evidence_diagnostics": {
                "token_coverage_at_k": 0.5,
                "requested_k": 1,
            },
            "timings": {"retrieval_s": 0.01},
            "total_latency_s": 0.01,
        }],
    }
    config_fingerprint = stable_hash([row["configuration_id"]], 64)
    _write_stage(
        store,
        "retrieval",
        [row],
        [result],
        input_artifact_id="selected-chunks",
        configuration_id=config_fingerprint,
        model_name=benchmark.settings.embedding_model,
        input_artifact_ids=["selected-chunks", "selected-vectors"],
    )

    full_pool = store.read_parquet("retrieval", "candidate_pool")
    rankings = store.read_parquet("retrieval", "rankings")
    retrieved = store.read_parquet("retrieval", "retrieved_chunks")
    assert [item["chunk_id"] for item in full_pool] == ["chunk-1", "chunk-2"]
    assert [item["chunk_id"] for item in rankings] == ["chunk-1", "chunk-2"]
    assert [item["chunk_id"] for item in retrieved] == ["chunk-1"]
    assert store.metadata["stages"]["retrieval/rankings"]["input_artifact_ids"] == [
        "selected-chunks", "selected-vectors"
    ]


def test_benchmark_rejects_unused_upstream_configuration_ids():
    with pytest.raises(ValueError, match="unused"):
        run_benchmark(
            phases=("retrieval",),
            upstream_configuration_ids={"retrieval": "retrieval-config"},
        )



def test_phase_task_coverage_rejects_empty_completed_result():
    from ragbench.experiments.runner import _validate_phase_task_coverage

    samples = [SimpleNamespace(task_id="task-1", sample_id="task-1")]

    with pytest.raises(ValueError, match="expected 1 per-task metric rows, received 0"):
        _validate_phase_task_coverage(
            "retrieval",
            "dense-top-k-5",
            {"dettagli": []},
            samples,
        )


def test_phase_task_coverage_rejects_incomplete_or_misaligned_task_results():
    from ragbench.experiments.runner import _validate_phase_task_coverage

    samples = [
        SimpleNamespace(task_id="task-1", sample_id="task-1"),
        SimpleNamespace(task_id="task-2", sample_id="task-2"),
    ]

    with pytest.raises(ValueError, match="expected 2 per-task metric rows, received 1"):
        _validate_phase_task_coverage(
            "retrieval",
            "dense-top-k-5",
            {"dettagli": [{"task_id": "task-1"}]},
            samples,
        )

    with pytest.raises(ValueError, match="do not match the selected cohort"):
        _validate_phase_task_coverage(
            "retrieval",
            "dense-top-k-5",
            {"dettagli": [{"task_id": "task-2"}, {"task_id": "task-1"}]},
            samples,
        )


def test_phase_task_coverage_accepts_one_row_per_selected_task():
    from ragbench.experiments.runner import _validate_phase_task_coverage

    samples = [
        SimpleNamespace(task_id="task-1", sample_id="task-1"),
        SimpleNamespace(task_id="task-2", sample_id="task-2"),
    ]

    _validate_phase_task_coverage(
        "retrieval",
        "dense-top-k-5",
        {"dettagli": [{"task_id": "task-1"}, {"task_id": "task-2"}]},
        samples,
    )



def test_chunking_phase_forwards_grid_search_ineligible_policy(tmp_path, monkeypatch):
    benchmark = load_benchmark_config()
    sample = SimpleNamespace(task_id="task-1", sample_id="task-1")
    store = ExperimentStore(tmp_path, "grid-search-ineligible")
    observed = {}

    def fake_chunking(
        samples, *, benchmark_config, configuration_ids, store,
        input_artifact_id=None, resume=False, include_ineligible=False,
    ):
        observed["include_ineligible"] = include_ineligible
        return {"phase": "chunking", "results": []}

    monkeypatch.setattr(
        "ragbench.experiments.phase_engines.run_chunking_phase",
        fake_chunking,
    )

    runner.run_benchmark_phase(
        "chunking",
        [sample],
        benchmark_config=benchmark,
        store=store,
        include_ineligible_chunkers=True,
    )

    assert observed["include_ineligible"] is True
