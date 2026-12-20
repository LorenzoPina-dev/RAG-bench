from types import SimpleNamespace

import pytest

from ragbench.pipeline.retrieval_runtime import RetrievalRuntime
from ragbench.pipeline.types import ConfigEsperimento
from ragbench.storage.manager import ExperimentStore


def _runtime(mode="controlled", nodes_by_question=None):
    cfg = SimpleNamespace(
        retrieval= "dense",
        retrieval_mode=mode,
        pool_size=5,
        sparse_top_k=5,
        hybrid_fusion="RRF",
        dense_weight=0.5,
        weighted_fusion_method="normalized_scores",
        retrieval_similarity="cosine",
    )
    return RetrievalRuntime(
        indice=object(),
        cfg=cfg,
        nodes_by_question=nodes_by_question or {},
        task_ids={0: "task-0"},
        alignments={},
    )


def test_controlled_retrieval_refuses_questions_without_their_own_chunks():
    runtime = _runtime(nodes_by_question={0: [object()]})
    with pytest.raises(ValueError, match="No chunks belong"):
        runtime.retriever_for_question_controlled(1)


def test_benchmark_runtime_never_falls_back_to_global_retrieval():
    runtime = _runtime(mode="global", nodes_by_question={0: [object()]})
    with pytest.raises(ValueError, match="Global retrieval is disabled"):
        runtime.retriever_for(0)
    controlled = _runtime(nodes_by_question={0: [object()]})
    with pytest.raises(ValueError, match="question_id is required"):
        controlled.retriever_for(None)
    with pytest.raises(ValueError, match="Global retrieval is disabled"):
        controlled.global_retriever()

    # Even an empty question->chunks map is still a benchmark runtime when
    # task IDs exist; it must not silently switch to a global corpus search.
    empty_benchmark = _runtime(nodes_by_question={})
    with pytest.raises(ValueError, match="question_id is required"):
        empty_benchmark.retriever_for(None)
    with pytest.raises(ValueError, match="Global retrieval is disabled"):
        empty_benchmark.global_retriever()


def test_controlled_retriever_is_built_with_exact_question_filter(monkeypatch):
    node = SimpleNamespace(metadata={"question_id": 4, "task_id": "task-4"})
    runtime = _runtime(nodes_by_question={4: [node]})
    captured = {}
    monkeypatch.setattr(runtime, "_build", lambda **kwargs: captured.update(kwargs) or "retriever")

    assert runtime.retriever_for_question_controlled(4) == "retriever"
    filter_value = captured["filters"].filters[0].value
    assert filter_value == 4


def test_chunking_metric_cache_is_content_sensitive_and_returns_copies(monkeypatch):
    import ragbench.pipeline.evaluation.levels as levels

    levels._METRIC_CACHE.clear()
    calls = []

    def fake_metrics(*args, **kwargs):
        calls.append(kwargs["target_chunk_size"])
        return {"n_chunks": 1, "mutable": []}

    def fake_common(*args, **kwargs):
        metrics = fake_metrics(*args, **kwargs)
        return metrics, []

    monkeypatch.setattr(levels, "calcola_metriche_chunking_comune", fake_common)
    node = SimpleNamespace(
        metadata={"chunk_id": "chunk-1", "question_id": 0, "task_id": "task-0"},
        get_content=lambda: "some source text",
    )
    alignment = SimpleNamespace(
        question_id="task-0",
        chunks=[],
        sentence_records=[],
        gold_sentence_ids=["s1"],
        utilized_sentence_ids=[],
        evaluable=True,
        reason=None,
        ambiguous_gold_sentence_ids=[],
    )
    cfg = ConfigEsperimento(nome="cache-test", chunker_kwargs={"chunk_size": 64})

    first = levels.valuta_chunking(["document"], [node], cfg, alignment, "task-0")
    first["mutable"].append("caller mutation")
    second = levels.valuta_chunking(["document"], [node], cfg, alignment, "task-0")

    assert calls == [64]
    assert second["mutable"] == []

    cfg.chunker_kwargs["chunk_size"] = 128
    levels.valuta_chunking(["document"], [node], cfg, alignment, "task-0")
    assert calls == [64, 128]

    alignment.sentence_coverage_by_id = {"s1": 0.25}
    levels.valuta_chunking(["document"], [node], cfg, alignment, "task-0")
    assert calls == [64, 128, 128]


def test_embedding_metric_cache_includes_vector_content_and_model(monkeypatch):
    import ragbench.pipeline.evaluation.levels as levels

    levels._METRIC_CACHE.clear()
    calls = []

    def fake_metrics(vectors, **kwargs):
        calls.append([list(vector) for vector in vectors])
        return {"vector_count": len(vectors)}

    def fake_common(vectors, **kwargs):
        return fake_metrics(vectors, **kwargs), 2

    monkeypatch.setattr(levels, "calcola_metriche_embedding_comune", fake_common)
    node = SimpleNamespace(
        metadata={"chunk_id": "chunk-1", "question_id": 0, "task_id": "task-0"},
        embedding=[0.1, 0.2],
        get_content=lambda: "chunk text",
    )
    alignment = SimpleNamespace(
        question_id="task-0",
        chunks=[],
        sentence_records=[],
        gold_sentence_ids=["s1"],
        utilized_sentence_ids=[],
        evaluable=True,
        reason=None,
        ambiguous_gold_sentence_ids=[],
    )

    first = levels.valuta_embedding([node], alignment)
    second = levels.valuta_embedding([node], alignment)
    assert first == second
    assert len(calls) == 1

    node.embedding = [0.2, 0.1]
    levels.valuta_embedding([node], alignment)
    assert len(calls) == 2


def test_cross_encoder_model_is_shared_but_top_n_is_per_configuration(monkeypatch):
    import ragbench.reranking.cross_encoder as cross_encoder

    cross_encoder._MODEL_CACHE.clear()
    created = []

    class FakeReranker:
        def __init__(self, model, top_n, device):
            self.model = object()
            self.top_n = top_n
            self.device = device

    def fake_new(model, top_n, device):
        instance = FakeReranker(model, top_n, device)
        created.append(instance)
        return instance

    monkeypatch.setattr(cross_encoder, "_new_reranker", fake_new)
    first = cross_encoder.build_cross_encoder_reranker(top_n=3, device="cpu", model="test-model")
    second = cross_encoder.build_cross_encoder_reranker(top_n=10, device="cpu", model="test-model")

    assert len(created) == 1
    assert first is not second
    assert first.model is second.model
    assert first.top_n == 3
    assert second.top_n == 10


def test_checkpoint_requires_matching_full_input_fingerprint(tmp_path):
    store = ExperimentStore(tmp_path, "checkpoint-test")
    store.write_checkpoint(
        "retrieval",
        "dense-cosine-k5",
        "input-fingerprint-a",
        {"result": {"dettagli": [{"task_id": "task-0"}]}, "chunks": []},
    )

    assert store.read_checkpoint(
        "retrieval", "dense-cosine-k5", "input-fingerprint-a"
    ) == {"result": {"dettagli": [{"task_id": "task-0"}]}, "chunks": []}
    assert store.read_checkpoint(
        "retrieval", "dense-cosine-k5", "input-fingerprint-b"
    ) is None



def test_phase_resume_skips_configurations_with_completed_checkpoints(
    tmp_path, monkeypatch
):
    import ragbench.experiments.phase_engines as phase_engines
    import ragbench.query_processing.factory as query_factory
    import ragbench.experiments.runner as runner
    from ragbench.core.configuration import generate_phase_configs, load_benchmark_config

    benchmark = load_benchmark_config()
    configuration_id = next(
        row["configuration_id"]
        for row in generate_phase_configs(benchmark, "query_processing")
        if row["runnable"] and row["strategy"] == "rewriting"
    )
    sample = SimpleNamespace(
        task_id="task-checkpoint",
        sample_id="task-checkpoint",
        question="A question?",
        documents=["A source document."],
        gold_variants=[],
    )
    store = ExperimentStore(tmp_path, "phase-resume")
    transform_calls = []

    class FakeTransform:
        def __init__(self):
            self.last_subquestions = ["A rewritten question?"]

        def run(self, _bundle):
            transform_calls.append("query")
            return SimpleNamespace(
                query_str="A rewritten question?",
                embedding_strs=["A rewritten question?"],
            )

    monkeypatch.setattr(
        query_factory,
        "costruisci_query_transform",
        lambda *_args, **_kwargs: FakeTransform(),
    )
    original_write_phase = phase_engines._write_phase

    def simulated_interruption(*args, **kwargs):
        raise RuntimeError("simulated interruption after checkpoint")

    # The independent query engine checkpoints task output before final phase
    # artifacts are written. Interrupt at that exact boundary.
    monkeypatch.setattr(phase_engines, "_write_phase", simulated_interruption)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run_benchmark_phase(
            "query_processing",
            [sample],
            benchmark_config=benchmark,
            configuration_ids=[configuration_id],
            store=store,
        )

    checkpoint_dir = store.root / ".checkpoints" / "query_processing"
    assert list(checkpoint_dir.glob("*.json"))
    assert transform_calls == ["query"]

    def unexpected_transform(*_args, **_kwargs):
        raise AssertionError("completed query transform must not run again")

    monkeypatch.setattr(
        query_factory,
        "costruisci_query_transform",
        unexpected_transform,
    )
    monkeypatch.setattr(phase_engines, "_write_phase", original_write_phase)
    resumed = runner.run_benchmark_phase(
        "query_processing",
        [sample],
        benchmark_config=benchmark,
        configuration_ids=[configuration_id],
        store=store,
        resume=True,
    )

    assert resumed["phase"] == "query_processing"
    assert transform_calls == ["query"]
    assert store.metadata["phase_progress"]["query_processing"]["status"] == "completed"
    assert not checkpoint_dir.exists()
    assert store.read_parquet("query_processing", "transformed_queries")[0][
        "transformed_query"
    ] == "A rewritten question?"



def test_dataset_input_fingerprint_tracks_phase_owned_content():
    from ragbench.experiments.phase_engines import _dataset_input_id

    original = SimpleNamespace(
        task_id="task-1",
        sample_id="task-1",
        question="What changed?",
        documents=["Document A"],
        gold_variants=[{"annotating_model_name": "GPT", "documents_sentences": [["gold"]]}],
        metadata={},
    )
    changed_corpus = SimpleNamespace(
        task_id="task-1",
        sample_id="task-1",
        question="What changed?",
        documents=["Document B"],
        gold_variants=[{"annotating_model_name": "GPT", "documents_sentences": [["gold"]]}],
        metadata={},
    )
    chunking_a = _dataset_input_id(
        [original], dataset_id="dataset", revision="rev-1",
        phase="chunking", model_name="embedding-model",
    )
    chunking_b = _dataset_input_id(
        [changed_corpus], dataset_id="dataset", revision="rev-1",
        phase="chunking", model_name="embedding-model",
    )
    query_a = _dataset_input_id(
        [original], dataset_id="dataset", revision="rev-1",
        phase="query_processing", model_name="llm-model",
    )
    query_b = _dataset_input_id(
        [changed_corpus], dataset_id="dataset", revision="rev-1",
        phase="query_processing", model_name="llm-model",
    )
    query_new_model = _dataset_input_id(
        [original], dataset_id="dataset", revision="rev-1",
        phase="query_processing", model_name="another-llm",
    )

    assert chunking_a != chunking_b
    assert query_a == query_b
    assert query_a != query_new_model
