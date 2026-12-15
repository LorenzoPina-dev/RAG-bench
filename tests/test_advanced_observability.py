from types import SimpleNamespace

from llama_index.core.callbacks.schema import CBEventType, EventPayload

from ragbench.experiments.dashboard_studio import load_node_task_records
from ragbench.experiments.lineage import (
    mark_running_configuration_nodes_failed,
    record_configuration_node,
    start_configuration_node,
)
from ragbench.experiments.phase_engines import (
    _embedding_resource_snapshot,
    _inspect_embedding_model,
)
from ragbench.pipeline.prompt_capture import PromptCaptureHandler
from ragbench.storage.manager import ExperimentStore


def test_prompt_capture_records_exact_formatted_prompt_and_llm_completion():
    handler = PromptCaptureHandler()
    handler.start_capture()
    prompt = "Context:\nAlpha\nQuestion: What is alpha?\nAnswer:"
    handler.on_event_start(
        CBEventType.LLM,
        {
            EventPayload.PROMPT: prompt,
            EventPayload.TEMPLATE: "context_aware",
            EventPayload.TEMPLATE_VARS: {"context_str": "Alpha", "query_str": "What is alpha?"},
            EventPayload.MODEL_NAME: "fixed-local-llm",
        },
        event_id="llm-event-1",
        parent_id="synthesize-event",
    )
    handler.on_event_end(
        CBEventType.LLM,
        {EventPayload.COMPLETION: "Alpha is the supplied context."},
        event_id="llm-event-1",
    )

    records = handler.stop_capture()

    assert len(records) == 1
    assert records[0]["prompt_text"] == prompt
    assert records[0]["template"] == "context_aware"
    assert records[0]["template_vars"]["query_str"] == "What is alpha?"
    assert records[0]["model_name"] == "fixed-local-llm"
    assert records[0]["llm_response"] == "Alpha is the supplied context."
    assert records[0]["capture_source"] == "llama_index.formatted_prompt"


def test_prompt_capture_records_chat_messages_without_reconstructing_prompt():
    handler = PromptCaptureHandler()
    handler.start_capture()
    handler.on_event_start(
        CBEventType.LLM,
        {
            EventPayload.MESSAGES: [
                SimpleNamespace(role=SimpleNamespace(value="system"), content="Use context only."),
                {"role": "user", "content": "Question: What is alpha?"},
            ],
        },
        event_id="llm-chat-1",
    )

    records = handler.stop_capture()

    assert len(records) == 1
    assert records[0]["prompt_text"] is None
    assert records[0]["capture_source"] == "llama_index.chat_messages"
    assert records[0]["messages"] == [
        {"role": "system", "content": "Use context only."},
        {"role": "user", "content": "Question: What is alpha?"},
    ]


def test_embedding_model_inspection_reports_revision_and_real_tokenizer_truncation():
    class Tokenizer:
        init_kwargs = {"_commit_hash": "revision-abc123"}
        name_or_path = "org/model"

        def encode(self, text, add_special_tokens=True):
            return str(text).split()

    tokenizer = Tokenizer()
    model_config = SimpleNamespace(
        _commit_hash="revision-abc123",
        _name_or_path="org/model",
    )
    module = SimpleNamespace(
        tokenizer=tokenizer,
        auto_model=SimpleNamespace(config=model_config),
    )

    class InnerModel:
        max_seq_length = 8

        @staticmethod
        def _first_module():
            return module

    model = SimpleNamespace(_model=InnerModel(), device="cpu")
    diagnostics, tokens = _inspect_embedding_model(
        model,
        "org/model",
        ["one two three", "one two three four five six seven eight nine"],
    )

    assert diagnostics["model_revision"] == "revision-abc123"
    assert diagnostics["model_revision_status"] == "resolved"
    assert diagnostics["model_identifier"] == "org/model"
    assert diagnostics["max_input_tokens"] == 8
    assert tokens["one two three"]["would_truncate"] is False
    assert tokens["one two three four five six seven eight nine"]["input_tokens"] == 9
    assert tokens["one two three four five six seven eight nine"]["would_truncate"] is True


def test_embedding_resource_snapshot_has_explicit_memory_fields():
    snapshot = _embedding_resource_snapshot()
    assert "process_rss_bytes" in snapshot
    assert "process_vms_bytes" in snapshot
    assert "cuda_available" in snapshot
    assert "cuda_memory_allocated_bytes" in snapshot
    assert "cuda_memory_reserved_bytes" in snapshot


def test_lineage_tracks_running_completed_and_failed_transitions(tmp_path):
    store = ExperimentStore(tmp_path, "incremental-dag")
    row = {
        "configuration_id": "dense-top20",
        "configuration": {"strategy": "dense", "top_k": 20},
    }
    running = start_configuration_node(
        store,
        phase="retrieval",
        row=row,
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
    )
    started_at = running["timestamps"]["started_at"]
    assert running["status"] == "running"
    assert [event["status"] for event in running["events"]] == ["running"]

    completed = record_configuration_node(
        store,
        phase="retrieval",
        configuration_id="dense-top20",
        configuration=row["configuration"],
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
        output_artifact_ids=["candidate-artifact"],
        metrics_artifact_id="metrics-artifact",
        status="completed",
    )
    assert completed["status"] == "completed"
    assert completed["timestamps"]["started_at"] == started_at
    assert [event["status"] for event in completed["events"]] == ["running", "completed"]

    failed_row = {
        "configuration_id": "sparse-bm25",
        "configuration": {"strategy": "sparse", "top_k": 20},
    }
    start_configuration_node(
        store,
        phase="retrieval",
        row=failed_row,
        input_artifact_ids=["chunk-artifact"],
    )
    failed = mark_running_configuration_nodes_failed(
        store, phase="retrieval", error=RuntimeError("BM25 index failed")
    )
    assert len(failed) == 1
    failed_node = store.metadata["lineage_nodes"][failed[0]]
    assert failed_node["status"] == "failed"
    assert "BM25 index failed" in failed_node["failure_reason"]
    assert [event["status"] for event in failed_node["events"]] == ["running", "failed"]


def test_dashboard_loads_task_level_metrics_for_selected_dag_node(tmp_path):
    store = ExperimentStore(tmp_path, "task-inspector")
    metrics = [
        {
            "experiment_id": store.experiment_id,
            "example_id": "task-1",
            "phase": "retrieval",
            "configuration_id": "dense-top20",
            "status": "completed",
            "execution_time": 0.125,
            "metrics": {"retrieval": {"mrr": 0.8}},
        },
        {
            "experiment_id": store.experiment_id,
            "example_id": "task-2",
            "phase": "retrieval",
            "configuration_id": "dense-top20",
            "status": "completed",
            "execution_time": 0.250,
            "metrics": {"retrieval": {"mrr": 0.5}},
        },
    ]
    metrics_id = store.write_parquet(
        "retrieval",
        "metrics_dense-top20",
        metrics,
        configuration_id="dense-top20",
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
    )
    prompts = [
        {
            "example_id": "task-1",
            "rendered_prompts": [{"prompt_text": "The exact LLM prompt for task 1"}],
            "prompt_capture_status": "captured",
        },
        {
            "example_id": "task-2",
            "rendered_prompts": [{"prompt_text": "The exact LLM prompt for task 2"}],
            "prompt_capture_status": "captured",
        },
    ]
    prompts_id = store.write_parquet(
        "retrieval",
        "prompts_dense-top20",
        prompts,
        configuration_id="dense-top20",
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
    )
    node = record_configuration_node(
        store,
        phase="retrieval",
        configuration_id="dense-top20",
        configuration={"strategy": "dense", "top_k": 20},
        input_artifact_ids=["chunk-artifact", "embedding-artifact"],
        output_artifact_ids=[metrics_id, prompts_id],
        metrics_artifact_id=metrics_id,
        status="completed",
    )

    tasks = load_node_task_records(
        tmp_path, store.experiment_id, node["node_id"]
    )

    assert [row["task_id"] for row in tasks] == ["task-1", "task-2"]
    assert tasks[0]["execution_time_s"] == 0.125
    assert '"mrr":0.8' in tasks[0]["metrics"]
    assert tasks[1]["_record"]["metrics"]["retrieval"]["mrr"] == 0.5
    assert tasks[0]["_record"]["task_artifacts"]["prompts_dense-top20"]["rendered_prompts"][0]["prompt_text"] == (
        "The exact LLM prompt for task 1"
    )



def test_embedding_phase_persists_batches_revision_and_separate_gold_annotators(
    tmp_path, monkeypatch
):
    from ragbench.core.configuration import load_benchmark_config
    import ragbench.config as runtime
    import ragbench.experiments.phase_engines as phase_engines
    import ragbench.integrations.llamaindex.models as embedding_models
    import ragbench.storage.chunk_cache as chunk_cache

    benchmark = load_benchmark_config()
    model_name = benchmark.settings.embedding_model
    monkeypatch.setattr(runtime, "EMBED_MODEL", model_name)

    class Tokenizer:
        init_kwargs = {"_commit_hash": "revision-test-123"}
        name_or_path = model_name
        model_max_length = 16

        @staticmethod
        def encode(text, add_special_tokens=True):
            return str(text).split()

    tokenizer = Tokenizer()
    model_config = SimpleNamespace(
        _commit_hash="revision-test-123",
        _name_or_path=model_name,
    )
    module = SimpleNamespace(
        tokenizer=tokenizer,
        auto_model=SimpleNamespace(config=model_config),
    )

    class InnerModel:
        max_seq_length = 16

        @staticmethod
        def _first_module():
            return module

    class FakeEmbeddingModel:
        _model = InnerModel()
        device = "cpu"

        @staticmethod
        def get_text_embedding_batch(texts):
            return [[0.25, float(len(text.split()))] for text in texts]

        @staticmethod
        def get_query_embedding(text):
            return [0.25, float(len(str(text).split()))]

    monkeypatch.setattr(embedding_models, "get_embed_model", lambda: FakeEmbeddingModel())
    monkeypatch.setattr(chunk_cache, "carica_embedding", lambda text, model: None)
    monkeypatch.setattr(chunk_cache, "salva_embedding", lambda text, model, vector: None)

    class FakeAlignmentEngine:
        def __init__(self, samples):
            self.samples = samples

        @staticmethod
        def align_index(question_id, nodes, gold_variant=None):
            label = (
                gold_variant.get("annotating_model_name")
                if gold_variant is not None
                else "canonical"
            )
            return SimpleNamespace(
                annotator=label,
                chunks=list(nodes),
                gold_chunk_ids=["chunk-1"],
            )

    monkeypatch.setattr(
        "ragbench.evaluation.validation.GroundTruthAlignmentEngine",
        FakeAlignmentEngine,
    )
    monkeypatch.setattr(
        phase_engines,
        "calcola_metriche_embedding",
        lambda vectors, **kwargs: {
            "vector_count": len(vectors),
            "annotator_marker": kwargs["alignment"].annotator,
        },
    )

    sample = SimpleNamespace(
        task_id="task-embedding-1",
        sample_id="sample-embedding-1",
        question="What is in this passage?",
        documents=["hello world from the embedding test"],
        gold_variants=[
            {"sample_id": "gpt-gold", "annotating_model_name": "GPT"},
            {"sample_id": "claude-gold", "annotating_model_name": "Claude"},
        ],
    )
    chunk_records = [{
        "configuration_id": "chunk-config-1",
        "chunk_id": "chunk-1",
        "task_id": sample.task_id,
        "question_id": 0,
        "text": "hello world",
        "metadata": {
            "chunk_id": "chunk-1",
            "task_id": sample.task_id,
            "question_id": 0,
            "doc_idx": 0,
            "document_id": "doc-1",
            "sentence_ids": ["sentence-1"],
        },
    }]
    store = ExperimentStore(tmp_path, "embedding-observability")

    phase_engines.run_embedding_phase(
        [sample],
        chunk_records,
        benchmark_config=benchmark,
        configuration_ids=None,
        store=store,
        input_artifact_id="chunk-artifact-1",
        resume=False,
    )

    vectors = store.read_parquet("embedding", "vectors")
    batches = store.read_parquet("embedding", "batches")
    metrics = store.read_parquet("embedding", "metrics")
    summary = store.read_parquet("embedding", "configuration_summary")[0]
    by_annotator = metrics[0]["metrics"]["embedding"]["by_annotator"]

    assert len(vectors) == 1
    assert vectors[0]["embedding_model_revision"] == "revision-test-123"
    assert vectors[0]["embedding_config_hash"]
    assert vectors[0]["input_token_count"] == 2
    assert vectors[0]["would_truncate"] is False
    assert len(batches) == 1
    assert batches[0]["batch_input_texts"] == 1
    assert batches[0]["texts_per_second"] is not None
    assert batches[0]["resources_before"]["process_rss_bytes"] is None or (
        batches[0]["resources_before"]["process_rss_bytes"] > 0
    )
    assert set(by_annotator) == {"GPT", "Claude"}
    assert by_annotator["GPT"]["annotator_marker"] == "GPT"
    assert by_annotator["Claude"]["annotator_marker"] == "Claude"
    assert summary["model_revision"] == "revision-test-123"
    assert summary["batch_count"] == 1
    query_vectors = store.read_parquet("embedding", "query_vectors")
    assert len(query_vectors) == 1
    assert query_vectors[0]["query_embedding_method"] == "get_query_embedding"
    assert query_vectors[0]["status"] == "completed"
    assert by_annotator["GPT"]["query_gold_similarity"]["status"] == "completed"
    assert by_annotator["GPT"]["query_gold_similarity"]["retrieval_performed"] is False
    assert by_annotator["Claude"]["query_gold_similarity"]["status"] == "completed"
    assert metrics[0]["metrics"]["embedding"]["query_gold_similarity_scope"] == (
        "diagnostic_only_no_retrieval_or_ranking"
    )
