from types import SimpleNamespace

import pytest

from ragbench_rag.pipeline.executor import PipelineRAG


def test_pipeline_rejects_candidate_from_another_task():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    foreign = SimpleNamespace(
        metadata={"question_id": 0, "task_id": "task-foreign"}
    )
    with pytest.raises(RuntimeError, match="task_id"):
        pipeline._verifica_isolamento_task([foreign], 0)


def test_pipeline_fails_closed_when_task_provenance_is_missing():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    missing = SimpleNamespace(metadata={"question_id": 0})
    with pytest.raises(RuntimeError, match="task_id"):
        pipeline._verifica_isolamento_task([missing], 0)


def test_pipeline_rejects_candidate_from_another_question():
    pipeline = object.__new__(PipelineRAG)
    pipeline._task_ids = {0: "task-expected"}
    foreign = SimpleNamespace(
        metadata={"question_id": 1, "task_id": "task-expected"}
    )
    with pytest.raises(RuntimeError, match="question_id"):
        pipeline._verifica_isolamento_task([foreign], 0)
