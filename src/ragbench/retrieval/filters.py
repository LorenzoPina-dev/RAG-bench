"""LlamaIndex metadata filters used to isolate per-question corpora."""

from typing import Any


def question_filter(question_id: int) -> Any:
    from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

    return MetadataFilters(
        filters=[ExactMatchFilter(key="question_id", value=question_id)]
    )
