"""LlamaIndex metadata filters used to isolate per-question corpora."""

from collections.abc import Mapping, Sequence
from typing import Any


def question_filter(question_id: int) -> Any:
    from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

    return MetadataFilters(
        filters=[ExactMatchFilter(key="question_id", value=question_id)]
    )


def filter_nodes(nodes: Sequence[Any], filters: Any = None) -> list[Any]:
    """Apply the same LlamaIndex metadata filters to an in-memory node scope."""
    scoped = list(nodes)
    if not scoped or filters is None:
        return scoped
    from llama_index.core.vector_stores.utils import build_metadata_filter_fn

    by_id = {node.node_id: node for node in scoped}
    matches = build_metadata_filter_fn(
        lambda node_id: dict(getattr(by_id[node_id], "metadata", {}) or {}),
        filters,
    )
    return [node for node in scoped if matches(node.node_id)]


def nodes_from_index(index: Any) -> list[Any]:
    """Recover searchable nodes from an index when no explicit scope is given."""
    explicit = getattr(index, "nodes", None)
    if isinstance(explicit, Sequence) and not isinstance(explicit, (str, bytes)):
        return list(explicit)
    docstore = getattr(index, "docstore", None)
    docs = getattr(docstore, "docs", None)
    if isinstance(docs, Mapping):
        return list(docs.values())
    return []
