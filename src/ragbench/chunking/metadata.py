"""Stable chunk identifiers and source-provenance metadata helpers."""

from __future__ import annotations

from llama_index.core.schema import BaseNode


def assign_chunk_ids(nodes: list[BaseNode]) -> list[BaseNode]:
    counters: dict[int, int] = {}
    for node in nodes:
        metadata = node.metadata
        question_id = int(metadata.get("question_id", -1))
        index = counters.get(question_id, 0)
        task_id = str(metadata.get("task_id") or "")
        config_hash = str(metadata.get("config_hash") or "")
        config_suffix = f"_{config_hash[:10]}" if config_hash else ""
        prefix = f"task_{task_id[:20]}{config_suffix}" if task_id else f"q{question_id}{config_suffix}"
        metadata["chunk_id"] = f"{prefix}_c{index}"
        metadata.setdefault("corpus_id", f"q{question_id}")
        counters[question_id] = index + 1
    return nodes


assegna_chunk_ids = assign_chunk_ids
