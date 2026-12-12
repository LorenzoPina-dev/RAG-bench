from types import SimpleNamespace
import pytest
from ragbench_rag.pipeline.context import seleziona_con_budget_contesto

class FakeNode:
    def __init__(self, chunk_id, text):
        self.metadata = {"chunk_id": chunk_id}
        self._text = text
    def get_content(self):
        return self._text

def item(chunk_id, text):
    return SimpleNamespace(node=FakeNode(chunk_id, text), score=1.0)

def test_budget_keeps_rank_prefix_and_drops_whole_chunks():
    nodes = [item("c1", "one two"), item("c2", "three four"), item("c3", "five six")]
    selected, report = seleziona_con_budget_contesto(
        nodes, 3, token_counter=lambda value: len(value.split())
    )
    assert [row.node.metadata["chunk_id"] for row in selected] == ["c1"]
    assert report["selected_chunk_ids"] == ["c1"]
    assert report["dropped_chunk_ids"] == ["c2", "c3"]
    assert report["used_tokens"] <= report["budget_tokens"]
    assert report["truncated"] is False
    assert report["policy"] == "rank_prefix_drop_tail"
    assert nodes[0].node.get_content() == "one two"

def test_budget_counts_join_separators():
    nodes = [item("c1", "one two"), item("c2", "three")]
    selected, report = seleziona_con_budget_contesto(
        nodes, 4, token_counter=lambda value: len(value.split())
    )
    assert len(selected) == 2
    assert report["used_tokens"] == 3

def test_none_budget_preserves_candidates():
    nodes = [item("c1", "one"), item("c2", "two")]
    selected, report = seleziona_con_budget_contesto(nodes, None)
    assert selected == nodes
    assert report is None

def test_invalid_budget_is_rejected():
    with pytest.raises(ValueError, match=">= 1"):
        seleziona_con_budget_contesto([item("c1", "one")], 0)
