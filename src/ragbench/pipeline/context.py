"""Context selection under a deterministic token budget."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def seleziona_con_budget_contesto(
    nodi: List[Any],
    budget_tokens: Optional[int],
    token_counter=None,
) -> tuple[List[Any], Optional[Dict[str, Any]]]:
    """Apply a deterministic rank-prefix context budget without truncation.

    The first chunk that would exceed the budget and every lower-ranked chunk
    are dropped. Token count is measured on the joined context, including the
    two-newline separators used by the context assembly. The source chunks are
    never edited.
    """
    if budget_tokens is None:
        return list(nodi), None
    if budget_tokens < 1:
        raise ValueError("context_budget_tokens deve essere >= 1")

    if token_counter is None:
        from ragbench.chunking import conta_token
        token_counter = conta_token

    selected = []
    dropped = []
    selected_texts = []
    for node_with_score in nodi:
        node = getattr(node_with_score, "node", node_with_score)
        chunk_text = node.get_content()
        candidate_texts = [*selected_texts, chunk_text]
        candidate_context = "\n\n".join(candidate_texts)
        candidate_tokens = int(token_counter(candidate_context))
        chunk_id = str((getattr(node, "metadata", {}) or {}).get("chunk_id") or "")
        if candidate_tokens > budget_tokens:
            dropped = [
                str((getattr(getattr(item, "node", item), "metadata", {}) or {}).get("chunk_id") or "")
                for item in nodi[len(selected):]
            ]
            break
        selected.append(node_with_score)
        selected_texts.append(chunk_text)

    used_tokens = int(token_counter("\n\n".join(selected_texts))) if selected_texts else 0
    report = {
        "budget_tokens": int(budget_tokens),
        "used_tokens": used_tokens,
        "remaining_tokens": max(0, int(budget_tokens) - used_tokens),
        "selected_chunk_ids": [
            str((getattr(getattr(item, "node", item), "metadata", {}) or {}).get("chunk_id") or "")
            for item in selected
        ],
        "dropped_chunk_ids": dropped,
        "policy": "rank_prefix_drop_tail",
        "truncated": False,
        "tokenizer": "LlamaIndex get_tokenizer (tiktoken cl100k_base)",
    }
    return selected, report
