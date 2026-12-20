"""Query-processing metrics."""
from __future__ import annotations

from itertools import combinations
from statistics import mean
from typing import Any, Optional, Sequence

from .common import _words

def calcola_metriche_query_processing(
    original_query: str, transformed_query: str,
    subquestions: Optional[Sequence[str]],
    subquery_result_ids: Optional[Sequence[Sequence[str]]],
) -> dict[str, Any]:
    """Expansion ratio uses normalized word-token counts; subquery duplicates
    count repeated unique chunk IDs across distinct subquery result lists.
    """
    original, transformed = _words(original_query), _words(transformed_query)
    questions = [str(q).strip() for q in (subquestions or []) if str(q).strip()]
    normalized_questions = [" ".join(_words(q)) for q in questions]
    unique_questions = list(dict.fromkeys(normalized_questions))
    duplicate_queries = len(normalized_questions) - len(unique_questions)
    result_lists = [
        list(dict.fromkeys(str(x) for x in ids if x not in (None, "")))
        for ids in (subquery_result_ids or [])
    ]
    occurrences = sum(len(x) for x in result_lists)
    unique_ids = set(x for ids in result_lists for x in ids)
    duplicates = max(0, occurrences - len(unique_ids))
    subquery_tokens = sum(len(_words(q)) for q in questions)

    pairwise_jaccard = []
    pairwise_overlap = []
    for left_index, right_index in combinations(range(len(result_lists)), 2):
        left, right = set(result_lists[left_index]), set(result_lists[right_index])
        union = left | right
        intersection = left & right
        pairwise_jaccard.append(len(intersection) / len(union) if union else 0.0)
        pairwise_overlap.append(len(intersection) / min(len(left), len(right)) if min(len(left), len(right)) else 0.0)

    seen_before: set[str] = set()
    subquery_details = []
    for index, ids in enumerate(result_lists):
        current = set(ids)
        marginal = current - seen_before
        subquery_details.append({
            "subquery_index": index,
            "result_count": len(ids),
            "marginal_unique_result_count": len(marginal),
            "marginal_unique_contribution_rate": len(marginal) / len(ids) if ids else None,
            "overlap_with_previous_subqueries": len(current & seen_before),
        })
        seen_before.update(current)

    return {
        "original_query_tokens": len(original), "transformed_query_tokens": len(transformed),
        "query_token_delta": len(transformed) - len(original),
        "query_expansion_ratio": len(transformed) / len(original) if original else None,
        "number_generated_subqueries": len(unique_questions),
        "number_generated_subqueries_raw": len(questions),
        "duplicate_subquery_count": duplicate_queries,
        "duplicate_subquery_rate": duplicate_queries / len(questions) if questions else None,
        "subquery_token_count_total": subquery_tokens,
        "subquery_expansion_ratio": subquery_tokens / len(original) if original else None,
        "subquery_result_occurrences": occurrences, "subquery_unique_result_count": len(unique_ids),
        "duplicate_results_across_subqueries": duplicates,
        "duplicate_result_rate_across_subqueries": duplicates / occurrences if occurrences else None,
        "subquery_result_overlap_rate": duplicates / occurrences if occurrences else None,
        "pairwise_subquery_result_jaccard_mean": mean(pairwise_jaccard) if pairwise_jaccard else None,
        "pairwise_subquery_result_overlap_mean": mean(pairwise_overlap) if pairwise_overlap else None,
        "subquery_details": subquery_details,
        # Expansion, HyDE and decomposition intentionally keep query_str
        # unchanged while altering the strings used for query embeddings.
        # Include those generated strings when reporting whether processing
        # actually changed the downstream retrieval input.
        "query_transform_changed": (
            " ".join(original) != " ".join(transformed)
            or any(
                " ".join(_words(question)) != " ".join(original)
                for question in questions
            )
        ),
    }
