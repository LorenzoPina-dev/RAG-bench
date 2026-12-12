"""Reranking quality and ranking-change metrics."""
from __future__ import annotations

import math
from itertools import combinations
from statistics import mean
from typing import Any, Optional, Sequence

def _kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        return None
    concordant = discordant = ties_x = ties_y = 0
    for i, j in combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            ties_x += 1
        elif b == 0:
            ties_y += 1
        elif a * b > 0:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None

def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        return None
    def ranks(values):
        order = sorted((value, i) for i, value in enumerate(values))
        output = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and order[end][0] == order[start][0]:
                end += 1
            rank = ((start + 1) + end) / 2
            for _, index in order[start:end]:
                output[index] = rank
            start = end
        return output
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    dx, dy = [v - mx for v in rx], [v - my for v in ry]
    denominator = math.sqrt(sum(v*v for v in dx) * sum(v*v for v in dy))
    return sum(a*b for a, b in zip(dx, dy)) / denominator if denominator else None

def calcola_metriche_reranking(
    candidate_ids: Optional[Sequence[str]], selected_ids: Optional[Sequence[str]], *, k: int,
) -> dict[str, Any]:
    """Compare initial and reranked order without inventing dropped-item ranks.

    Rank correlations and rank displacement use only candidates retained in
    both initial and reranked lists. Top-k set overlap and retention measure
    candidate selection separately.
    """
    if k < 1:
        raise ValueError("K deve essere >= 1")
    candidates = list(dict.fromkeys(str(x) for x in (candidate_ids or []) if x not in (None, "")))
    selected_raw = [str(x) for x in (selected_ids or []) if x not in (None, "")]
    selected = list(dict.fromkeys(selected_raw))
    pool = set(candidates)
    outside = [x for x in selected if x not in pool]
    valid = [x for x in selected if x in pool]
    n = len(candidates)
    result = {
        "candidate_pool_size": n, "final_retrieved_count": len(valid),
        "selected_unique_count": len(selected), "duplicate_selected_count": len(selected_raw) - len(selected),
        "selected_outside_candidate_pool_count": len(outside),
        "reranker_pool_integrity": not outside,
        "retained_candidate_fraction": len(valid) / n if n else None, "top_k": k,
        "top_k_jaccard": None,
        "top_k_overlap_count": None,
        "top_k_retention_precision": None,
        "top_k_retention_recall": None,
        "kendall_tau_b_retained_candidates": None,
        "spearman_rank_correlation_retained_candidates": None,
        "n_common_candidates": len(valid),
        "rank_correlation_scope": "intersection_of_initial_and_reranked_candidate_sets",
        "mean_absolute_rank_displacement_retained": None, "reranking_reason": None,
    }
    if not n:
        result["reranking_reason"] = "empty_candidate_pool"
        return result
    if outside:
        result["reranking_reason"] = "selected_chunk_outside_candidate_pool"
        return result
    base_top, new_top = set(candidates[:k]), set(valid[:k])
    union = base_top | new_top
    result["top_k_jaccard"] = len(base_top & new_top) / len(union) if union else 1.0
    # Keep absolute positions in the original candidate pool. Compressing
    # ranks after removing candidates hides real movement (e.g. original rank
    # 20 becoming reranked rank 1 would incorrectly look like rank 1 -> 1).
    retained_initial_rank = {x: i + 1 for i, x in enumerate(candidates)}
    retained_reranked_rank = {x: i + 1 for i, x in enumerate(valid)}
    retained_initial_ranks = [retained_initial_rank[x] for x in valid]
    retained_reranked_ranks = [retained_reranked_rank[x] for x in valid]
    result["top_k_overlap_count"] = len(base_top & new_top)
    result["top_k_retention_precision"] = (
        len(base_top & new_top) / len(new_top) if new_top else None
    )
    result["top_k_retention_recall"] = (
        len(base_top & new_top) / len(base_top) if base_top else None
    )
    result["kendall_tau_b_retained_candidates"] = _kendall_tau_b(
        retained_initial_ranks, retained_reranked_ranks
    )
    result["spearman_rank_correlation_retained_candidates"] = _spearman(
        retained_initial_ranks, retained_reranked_ranks
    )
    result["mean_absolute_rank_displacement_retained"] = (
        mean(abs(retained_initial_rank[x] - retained_reranked_rank[x]) for x in valid)
        if valid else None
    )
    return result
