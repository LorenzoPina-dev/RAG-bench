"""Embedding distribution and gold-alignment metrics."""
from __future__ import annotations

import math
import random
from statistics import mean
from typing import Any, Mapping, Optional, Sequence

from .common import _EPS, _metadata, descriptive_stats

def _vector(value: Any) -> Optional[list[float]]:
    try:
        output = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    return output or None

def _cosine(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) != len(b):
        return None
    na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
    if na <= _EPS or nb <= _EPS:
        return None
    return sum(x*y for x, y in zip(a, b)) / (na * nb)

def calcola_metriche_embedding_comune(
    vectors: Sequence[Any],
    *,
    n_input_texts: Optional[int] = None,
    nodes: Optional[Sequence[Any]] = None,
) -> tuple[dict[str, Any], Optional[int]]:
    """Compute vector-health metrics once, independently of annotator gold."""
    raw = list(vectors or [])
    if nodes is not None and len(nodes) != len(raw):
        raise ValueError(
            "nodes e vectors devono essere allineati uno-a-uno: "
            f"{len(nodes)} nodi vs {len(raw)} vettori."
        )
    expected_dim = None
    valid: list[list[float]] = []
    norms = []
    invalid = zero = dimension_mismatches = 0
    for value in raw:
        vector = _vector(value)
        if vector is None or any(not math.isfinite(x) for x in vector):
            invalid += 1
            continue
        if expected_dim is None:
            expected_dim = len(vector)
        if len(vector) != expected_dim:
            invalid += 1
            dimension_mismatches += 1
            continue
        norm = math.sqrt(sum(x*x for x in vector))
        norms.append(norm)
        zero += int(norm <= _EPS)
        valid.append(vector)
    n_inputs = max(0, int(n_input_texts if n_input_texts is not None else len(raw)))
    common = {
        "n_input_texts": n_inputs,
        "n_vectors": len(raw),
        "n_valid_vectors": len(valid),
        "n_missing_vectors": max(0, n_inputs - len(raw)),
        "n_unusable_input_vectors": max(0, n_inputs - len(valid)),
        "n_extra_vectors": max(0, len(raw) - n_inputs),
        "n_invalid_vectors": invalid,
        "invalid_vector_rate": invalid / len(raw) if raw else None,
        "embedding_vector_provision_rate": min(len(raw), n_inputs) / n_inputs if n_inputs else None,
        "valid_embedding_coverage_rate": min(len(valid), n_inputs) / n_inputs if n_inputs else None,
        "dimension_mismatch_count": dimension_mismatches,
        "embedding_dimension": expected_dim,
        "n_zero_vectors": zero,
        "zero_vector_rate": zero / len(valid) if valid else None,
        "vector_norm_distribution": descriptive_stats(norms),
    }
    return common, expected_dim


def calcola_metriche_embedding_gold(
    vectors: Sequence[Any],
    *,
    nodes: Optional[Sequence[Any]],
    alignment: Any,
    expected_dim: Optional[int],
) -> dict[str, Any]:
    """Compute only the gold-alignment similarity diagnostics."""
    raw = list(vectors or [])
    margin = pos_mean = neg_mean = None
    pos_n = neg_n = None
    total_pairs = pair_sample_count = valid_pair_count = None
    pair_sampling_seed = 42
    margin_reason = "ground_truth_alignment_not_available"
    alignment_valid = (
        alignment is not None
        and bool(getattr(alignment, "evaluable", False))
        and not bool(getattr(alignment, "ambiguous_gold_sentence_ids", []) or [])
        and bool(getattr(alignment, "gold_sentence_ids", []) or [])
    )
    if nodes is not None and alignment_valid:
        chunk_map = {x.chunk_id: x for x in (getattr(alignment, "chunks", []) or [])}
        gold_ids = set(getattr(alignment, "gold_sentence_ids", []) or [])
        aligned = []
        unmatched_chunk_ids = 0
        for node, value in zip(nodes, raw):
            vector = _vector(value)
            if vector is None or any(not math.isfinite(x) for x in vector) or len(vector) != expected_dim:
                continue
            chunk_id = str(_metadata(node).get("chunk_id") or "")
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                unmatched_chunk_ids += 1
                continue
            sentence_ids = {
                sid for sid, match in (chunk.sentence_matches or {}).items()
                if sid in gold_ids and match.get("status") != "none"
            }
            aligned.append((vector, sentence_ids))
        n = len(aligned)
        total_pairs = n * (n - 1) // 2
        pair_sample_count = min(total_pairs, 100_000)
        pair_sampling_seed = 42
        # Uniform deterministic sample of pair indices. This avoids the
        # quadratic-time walk through every pair when the vector set is large.
        pair_indices = (
            random.Random(pair_sampling_seed).sample(
                range(total_pairs), pair_sample_count
            )
            if pair_sample_count < total_pairs
            else list(range(total_pairs))
        )

        def pair_from_index(pair_index: int) -> tuple[int, int]:
            low, high = 0, n - 2
            while low < high:
                middle = (low + high + 1) // 2
                prefix = middle * (2 * n - middle - 1) // 2
                if prefix <= pair_index:
                    low = middle
                else:
                    high = middle - 1
            i = low
            prefix = i * (2 * n - i - 1) // 2
            return i, i + 1 + (pair_index - prefix)

        positive, negative = [], []
        valid_pair_count = 0
        for pair_index in pair_indices:
            i, j = pair_from_index(pair_index)
            score = _cosine(aligned[i][0], aligned[j][0])
            if score is None:
                continue
            valid_pair_count += 1
            (positive if aligned[i][1] & aligned[j][1] else negative).append(score)
        pos_n, neg_n = len(positive), len(negative)
        if positive and negative:
            pos_mean, neg_mean = mean(positive), mean(negative)
            margin, margin_reason = pos_mean - neg_mean, None
        elif not positive:
            margin_reason = "no_positive_gold_pairs"
        else:
            margin_reason = "no_negative_gold_pairs"
    elif alignment is not None:
        if bool(getattr(alignment, "ambiguous_gold_sentence_ids", []) or []):
            margin_reason = "ambiguous_gold_sentence_alignment"
        elif not bool(getattr(alignment, "evaluable", False)):
            margin_reason = getattr(alignment, "reason", None) or "gold_alignment_not_evaluable"
        else:
            margin_reason = "no_gold_sentence_labels"
    return {
        "positive_non_gold_similarity_gap": margin,
        "mean_positive_similarity": pos_mean,
        "mean_non_gold_pair_similarity": neg_mean,
        "n_positive_pairs": pos_n,
        "n_non_gold_pairs": neg_n,
        "positive_non_gold_similarity_gap_reason": margin_reason,
        "positive_negative_margin": margin,
        "mean_negative_similarity": neg_mean,
        "n_negative_pairs": neg_n,
        "n_vectors_without_chunk_alignment": unmatched_chunk_ids if alignment_valid and nodes is not None else None,
        "positive_negative_margin_reason": margin_reason,
        "n_total_candidate_pairs": total_pairs,
        "n_sampled_candidate_pairs": pair_sample_count,
        "n_valid_cosine_pairs": valid_pair_count,
        "pair_sampling_fraction": (
            pair_sample_count / total_pairs if pair_sample_count is not None and total_pairs else None
        ),
        "pair_sampling_seed": pair_sampling_seed if alignment_valid and nodes is not None else None,
        "pair_sampling_strategy": "uniform_without_replacement" if alignment_valid and nodes is not None else None,
        "similarity_scope": "positive_gold_overlap_vs_unlabeled_non_gold_pairs",
        "similarity_interpretation": (
            "Pairs sharing a mapped gold sentence are positive; pairs sharing none "
            "are unlabeled comparisons, not verified negatives."
        ),
    }


def calcola_metriche_embedding(
    vectors: Sequence[Any],
    *,
    n_input_texts: Optional[int] = None,
    nodes: Optional[Sequence[Any]] = None,
    alignment: Any = None,
) -> dict[str, Any]:
    """Vector validity and gold-overlap similarity metrics."""
    common, expected_dim = calcola_metriche_embedding_comune(
        vectors, n_input_texts=n_input_texts, nodes=nodes
    )
    gold = calcola_metriche_embedding_gold(
        vectors, nodes=nodes, alignment=alignment, expected_dim=expected_dim
    )
    return {**common, **gold}
