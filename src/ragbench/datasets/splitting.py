"""Deterministic task-cohort selection for chunk-size comparisons."""
from __future__ import annotations

import random
from typing import Any, Iterable, Mapping


def select_indices(
    size: int,
    num_samples: int | None = None,
    seed: int = 42,
    strategy: str = "seeded",
) -> list[int]:
    """Return stable sample indices for ``seeded``, ``first`` or ``all``."""
    if size <= 0:
        return []
    if num_samples is None or num_samples <= 0 or num_samples >= size:
        return list(range(size))
    if strategy == "all":
        return list(range(size))
    if strategy == "first":
        return list(range(num_samples))
    if strategy != "seeded":
        raise ValueError(f"Unknown sampling strategy {strategy!r}.")
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    return sorted(indices[:num_samples])


seleziona_indici = select_indices


def select_common_cohort(
    chunk_counts: Mapping[str, Mapping[str, int]],
    evaluable_task_ids: Iterable[str],
    *,
    min_chunks: int = 20,
) -> dict[str, Any]:
    """Intersect gold-evaluable tasks passing every per-task chunk threshold."""
    if min_chunks < 1:
        raise ValueError("min_chunks deve essere >= 1")
    if not chunk_counts:
        raise ValueError("chunk_counts non può essere vuoto")

    evaluable = set(map(str, evaluable_task_ids))
    all_tasks = set(evaluable)
    for counts in chunk_counts.values():
        all_tasks.update(map(str, counts.keys()))

    eligible_by_config: dict[str, set[str]] = {}
    under_min_by_config: dict[str, list[str]] = {}
    for name, counts in chunk_counts.items():
        eligible = {
            task_id for task_id in all_tasks
            if int(counts.get(task_id, 0) or 0) >= min_chunks
        }
        eligible_by_config[name] = eligible
        under_min_by_config[name] = sorted(all_tasks - eligible)

    common = set(evaluable)
    for eligible in eligible_by_config.values():
        common.intersection_update(eligible)

    excluded = {}
    for task_id in sorted(all_tasks - common):
        reasons = []
        if task_id not in evaluable:
            reasons.append("gold_not_evaluable_or_conflicted")
        for name, counts in chunk_counts.items():
            n_chunks = int(counts.get(task_id, 0) or 0)
            if n_chunks < min_chunks:
                reasons.append(f"below_min_chunks:{name}:{n_chunks}")
        excluded[task_id] = reasons

    return {
        "min_chunks_per_task": min_chunks,
        "task_universe": sorted(all_tasks),
        "evaluable_task_ids": sorted(evaluable),
        "eligible_by_config": {name: sorted(ids) for name, ids in eligible_by_config.items()},
        "under_min_by_config": under_min_by_config,
        "common_cohort": sorted(common),
        "common_cohort_size": len(common),
        "excluded": excluded,
        "exclusion_rate": (len(all_tasks) - len(common)) / len(all_tasks) if all_tasks else 0.0,
    }


def select_individual_cohorts(
    chunk_counts: Mapping[str, Mapping[str, int]],
    evaluable_task_ids: Iterable[str],
    *,
    min_chunks: int = 20,
) -> dict[str, list[str]]:
    evaluable = set(map(str, evaluable_task_ids))
    return {
        name: sorted(
            str(task_id) for task_id, count in counts.items()
            if str(task_id) in evaluable and int(count) >= min_chunks
        )
        for name, counts in chunk_counts.items()
    }
