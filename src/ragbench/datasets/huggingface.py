"""Hugging Face dataset loading and deterministic row selection."""

from __future__ import annotations

from datasets import Dataset, load_dataset

from ragbench.config import (
    NUM_SAMPLES,
    RANDOM_SEED,
    RAGBENCH_CONFIG,
    RAGBENCH_DATASET_ID,
    RAGBENCH_DEDUP_QUESTIONS,
    RAGBENCH_REVISION,
    RAGBENCH_SPLIT,
    SAMPLING_STRATEGY,
)
from ragbench.datasets.splitting import select_indices


def load_ragbench(
    config: str = RAGBENCH_CONFIG,
    split: str = RAGBENCH_SPLIT,
    num_samples: int | None = NUM_SAMPLES,
    dataset_id: str = RAGBENCH_DATASET_ID,
    seed: int = RANDOM_SEED,
    strategy: str = SAMPLING_STRATEGY,
    revision: str | None = RAGBENCH_REVISION,
    dedup_questions: bool | None = None,
) -> Dataset:
    """Load one pinned dataset split and optionally canonicalize task variants."""
    data = load_dataset(dataset_id, config, split=split, revision=revision)
    canonicalize = (
        RAGBENCH_DEDUP_QUESTIONS and config.lower() in {"techqa", "cuad"}
        if dedup_questions is None
        else bool(dedup_questions)
    )
    if canonicalize:
        from ragbench.datasets.normalization import canonicalize_task_records

        records, _audit = canonicalize_task_records(
            data, dataset=config, split=split
        )
        data = Dataset.from_list(records)
    indices = select_indices(len(data), num_samples, seed=seed, strategy=strategy)
    return data.select(indices) if len(indices) != len(data) else data


carica_ragbench = load_ragbench
