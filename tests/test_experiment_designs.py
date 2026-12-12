import pytest

from ragbench.core.configuration import load_benchmark_config
from ragbench.experiments.ablation import ablation_configs
from ragbench.experiments.comparison import paired_differences
from ragbench.experiments.factorial import full_factorial
from ragbench.experiments.grid_search import grid_search
from ragbench.experiments.random_search import random_search
from ragbench.experiments.scheduler import (
    ordered_phases,
    schedule_phases,
    select_chunk_records,
)


def test_factorial_grid_and_seeded_random_search_are_deterministic():
    factors = {"chunk_size": [64, 128], "strategy": ["fixed", "recursive"]}

    full = list(full_factorial(factors))

    assert len(full) == 4
    assert grid_search(factors) == full
    first = random_search(factors, 3, seed=7)
    assert first == random_search(factors, 3, seed=7)
    assert len({tuple(sorted(row.items())) for row in first}) == 3


def test_ablation_and_paired_comparison_validate_their_inputs():
    baseline = {"retrieval": "dense", "top_k": 5}
    assert ablation_configs(
        baseline, {"retrieval": ["dense", "hybrid"], "top_k": [10]}
    ) == [
        baseline,
        {"retrieval": "hybrid", "top_k": 5},
        {"retrieval": "dense", "top_k": 10},
    ]

    pairs = paired_differences(
        [{"task_id": "a", "mrr": 0.5}],
        [{"task_id": "a", "mrr": 0.75}],
        id_field="task_id",
        metric_field="mrr",
    )
    assert pairs[0]["difference"] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="identical sample cohorts"):
        paired_differences(
            [{"task_id": "a", "mrr": 0.5}],
            [{"task_id": "b", "mrr": 0.75}],
            id_field="task_id",
            metric_field="mrr",
        )


def test_phase_scheduler_uses_canonical_order_and_rejects_duplicates():
    assert ordered_phases(
        ("prompting", "chunking", "retrieval"), ("chunking", "retrieval")
    ) == ("chunking", "retrieval", "prompting")
    with pytest.raises(ValueError, match="unique"):
        ordered_phases(("chunking", "chunking"), ("chunking",))

    scheduled = schedule_phases(load_benchmark_config(), ("retrieval", "chunking"))
    assert tuple(scheduled) == ("chunking", "retrieval")
    assert all(row["runnable"] for rows in scheduled.values() for row in rows)


def test_chunk_artifact_selection_prefers_recursive_profile_and_validates_ids():
    rows = [
        {
            "configuration_id": config_id,
            "metadata": {
                "chunker": chunker,
                "chunker_params": {"chunk_size": size, "chunk_overlap": overlap},
            },
        }
        for config_id, chunker, size, overlap in (
            ("recursive-small", "recursive", 64, 16),
            ("recursive-profile", "recursive", 128, 32),
            ("fixed-profile", "fixed", 128, 32),
        )
    ]

    selected_id, selected_rows = select_chunk_records(rows, preferred_size=128)

    assert selected_id == "recursive-profile"
    assert selected_rows == [rows[1]]
    with pytest.raises(ValueError, match="absent or ineligible"):
        select_chunk_records(rows, preferred_size=128, configuration_id="not-saved")
