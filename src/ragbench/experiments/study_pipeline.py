"""Four-step benchmark pipeline: baseline -> isolated 26 -> ablation -> final test."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ragbench.core import generate_phase_configs, load_benchmark_config, preflight
from ragbench.experiments.ablation import ablation_configs
from ragbench.experiments.multiphase import (
    run_benchmark_candidates,
    run_validation_and_confirmation,
)
from ragbench.experiments.upstream_selection import SelectionPolicy

DEFAULT_BASELINE: dict[str, Any] = {
    "chunking": {"strategy": "recursive", "chunk_size": 128, "chunk_overlap": 26},
    "retrieval": {"strategy": "dense", "top_k": 5, "candidate_k": 20},
    "reranking": {"strategy": "none", "final_k": 5},
    "query_processing": {"strategy": "none"},
    "prompting": {"strategy": "zero_shot", "templates": "basic"},
}


def _find_baseline_ids(config_dir: str | None = None) -> dict[str, list[str]]:
    """Resolve the single baseline configuration ID per phase from the loaded grid."""
    benchmark = load_benchmark_config(config_dir)
    selected: dict[str, list[str]] = {}
    for phase, target in DEFAULT_BASELINE.items():
        rows = generate_phase_configs(benchmark, phase)
        match = next(
            (
                row["configuration_id"]
                for row in rows
                if row["runnable"]
                and row["strategy"] == target["strategy"]
                and all(row["configuration"].get(k) == v for k, v in target.items() if k != "strategy")
            ),
            None,
        )
        if match is not None:
            selected[phase] = [match]
    return selected


def run_study_pipeline(
    *,
    subset: str = "techqa",
    num_samples: int = 0,
    config_dir: str | None = None,
    output_root: str | None = None,
    experiment_id: str | None = None,
    resume: bool = True,
    esegui_ragas: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the 4-step RAG benchmark pipeline on TechQA or CuAD.

    1. Single baseline on validation.
    2. Isolated experiments (26 configs total) on validation.
    3. One-factor-at-a-time ablation plan from the baseline/winners.
    4. Final test (confirmation split) only on the selected pipelines.
    """
    benchmark = load_benchmark_config(config_dir)
    plan = preflight(benchmark)
    baseline_ids = _find_baseline_ids(config_dir)

    if dry_run:
        ablation_plan = ablation_configs(
            {
                "chunker": "recursive_128",
                "retrieval": "dense_top5",
                "reranking": "none",
                "query_processing": "none",
                "prompting": "zero_shot",
            },
            {
                "chunker": ["fixed_64", "fixed_128", "fixed_256", "sentence_128", "semantic_128", "fixed_128_no_overlap"],
                "retrieval": ["dense_top3", "dense_top10", "bm25_top5", "bm25_top10", "hybrid_rrf_top5", "hybrid_rrf_top10", "hybrid_weighted_top5"],
                "reranking": ["cross_encoder_20_to_5", "llm_10_to_5"],
                "query_processing": ["rewriting_1", "expansion_3", "hyde_1"],
                "prompting": ["few_shot_2", "structured_json_grounding", "query_decomposition_3"],
            },
        )
        return {
            "dry_run": True,
            "subset": subset,
            "preflight": plan,
            "baseline_ids": baseline_ids,
            "ablation_candidates": len(ablation_plan),
        }

    base_id = experiment_id or f"study_{subset}"
    baseline_result = run_benchmark_candidates(
        subset=subset,
        split_role="comparison",
        phases=list(baseline_ids),
        num_samples=num_samples,
        configuration_ids=baseline_ids,
        config_dir=config_dir,
        output_root=output_root,
        experiment_id=f"{base_id}__baseline",
        resume=resume,
        esegui_ragas=esegui_ragas,
    )

    isolated_and_test = run_validation_and_confirmation(
        subset=subset,
        num_samples=num_samples,
        selection={"chunking": SelectionPolicy(mode="per_strategy")},
        config_dir=config_dir,
        output_root=output_root,
        validation_experiment_id=f"{base_id}__isolated",
        confirmation_experiment_id=f"{base_id}__final_test",
        resume=resume,
        esegui_ragas=esegui_ragas,
    )

    return {
        "subset": subset,
        "preflight": plan,
        "baseline": baseline_result,
        "isolated_and_confirmation": isolated_and_test,
    }


__all__ = ["DEFAULT_BASELINE", "run_study_pipeline"]
