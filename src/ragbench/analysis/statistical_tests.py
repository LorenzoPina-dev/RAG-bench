"""Paired bootstrap procedures with explicit cluster handling."""
from __future__ import annotations

import math
import random
from collections import Counter
from statistics import mean, median, stdev
from typing import Any, Mapping, Sequence


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def summarize(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if _finite(v)]
    if not clean:
        return {
            "n": 0, "mean": None, "median": None, "std": None,
            "min": None, "max": None, "p25": None, "p50": None,
            "p75": None, "p90": None, "p95": None,
        }
    ordered = sorted(clean)

    def percentile(p: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        position = (len(ordered) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    return {
        "n": len(clean), "mean": mean(clean), "median": median(clean),
        "std": stdev(clean) if len(clean) > 1 else 0.0,
        "min": ordered[0], "max": ordered[-1],
        "p25": percentile(0.25), "p50": percentile(0.50),
        "p75": percentile(0.75), "p90": percentile(0.90),
        "p95": percentile(0.95),
    }


def _validate_bootstrap(n_boot: int, alpha: float) -> None:
    if n_boot < 1:
        raise ValueError("n_boot deve essere >= 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha deve essere compreso tra 0 e 1")


def _validate_finite_pairs(values_a: Mapping[str, float], values_b: Mapping[str, float]) -> None:
    invalid = [
        task for task in values_a
        if not _finite(values_a[task]) or not _finite(values_b[task])
    ]
    if invalid:
        raise ValueError(f"Valori non finiti per {len(invalid)} task appaiati")


def _paired_effect_size(values: Sequence[float]) -> dict[str, float | None]:
    """Paired standardized effect (Cohen dz) and Hedges small-sample correction."""
    clean = [float(value) for value in values if _finite(value)]
    if len(clean) < 2:
        return {"cohens_dz": None, "hedges_gz": None}
    spread = stdev(clean)
    dz = 0.0 if spread == 0 and mean(clean) == 0 else (
        mean(clean) / spread if spread > 0 else None
    )
    correction = 1.0 - 3.0 / (4.0 * len(clean) - 5.0) if len(clean) > 2 else None
    return {
        "cohens_dz": dz,
        "hedges_gz": dz * correction if dz is not None and correction is not None else None,
    }


def _ci(draws: list[float], alpha: float) -> tuple[float, float]:
    if not draws:
        raise ValueError("Nessuna replica bootstrap valida")
    ordered = sorted(draws)

    def percentile(p: float) -> float:
        position = (len(ordered) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    return percentile(alpha / 2), percentile(1 - alpha / 2)


def paired_bootstrap(
    values_a: Mapping[str, float], values_b: Mapping[str, float],
    *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42,
) -> dict[str, Any]:
    """Paired task-level bootstrap; delta is B minus A."""
    if set(values_a) != set(values_b):
        raise ValueError("Paired bootstrap richiede gli stessi task_id")
    _validate_bootstrap(n_boot, alpha)
    _validate_finite_pairs(values_a, values_b)
    ids = sorted(values_a)
    if not ids:
        raise ValueError("Nessun task appaiato")
    deltas = [float(values_b[i]) - float(values_a[i]) for i in ids]
    rng = random.Random(seed)
    draws = [mean(deltas[rng.randrange(len(deltas))] for _ in deltas) for _ in range(n_boot)]
    low, high = _ci(draws, alpha)
    return {
        **summarize(deltas), **_paired_effect_size(deltas),
        "delta_mean": mean(deltas), "ci_low": low, "ci_high": high,
        "confidence": 1 - alpha, "bootstrap_unit": "task_id", "n_boot": n_boot,
    }


def paired_cluster_bootstrap(
    values_a: Mapping[str, float], values_b: Mapping[str, float],
    cluster_by_task: Mapping[str, str],
    *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42,
) -> dict[str, Any]:
    """Resample clusters with replacement and retain all tasks in sampled clusters."""
    if set(values_a) != set(values_b):
        raise ValueError("Paired cluster bootstrap richiede gli stessi task_id")
    _validate_bootstrap(n_boot, alpha)
    _validate_finite_pairs(values_a, values_b)
    if not values_a:
        raise ValueError("Nessun task appaiato")
    missing = set(values_a) - set(cluster_by_task)
    if missing:
        raise ValueError(f"Cluster mancante per {len(missing)} task")
    clusters: dict[str, list[str]] = {}
    for task_id in sorted(values_a):
        clusters.setdefault(str(cluster_by_task[task_id]), []).append(task_id)
    labels = sorted(clusters)
    if len(labels) < 2:
        raise ValueError("Servono almeno due cluster distinti")
    deltas = {task: float(values_b[task]) - float(values_a[task]) for task in values_a}
    # Estimate a macro effect: each contract/template cluster has equal weight,
    # regardless of how many questions it contributes to the dataset.
    cluster_means = {
        label: mean(deltas[task] for task in clusters[label])
        for label in labels
    }
    rng = random.Random(seed)
    draws = [
        mean(cluster_means[labels[rng.randrange(len(labels))]] for _ in labels)
        for _ in range(n_boot)
    ]
    low, high = _ci(draws, alpha)
    cluster_effect = _paired_effect_size(list(cluster_means.values()))
    task_effect = _paired_effect_size(list(deltas.values()))
    return {
        **summarize(list(deltas.values())),
        **{f"cluster_macro_{key}": value for key, value in cluster_effect.items()},
        **{f"task_weighted_{key}": value for key, value in task_effect.items()},
        "delta_mean": mean(cluster_means.values()),
        "task_weighted_delta_mean": mean(deltas.values()),
        "cluster_macro_summary": summarize(list(cluster_means.values())),
        "ci_low": low, "ci_high": high, "confidence": 1 - alpha,
        "bootstrap_unit": "cluster",
        "bootstrap_estimand": "equal_weighted_mean_of_cluster_task_means",
        "n_clusters": len(labels), "n_boot": n_boot,
    }


def paired_crossed_cluster_bootstrap(
    values_a: Mapping[str, float], values_b: Mapping[str, float],
    contract_by_task: Mapping[str, str], template_by_task: Mapping[str, str],
    *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42,
) -> dict[str, Any]:
    """Pigeonhole bootstrap: each task weight is contract weight × template weight."""
    ids = set(values_a)
    if ids != set(values_b):
        raise ValueError("Crossed bootstrap richiede gli stessi task_id")
    _validate_bootstrap(n_boot, alpha)
    _validate_finite_pairs(values_a, values_b)
    if not ids:
        raise ValueError("Nessun task appaiato")
    if ids - set(contract_by_task) or ids - set(template_by_task):
        raise ValueError("Mapping contract/template incompleto")
    contracts = sorted({str(contract_by_task[i]) for i in ids})
    templates = sorted({str(template_by_task[i]) for i in ids})
    deltas = {i: float(values_b[i]) - float(values_a[i]) for i in ids}
    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        wc = Counter(contracts[rng.randrange(len(contracts))] for _ in contracts)
        wt = Counter(templates[rng.randrange(len(templates))] for _ in templates)
        weighted_sum = weight_sum = 0.0
        for task_id in sorted(ids):
            weight = wc[str(contract_by_task[task_id])] * wt[str(template_by_task[task_id])]
            weighted_sum += weight * deltas[task_id]
            weight_sum += weight
        if weight_sum:
            draws.append(weighted_sum / weight_sum)
    if not draws:
        raise ValueError("Bootstrap incrociato ha prodotto solo pesi nulli")
    low, high = _ci(draws, alpha)
    return {
        **summarize(list(deltas.values())),
        **{f"task_weighted_{key}": value for key, value in _paired_effect_size(list(deltas.values())).items()},
        "delta_mean": mean(deltas.values()),
        "ci_low": low, "ci_high": high, "confidence": 1 - alpha,
        "bootstrap_unit": "crossed_contract_template_pigeonhole",
        "n_contracts": len(contracts), "n_templates": len(templates),
        "n_boot": len(draws),
    }
