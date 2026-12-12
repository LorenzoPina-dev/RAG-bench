"""Prepare runnable phase configurations in canonical benchmark order."""

from collections.abc import Mapping, Sequence
from typing import Any

from ragbench.core.configuration import PHASES, BenchmarkConfig, generate_phase_configs


def ordered_phases(
    phases: tuple[str, ...], defaults: tuple[str, ...]
) -> tuple[str, ...]:
    requested = tuple(phases or defaults)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("phases must contain unique known phase names.")
    unknown = set(requested) - set(PHASES)
    if unknown:
        raise ValueError(f"Unknown experiment phases: {sorted(unknown)}")
    return tuple(phase for phase in PHASES if phase in requested)


def schedule_phases(
    config: BenchmarkConfig, phases: tuple[str, ...] | None = None
) -> dict[str, list[dict]]:
    ordered = ordered_phases(
        tuple(phases or config.default_phases), config.default_phases
    )
    return {
        phase: [row for row in generate_phase_configs(config, phase) if row["runnable"]]
        for phase in ordered
    }


def select_chunk_records(
    records: Sequence[Mapping[str, Any]],
    *,
    preferred_size: int,
    configuration_id: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Select one eligible chunk configuration, preferring recursive baseline."""
    groups: dict[str, list[dict[str, Any]]] = {}
    metadata_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for row in records:
        config_id = str(row.get("configuration_id") or "")
        metadata = row.get("metadata") or {}
        if not config_id or not isinstance(metadata, Mapping):
            raise ValueError("Chunk records require configuration_id and metadata.")
        chunker = str(metadata.get("chunker") or "")
        params = metadata.get("chunker_params") or {}
        if not chunker or not isinstance(params, Mapping):
            raise ValueError(
                "Chunk records require chunker and chunker_params metadata."
            )
        params = dict(params)
        signature = (chunker, params)
        if config_id in metadata_by_id and metadata_by_id[config_id] != signature:
            raise ValueError(f"Configuration {config_id!r} has mixed chunk metadata.")
        metadata_by_id[config_id] = signature
        groups.setdefault(config_id, []).append(dict(row))
    if not groups:
        raise ValueError("The chunk artifact contains no eligible chunks.")
    if configuration_id is not None:
        if configuration_id not in groups:
            raise ValueError(
                f"Chunk configuration {configuration_id!r} is absent or ineligible."
            )
        return configuration_id, groups[configuration_id]

    target_overlap = round(preferred_size * 0.20)

    def score(config_id: str) -> tuple[int, int, int, str]:
        chunker, params = metadata_by_id[config_id]
        size = int(params.get("chunk_size", preferred_size))
        overlap = int(params.get("chunk_overlap", target_overlap))
        return (
            0 if chunker == "recursive" else 1,
            abs(size - preferred_size),
            abs(overlap - target_overlap),
            config_id,
        )

    selected_id = min(groups, key=score)
    return selected_id, groups[selected_id]


__all__ = ["ordered_phases", "schedule_phases", "select_chunk_records"]
