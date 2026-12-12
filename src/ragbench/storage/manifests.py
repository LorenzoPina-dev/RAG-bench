"""Serializable run manifest schema."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class RunManifest:
    run_id: str
    experiment_name: str
    dataset: str
    dataset_subset: str
    split: str
    sampling_seed: int
    num_samples: int | None
    timestamp: str
    git_commit: str | None
    git_dirty: bool | None
    source_fingerprint: str | None
    python_version: str
    platform: str
    library_versions: dict[str, str]
    embedding_model: str
    llm: str
    chunker: str
    retriever: str
    reranker: str | None
    config: dict[str, Any] = field(default_factory=dict)
    config_hash: str | None = None
    status: str = "running"
    reason: str | None = None
    dataset_revision: str | None = None
    task_ids: list[str] = field(default_factory=list)
    cohort_hash: str | None = None
    contract_ids: list[str] = field(default_factory=list)
    template_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = ["RunManifest"]
