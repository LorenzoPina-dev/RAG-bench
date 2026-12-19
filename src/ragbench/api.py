"""Public, notebook-friendly API for loading RAGBench data and building RAG indexes."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional, Sequence

import ragbench.config as config
from ragbench.datasets import DatasetSample
from ragbench.framework import (
    IndiceRAG,
    costruisci_prompt as _costruisci_prompt,
    costruisci_postprocessors as _costruisci_postprocessors,
    costruisci_query_transform as _costruisci_query_transform,
    costruisci_retriever as build_retriever,
)
from ragbench.framework.models import get_llm
from ragbench.pipeline.types import ConfigEsperimento
from ragbench.pipeline.executor import PipelineRAG


def _validate_subset(subset: str) -> str:
    normalized = str(subset).strip().lower()
    if normalized not in {"techqa", "cuad"}:
        raise ValueError("subset deve essere 'techqa' oppure 'cuad'.")
    return normalized


def load_rows(
    subset: str = "techqa",
    *,
    split: str = config.RAGBENCH_SPLIT,
    num_samples: Optional[int] = config.NUM_SAMPLES,
    seed: int = config.RANDOM_SEED,
    sampling: str = config.SAMPLING_STRATEGY,
    unique: bool = True,
    dataset_id: str = config.RAGBENCH_DATASET_ID,
    revision: Optional[str] = config.RAGBENCH_REVISION,
):
    """Load raw or canonicalized RAGBench records for TechQA or CuAD.

    With ``unique=True``, TechQA's generator variants are reconciled into one
    task while preserving their annotation/response variants. CuAD remains one
    row per contract-question pair.
    """
    from ragbench.datasets import loader as dataset_loader

    subset = _validate_subset(subset)
    return dataset_loader.carica_ragbench(
        config=subset,
        split=split,
        num_samples=num_samples,
        seed=seed,
        strategy=sampling,
        dedup_questions=unique,
        dataset_id=dataset_id,
        revision=revision,
    )


def load_samples(
    subset: str = "techqa",
    *,
    split: str = config.RAGBENCH_SPLIT,
    num_samples: Optional[int] = config.NUM_SAMPLES,
    seed: int = config.RANDOM_SEED,
    sampling: str = config.SAMPLING_STRATEGY,
    unique: bool = True,
    dataset_id: str = config.RAGBENCH_DATASET_ID,
    revision: Optional[str] = config.RAGBENCH_REVISION,
) -> list[DatasetSample]:
    """Load normalized samples; canonicalize duplicate TechQA/CuAD tasks by default."""
    from ragbench.datasets import loader as dataset_loader

    subset = _validate_subset(subset)
    return dataset_loader.carica_campioni_normalizzati(
        config=subset,
        split=split,
        num_samples=num_samples,
        seed=seed,
        strategy=sampling,
        dedup_questions=unique,
        dataset_id=dataset_id,
        revision=revision,
    )


def build_documents(samples: Iterable[DatasetSample]):
    """Convert samples into source-separated LlamaIndex documents."""
    from ragbench.data import costruisci_documenti

    return costruisci_documenti(samples)


def build_postprocessors(
    reranker: Optional[str],
    top_n: int = 3,
    device: str = "cpu",
    model: Optional[str] = None,
):
    """Build the selected reranker, creating the LLM only when required."""
    return _costruisci_postprocessors(
        reranker,
        top_n=top_n,
        device=device,
        model=model,
        get_llm=get_llm if reranker == "llm" else None,
    )


def build_prompt(prompting: str, **kwargs):
    """Build the selected generation prompt."""
    return _costruisci_prompt(prompting, **kwargs)


def build_query_transform(name: Optional[str], **kwargs):
    """Build a query transform using the configured LLM on demand."""
    return _costruisci_query_transform(name, get_llm, **kwargs)


def build_index(
    samples: Sequence[DatasetSample],
    *,
    subset: str = "techqa",
    split: str = config.RAGBENCH_SPLIT,
    chunker: str = "recursive",
    chunker_kwargs: Optional[Mapping[str, Any]] = None,
    use_cache: bool = True,
    collection_prefix: str = "ragbench",
    similarity: str = "cosine",
) -> IndiceRAG:
    """Build a cached vector index from samples using the subset's chunk profile.

    Identical source documents, notably CuAD contracts reused by many questions,
    share their cached chunks and embeddings.
    """
    from ragbench.framework import costruisci_indice
    from ragbench.experiments.base import profilo_subset

    subset = _validate_subset(subset)
    samples = list(samples)
    if chunker_kwargs is None:
        profile = profilo_subset(subset)
        params = (
            {
                "chunk_size": profile["chunk_size"],
                "chunk_overlap": profile["chunk_overlap"],
            }
            if chunker in {"fixed", "recursive"}
            else {}
        )
    else:
        params = dict(chunker_kwargs)

    documents = build_documents(samples)
    return costruisci_indice(
        documents,
        chunker_type=chunker,
        collection_prefix=collection_prefix,
        samples=samples,
        use_cache=use_cache,
        dataset_config=subset,
        split=split,
        vector_similarity=similarity,
        sample_ids=[
            str(sample.task_id or sample.sample_id) for sample in samples
        ],
        **params,
    )


def build_index_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
    samples: Sequence[DatasetSample],
    *,
    chunker: Optional[str] = None,
    chunker_kwargs: Optional[Mapping[str, Any]] = None,
    collection_prefix: str = "ragbench_saved_chunks",
    similarity: str = "cosine",
    embedding_records: Sequence[Mapping[str, Any]] | None = None,
    build_vector_index: bool = True,
):
    """Materialize saved chunks and optional vectors without chunking again.

    Retrieval consumes persisted corpus vectors. Reranking and generation can
    request nodes only, without rebuilding a vector index or repeating retrieval.
    """
    records = list(chunks)
    if not records:
        raise ValueError("chunks must contain at least one persisted chunk.")
    if any(not isinstance(record, Mapping) for record in records):
        raise TypeError("Each chunk record must be a mapping.")
    first_metadata_value = records[0].get("metadata") or {}
    if not isinstance(first_metadata_value, Mapping):
        raise TypeError("Chunk record metadata must be a mapping.")
    first_metadata = dict(first_metadata_value)
    stored_chunker = first_metadata.get("chunker")
    stored_kwargs_value = first_metadata.get("chunker_params") or {}
    if not isinstance(stored_kwargs_value, Mapping):
        raise TypeError("Saved chunker_params metadata must be a mapping.")
    stored_kwargs = dict(stored_kwargs_value)
    if chunker and stored_chunker and chunker != stored_chunker:
        raise ValueError("chunker does not match the saved chunk configuration.")
    if (
        chunker_kwargs is not None
        and stored_kwargs
        and dict(chunker_kwargs) != stored_kwargs
    ):
        raise ValueError("chunker_kwargs do not match the saved chunk configuration.")
    for row_number, record in enumerate(records[1:], start=1):
        metadata_value = record.get("metadata") or {}
        if not isinstance(metadata_value, Mapping):
            raise TypeError(f"Chunk record {row_number} metadata must be a mapping.")
        metadata = dict(metadata_value)
        params_value = metadata.get("chunker_params") or {}
        if not isinstance(params_value, Mapping):
            raise TypeError(
                f"Chunk record {row_number} chunker_params must be a mapping."
            )
        if (
            metadata.get("chunker") != stored_chunker
            or dict(params_value) != stored_kwargs
        ):
            raise ValueError(
                f"Chunk record {row_number} belongs to a different configuration."
            )
    from ragbench.integrations.llamaindex.chunk_artifacts import (
        costruisci_indice_da_chunk_records,
    )

    return costruisci_indice_da_chunk_records(
        records,
        samples=list(samples),
        chunker_type=chunker or stored_chunker or "recursive",
        chunker_kwargs=(
            stored_kwargs if chunker_kwargs is None else dict(chunker_kwargs)
        ),
        collection_prefix=collection_prefix,
        vector_similarity=similarity,
        embedding_records=embedding_records,
        build_vector_index=build_vector_index,
    )


def run_phase(
    phase: str,
    samples: Sequence[DatasetSample],
    *,
    subset: str = "techqa",
    save: bool = True,
    resume: bool = False,
    retrieval_only: bool = False,
):
    """Run one existing experiment level on the supplied normalized samples."""
    from ragbench.experiments import esegui_esperimento

    return esegui_esperimento(
        phase,
        list(samples),
        salva=save,
        resume=resume,
        dataset_config=_validate_subset(subset),
        retrieval_only=retrieval_only,
    )


__all__ = [
    "benchmark_preflight",
    "ConfigEsperimento",
    "create_experiment_store",
    "DatasetSample",
    "IndiceRAG",
    "PipelineRAG",
    "build_documents",
    "build_index",
    "build_index_from_chunks",
    "build_postprocessors",
    "build_prompt",
    "build_query_transform",
    "build_retriever",
    "load_rows",
    "load_benchmark_config",
    "load_samples",
    "generate_phase_configs",
    "run_phase",
    "run_benchmark",
    "run_benchmark_phase",
]


def load_benchmark_config(config_dir=None):
    """Load the phase YAML files and the validated experiment settings."""
    from ragbench.core.configuration import load_benchmark_config as load

    return load(config_dir)


def generate_phase_configs(config, phase):
    """Expand a phase grid into stable, validated configuration records."""
    from ragbench.core.configuration import generate_phase_configs as generate

    return generate(config, phase)


def benchmark_preflight(config):
    """Return config counts and invalid combinations without loading models."""
    from ragbench.core.configuration import preflight

    return preflight(config)


def create_experiment_store(
    output_root, experiment_id=None, *, metadata=None, resume=False
):
    """Create an immutable experiment output directory and its manifest."""
    from ragbench.storage import ExperimentStore

    return ExperimentStore(
        output_root, experiment_id, metadata=metadata, resume=resume
    )


def run_benchmark_phase(phase, samples, **kwargs):
    """Run one YAML-configured phase and persist its Parquet artifacts."""
    from ragbench.experiments.runner import run_benchmark_phase as run

    return run(phase, samples, **kwargs)


def run_benchmark(**kwargs):
    """Load RAGBench data and execute the requested benchmark stages."""
    from ragbench.experiments.runner import run_benchmark as run

    return run(**kwargs)
