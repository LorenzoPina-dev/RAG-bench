# Running the staged benchmark

The public library lives in `src/ragbench/`; `esperimenti/` and
`ragbench_rag/` are compatibility facades. YAML files in `configs/` define
dataset settings and phase grids. The staged runner uses the existing
LlamaIndex pipeline, keeping the configured embedding model, LLM and Qdrant
infrastructure fixed.

## Run from Python

```python
from ragbench import run_benchmark

result = run_benchmark(
    subset="techqa",                    # "techqa" or "cuad"
    split_role="comparison",            # exploration / comparison / confirmation
    phases=("chunking", "retrieval"),   # rerun only the needed phases
    num_samples=0,                       # 0 means the complete split
)
print(result["experiment_id"], result["directory"])
```

For a selected subset of configurations, pass their stable IDs from
`generate_phase_configs`. Reopen a run by passing its ID and `resume=True`;
completed artifacts are reused only when configuration and input artifact IDs
match. Changed inputs are not overwritten: create a new experiment instead.

```python
from ragbench import generate_phase_configs, load_benchmark_config, run_benchmark

config = load_benchmark_config()
ids = [
    row["configuration_id"]
    for row in generate_phase_configs(config, "retrieval")
    if row["runnable"] and row["strategy"] == "dense"
]
result = run_benchmark(
    subset="cuad",
    phases=("retrieval",),
    configuration_ids={"retrieval": ids},
)
```

`run_benchmark_phase(phase, samples, ...)` is the lower-level option when the
caller already has normalized `DatasetSample` records or an
`ExperimentStore`. It writes into the same phase layout as `run_benchmark`.

The phase artifacts are durable outputs and same-phase resume checkpoints.
When a chunking artifact exists in the same experiment, later phases pin one
eligible chunk configuration in `selected_chunks_<configuration_id>.parquet`
and build their index from those saved chunks instead of running the chunker.
The default is the recursive configuration nearest the subset's profile size
and 20% overlap; pass `chunking_configuration_id` to choose another eligible
configuration. Matching embeddings are reused from the document cache.

Saved stage outputs are also passed forward: transformed queries feed
retrieval, retrieval rankings feed reranking, and before/after reranking
rankings feed prompting. If an upstream phase has multiple configurations,
`run_benchmark` picks a deterministic default (fewest rewrites, hybrid Top-K
nearest the subset profile, or cross-encoder candidate/final K nearest the
profile). To use a different upstream result, pass its stable ID explicitly:

```python
result = run_benchmark(
    subset="techqa",
    phases=("reranking",),
    experiment_id="<existing-experiment-id>",
    resume=True,
    upstream_configuration_ids={
        "retrieval": "<retrieval-configuration-id>",
    },
)
```

The selected upstream artifact IDs are recorded as inputs to the current
phase. Before handoff, the runner writes immutable, configuration-filtered
snapshots named `selected_<artifact>_<configuration_id>` in the source phase
directory, so choosing a different upstream configuration changes downstream
input IDs and cannot accidentally reuse stale results. It checks that the saved
rows cover the same sample cohort and were produced from the selected chunk
artifact; mismatched lineage fails explicitly rather than silently falling
back to recomputation.

For notebook workflows, filter `chunks.parquet` to one `configuration_id` and
use `build_index_from_chunks`. Pass the same normalized samples in the same
order used to create the artifact; the API validates each chunk's task
identity. It reuses cached embeddings when the source document, chunker,
parameters and model match; otherwise it embeds the saved text with the
configured embedding model before building the LlamaIndex/Qdrant index:

```python
from ragbench import (
    build_index_from_chunks,
    create_experiment_store,
    load_benchmark_config,
    load_samples,
    run_benchmark,
)

result = run_benchmark(
    subset="techqa", split_role="comparison", phases=("chunking",), num_samples=0
)
store = create_experiment_store(
    "results/experiments", result["experiment_id"], resume=True
)
chunk_records = store.read_parquet("chunking", "chunks")
configuration_id = chunk_records[0]["configuration_id"]
chunks = [
    row for row in chunk_records
    if row["configuration_id"] == configuration_id
]
benchmark = load_benchmark_config()
samples = load_samples(
    "techqa",
    split=benchmark.settings.split_roles["comparison"],
    num_samples=0,
    seed=benchmark.settings.seed,
    dataset_id=benchmark.settings.dataset_id,
    revision=benchmark.settings.revision,
)
index = build_index_from_chunks(chunks, samples)
try:
    # Use index with the public retrieval/pipeline components.
    ...
finally:
    index.chiudi(force=True)
```

## Dataset and configuration

The primary subsets are TechQA and CuAD from the pinned
`galileo-ai/ragbench` revision. Use unique normalized tasks, keep the dataset
split role fixed across comparisons, and report raw annotation counts
separately from source-aligned evaluability. Expected sentence-gold counts are
TechQA 272/304 and CuAD 418/510.

Chunk-size grids in `configs/chunking/default.yaml` use 64, 128 and 256 tokens for
fixed and recursive chunking. Every chunking result records per-question chunk
counts; a configuration is retained only if every question has at least the
configured minimum (20 by default). Ineligible configurations and their
per-question counts are written to `eligibility.parquet`. Sentence and semantic
chunking use their own sentence/threshold parameters and the same eligibility
rule.

Retrieval compares dense, BM25 sparse and hybrid strategies across Top-K.
Reranking compares a shared candidate pool with baseline, cross-encoder and
LLM reranking. Query processing and prompting vary only their configured
transforms/templates. `mode: full_factorial` is currently rejected explicitly;
the implemented runner is staged and one-factor-at-a-time.

## Artifacts and phase boundaries

Each experiment is immutable and stored at
`results/experiments/<experiment-id>/` (or the configured output directory):

| Phase directory | Artifacts | First code to inspect |
| --- | --- | --- |
| `01_chunking/` | `chunks.parquet`, `eligibility.parquet`, `configuration_summary.parquet`, `metrics.parquet`, `summary.json` | `src/ragbench/experiments/runner.py`, `src/ragbench/integrations/llamaindex/indexing.py` |
| `02_query_processing/` | `transformed_queries.parquet`, `configuration_summary.parquet`, `metrics.parquet`, `summary.json` | `src/ragbench/integrations/llamaindex/prompts.py`, `src/ragbench/pipeline/executor.py` |
| `03_retrieval/` | `retrieved_chunks.parquet`, `rankings.parquet`, `configuration_summary.parquet`, `metrics.parquet`, `summary.json` | `src/ragbench/integrations/llamaindex/retrieval.py`, `src/ragbench/pipeline/executor.py` |
| `04_reranking/` | `rankings_before.parquet`, `rankings_after.parquet`, `configuration_summary.parquet`, `metrics.parquet`, `summary.json` | `src/ragbench/integrations/llamaindex/retrieval.py`, `src/ragbench/pipeline/executor.py` |
| `05_prompting/` | `prompts.parquet`, `generated_answers.parquet`, `configuration_summary.parquet`, `metrics.parquet`, `summary.json` | `src/ragbench/integrations/llamaindex/prompts.py`, `src/ragbench/pipeline/evaluation/run.py` |

`metadata.json` records dataset revision, subset, split, fixed models, stage
status and artifact hashes. Every result row follows the common schema defined
in `src/ragbench/storage/manager.py`. Phase summaries report evaluable and
non-evaluable counts per configuration, requested K values, and mean corpus
token coverage at K, so ranking quality can be distinguished from corpus
saturation. Expected gold evaluability counts are also recorded in the manifest
and phase summary.

See `docs/AI_DEBUG_INDEX.md` for symptom-to-file-to-artifact troubleshooting.
