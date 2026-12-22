# Experimental protocol and implementation status

## Canonical phase graph

Dataset / ground truth → Chunking → Embedding & index → Retrieval →
Reranking → Context assembly → Prompting / generation → End-to-end evaluation

Original question → Query Processing (independent experiment level)

The repository has executable engines for chunking, embedding, query processing,
retrieval, reranking and prompting. Query Processing is independent of the
document/chunk path: the staged runner executes its complete configuration grid
once per task before opening chunking branches. It is not crossed with Chunking
and is not ranked as an upstream prerequisite. The staged retrieval sweep uses
the deterministic `none` query-transform baseline; the other QP variants are
reported as independent phase results.

Context Assembly and a separate End-to-End Evaluation phase are not yet
first-class entries in `ragbench.core.configuration.PHASES`; a UI node or a
stored context fragment does not make these phases complete.

## Split policy

The dataset configuration declares three distinct physical splits:

- `exploration`: exploratory development and coarse search.
- `comparison`: repeated hyperparameter optimization and candidate selection
  (validation).
- `confirmation`: held-out final evaluation (test).

The corpus may be shared across query splits only when the objective is
unseen-query retrieval against a known corpus. Query identities, duplicate
groups, answer labels and evidence annotations must not cross split
boundaries. A split's physical name and semantic role are persisted in
experiment metadata.

Confirmation runs are locked by `ragbench.experiments.protocol`. They require
a frozen selection snapshot in a completed comparison experiment and may only
execute the exact selected configuration IDs. Dataset revision, subset and seed must
match. The selection ID includes the subset identity; legacy snapshots without
a subset identity are rejected for a new confirmation run. The test experiment is stored separately and records the validation
experiment and selection ID. Snapshots use schema version 2; their selection
fingerprint is a deterministic SHA-256 digest binding the selected IDs, subset
identity and source metrics artifact IDs. Loading verifies provenance completeness,
reopens each source experiment, checks its protocol identity and completed metrics
stage, recomputes the Parquet content hash, and confirms that the selected
configuration still has a completed result. This checksum detects accidental
or inconsistent edits; it is not a keyed digital signature and does not protect
against an actor who can rewrite the metadata and recompute the digest. For
branch-based experiments, the snapshot keeps the provenance of every selected
phase/configuration artifact, including multiple branch artifacts that share
a retrieval configuration ID.

The workspace exposes a Freeze action in the Validation results view and a source
validation experiment ID in Experiment Studio. Confirmation runs use the
`all` upstream-selection policy over the frozen candidate set: test metrics
must not be used to select the next configuration. Changing a method after
looking at test results requires a new experiment version and a new validation
selection.

## Chunker × retrieval panel

Validation Lab can prepare a fixed chunker/retriever panel using the current
YAML grid:

- Chunkers: Fixed, Recursive, Sentence and Semantic (all runnable configs in
  those four families).
- Dense baseline: cosine similarity, Top-10, candidate pool 20.
- BM25 baseline: Top-10, candidate pool 20.
- Hybrid baseline: RRF, Top-10, candidate pool 20, with the grid's fixed
  dense-weight setting.

The runner persists a `configuration_plan` in the root experiment manifest
containing every runnable ID requested per phase. The Validation Lab freeze
action checks that all planned chunker IDs and all three baseline retrieval IDs
have actual output rows before selecting winners; a missing planned run blocks
the freeze. The baselines are resolved deterministically from the declared configuration
grid, not from observed validation or test performance. One identical
retrieval configuration ID per Dense/BM25/Hybrid family must be used for every
chunker. The score is rejected when a baseline is missing, duplicated or
changes between chunker branches.

For a given dataset, query-level retrieval ranking metric values (Precision@K,
Recall@K, F1@K, Hit Rate@K, MRR@K, MAP@K, nDCG@K; the Validation Lab UI currently
exposes Recall@K and nDCG@K) are aggregated only on the intersection of evaluable
query IDs shared by every chunker-configuration × retriever combination in the panel. This avoids comparing different query
cohorts. Each retriever receives weight 1/3:

`macro_score = (Dense + BM25 + Hybrid) / 3`.

When multiple datasets are included, each dataset's panel score is averaged
with equal weight before choosing one representative per chunker family.
All individual retriever scores, the common query count and incomplete-panel
reasons remain visible. The Freeze-winners action stores the best
macro-scoring configuration for Fixed, Recursive, Sentence and Semantic and
the corresponding shared retrieval/embedding baselines in an immutable
validation selection snapshot.

**Important limitations:** this currently uses a fixed Top-10 / candidate-20
panel, not a fixed context-token budget. Retrieval ranking metrics (including
Recall@K and nDCG@K) are not Evidence Recall. Evidence Recall is only reportable when the dataset contains aligned
evidence spans/offsets; the current panel does not substitute sentence recall
for evidence-span recall. The retrieval grid does not yet expose every
parameter in the proposed protocol (for example RRF K and a unified token
budget).

## Search procedure

The intended research procedure is:

1. Run bounded exploration using grid or seeded random search.
2. Run the fixed retrieval panel for all chunker candidates on validation.
3. Select candidates within each algorithm family using the equal-weight
   retrieval macro score and the shared query cohort.
4. Refine near promising candidates; retain every attempted configuration.
5. Freeze one representative per family with metric, validation run IDs and
   artifact provenance.
6. Run the frozen candidates on confirmation/test once.
7. Report per-query paired differences and bootstrap confidence intervals.

The current panel preparation, macro scoring and freeze action cover steps 2,
3 and 5 for the retrieval ranking metrics (the Validation Lab UI exposes
Recall@K/nDCG@K). The workspace calculates deterministic 95%
percentile bootstrap intervals (1,000 resamples) for each retrieval baseline
and the per-query Dense/BM25/Hybrid macro score on the shared cohort. Family
winners use a hierarchical bootstrap that samples datasets with equal weight
and then queries within each dataset. The Test Results page calculates
validation and test mean intervals separately and the delta interval by
independent resampling, because the two splits contain different queries.
If query IDs overlap across splits or are duplicated within a split, the delta
interval is suppressed and the reason is recorded.

The Validation Lab now exposes pairwise candidate-vs-candidate differences
within each chunker family. These are computed from identical query IDs and
use a paired hierarchical bootstrap (equal dataset weights, then query
resampling within each dataset). The intervals are exploratory and currently
have no multiple-comparison correction; they must not be interpreted as
selection-adjusted confirmatory evidence. Bayesian/Optuna refinement and the
full evidence-span/context-budget protocol remain work to do.

Never select a winner from a metric that the dataset cannot support. Keep
document-, chunk- and span-level relevance distinct. For overlapping chunks,
union original-document offsets before computing span coverage to avoid
double-counting.

## Artifact and lineage contract

Every phase output should carry the resolved configuration ID, run ID, dataset
revision, split role and split name, seed, model identity, input artifact IDs,
output artifact ID, status and timing. A downstream phase must consume explicit
upstream artifact IDs. Cache keys must include every input identity and
algorithm/model revision. A skipped phase must store its actual reason.

## Frontend information architecture

The supported interactive workspace is the standalone FastAPI + JavaScript
application in `frontend/`; Dash-based interfaces have been removed. The
primary navigation contains four workflows:

- **Dataset**: descriptive profiling of the selected subset and split,
  document structure, gold annotation coverage and annotator variants.
- **Experiments**: candidate configuration selection, parameter editing and
  staged Validation runs.
- **Progress**: persisted phase/configuration status, logs, errors and live
  refresh.
- **Results**: validation comparisons and the separate confirmation/Test
  report. Technical drill-downs for artifacts, lineage and task inspection
  remain reachable from the relevant results views.

The browser talks to FastAPI endpoints. Experiment execution, progress
snapshots, lineage and result aggregation are implemented as backend services;
the UI does not depend on a second dashboard runtime. Missing metrics remain
unavailable rather than being replaced with demo values.

## Known gaps

- Query duplicate/semantic-group split audit and leakage report.
- Full context-token budget handling and Context Assembly phase.
- Evidence-span metrics at original-document offsets, with deduplication for
  overlapping chunks.
- Paired query-level confidence intervals for candidate-vs-candidate deltas in Validation Lab; the current panel exposes mean CIs and independent Validation/Test delta CIs.
- Bayesian/Optuna search and automated local refinement.
- Full reranking/query-processing/prompting/context-assembly/end-to-end
  interactions in the validation/test comparison.
- Strict same-query cohort validation for every stage beyond the chunking
  retrieval panel.
- Query-level Pipeline Explorer with complete prompt/context/citation
  rendering.
- Artifact previews/downloads, richer run logs/resources and fully interactive
  parameter-analysis views.
- More detailed per-phase error analysis and broader paired statistical
  comparisons beyond the retrieval-focused Validation reports.
