# Experimental protocol and implementation status

## Canonical phase graph

Dataset / ground truth → Chunking → Embedding & index → Query processing →
Retrieval → Reranking → Context assembly → Prompting / generation →
End-to-end evaluation.

The current implementation has executable phase engines for chunking, embedding,
query processing, retrieval, reranking and prompting. Context assembly and a
separate end-to-end evaluation phase are not yet first-class entries in
`ragbench.core.configuration.PHASES`; do not present them as completed merely
because the dashboard can display a pipeline node.

## Split policy

The dataset configuration must declare three distinct physical splits:

- `exploration`: exploratory development and coarse search.
- `comparison`: repeated hyperparameter optimization and candidate selection
  (the current validation role).
- `confirmation`: held-out final evaluation (the current test role).

The corpus may be shared across query splits only when the benchmark objective
is unseen-query retrieval against a known corpus. Query identities, duplicate
groups, answer labels and evidence annotations must not cross split boundaries.
A split's physical name and its semantic role are both persisted in run metadata.

Confirmation runs are locked by `ragbench.experiments.protocol`: they require
a frozen selection snapshot and may only execute the exact selected
configuration IDs. A changed dataset revision or seed is rejected. To change
the selected method after looking at confirmation results, create a new
experiment version and perform a new validation selection.

## Chunker selection protocol

The primary chunker-selection score is macro-averaged equally across the fixed
Dense, BM25 and Hybrid retrieval panel. The panel configurations must be pinned
before chunker search starts and must use the same embedding model, candidate
policy and token context budget. Preserve per-retriever and per-dataset metrics;
never replace them with only the macro score.

The current implementation has retrieval and chunking grids, but the complete
fixed three-retriever panel and evidence-at-fixed-context-budget protocol must
be verified against the dataset annotations before claiming this criterion is
satisfied. Evidence Recall is only reportable when evidence spans/offsets exist.

## Search procedure

1. Run bounded exploration using grid or seeded random search.
2. Select candidates within each algorithm family on comparison/validation.
3. Refine near promising candidates; retain every attempted configuration.
4. Freeze one representative per family with metric, validation run IDs and
   rationale.
5. Run the frozen candidates on confirmation/test once.
6. Report paired query-level differences and bootstrap confidence intervals.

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

## Dashboard information architecture

The Figma `bench` design defines a persistent dark navy sidebar, white project
context header, pale blue-gray workspace, compact KPI cards, a dark active-run
summary, a horizontal nine-stage pipeline, and activity/diagnostic panels.
Use the same visual language for Overview, Experiment Studio, Validation Lab,
Test Results, Pipeline Explorer, DAG / Lineage, Runs, Artifacts and Settings.

Important: the Figma file contains demo/sample values. They are visual
references only. Production UI must bind all metrics, statuses, progress,
logs, artifacts and graphs to backend data. Missing metrics must be shown as
unavailable, never populated with the Figma demo numbers.

## Known gaps to track

- Query duplicate/semantic-group split audit and leakage report.
- Paired bootstrap confidence intervals.
- Fixed Dense/BM25/Hybrid panel and macro selection score.
- Evidence-span metrics backed by original document offsets.
- Explicit immutable selection snapshots surfaced in the API/UI.
- First-class context assembly and end-to-end evaluation phases.
- Real-time status and actual skipped/blocked reasons.
- Full query-level Pipeline Explorer and artifact lineage across all phases.
- Responsive implementation of every Figma screen and its interactions.
