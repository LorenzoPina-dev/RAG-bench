# Multi-phase dashboard, reports and upstream selection

The staged experiment runner stores phase outputs as Parquet artifacts under
results/experiments/<experiment-id>. The multi-phase dashboard reads those
artifacts directly; it does not read the legacy JSONL format used by the
dedicated chunking-study dashboard.

## Run with upstream branching

The default policy is top: the next phase receives the best configuration
from the immediately preceding phase, ranked by that phase's declared
primary metric.

Examples:

    uv run ragbench run-pipeline --dataset techqa --phases all --samples 0

    uv run ragbench run-pipeline --dataset techqa \
      --select chunking=best_k:3 \
      --select query_processing=top \
      --select retrieval=all \
      --select reranking=top

Supported policies are:

- top: use only the highest-ranked eligible configuration.
- best_k:N: create one isolated downstream branch for each of the best N.
- all: create one isolated downstream branch for every configuration with
  an evaluable primary metric.

Each branch has its own ExperimentStore directory and copies upstream
Parquet artifacts by content, retaining artifact IDs. This prevents results
from different upstream configurations from being mixed. The parent
metadata lists its immediate branch experiment IDs; nested branches list
their own children.

Ranking uses the primary metric declared in reporting.phase_report.PHASE_SPEC:
sentence strict nDCG for chunking, query processing, retrieval and reranking;
answer token F1 for prompting. Configurations without finite primary-metric
values are not eligible for top/best_k/all.

## Dashboard

Install optional dependencies and launch:

    uv sync --extra plotly
    uv pip install dash
    uv run ragbench dashboard --experiment-id <experiment-id>

The dashboard provides phase filtering, per-task scatter exploration,
configuration aggregation, branch lineage and upstream-selection previews.
Selection previews are shown per branch so that results from different
upstream chunkers or retrieval configurations are not pooled together.

## Launching runs from Experiment Studio

Install the dashboard dependencies and start the interactive launcher:

    uv sync --extra dashboard
    uv run ragbench experiment-studio --results-dir results/experiments --config-dir configs --port 8050

Open http://127.0.0.1:8050. The Studio has one independent multi-select for
each configurable phase: chunking, query processing, retrieval, reranking and
prompting. Select the exact configurations to run in each menu. The number of
selected entries is the number of configurations scheduled for that phase.
Leaving a menu empty means **all runnable configurations** for that phase;
unchecking a phase in the phase checklist means that phase is not run.

Embedding currently has one fixed model configuration and no model sweep. It
is inserted automatically when the selected retrieval configurations include
Dense or Hybrid and require vectors.

The upstream controls are different from the per-phase selectors: Top,
Best K and All decide how many *completed upstream configurations* are carried
into the next phase as isolated branches. For example, selecting four retrieval
configurations schedules all four for retrieval; choosing Top after Retrieval
then forwards only the best eligible retrieval result to reranking. Query
Processing does not filter downstream candidates: every selected and completed
query-processing configuration proceeds to Retrieval.

## Experiment Studio: live progress, DAG and metrics

Start the interactive launcher with:

    uv sync --extra dashboard
    uv run ragbench experiment-studio --results-dir results/experiments --config-dir configs --port 8050

The Studio is divided into four tabs:

- **Configurazione run**: dataset, sample, phase checklist, independent per-phase configuration selectors and upstream branch policies.
- **Avanzamento**: progress by phase and branch, refreshed while artifacts are written.
- **DAG / Lineage**: configuration nodes, dependencies, statuses, input/output artifacts, node details and per-task records.
- **Metriche e grafici**: live chunking ranking, gold fragmentation, gold coverage/integrity, verified boundary cuts, execution time, chunk structure and the primary metric for downstream phases.

The chart refresh is driven by the same persisted Parquet artifacts used by the benchmark; it does not recompute or alter evaluation metrics. GPT/Claude (or other annotator) gold variants are charted separately and are never unioned.

### Chunking eligibility and skipped status

A chunking configuration is eligible for downstream phases only when every task in the selected cohort produces at least
`minimum_chunks_per_question` chunks (20 in the default dataset configuration). One task below the threshold makes that configuration non-eligible for downstream indexing/selection. The chunking metrics are still calculated and stored for inspection; the configuration is shown as skipped/non-eligible and is not included in the eligible upstream ranking.

The eligibility artifact records the minimum observed chunk count, the configured threshold, the number and IDs of tasks below the threshold, and the reason. The DAG node exposes the same skip reason. The live charts display non-eligible configurations in grey, separately from the eligible ranking.

Gold fragmentation rate is the share of gold sentences whose complete token span can be reconstructed only by combining at least two chunks. It does not count partially recovered or unrecovered sentences as successful fragmentation. Gold boundary break rate is a separate metric and requires verified source offsets. Gold span coverage (union of chunks) and single-chunk gold integrity are distinct and should be read together.

## Scientific phase report

Generate a phase report from one experiment store:

    uv run ragbench phase-report --experiment-id <experiment-id> --phase retrieval

For a downstream branch, pass that branch's experiment ID. Reports reuse
the existing phase report catalog, confidence intervals, paired comparisons,
Pareto analysis and phase-specific plots. Settings are in
configs/reporting/phases.yaml; dashboard settings are in
configs/dashboard/phases.yaml.

## Current phase boundary

The staged runner currently defines chunking, query_processing, retrieval,
reranking and prompting. Embedding metrics are recorded as part of index
construction and are not currently an independent staged phase.

Selection rankings use the intersection of task IDs with finite primary-metric values across all eligible configurations, so configurations are never compared over different task cohorts.
