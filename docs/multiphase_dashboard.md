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

The redesigned Studio follows the Figma `bench` workspace language: persistent dark sidebar, project/dataset/experiment context header, pale work canvas, compact KPI cards and dark active-run summary.

The navigation exposes nine work areas:

- **Overview**: real run status, configuration counters, phase progress and skipped/failed diagnostics from the experiment manifest and lineage.
- **Experiment Studio**: independent per-phase multi-selects, dataset/split selection, upstream policies and execution launch.
- **Validation Lab**: chunking analysis, retrieval interaction matrix, fixed Dense/BM25/Hybrid panel score and immutable validation selection.
- **Test Results**: confirmation runs, frozen validation source, test matrix and validation-vs-test deltas.
- **Pipeline Explorer**: selected DAG node and task records; the current view is a linked trace/detail surface, not yet a full visual prompt/context inspector.
- **DAG / Lineage**: configuration nodes, dependencies, statuses, input/output artifacts, node details and per-task records.
- **Runs & Execution**: phase/branch progress and live persisted status.
- **Artifacts**: catalog of manifest-backed artifacts, with metadata and related phase/run identifiers.
- **Settings**: loaded YAML settings and preflight configuration counts.

The chart refresh reads the same persisted Parquet artifacts used by the benchmark; it does not recompute or alter evaluation metrics. GPT/Claude (or other annotator) gold variants remain separate. The Figma file contains demo values that are visual references only; production metrics and statuses must come from the backend. The current implementation is an incremental port: artifact previews/download, a full query-level prompt/context view, detailed live logs/resource meters and some advanced parameter-analysis plots remain incomplete.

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

## Fixed chunker × retriever validation panel

In Validation Lab, use **Prepara esperimento chunking × retrieval** to populate Experiment Studio with all runnable Fixed, Recursive, Sentence and Semantic chunker configurations, plus one deterministic Dense, one BM25 and one Hybrid baseline from the current YAML grid. The current panel fixes Top-10 and candidate pool 20; it is not a fixed context-token budget experiment.

The intended execution is:

1. Run the panel on the comparison/validation split with upstream chunking selection set to All.
2. Inspect the chunker × retriever matrix and its per-query results.
3. The macro score is computed only if every chunker-configuration × retriever cell exists with the same baseline configuration IDs and a shared intersection of evaluable query IDs.
4. Dense, BM25 and Hybrid have equal weight (1/3 each). When more than one dataset is included, dataset scores are averaged with equal weight.
5. Use **Congela i migliori 4 chunker per macro-media** only when all four families have complete panel scores and one common embedding configuration is used for Dense/Hybrid.

The runner persists the complete requested runnable configuration set in `configuration_plan` in the root manifest. Freeze compares the observed retrieval outputs with that plan and refuses to proceed if even one planned chunker configuration or one of the three retrieval baselines has no result. This prevents a partially executed panel from silently selecting winners. The freeze operation stores the selected configuration IDs and source artifact provenance in the completed validation experiment metadata. To execute Test, enter that validation experiment ID in Experiment Studio and use **Carica snapshot congelato**. This preloads the exact configuration IDs and confirmation split. Confirmation runs are stored separately and use all frozen selections; they do not rank configurations again from test metrics.

The panel scoring supports Precision@K, Recall@K, F1@K, Hit Rate@K, MRR@K, MAP@K and nDCG@K; the Validation Lab UI currently exposes Recall@K and nDCG@K. These ranking metrics are not Evidence Recall. Do not interpret them as span-level evidence metrics. The score table exposes deterministic 95% query-bootstrap CIs on the common cohort; family-level scores use a hierarchical equal-dataset/query bootstrap. Test Results uses independent resampling for the validation-test delta and suppresses that CI when query IDs overlap or are duplicated. Paired candidate-vs-candidate delta intervals within validation, context-token budget normalization and Evidence Recall on aligned source offsets remain separate work.

## Frozen validation selections and confirmation lock

The helpers in `ragbench.experiments.protocol` can also freeze a selection from code:

```python
from ragbench.experiments.protocol import freeze_experiment_selection

snapshot = freeze_experiment_selection(
    "results/experiments",
    "<completed-validation-experiment-id>",
    selected_configurations={
        "chunking": ["<fixed-id>", "<recursive-id>"],
        "retrieval": ["<dense-id>", "<bm25-id>", "<hybrid-id>"],
        "embedding": ["<embedding-id>"],
    },
    primary_metric="chunking_panel.macro_retriever_recall",
)
```

The test runner must reference the validation source experiment and pass exactly the frozen IDs for every requested phase. A different dataset revision, dataset subset, seed, phase set or configuration set is rejected. Frozen IDs are rechecked against the current runnable configuration grid before execution; snapshots also carry a schema-versioned signature over their validation artifact provenance. To change a method after observing confirmation results, create a new experiment version and repeat validation selection; do not modify the existing snapshot.

## Current phase boundary

The staged runner currently defines chunking, query_processing, retrieval,
reranking and prompting. Embedding metrics are recorded as part of index
construction and are not currently an independent staged phase.

Selection rankings use the intersection of task IDs with finite primary-metric values across all eligible configurations, so configurations are never compared over different task cohorts.
