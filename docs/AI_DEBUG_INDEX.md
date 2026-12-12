# AI Debug Index

Use the first matching row to locate the stage, source file, persisted evidence
and focused tests. Fix the earliest incorrect stage; do not infer ranking
quality from a saturated corpus or answer quality from retrieval scores alone.

## Symptom to source, artifact and test

| Symptom | Start with | Inspect | Focused tests |
| --- | --- | --- | --- |
| Wrong TechQA/CuAD rows, duplicate tasks or split | `src/ragbench/datasets/loader.py`, `ragbench.py`, `normalization.py`, `task_identity.py` | loaded row/task counts, source record IDs, conflicts and split audit | `tests/test_data.py`, `tests/test_task_identity.py`, `tests/test_dataset_audit.py` |
| Wrong chunk boundaries, token budgets or sentence IDs | `src/ragbench/chunking/factory.py` dispatches; inspect the matching implementation in `fixed.py`, `recursive.py`, `sentence.py` or `semantic.py`; tokenizer and shared splitting live in `tokenizer.py` and `base.py`; metadata IDs live in `metadata.py` | `01_chunking/chunks.parquet`; inspect each question's `chunk_counts_by_question` in `eligibility.parquet` | `tests/test_chunking.py`, `tests/test_source_provenance.py`, `tests/test_strategy_components.py` |
| A chunking config is missing from the result | `src/ragbench/experiments/runner.py`, `src/ragbench/core/configuration.py` | `01_chunking/eligibility.parquet`; each config must make at least 20 chunks for every question | `tests/test_experiment_runner.py`, `tests/test_benchmark_config.py` |
| CuAD documents are chunked or embedded repeatedly | `src/ragbench/storage/chunk_cache.py`, `src/ragbench/integrations/llamaindex/indexing.py` | persistent chunk-cache entries and embedding-build cache counters | `tests/test_chunk_cache.py`, `tests/test_public_api.py` |
| Reusing persisted chunks fails or builds the wrong index | `src/ragbench/api.py`, `src/ragbench/integrations/llamaindex/chunk_artifacts.py` | selected `configuration_id`, chunk metadata, `task_id`/`question_id` ordering | `tests/test_saved_chunks.py`, `tests/test_public_api.py` |
| A resumed downstream phase uses unexpected chunks | `src/ragbench/experiments/runner.py`, `src/ragbench/experiments/scheduler.py` | `chunking/selected_chunks_<configuration_id>.parquet` and its input artifact ID | `tests/test_experiment_runner.py`, `tests/test_saved_chunks.py` |
| A phase ignores or misaligns a previous phase's output | `src/ragbench/experiments/runner.py` selects and validates stage artifacts; `src/ragbench/pipeline/executor.py` injects them into LlamaIndex execution | `selected_<artifact>_<configuration_id>.parquet`, `example_id` coverage, and the current phase's `input_artifact_ids` | `tests/test_experiment_runner.py`, `tests/test_reranking.py` |
| Vector count or similarity metric is wrong | `src/ragbench/retrieval/indexing.py`, `src/ragbench/retrieval/vector_store.py`, `src/ragbench/integrations/llamaindex/indexing.py`, `src/ragbench/pipeline/executor.py` | index build metrics, configured similarity, chunk IDs and Qdrant collection | `tests/test_retrieval.py`, `tests/test_task_isolation.py` |
| Retrieval sees another question's documents or K is misleading | `src/ragbench/retrieval/{factory,dense,sparse,bm25,filters}.py`, `src/ragbench/pipeline/executor.py`, `src/ragbench/retrieval/schemas.py` | `03_retrieval/rankings.parquet`; compare requested K, retrieved count, chunk coverage and token coverage | `tests/test_retrieval.py`, `tests/test_task_isolation.py`, `tests/test_strategy_components.py` |
| Hybrid scores/order are unexpected | `src/ragbench/retrieval/{hybrid,fusion}.py` | dense/sparse candidate scores and weighted fusion config | `tests/test_strategy_components.py` |
| Rewrite, expansion, HyDE or decomposition is wrong | `src/ragbench/query_processing/{rewriting,expansion,hyde,decomposition}.py`; strategy selection is in `query_processing/factory.py`, and `integrations/llamaindex/prompts.py` is the compatibility export | `02_query_processing/transformed_queries.parquet` and query-processing metrics | `tests/test_strategy_components.py`, `tests/test_integration.py` |
| Prompt template or answer format is wrong | `src/ragbench/prompting/{zero_shot,few_shot,structured,generation}.py` | `05_prompting/prompts.parquet` and the selected prompt configuration | `tests/test_strategy_components.py`, `tests/test_context_budget.py` |
| Reranking introduces/removes candidates | `src/ragbench/reranking/{factory,cross_encoder,llm_reranker}.py`, `src/ragbench/pipeline/executor.py` | `04_reranking/rankings_before.parquet` vs `rankings_after.parquet` | `tests/test_reranking.py`, `tests/test_artefatti.py` |
| Correct evidence is lost before answer generation | `src/ragbench/pipeline/context.py`, `src/ragbench/integrations/llamaindex/prompts.py` | `05_prompting/prompts.parquet`, selected/dropped chunk IDs, context budget | `tests/test_context_budget.py`, `tests/test_context_budget_level.py` |
| Evaluable counts or quality metrics look wrong | `src/ragbench/evaluation/metrics/`, `src/ragbench/evaluation/validation/`, `src/ragbench/pipeline/evaluation/run.py` | `metrics.parquet` record-level `metrics`, `summary.json` denominators, expected sentence-gold counts | `tests/test_metrics.py`, `tests/test_metrics_additional.py`, `tests/test_evidence_diagnostics.py` |
| Corpus coverage looks like ranking quality | `src/ragbench/pipeline/evidence.py`, `src/ragbench/experiments/runner.py` | `metrics.parquet` evidence `requested_k`, `token_coverage_at_k`, and summary K values | `tests/test_evidence_diagnostics.py`, `tests/test_experiment_runner.py` |
| Phase reruns work or stale output is reused | `src/ragbench/storage/manager.py`, `src/ragbench/experiments/runner.py` | experiment `metadata.json`, stage artifact IDs, config IDs and input artifact IDs | `tests/test_experiment_storage.py`, `tests/test_experiment_runner.py` |
| Grid, seeded sample, ablation or paired comparison is wrong | `src/ragbench/experiments/{factorial,grid_search,random_search,ablation,comparison,scheduler}.py` | expanded configurations and matched `example_id` cohorts | `tests/test_experiment_designs.py` |
| CLI argument parsing or command execution is wrong | `src/ragbench/cli/main.py` routes to the matching module: `run.py`, `evaluate.py`, `analyze.py` or `report.py` | parsed command name and selected handler module | `tests/test_cli.py` |
| Public API or legacy imports break | `src/ragbench/api.py`, `src/ragbench/__init__.py`, `src/ragbench_rag/` | canonical `ragbench` exports and compatibility import mapping | `tests/test_public_api.py`, `tests/test_integration.py` |

## Debug in phase order

1. **Dataset:** verify dataset revision, split, canonical task IDs and expected
   annotation counts (TechQA 272/304; CuAD 418/510).
2. **Chunking:** inspect chunk payloads, per-question counts and eligibility.
   The configured minimum is 20 chunks for every question.
3. **Index/embedding:** confirm vector count, similarity function and cache
   behavior before investigating retrieval.
4. **Query processing/retrieval:** inspect transformed queries and candidate
   rankings; include requested K and corpus coverage with ranking metrics.
5. **Reranking:** compare the candidate IDs before and after ordering. A
   reranker may reorder or truncate, but must not create candidates.
6. **Prompt/generation:** inspect exact prompt/context before judging answer
   metrics.
7. **Aggregation:** check record-level metric values and evaluable denominators
   before trusting summary means.

## Resuming work

The immutable experiment manifest and Parquet artifacts live under
`results/experiments/<experiment-id>/`. Resume with the same experiment ID and
configuration; completed artifacts for the same phase are reused only when
input artifact IDs and configuration IDs match. Changed inputs cannot
overwrite an existing artifact; start a new experiment instead. Downstream
phases consume the selected persisted chunk artifact and build their
LlamaIndex index from it. Transformed queries, retrieval rankings, and
reranking selections are likewise passed to the next relevant phase. The
`upstream_configuration_ids` option selects a particular saved configuration;
without it the runner uses a deterministic profile-based default. The older
`results/.artefatti/` checkpoints and `esperimenti/` entry points remain
available for compatibility with the legacy pipeline.
