# Reproducibility

Use Python 3.11+, uv and pyproject.toml dependencies. Dataset ID is galileo-ai/ragbench; RAGBENCH_REVISION in config.py pins the source revision and is recorded in run manifests.

## Audit first

    uv run ragbench-rag audit --dataset techqa --split validation
    uv run ragbench-rag audit --dataset cuad --split validation
    uv run ragbench-rag audit --dataset cuad --split validation --cross-split

Review the count checks and every annotation conflict before selecting the main cohort.

## Inspect plans

    uv run ragbench-rag study --dataset techqa --plan
    uv run ragbench-rag study --dataset cuad --plan
    uv run ragbench-rag study --dataset both --plan
    uv run ragbench-rag study --dataset both --plan --phases context_budget --context-budgets 512,1024,2048

Plan mode does not load data, embeddings or LLMs. Exact cohort size is measured only by audit/chunk-count execution.

## Run

    uv run ragbench-rag study       --dataset both --split validation       --chunk-sizes 64,128,256 --min-chunks 20       --k-values 1,3,5,10,20 --context-budgets 512,1024,2048       --seed 42 --samples 0

Use --phases for a subset of levels, --no-ragas to skip judge metrics. --no-generation does not guarantee query transforms or LLM rerankers are model-free. Global retrieval is rejected by primary study.

## Tests

    uv sync --extra dev
    uv run pytest -q

Tests are synthetic and should not download RAGBench or models. Only report tests as passed after local/CI execution.

## Runs and cache
Run manifests preserve revision, task IDs, cohort hash, contract/template IDs and configuration. Old run artifacts are not deleted. Cache schema versions were bumped for task-keyed identity. Paired reports require identical task IDs, dataset/split/revision and cohort metadata.
