# RAGBench-RAG documentation

Start here, then follow the guide for the work you need to do:

| Goal | Read |
| --- | --- |
| Install runtime dependencies | [Installation](installation.md) |
| Run a first local experiment | [Quickstart](quickstart.md) |
| Understand package boundaries | [Architecture](architecture.md) |
| Understand the experimental protocol and fixed variables | [Methodology](METHODOLOGY.md) |
| Run a staged benchmark or resume a phase | [Experiments](EXPERIMENTS.md) |
| Reproduce runs and inspect their manifests | [Reproducibility](REPRODUCIBILITY.md) |
| Load and normalize RAGBench data | [Dataset format](dataset_format.md) |
| Change YAML grids and settings | [Configuration](configuration.md) |
| Interpret metric definitions and denominators | [Metrics reference](METRICS_REFERENCE.md) |
| Read and write benchmark outputs | [Storage](storage.md) |
| Use the notebook-friendly library API | [API reference](api_reference.md) |
| Inspect dataset identity, duplicates and annotation quality | [Dataset analysis](DATASET_ANALYSIS.md) |
| Diagnose a bad result by phase, artifact and test | [AI debug index](AI_DEBUG_INDEX.md) |

## Code map

- `src/ragbench/core/`: configuration, data contracts, validation and
  reproducibility primitives.
- `src/ragbench/datasets/`: Hugging Face loading, normalization, splitting and
  caching.
- `src/ragbench/chunking/`, `query_processing/`, `retrieval/`, `reranking/` and
  `prompting/`: independently selectable RAG strategies.
- `src/ragbench/integrations/llamaindex/`: LlamaIndex adapters; this is the
  framework boundary, not the home of benchmark policy.
- `src/ragbench/pipeline/`: execution, context construction and per-example
  evaluation.
- `src/ragbench/experiments/`: configuration grids, phase execution, search,
  ablation and result comparison.
- `src/ragbench/cli/`: parser plus separate run, evaluation, analysis and
  reporting command handlers.
- `src/ragbench/storage/`: immutable Parquet artifacts and manifests.
- `src/ragbench/evaluation/`, `analysis/` and `reporting/`: metrics, statistical
  analysis and generated reports.
- `configs/`: dataset settings and per-phase experimental grids.
- `esperimenti/` and `ragbench_rag/`: compatibility entry points.

## Development checks

Run the focused tests while changing a phase, then the full suite before
publishing:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_strategy_components.py
.\.venv\Scripts\python.exe -m pytest -q
```

The chunk-size study is intentionally centered on TechQA and CuAD. Read the
methodology before comparing other subsets; their corpus shape and gold labels
do not make them interchangeable with the primary benchmark.
