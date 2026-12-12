# RAG-Bench V2 — implementation plan

**Branch:** refactor/benchmark-v2  
**Primary datasets:** TechQA and CuAD; validation split; revision pinned in config.py.

> Historical implementation snapshot. Current module paths and diagnostics are
> in [docs/AI_DEBUG_INDEX.md](docs/AI_DEBUG_INDEX.md).

## Initial audit

The repository already had a modular LlamaIndex pipeline, per-task document construction, GroundTruthAlignmentEngine, strict/inclusive chunk and sentence metrics, dense/sparse/hybrid retrieval, reranking, query processing, prompting, optional RAGAS, Qdrant/Ollama, artifact caching, RunStore, reporting and level-based experiments.

| Area | Initial verified condition | V2 action |
|---|---|---|
| TechQA | MD5(question, corpus); first duplicate row silently won; dedup off by default | SHA-256 identity, compare annotations, keep all response variants, expose conflicts |
| CuAD | Question-contract pairs retained but no stable contract/template/task IDs | Content-derived contract and task IDs; exact normalized question template |
| Corpus | Existing per-question document construction | Preserve, attach task/source provenance and assert no foreign candidates |
| Retrieval | controlled filter pre-top-K; global also existed | Keep controlled/per_question, reject global in primary study |
| Chunking | Grid and secondary chunkers already existed | Reuse existing recursive 64/128/256 primary grid |
| Ground truth | Full/partial/none matching and source sentence intervals existed | Add retrieval-time evidence recovery and distinct source corpus coverage |
| Statistics | Query-row bootstrap | Paired task bootstrap and CuAD contract/template cluster analysis |
| Runs/CLI | Existing artifact store, manifest, reports and individual level commands | Task-keyed artifacts, expanded manifests, audit and study/plan commands |

## Work implemented

- task_identity.py: canonical Unicode/whitespace text normalization, namespaced SHA-256; TechQA question+corpus identity; CuAD contract-content/template/task identities; conflict-aware grouping preserving source IDs, generated responses and complete annotation variants.
- data.py/config.py: canonicalize TechQA/CuAD before sampling; attach task_id, contract_id and question_template_id to samples and source docs; defaults for chunk grid, min chunks and K.
- dataset_audit.py: raw/canonical counts, unique questions/documents/contracts/templates, gold evaluability, conflict and alignment reports, split-overlap audit.
- cohort.py: per-task threshold, common intersection and per-configuration eligibility/exclusions.
- framework_base.py/retrieval.py/runner.py: provenance, task-scope checks, strict/inclusive evidence metrics, chunk coverage and original corpus token coverage; fixed context-budget selection.
- artefatti.py: task-keyed intermediate rows and cache-version bump; prior runs/files are not deleted.
- runs.py/report.py: task/cohort/revision/contract/template manifest fields, evidence CSV metrics, paired task and clustered CuAD bootstrap.
- statistical_analysis.py: paired task bootstrap, one-way contract/template cluster bootstrap and crossed contract×template pigeonhole sensitivity.
- livelli/context_budget.py: fixed retriever/top-K, configurable context-token budgets.
- CLI: audit, optional cross-split audit, study, plan/dry-run, phases, seed, samples, config and budget controls.
- Synthetic tests added for identity/conflicts, expected count fixtures, cohorts, bootstrap, task isolation, source offsets, evidence reconstruction and context budget.
- Scientific docs added under docs/.

## P1–P11 status

| Phase | Status | Notes |
|---|---|---|
| P1 Dataset model/audit | Implemented; real-data check pending | Expected counts are not observed until audit runs |
| P2 Per-query corpus | Strengthened | Existing corpus isolation retained; task/question checks fail closed |
| P3 Ground truth | Partial | Evidence union/strict-inclusive diagnostics added; boundary and tokenizer edge cases need more validation |
| P4 Cohort | Implemented selection | Secondary per-config IDs saved; secondary runs/aggregation not automated |
| P5 Chunking | Primary grid wired | Recursive size grid reused; full dimensional statistics and factorial chunker interactions remain |
| P6 Embeddings/retrieval | Partial | Existing dense/sparse/hybrid reused; multi-model embedding sweep remains |
| P7 Reranking/query/prompting | Existing levels reused | Full candidate-pool manifests and generation evaluation require further validation |
| P8 Statistics | Core implemented | Crossed cluster bootstrap is sensitivity-only pending statistical review |
| P9 Orchestration | Partial | Audit/study/plan exist; plan counts are not runtime estimates |
| P10 Reports/docs | Partial | Audit/cohort/docs exist; full chart suite and contract/template dashboards remain |
| P11 Tests | Added, not executed | No tests may be claimed passing until pytest/CI executes them |

## Decisions and risks

1. CuAD template ID uses exact normalized question text; verify that this yields 41 templates in the pinned data. No fuzzy semantic grouping is performed.
2. Conflicting annotation groups remain non-evaluable; all original annotation payloads are preserved. No majority vote, first-row choice or silent union.
3. Split is metadata, not part of task ID, so identical tasks across splits can be detected.
4. TechQA document texts are normalized and sorted for identity hashing, but original documents remain unchanged in records.
5. Corpus Token Coverage only counts chunks with exact source-substring offsets; offset availability is reported, unknown offsets are not guessed.
6. Fixed-context budget counts joined retrieved text and separators, not system prompt/synthesizer overhead.
7. Crossed CuAD bootstrap uses the product of contract and template resampling weights; it requires independent statistical review.
8. No real dataset audit or full benchmark has been run as part of this coding increment.

## Phase reports (relazione di fase)

- `phase_report.py`: at the end of each study phase writes `relazione.md` (data-driven Italian report: objective, design, statistics, ranking with 95% CI and Bonferroni-adjusted paired comparisons, discussion, threats to validity), `tables/*.csv|md` and `fig_*.png` with full captions (dataset, split, cohort, N, configurations, aggregation, CI).
- Primary metric is declared a priori per phase (`PHASE_SPEC`); the winner is decided only on it. Mean rank over other metrics is descriptive. CuAD: contract-cluster bootstrap (primary), template views as sensitivity.
- `genera_report_finale` / `ragbench-rag final-report`: per-dataset summary of the latest phase reports; the composed pipeline is explicitly flagged as not yet measured.
- Tests: `tests/test_phase_report.py` (synthetic data only). Status: 11 passed in an isolated sandbox with synthetic frames; NOT yet executed inside this repository.
- Known gaps: column names of evidence/chunking task-level metrics are resolved by candidate lists and suffix fallback; verify on a real run that no figure/table appears in `warnings` of `phase_report.json`. Micro-per-evidence aggregation needs a gold-token-count column that may not exist.

## Required next steps

- Run uv sync --extra dev and uv run pytest -q; correct all failures.
- Run audits on the pinned real validation split; inspect annotation conflicts and verify 304/152 and 510/102/41.
- Validate source offsets on repeated phrases, normalized whitespace and all chunkers.
- Complete boundary-break/overlap/token-distribution statistics.
- Implement multi-model embedding sweeps with cache invalidation and isolated vector collections.
- Execute secondary per-config cohorts and macro-per-contract/template aggregation.
- Complete full chart suite and CPU/RAM/GPU/latency/token instrumentation.
- Add a mock-only end-to-end integration run before real-model experiments.

## Safe commands

    uv run ragbench-rag audit --dataset techqa --split validation
    uv run ragbench-rag audit --dataset cuad --split validation
    uv run ragbench-rag audit --dataset cuad --split validation --cross-split
    uv run ragbench-rag study --dataset techqa --plan
    uv run ragbench-rag study --dataset cuad --plan
    uv run pytest -q

Plan commands do not load datasets or models. The real study is intentionally not run during implementation.
