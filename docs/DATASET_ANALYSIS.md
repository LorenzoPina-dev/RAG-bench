# Dataset analysis — TechQA and CuAD

## Count status
The following are expected acceptance checks, not observed values from this implementation increment. The pinned real Hugging Face validation split has not been loaded.

| Subset | Expected raw rows | Expected canonical tasks | Further expected structure |
|---|---:|---:|---|
| TechQA | 304 | 152 | Two generator variants per question/corpus task |
| CuAD | 510 | 510 | 102 contracts and 41 exact question templates |

Mismatches are reported, not corrected artificially.

## TechQA
Identity: dataset + normalized question + normalized source corpus. Generator and generated response do not affect task identity. Each canonical task preserves source IDs and all GPT/Claude response variants. Before grouping, sentence annotations, relevant/utilized sentence keys and annotation metadata are compared. Conflict groups retain every annotation payload and are excluded from the primary gold-evaluable cohort.

## CuAD
Identity: contract-content hash + exact normalized question-template hash + question. Same question over different contracts is a different task; different question over the same contract is a different task. Exact duplicate question-contract rows are collapsed only after annotation comparison. Contract IDs derive from content, template IDs from exact normalized question text. The audit checks 510 tasks, 102 contracts and 41 templates.

## Gold evaluability
A source task is initially evaluable when it has at least one gold sentence key and every referenced key exists in source documents_sentences, with no unresolved conflict. This pre-chunking check is not a substitute for exact span/offset validation; chunk-specific alignment is assessed by GroundTruthAlignmentEngine.

## Cross-split contamination
audit --cross-split compares task IDs, normalized question hashes, exact document hashes and CuAD contract hashes across train/validation/test. Shared document/contract content implies dependence even when questions differ. This is diagnostic evidence, not proof of split independence.

## Outputs
Audit files are written to results/<dataset>/dataset_audit/<UTC timestamp>/ with JSON and Markdown summary, plus a cross-split JSON when requested. No real counts are embedded until the audit is run on the pinned dataset revision.


## Persistent metric cache

Dataset analysis artifacts are stored under `results/.content-cache/analysis/`
(the root can be redirected with `RAGBENCH_CONTENT_CACHE_DIR`). The cache is
keyed by the pinned Hugging Face revision, subset/configuration, split, sample
limit, seed, canonicalization policy, analysis schema and relevant tokenizer /
chunk-estimator settings.

- The frontend profile is cached as a complete report, including distributions
  and per-task summary rows. It is checked before loading the dataset or
  tokenizer assets, so a warm request survives a server restart.
- Task-detail responses are cached by source annotations and also indexed by
  cohort + task ID for click-through requests.
- The CLI partition analysis caches the full partition summary and each
  content-derived task profile. Changing only report aggregation settings
  reuses per-task profiles; changing the input revision or metric parameters
  invalidates the appropriate layer.
- Dataset audits cache the complete canonicalized audit per pinned split and
  reuse token counts per source text. Token counts from dataset profiling are
  stored in the shared content cache as well.

Use `--refresh` on the dataset-analysis CLI or `refresh=True` on the audit /
profile API to force a recalculation. Bump the relevant cache schema/version
whenever metric semantics change.


## Real chunk-count cache for the study command

The pre-study cohort calculation uses the real recursive splitter, not a theoretical
chunk-count approximation. Its result is cached at three levels:

- dataset revision + ordered task IDs + complete chunk-size grid, returning the
  task-to-count matrix before reading or hashing document text;
- task ID -> ordered document hashes, avoiding repeated text hashing when only
  the chunk grid or cohort composition changes;
- unique source-document hash + recursive chunker parameters, allowing changed
  cohorts and grids to reuse the document counts already measured.

The warm cohort hit does not instantiate the splitter or touch document payloads.
Shared contracts referenced by multiple questions are chunked once per size /
overlap. The generated cohort manifest records hit/miss counts under
`chunk_count_cache`.
