# Methodology — RAG-Bench V2

## Objective
Measure how chunking and retrieval choices affect ranking, preservation, completeness, redundancy and computational cost of source evidence. TechQA and CuAD remain separate benchmarks.

## Data and identity
Use validation and the revision pinned in config.py. TechQA task identity is dataset + normalized question + normalized source corpus; generator and generated response are excluded. CuAD task identity is normalized contract content + exact normalized question template + question text. Contract IDs are content-derived. Template IDs use exact question text, not semantic similarity. Split is metadata rather than part of task identity, supporting cross-split overlap audit.

## Duplicates and annotation conflicts
Canonicalization occurs before sampling. Source record IDs, response variants and complete annotation payloads/signatures are preserved. Any disagreement in the compared annotation payload marks the task conflicted and non-evaluable in the primary cohort. No first-row gold, majority vote or silent union is applied. Dataset response fields remain generated outputs, not human-verified reference answers.

## Per-task corpus and isolation
Each task uses only its own documents. Source documents remain separate through chunking. Chunks carry task, source, contract/template (CuAD), chunk and source-offset provenance. The primary study rejects global retrieval. controlled applies a metadata filter before candidate selection; per_question builds task-only indexes. Retrieved and cached candidates must carry matching question/task provenance or retrieval fails closed.

## Chunking and cohort
Primary size grid: recursive splitter at 64/128/256 tokens, overlap rounded to 13/26/51 (20%). The algorithm is held fixed across the primary size comparison. For each task, the common cohort intersects tasks with source-level valid non-conflicting gold and at least 20 chunks for every configured size. Per-configuration eligibility and exclusion reasons are saved separately.

## Evidence metrics
Sentence matching retains full, partial and none states. Retrieved chunk intervals are unioned so overlapping chunks do not double-count gold tokens. Inclusive reconstruction permits complementary partial chunks to complete a sentence; strict reconstruction accepts full sentence-to-chunk matches only. Source corpus Token Coverage is a separate metric and requires exact source character offsets; chunks without exact offsets are not assigned guessed positions.

## Fixed K and fixed context budget
Fixed K compares a common result count, bounded by available results. Fixed Context Budget varies the maximum joined retrieved-text token count with retriever and top-K held constant. Current policy retains a ranked prefix and drops the first whole chunk exceeding the budget and all lower-ranked chunks. No chunk is truncated or rewritten. Budget counts chunk text plus two-newline separators, not system prompt or synthesizer template overhead.

## Statistics
TechQA inferential unit: canonical task_id, paired bootstrap over tasks. CuAD: 510 task rows are dependent; contract-clustered paired bootstrap is primary, template-clustered bootstrap is sensitivity, crossed contract×template pigeonhole bootstrap is further sensitivity. Paired comparisons require identical task IDs and matching dataset/split/revision/cohort metadata. Crossed bootstrap requires statistical review.

## Limitations
Multi-model embedding sweeps, automatic execution of secondary cohorts, full factorial chunker interactions, complete per-contract/template tables and the full chart suite remain open. Fixed-context budget phase evaluates evidence selection, not generated answer quality. Real dataset counts/results are not asserted until audit/study runs.
