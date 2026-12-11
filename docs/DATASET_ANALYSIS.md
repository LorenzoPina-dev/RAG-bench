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
