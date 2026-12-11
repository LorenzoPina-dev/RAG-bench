# Experiment protocol — RAG-Bench V2

## Primary chunking
Recursive chunker at 64/128/256 tokens and 20% overlap (13/26/51 after rounding). The algorithm is fixed while size changes. Fixed and semantic chunkers remain secondary.

## Fixed K
Existing retrieval level compares dense, BM25 sparse and hybrid over requested K values, using each task's own corpus. If fewer candidates are available than K, report the available result count rather than pretending K results exist.

## Fixed Context Budget
The context_budget level fixes hybrid retrieval and dataset-profile top-K, then varies --context-budgets (default 512,1024,2048). Budget is applied after retrieval/reranking and before synthesis. A ranked prefix is retained; the first complete chunk that would exceed the budget and all lower-ranked chunks are dropped. Chunk text is never truncated. Per-task details include total/used/remaining budget and selected/dropped chunk IDs. The current CLI invokes this phase retrieval-only: it evaluates which evidence fits, not generated answer quality.

## Cohort
Common cohort requires source-level evaluable gold, no unresolved conflicts and at least the minimum chunks per task for every primary size. Per-config ID sets/exclusions are saved. The main run executes the common cohort; secondary per-config runs and their aggregation are not automatic yet.

## Existing levels reused
- livelli/chunking.py: existing primary grid and alternative chunkers.
- livelli/retrieval.py: dense, sparse, hybrid and K sweep.
- livelli/reranking.py: baseline, cross-encoder, LLM and optional FlashRank.
- livelli/query_processing.py: rewriting, expansion, HyDE and decomposition.
- livelli/prompting.py: zero-shot, few-shot, structured and context formatting.
- livelli/context_budget.py: fixed context-token budget.
- livelli/composizione.py: cumulative composition, separate from one-factor-at-a-time primary analysis.

## Remaining
Multi-model embedding sweep, factorial chunker interactions, execution/aggregation of secondary cohorts, full contract/template macro tables, all requested charts and complete performance instrumentation are not yet integrated.
