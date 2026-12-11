# Metrics reference — RAG-Bench V2

Do not combine chunk-, sentence-, evidence-, corpus-coverage and RAGAS metrics into one score.

## Ranking
Let R be the unique relevant units and L_K the unique retrieved units up to K.

| Metric | Definition | Unit |
|---|---|---|
| Precision@K | relevant unique results in L_K / K (also report available result count when fewer than K are returned) | chunk/sentence |
| Recall@K | relevant unique results in L_K / |R| | chunk/sentence |
| Hit Rate@K | 1 if L_K intersects R, else 0 | chunk/sentence |
| MRR | reciprocal rank of first relevant result; 0 if none | chunk/sentence |
| MAP@K | mean precision at relevant ranks with K-limited normalization | chunk/sentence |
| nDCG@K | binary-gain DCG / ideal DCG | chunk/sentence |

Strict/inclusive variants remain separate. Sentence IDs are deduplicated.

## Evidence
For each gold sentence, matched token intervals from retrieved chunks are unioned before counting.

| Metric | Definition |
|---|---|
| Gold Evidence Coverage@K | unique gold sentence tokens covered / total gold sentence tokens |
| Gold Evidence Complete Recall@K | fully reconstructed gold sentences / usable gold sentence count |
| Gold Sentence Recovery Rate@K | gold sentences with any recovered token / usable gold sentence count |
| Evidence MRR | mean reciprocal rank of first contributing chunk per gold sentence; missing sentences contribute zero |
| First Relevant Evidence Rank | first rank contributing any gold interval |
| First Complete Evidence Rank | first rank at which a gold sentence becomes complete |
| Evidence Fragmentation | mean contributing chunks per recovered sentence |
| Chunks-to-Completion | mean number of contributing chunks needed for complete reconstruction |
| Duplicate Evidence Rate | repeated gold token contributions / all gold-token contributions |
| Unique Gold Sentences@K | number of gold sentence IDs with non-zero recovery |

Strict evidence accepts full sentence matches only; inclusive evidence unions full and partial intervals.

## Corpus coverage
Chunk Coverage@K = unique retrieved chunk IDs / total task chunks. Token Coverage@K = unique source tokens intersected by the union of exact source-character offsets / all source-document tokens. Gold Evidence Coverage@K = unique gold tokens covered / total gold tokens. Their denominators are different. Token Coverage is only reported from exact source offsets; offset-aligned fraction is a separate diagnostic.

## Aggregation
Macro per task gives every task equal weight. Macro per contract/template first aggregates within each group, then weights groups equally. Micro per evidence/token pools numerators and denominators before division. Current report implements task-macro evidence metrics and micro strict/inclusive evidence aggregates; full contract/template macro tables remain open.

## Fixed K and Fixed Context Budget
Fixed K uses a common result count. Fixed Context Budget retains whole ranked chunks under a shared token cap, dropping the first over-budget chunk and all lower-ranked chunks. The budget counts joined context text and separators, not the complete prompt template.

## Statistics
TechQA: paired bootstrap over task_id. CuAD: primary contract-clustered paired bootstrap, template-clustered sensitivity and crossed-cluster pigeonhole sensitivity. Crossed task weights are products of contract and template bootstrap multiplicities and require statistical review.

## RAGAS and performance
Context Precision/Recall, Faithfulness, Answer Relevancy and Answer Correctness are judge/reference-based RAG quality metrics, not exact IR metrics. Generated dataset response is not a human gold answer. System latency and evaluation/judge latency must be separate; index build time is not query latency. GPU and token metrics depend on backend observability.
