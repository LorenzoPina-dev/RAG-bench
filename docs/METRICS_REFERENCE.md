# Metrics reference — RAG-Bench V2

Do not combine chunk-, sentence-, evidence-, corpus-coverage and RAGAS metrics into one score.

## Ranking
Let R be the unique relevant units and L_K the unique retrieved units up to K.

| Metric | Definition | Unit |
|---|---|---|
| Precision@K | relevant unique results in L_K / K (also report available result count when fewer than K are returned) | chunk/sentence |
| Recall@K | relevant unique results in L_K / |R| | chunk/sentence |
| F1@K | harmonic mean of Precision@K and Recall@K: 2·P·R/(P+R), 0 when P+R=0 | chunk/sentence |
| Hit Rate@K | 1 if L_K intersects R, else 0 | chunk/sentence |
| MRR | reciprocal rank of first relevant result; 0 if none | chunk/sentence |
| MAP@K | mean precision at relevant ranks with K-limited normalization | chunk/sentence |
| nDCG@K | binary-gain DCG / ideal DCG | chunk/sentence |
| Retrieved Count@K | unique returned units in the visible prefix (not a quality score) | chunk/sentence |
| First Relevant Rank | expected rank of the first relevant item in the complete ranking | chunk/sentence |
| First Relevant Rank Bounds | minimum/maximum possible first relevant rank when items are tied | chunk/sentence |
| First Relevant Rank@K | expected first relevant rank conditional on a relevant item occurring within K; null when the top-K hit probability is zero | chunk/sentence |

Strict/inclusive variants remain separate. Sentence IDs are deduplicated. When multiple
sentences belong to the same retrieved chunk, they are treated as a tied rank group:
reported metrics are expectations over every uniform permutation within that group,
not values from an arbitrary sentence order. Precision uses the fixed denominator K.
MAP@K uses the K-limited denominator min(number of relevant units, K).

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
Within each retrieved chunk, token intervals are unioned before counting contributions;
overlap between different retrieved chunks is counted as duplicate evidence.

## Chunking preservation and boundaries
Gold Sentence Fragmentation Rate = gold sentences whose complete token span can be
reconstructed only by combining at least two chunks / all valid gold sentences.
It does not count a partly recovered but still incomplete sentence as successfully
fragmented/reconstructed.

Gold Boundary Break Rate = gold sentences crossed by at least one exact chunk start or
end offset strictly inside the source sentence / valid gold sentences with exact source
offsets. It is calculated only when every evaluated gold sentence and every chunk has an
exact, verified source offset. Otherwise the value is null and a reason is recorded.
This is different from fragmentation: an overlap may preserve a complete sentence in
one chunk even when another chunk boundary also crosses it.

## Corpus coverage
Chunk Coverage@K = unique retrieved chunk IDs / total task chunks. Token Coverage@K = unique source tokens intersected by the union of exact source-character offsets / all source-document tokens. Gold Evidence Coverage@K = unique gold tokens covered / total gold tokens. Their denominators are different. Token Coverage is only reported from exact source offsets; offset-aligned fraction is a separate diagnostic.

## Aggregation
Macro per task gives every task equal weight. Macro per contract/template first aggregates within each group, then weights groups equally. Micro per evidence/token pools numerators and denominators before division. Current report implements task-macro evidence metrics and micro strict/inclusive evidence aggregates; full contract/template macro tables remain open.

## Fixed K and Fixed Context Budget
Fixed K uses a common result count. Fixed Context Budget retains whole ranked chunks under a shared token cap, dropping the first over-budget chunk and all lower-ranked chunks. The budget counts joined context text and separators, not the complete prompt template.

## Statistics
TechQA: paired bootstrap over task_id. CuAD: primary contract-clustered paired bootstrap, template-clustered sensitivity and crossed-cluster pigeonhole sensitivity. Crossed task weights are products of contract and template bootstrap multiplicities and require statistical review.

## RAGAS and performance
Context Precision/Recall, Faithfulness, Answer Relevancy and Answer Correctness are judge/reference-based RAG quality metrics, not exact IR metrics. Generated dataset response is not a human gold answer. System latency and evaluation/judge latency must be separate; index build time is not query latency. GPU and token metrics depend on backend observability. Retrieval-only runs mark answer
quality metrics as not applicable (null); an empty answer is not scored as a failed
generation. Estimated token counts are explicitly not model-reported usage.
