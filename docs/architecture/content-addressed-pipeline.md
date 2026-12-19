# Content-addressed experiment pipeline

The staged v2 runner remains responsible for configuration generation, eligibility,
upstream selection, branching, retrieval, reranking and prompting. This branch adds
a content-addressed preparation/cache layer before and across those existing phases.

## Identities and duplicate reconciliation

- A document key is SHA-256 of the exact UTF-8 document text. Whitespace is not
  normalized because offsets, tokenization and chunk boundaries depend on it.
- A query key is SHA-256 of the exact UTF-8 question.
- A corpus key is a deterministic hash of the ordered document-hash list.
- A task-content key is the pair of query hash and corpus hash. Identical query
  strings against different corpora therefore remain different retrieval tasks.
- `unique_documents`, `unique_queries`, and `unique_corpora` are dictionaries
  keyed directly by their SHA-256/deterministic identity, not arrays requiring a
  secondary scan.
- `content_catalog.json` stores unique document text (keyed by hash), unique
  questions, unique ordered corpora, task-to-content mappings and original response
  / annotation records. The experiment manifest points to this immutable cohort
  catalog and includes its summary.

The existing canonical dataset loader remains in use. Its annotation and response
variants are retained; the catalog adds a source-row mapping rather than merging
gold labels or discarding generator-specific responses.

## Persistent cache layout

The default root is `results/.content-cache`; override it with
`RAGBENCH_CONTENT_CACHE_DIR`.

- `documents/<document_sha>/chunking/<configuration_sha>.json`: chunk texts,
  per-chunk source offsets and reusable splitter metadata.
- `documents/<document_sha>/embedding/<configuration_sha>.json`: vectors for
  chunks produced from that document with that chunker/configuration/model.
- `questions/<query_sha>/query_processing/<configuration_sha>.json`: transformed
  query, subquestions, model and transform configuration.
- `questions/<query_sha>/embedding/<configuration_sha>.json`: query vector and
  embedding model/method.

Chunker parameters, semantic chunker model and embedding model participate in
cache identities. A cache entry is validated before use; corrupt or incomplete
entries are recomputed. When all chunk and query vectors are cached, the embedding
model is not loaded just to recreate vectors; query-processing models are also
loaded only on a cache miss. The new chunk cache can migrate compatible entries
from the pre-existing `.chunk-cache`.

## Gold overlap convention

Chunk records carry `isGoldByVariant`, `goldOverlapByVariant`, and an aggregate
`isGold` convenience flag. The 5% threshold is measured against each relevant
sentence span: a chunk is positive for an annotator variant when it overlaps at
least 5% of any relevant span in the same source document. The aggregate flag is
the union across variants for filtering/inspection only. Retrieval evaluation
continues to align and score each independent gold variant separately; conflicting
annotator labels are not collapsed into a single relevance judgment.

Only exact source offsets emitted by provenance alignment are used for this label.
Chunks without exact offsets remain unlabeled rather than receiving guessed gold.

## Persisted outputs

The regular v2 Parquet artifacts and configuration DAG are preserved. Splitter and
semantic-model construction is lazy: a full chunk-cache hit does not instantiate
the chunker model. In addition to chunk records and task metrics, chunking now writes `corpus_metrics` per task
and chunker configuration, including source sizes, chunk counts, unique chunks and
variant-specific gold chunk counts. Embedding records retain chunk/document hashes
and gold flags; query-processing and query-embedding artifacts still emit one row
per task so downstream branches can recover the original task mapping.

The content catalog and cache are optimization/source artifacts; they do not
replace the v2 experiment manifest, per-configuration metrics, split-role checks,
or validation-to-confirmation protocol.
