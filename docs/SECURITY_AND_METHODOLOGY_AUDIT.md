# RAG-Bench V2 — security and methodological audit

**Audited source:** `refactor/benchmark-v2` at
`b6d45d421d9eaa366e6f64958286252e544a8549` (22 December 2026).

**Status:** static code review plus repository CI inspection. This is not a
formal security verification, a proof of scientific validity, or a claim that
the real benchmark datasets have been executed.

## What the code supports

### RAG execution path

The staged experiment runner processes one task at a time. It selects chunks
by canonical `task_id`, fails when a task has no stored chunks, rebases the
active `question_id` inside the task-local pipeline, and validates that the
persisted chunk IDs and embeddings match. Dense and hybrid retrieval build a
separate Qdrant collection for each task and similarity setting. BM25 receives
only that task's nodes. The pipeline is configured with
`retrieval_mode="per_question"`; retrieved candidates are checked against
both `question_id` and `task_id`.

The older `controlled` mode uses one shared index with a metadata filter. It
is retained for compatibility and experiments, but it is not equivalent to
physical per-task isolation. Do not describe the two modes as the same
guarantee. Global retrieval is rejected when benchmark task metadata is active.

### Ground truth and retrieval metrics

The dataset adapter preserves source sentence annotations and annotation
variants. The generated `response` is not silently promoted to a verified
reference answer. Generation metrics are unavailable when a verified
reference is absent.

The alignment engine distinguishes full, partial and absent sentence matches,
records unmapped gold sentences, and unions matched token intervals so
overlapping chunks do not double-count source coverage. Sentence ranking
groups sentences originating in the same retrieved chunk as ties; the ranking
metrics calculate expected values over permutations within those ties.

A source annotation with a missing or duplicate sentence key is not valid
retrieval ground truth. The audit branch fixes the evaluability flag and
ensures chunk-level as well as sentence-level retrieval metrics remain
unavailable for those records. A valid gold sentence that the chunker fails to
preserve is different: it remains evaluable and receives a zero chunk-level
score where no gold chunk was produced.

### Selection and reproducibility controls

The validation/confirmation path freezes selected configuration IDs together
with dataset identity, revision, subset, seed and provenance of source metric
artifacts. Confirmation requires that frozen selection rather than selecting
new winners from test metrics. Artifact references and experiment IDs have
path-component checks; YAML configuration is loaded using `yaml.safe_load`.

## Security boundaries and remaining risk

- The FastAPI server defaults to `127.0.0.1`, but has no user
  authentication. Keep it local. Do not expose it on a public interface or
  shared network without authentication, authorization, TLS and request
  protection.
- Retrieved documents are untrusted input. Prompts asking the model to answer
  only from context do not, by themselves, prevent prompt injection embedded
  in retrieved passages. Treat context as data, not instructions; add
  adversarial prompt-injection tests before using untrusted corpora.
- The validation-selection SHA-256 digest detects accidental changes but is
  not a keyed signature. Anyone able to rewrite both the metadata and the
  digest can forge the snapshot.
- The inspected branch was not protected and its head commit was unsigned.
  Require protected branches, mandatory passing checks and signed commits
  where project governance requires provenance.
- Static inspection cannot establish absence of vulnerabilities in all
  322 files or all dependencies. Run dependency and secret scanning and
  review the complete application deployment configuration.

## Methodological limits — do not overclaim

1. The repository documentation identifies expected dataset sizes and
   annotation counts, but those expectations are not experimental results.
   Run the audit against the pinned Hugging Face revision and retain its
   output before reporting actual denominators or performance.
2. The documented primary design is staged/one-factor-at-a-time, not a full
   factorial design. It does not estimate all interactions between chunking,
   retrieval, reranking, query processing and prompting.
3. Context assembly and a complete end-to-end evaluation are not yet
   first-class experiment phases. Fixed top-K results are not equivalent to
   a fixed context-token budget.
4. Retrieval Precision/Recall/nDCG, sentence coverage and evidence-span
   coverage are distinct endpoints. Do not label sentence or chunk recall
   as Evidence Recall.
5. The documented pairwise validation comparisons are exploratory and do not
   apply multiple-comparison correction. Select a primary endpoint and a
   small set of confirmatory contrasts, or apply a declared correction such
   as Holm to the family of confirmatory tests.
6. CuAD questions are clustered by contract and may also share templates.
   Contract-clustered inference is a sensible primary analysis; template and
   crossed-cluster analyses should be declared sensitivity analyses, with
   their estimands clearly explained.
7. Deterministic settings and a dataset revision pin help reproducibility,
   but the experiment record should also capture exact embedding-weight
   revision, Ollama model digest, package lock, hardware/runtime and all RNG
   seeds. A model name alone is not an immutable model identity.
8. No sample-size/power justification is encoded as a completed result. Report
   the actual evaluable task count and uncertainty, not just the raw number
   of dataset rows.

## Minimal execution gate before an academic claim

1. Run the full test suite and retain the CI run URL and test summary.
2. Run the dataset audit on the pinned revision for exploration, validation
   and test. Publish raw rows, canonical tasks, duplicates, annotation
   conflicts, invalid/missing gold and final evaluable denominators.
3. Verify that no task, duplicate group, contract (where the protocol requires
   it), or annotation variant leaks across the split boundaries.
4. Freeze the primary metric, K or context budget, comparison cohort and
   configuration-selection rule before opening the test results.
5. Run confirmation once with the frozen candidates. Report paired deltas,
   confidence intervals, effect sizes, cluster-aware inference for CuAD and
   correction for any confirmatory multiple comparisons.
6. Archive configuration, code commit, dataset revision, model digests,
   environment, per-task outputs and failure/exclusion reasons.

Passing tests demonstrates tested software properties; it does not prove that
the benchmark answers a scientific question or that a thesis deserves a
particular grade.
