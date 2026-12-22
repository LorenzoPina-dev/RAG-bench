"""Live phase analytics and figures for the standalone RAGBench frontend.

The module reads immutable per-configuration Parquet artifacts. It never
recomputes benchmark metrics or merges gold annotation variants.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Mapping, Sequence

_STATUS_COLORS = {
    "completed": "#16a34a",
    "running": "#f59e0b",
    "failed": "#dc2626",
    "skipped": "#9ca3af",
    "pending": "#64748b",
}

_CHUNK_GOLD_METRICS = (
    "n_gold_sentences",
    "gold_tokens",
    "gold_words",
    "recovered_gold_tokens",
    "recovered_gold_words",
    "gold_alignment_success_rate",
    "gold_evidence_preservation_rate",
    "gold_span_coverage",
    "gold_span_integrity",
    "gold_span_integrity_single_chunk",
    "gold_single_chunk_integrity",
    "complete_gold_sentence_preservation",
    "gold_sentence_recovery_rate",
    "gold_partial_or_full_preservation_rate",
    "gold_sentence_average_coverage",
    "gold_sentence_fragmentation_rate",
    "gold_fragmentation_rate",
    "gold_fragmentation_mean_intersecting_chunks",
    "gold_mean_chunks_intersecting_per_sentence",
    "gold_boundary_break_rate",
    "gold_single_chunk_failure_rate",
    "gold_boundary_break_rate_single_chunk",
    "gold_boundary_cut_count",
    "gold_boundary_evaluable_sentences",
    "gold_boundary_offset_coverage",
    "gold_sentence_fragmentation_count",
    "gold_sentence_fragmentation_mean_chunks",
    "gold_duplicate_token_occurrences",
    "gold_duplicate_word_occurrences",
    "gold_duplicate_rate",
    "gold_word_duplication_rate",
    "unmapped_gold_sentence_count",
    "unmapped_gold_sentence_rate",
)

# Curated diagnostic metrics shown by the phase-results dashboard. Paths are
# taken from the persisted metric contract; metrics with different units are
# intentionally selected one at a time in the UI.
_PHASE_DIAGNOSTIC_SPECS = {
    "chunking": (
        ("n_documents", "Source documents", None, (("chunking", "n_documents"),)),
        ("n_chunks", "Chunks", None, (("chunking", "n_chunks"),)),
        ("chunk_count", "Chunk count", None, (("chunking", "dimensional", "chunk_count"),)),
        ("mean_chunk_length", "Mean chunk length", None,
         (("chunking", "dimensional", "average_chunk_length"),)),
        ("median_chunk_length", "Median chunk length", None,
         (("chunking", "dimensional", "median_chunk_length"),)),
        ("std_chunk_length", "Chunk length standard deviation", None,
         (("chunking", "dimensional", "std_chunk_length"),)),
        ("min_chunk_length", "Minimum chunk length", None,
         (("chunking", "dimensional", "min_chunk_length"),)),
        ("max_chunk_length", "Maximum chunk length", None,
         (("chunking", "dimensional", "max_chunk_length"),)),
        ("p25_chunk_length", "Chunk length P25", None,
         (("chunking", "dimensional", "p25_chunk_length"),)),
        ("p75_chunk_length", "Chunk length P75", None,
         (("chunking", "dimensional", "p75_chunk_length"),)),
        ("p90_chunk_length", "Chunk length P90", None,
         (("chunking", "dimensional", "p90_chunk_length"),)),
        ("p95_chunk_length", "Chunk length P95", None,
         (("chunking", "dimensional", "p95_chunk_length"),)),
        ("target_chunk_size", "Target chunk size", None,
         (("chunking", "dimensional", "target_chunk_size"),)),
        ("oversize_chunk_count", "Oversize chunks", "min",
         (("chunking", "dimensional", "oversize_chunk_count"),)),
        ("oversize_chunk_rate", "Oversize chunk rate", "min",
         (("chunking", "dimensional", "oversize_chunk_rate"),)),
        ("within_target_size_rate", "Within-target-size rate", "max",
         (("chunking", "dimensional", "within_target_size_rate"),)),
        ("size_compliance_rate", "Chunk size compliance rate", "max",
         (("chunking", "dimensional", "size_compliance_rate"),)),
        ("empty_chunk_count", "Empty chunks", "min",
         (("chunking", "dimensional", "empty_chunk_count"),)),
        ("empty_chunk_rate", "Empty chunk rate", "min",
         (("chunking", "dimensional", "empty_chunk_rate"),)),
        ("unique_chunk_text_rate", "Unique chunk text rate", "max",
         (("chunking", "dimensional", "unique_chunk_text_rate"),)),
        ("duplicate_content_rate", "Duplicate chunk content rate", "min",
         (("chunking", "dimensional", "duplicate_content_rate"),)),
        ("chunks_per_1000_source_tokens", "Chunks per 1,000 source tokens", None,
         (("chunking", "dimensional", "chunks_per_1000_source_tokens"),)),
        ("average_overlap_words", "Mean overlap words", "min",
         (("chunking", "overlap_redundancy", "average_overlap_words"),)),
        ("word_duplication_rate", "Source-word duplication rate", "min",
         (("chunking", "overlap_redundancy", "word_duplication_rate"),)),
        ("duplicate_source_word_occurrences", "Duplicate source-word occurrences", "min",
         (("chunking", "overlap_redundancy", "duplicate_source_word_occurrences"),)),
        ("chunk_source_word_occurrences", "Chunk source-word occurrences", None,
         (("chunking", "overlap_redundancy", "chunk_source_word_occurrences"),)),
        ("unique_source_words_covered", "Unique source words covered", None,
         (("chunking", "overlap_redundancy", "unique_source_words_covered"),)),
        ("word_duplication_factor", "Word duplication factor", "min",
         (("chunking", "overlap_redundancy", "word_duplication_factor"),)),
        ("effective_corpus_size_words", "Effective corpus size (words)", None,
         (("chunking", "overlap_redundancy", "effective_corpus_size_words"),)),
        ("overlap_ratio_of_verified_chunk_words", "Overlap ratio of verified chunk words", "min",
         (("chunking", "overlap_redundancy", "overlap_ratio_of_verified_chunk_words"),)),
        ("unique_source_tokens_covered", "Unique source tokens covered", None,
         (("chunking", "overlap_redundancy", "unique_source_tokens_covered"),)),
        ("duplicate_source_token_occurrences", "Duplicate source-token occurrences", "min",
         (("chunking", "overlap_redundancy", "duplicate_source_token_occurrences"),)),
        ("chunk_source_token_occurrences", "Chunk source-token occurrences", None,
         (("chunking", "overlap_redundancy", "chunk_source_token_occurrences"),)),
        ("token_duplication_factor", "Token duplication factor", "min",
         (("chunking", "overlap_redundancy", "token_duplication_factor"),)),
        ("effective_corpus_size_tokens", "Effective corpus size (tokens)", None,
         (("chunking", "overlap_redundancy", "effective_corpus_size_tokens"),)),
        ("overlap_ratio_of_chunk_tokens", "Overlap ratio of chunk tokens", "min",
         (("chunking", "overlap_redundancy", "overlap_ratio_of_chunk_tokens"),)),
        ("unique_token_coverage", "Unique source-token coverage", "max",
         (("chunking", "overlap_redundancy", "unique_token_coverage"),)),
        ("offset_measurement_complete", "Offset measurement complete", None,
         (("chunking", "overlap_redundancy", "offset_measurement_complete"),)),
        ("source_word_coverage_lower_bound", "Source-word coverage lower bound", "max",
         (("chunking", "overlap_redundancy", "source_word_coverage_lower_bound"),)),
        ("offset_aligned_chunk_count", "Offset-aligned chunks", None,
         (("chunking", "overlap_redundancy", "offset_aligned_chunk_count"),)),
        ("offset_aligned_chunk_fraction", "Offset-aligned chunk fraction", "max",
         (("chunking", "overlap_redundancy", "offset_aligned_chunk_fraction"),)),
        ("source_token_coverage", "Source-token coverage", "max",
         (("chunking", "overlap_redundancy", "source_token_coverage"),)),
        ("missing_source_tokens", "Missing source tokens", "min",
         (("chunking", "overlap_redundancy", "missing_source_tokens"),)),
        ("total_source_tokens", "Total source tokens", None,
         (("chunking", "overlap_redundancy", "total_source_tokens"),)),
        ("sentence_boundary_preservation_rate", "Sentence-boundary preservation", "max",
         (("chunking", "integrity", "sentence_boundary_preservation_rate"),)),
        ("sentence_split_rate", "Sentence split rate", "min",
         (("chunking", "integrity", "sentence_split_rate"),)),
        ("sentence_boundary_evaluable_sentences", "Sentence boundaries evaluable", None,
         (("chunking", "integrity", "sentence_boundary_evaluable_sentences"),)),
        ("sentence_boundary_offset_coverage", "Sentence-boundary offset coverage", "max",
         (("chunking", "integrity", "sentence_boundary_offset_coverage"),)),
        ("invalid_offset_rate", "Invalid chunk-offset rate", "min",
         (("chunking", "integrity", "invalid_offset_rate"),)),
        ("sentence_split_evaluable_sentences", "Sentence splits evaluable", None,
         (("chunking", "integrity", "sentence_split_evaluable_sentences"),)),
        ("paragraph_boundary_preservation_rate", "Paragraph-boundary preservation", "max",
         (("chunking", "integrity", "paragraph_boundary_preservation_rate"),)),
        ("paragraph_integrity_rate", "Paragraph integrity", "max",
         (("chunking", "integrity", "paragraph_integrity_rate"),)),
        ("paragraph_split_rate", "Paragraph split rate", "min",
         (("chunking", "integrity", "paragraph_split_rate"),)),
        ("paragraph_boundary_evaluable_paragraphs", "Paragraph boundaries evaluable", None,
         (("chunking", "integrity", "paragraph_boundary_evaluable_paragraphs"),)),
        ("paragraph_split_evaluable_paragraphs", "Paragraph splits evaluable", None,
         (("chunking", "integrity", "paragraph_split_evaluable_paragraphs"),)),
        ("document_boundary_integrity_rate", "Document provenance integrity", "max",
         (("chunking", "integrity", "document_boundary_integrity_rate"),)),
        ("chunk_provenance_integrity_rate", "Chunk provenance integrity", "max",
         (("chunking", "integrity", "chunk_provenance_integrity_rate"),)),
        ("provenance_valid_chunks", "Chunks with valid provenance", None,
         (("chunking", "integrity", "provenance_valid_chunks"),)),
        ("provenance_total_chunks", "Chunks checked for provenance", None,
         (("chunking", "integrity", "provenance_total_chunks"),)),
        ("token_duplication_rate", "Source-token duplication rate", "min",
         (("chunking", "overlap_redundancy", "token_duplication_rate"),)),
        ("gold_span_coverage", "Gold span coverage", "max",
         (("chunking", "gold", "gold_span_coverage"),)),
        ("gold_span_integrity", "Gold span integrity", "max",
         (("chunking", "gold", "gold_span_integrity"),)),
        ("gold_span_integrity_single_chunk", "Gold Span Integrity · single chunk", "max",
         (("chunking", "gold", "gold_span_integrity_single_chunk"),)),
        ("gold_sentence_fragmentation_rate", "Gold sentence fragmentation rate", "min",
         (("chunking", "gold", "gold_sentence_fragmentation_rate"),)),
        ("gold_boundary_break_rate", "Gold boundary break rate", "min",
         (("chunking", "gold", "gold_boundary_break_rate"),)),
        ("gold_duplicate_rate", "Gold duplicate rate", "min",
         (("chunking", "gold", "gold_duplicate_rate"),)),
    ),
    "embedding": (
        ("invalid_vector_rate", "Invalid vector rate", "min",
         (("embedding_metrics", "invalid_vector_rate"), ("embedding", "invalid_vector_rate"))),
        ("embedding_dimension", "Embedding dimension", None,
         (("embedding_metrics", "embedding_dimension"), ("embedding", "embedding_dimension"))),
        ("embedding_latency_s", "Embedding latency (s)", "min",
         (("embedding_metrics", "embedding_latency_s"), ("embedding", "embedding_latency_s"))),
        ("embedding_throughput", "Unique-text throughput (texts/s)", "max",
         (("embedding_metrics", "embedding_throughput_unique_texts_s"), ("embedding", "embedding_throughput_unique_texts_s"))),
        ("query_embedding_latency_s", "Query embedding latency (s)", "min",
         (("embedding_metrics", "query_embedding_latency_s"), ("embedding", "query_embedding_latency_s"))),
        ("input_token_count_mean", "Mean input tokens per chunk", None,
         (("embedding_metrics", "input_token_count_mean"), ("embedding", "input_token_count_mean"))),
        ("truncated_text_rate", "Estimated truncation rate", "min",
         (("embedding_metrics", "truncated_text_rate"), ("embedding", "truncated_text_rate"))),
        ("unique_texts_in_task", "Unique chunk texts per task", None,
         (("embedding_metrics", "unique_texts_in_task"), ("embedding", "unique_texts_in_task"))),
        ("valid_embedding_coverage_rate", "Valid embedding coverage rate", "max",
         (("embedding_metrics", "valid_embedding_coverage_rate"), ("embedding", "valid_embedding_coverage_rate"))),
        ("embedding_vector_provision_rate", "Embedding vector provision rate", "max",
         (("embedding_metrics", "embedding_vector_provision_rate"), ("embedding", "embedding_vector_provision_rate"))),
        ("zero_vector_rate", "Zero-vector rate", "min",
         (("embedding_metrics", "zero_vector_rate"), ("embedding", "zero_vector_rate"))),
        ("n_valid_vectors", "Valid vectors", None,
         (("embedding_metrics", "n_valid_vectors"), ("embedding", "n_valid_vectors"))),
        ("n_invalid_vectors", "Invalid vectors", None,
         (("embedding_metrics", "n_invalid_vectors"), ("embedding", "n_invalid_vectors"))),
        ("n_zero_vectors", "Zero vectors", None,
         (("embedding_metrics", "n_zero_vectors"), ("embedding", "n_zero_vectors"))),
        ("n_input_texts", "Input texts", None,
         (("embedding_metrics", "n_input_texts"), ("embedding", "n_input_texts"))),
        ("n_vectors", "Vectors produced", None,
         (("embedding_metrics", "n_vectors"), ("embedding", "n_vectors"))),
        ("n_missing_vectors", "Missing vectors", "min",
         (("embedding_metrics", "n_missing_vectors"), ("embedding", "n_missing_vectors"))),
        ("n_unusable_input_vectors", "Unusable input vectors", "min",
         (("embedding_metrics", "n_unusable_input_vectors"), ("embedding", "n_unusable_input_vectors"))),
        ("n_extra_vectors", "Extra vectors", None,
         (("embedding_metrics", "n_extra_vectors"), ("embedding", "n_extra_vectors"))),
        ("dimension_mismatch_count", "Vector dimension mismatches", "min",
         (("embedding_metrics", "dimension_mismatch_count"), ("embedding", "dimension_mismatch_count"))),
        ("mean_vector_norm", "Mean vector norm", None,
         (("embedding_metrics", "vector_norm_distribution", "mean"), ("embedding", "vector_norm_distribution", "mean"))),
        ("median_vector_norm", "Median vector norm", None,
         (("embedding_metrics", "vector_norm_distribution", "median"), ("embedding", "vector_norm_distribution", "median"))),
        ("std_vector_norm", "Vector norm standard deviation", None,
         (("embedding_metrics", "vector_norm_distribution", "std"), ("embedding", "vector_norm_distribution", "std"))),
        ("min_vector_norm", "Minimum vector norm", None,
         (("embedding_metrics", "vector_norm_distribution", "min"), ("embedding", "vector_norm_distribution", "min"))),
        ("max_vector_norm", "Maximum vector norm", None,
         (("embedding_metrics", "vector_norm_distribution", "max"), ("embedding", "vector_norm_distribution", "max"))),
        ("p25_vector_norm", "Vector norm P25", None,
         (("embedding_metrics", "vector_norm_distribution", "p25"), ("embedding", "vector_norm_distribution", "p25"))),
        ("p50_vector_norm", "Vector norm P50", None,
         (("embedding_metrics", "vector_norm_distribution", "p50"), ("embedding", "vector_norm_distribution", "p50"))),
        ("p75_vector_norm", "Vector norm P75", None,
         (("embedding_metrics", "vector_norm_distribution", "p75"), ("embedding", "vector_norm_distribution", "p75"))),
        ("p90_vector_norm", "Vector norm P90", None,
         (("embedding_metrics", "vector_norm_distribution", "p90"), ("embedding", "vector_norm_distribution", "p90"))),
        ("p95_vector_norm", "Vector norm P95", None,
         (("embedding_metrics", "vector_norm_distribution", "p95"), ("embedding", "vector_norm_distribution", "p95"))),
    ),
    "query_processing": (
        ("transform_success", "Transform success rate", "max",
         (("query_processing_metrics", "transform_success"), ("query_processing", "transform_success"))),
        ("transform_attempted", "Transform attempted", None,
         (("query_processing_metrics", "transform_attempted"), ("query_processing", "transform_attempted"))),
        ("transform_fallback_used", "Fallback rate", "min",
         (("query_processing_metrics", "transform_fallback_used"), ("query_processing", "transform_fallback_used"))),
        ("generated_query_count", "Generated query/document count", None,
         (("query_processing_metrics", "generated_query_count"), ("query_processing", "generated_query_count"))),
        ("query_expansion_ratio", "Query-string expansion ratio", None,
         (("query_processing_metrics", "query_expansion_ratio"), ("query_processing", "query_expansion_ratio"))),
        ("subquery_expansion_ratio", "Generated embedding-input expansion ratio", None,
         (("query_processing_metrics", "subquery_expansion_ratio"), ("query_processing", "subquery_expansion_ratio"))),
        ("number_generated_subqueries", "Distinct generated query/document count", None,
         (("query_processing_metrics", "number_generated_subqueries"), ("query_processing", "number_generated_subqueries"))),
        ("duplicate_subquery_rate", "Duplicate generated query rate", "min",
         (("query_processing_metrics", "duplicate_subquery_rate"), ("query_processing", "duplicate_subquery_rate"))),
        ("transform_latency_s", "Generation latency (s)", "min",
         (("query_processing_metrics", "transform_latency_s"), ("query_processing", "transform_latency_s"))),
        ("task_processing_latency_s", "Task processing latency (s)", "min",
         (("query_processing_metrics", "task_processing_latency_s"), ("query_processing", "task_processing_latency_s"))),
        ("transform_cache_hit", "Transform cache hit", None,
         (("query_processing_metrics", "transform_cache_hit"), ("query_processing", "transform_cache_hit"))),
        ("original_query_tokens", "Original query tokens", None,
         (("query_processing_metrics", "original_query_tokens"), ("query_processing", "original_query_tokens"))),
        ("transformed_query_tokens", "Transformed query tokens", None,
         (("query_processing_metrics", "transformed_query_tokens"), ("query_processing", "transformed_query_tokens"))),
        ("query_token_delta", "Query token delta", None,
         (("query_processing_metrics", "query_token_delta"), ("query_processing", "query_token_delta"))),
        ("number_generated_subqueries_raw", "Raw generated subqueries", None,
         (("query_processing_metrics", "number_generated_subqueries_raw"), ("query_processing", "number_generated_subqueries_raw"))),
        ("duplicate_subquery_count", "Duplicate subqueries", None,
         (("query_processing_metrics", "duplicate_subquery_count"), ("query_processing", "duplicate_subquery_count"))),
        ("subquery_token_count_total", "Total generated subquery tokens", None,
         (("query_processing_metrics", "subquery_token_count_total"), ("query_processing", "subquery_token_count_total"))),
        ("subquery_result_occurrences", "Subquery result occurrences", None,
         (("query_processing_metrics", "subquery_result_occurrences"), ("query_processing", "subquery_result_occurrences"))),
        ("subquery_result_overlap_rate", "Subquery result overlap rate", "min",
         (("query_processing_metrics", "subquery_result_overlap_rate"), ("query_processing", "subquery_result_overlap_rate"))),
        ("subquery_unique_result_count", "Unique subquery results", None,
         (("query_processing_metrics", "subquery_unique_result_count"), ("query_processing", "subquery_unique_result_count"))),
        ("duplicate_results_across_subqueries", "Duplicate results across subqueries", None,
         (("query_processing_metrics", "duplicate_results_across_subqueries"), ("query_processing", "duplicate_results_across_subqueries"))),
        ("duplicate_result_rate_across_subqueries", "Duplicate result rate across subqueries", "min",
         (("query_processing_metrics", "duplicate_result_rate_across_subqueries"), ("query_processing", "duplicate_result_rate_across_subqueries"))),
        ("pairwise_subquery_result_jaccard_mean", "Mean pairwise subquery Jaccard", None,
         (("query_processing_metrics", "pairwise_subquery_result_jaccard_mean"), ("query_processing", "pairwise_subquery_result_jaccard_mean"))),
        ("pairwise_subquery_result_overlap_mean", "Mean pairwise subquery overlap", None,
         (("query_processing_metrics", "pairwise_subquery_result_overlap_mean"), ("query_processing", "pairwise_subquery_result_overlap_mean"))),
        ("query_transform_changed", "Downstream query input changed", None,
         (("query_processing_metrics", "query_transform_changed"), ("query_processing", "query_transform_changed"))),
    ),
    "retrieval": (
        ("sentence_ndcg", "Sentence nDCG@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "ndcg"), ("retrieval", "sentence_strict", "ndcg"))),
        ("sentence_recall", "Sentence Recall@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "recall"), ("retrieval", "sentence_strict", "recall"))),
        ("sentence_precision", "Sentence Precision@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "precision"), ("retrieval", "sentence_strict", "precision"))),
        ("sentence_f1", "Sentence F1@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "f1"), ("retrieval", "sentence_strict", "f1"))),
        ("sentence_mrr", "Sentence MRR@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "mrr"), ("retrieval", "sentence_strict", "mrr"))),
        ("sentence_map", "Sentence MAP@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "map"), ("retrieval", "sentence_strict", "map"))),
        ("sentence_hit_rate", "Sentence Hit Rate@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "hit_rate"), ("retrieval", "sentence_strict", "hit_rate"))),
        ("chunk_ndcg", "Chunk nDCG@K (strict)", "max",
         (("retrieval", "chunk_strict", "metrics", "ndcg"), ("retrieval", "chunk_strict", "ndcg"))),
        ("chunk_recall", "Chunk Recall@K (strict)", "max",
         (("retrieval", "chunk_strict", "metrics", "recall"), ("retrieval", "chunk_strict", "recall"))),
        ("evidence_coverage", "Gold evidence coverage@K", "max",
         (("evidence", "evidence_coverage_at_k"),)),
        ("evidence_complete_recall", "Gold evidence complete recall@K", "max",
         (("evidence", "evidence_complete_recall_at_k"),)),
        ("duplicate_evidence_rate", "Duplicate evidence rate@K", "min",
         (("evidence", "duplicate_evidence_rate"),)),
        ("chunk_coverage_at_k", "Retrieved chunk coverage@K", "max",
         (("evidence", "chunk_coverage_at_k"),)),
        ("requested_k", "Requested K", None,
         (("evidence", "requested_k"),)),
        ("retrieved_chunk_count", "Retrieved chunks", None,
         (("evidence", "retrieved_chunk_count"),)),
        ("source_chunk_count", "Source chunks", None,
         (("evidence", "source_chunk_count"),)),
        ("token_coverage_at_k", "Source-token coverage@K", "max",
         (("evidence", "token_coverage_at_k"),)),
        ("source_tokens_total", "Source tokens", None,
         (("evidence", "source_tokens_total"),)),
        ("source_tokens_covered", "Retrieved source tokens", None,
         (("evidence", "source_tokens_covered"),)),
        ("retrieved_unique_source_token_count", "Unique retrieved source tokens", None,
         (("evidence", "retrieved_unique_source_token_count"),)),
        ("retrieved_source_token_duplicate_rate", "Retrieved source-token duplication rate", "min",
         (("evidence", "retrieved_source_token_duplicate_rate"),)),
        ("retrieved_token_count", "Retrieved token count", None,
         (("evidence", "retrieved_token_count"),)),
        ("offset_aligned_chunk_fraction", "Retrieved offset-aligned chunk fraction", "max",
         (("evidence", "offset_aligned_chunk_fraction"),)),
    ),
    "reranking": (
        ("sentence_ndcg", "Sentence nDCG@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "ndcg"), ("retrieval", "sentence_strict", "ndcg"))),
        ("sentence_recall", "Sentence Recall@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "recall"), ("retrieval", "sentence_strict", "recall"))),
        ("sentence_precision", "Sentence Precision@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "precision"), ("retrieval", "sentence_strict", "precision"))),
        ("sentence_mrr", "Sentence MRR@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "mrr"), ("retrieval", "sentence_strict", "mrr"))),
        ("sentence_map", "Sentence MAP@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "map"), ("retrieval", "sentence_strict", "map"))),
        ("sentence_hit_rate", "Sentence Hit Rate@K (strict)", "max",
         (("retrieval", "sentence_strict", "metrics", "hit_rate"), ("retrieval", "sentence_strict", "hit_rate"))),
        ("evidence_coverage", "Gold evidence coverage@K", "max",
         (("evidence", "evidence_coverage_at_k"),)),
        ("duplicate_evidence_rate", "Duplicate evidence rate@K", "min",
         (("evidence", "duplicate_evidence_rate"),)),
        ("candidate_pool_size", "Reranking candidate pool size", None,
         (("reranking", "candidate_pool_size"),)),
        ("final_retrieved_count", "Final retrieved count", None,
         (("reranking", "final_retrieved_count"),)),
        ("selected_unique_count", "Unique selected chunks", None,
         (("reranking", "selected_unique_count"),)),
        ("duplicate_selected_count", "Duplicate selected chunks", "min",
         (("reranking", "duplicate_selected_count"),)),
        ("selected_outside_candidate_pool_count", "Selected outside candidate pool", "min",
         (("reranking", "selected_outside_candidate_pool_count"),)),
        ("reranker_pool_integrity", "Reranker candidate-pool integrity", "max",
         (("reranking", "reranker_pool_integrity"),)),
        ("retained_candidate_fraction", "Retained candidate fraction", "max",
         (("reranking", "retained_candidate_fraction"),)),
        ("top_k_jaccard", "Top-K Jaccard before/after", "max",
         (("reranking", "top_k_jaccard"),)),
        ("top_k_overlap_count", "Top-K overlap count", None,
         (("reranking", "top_k_overlap_count"),)),
        ("top_k_retention_precision", "Top-K retention precision", "max",
         (("reranking", "top_k_retention_precision"),)),
        ("top_k_retention_recall", "Top-K retention recall", "max",
         (("reranking", "top_k_retention_recall"),)),
        ("kendall_tau_b_retained_candidates", "Kendall tau-b retained candidates", "max",
         (("reranking", "kendall_tau_b_retained_candidates"),)),
        ("spearman_rank_correlation_retained_candidates", "Spearman rank correlation retained candidates", "max",
         (("reranking", "spearman_rank_correlation_retained_candidates"),)),
        ("mean_absolute_rank_displacement_retained", "Mean absolute rank displacement", "min",
         (("reranking", "mean_absolute_rank_displacement_retained"),)),
        ("n_common_candidates", "Common candidates", None,
         (("reranking", "n_common_candidates"),)),
        ("top_k", "Reranking K", None,
         (("reranking", "top_k"),)),
        ("chunk_coverage_at_k", "Retrieved chunk coverage@K", "max",
         (("evidence", "chunk_coverage_at_k"),)),
        ("requested_k", "Requested K", None,
         (("evidence", "requested_k"),)),
        ("retrieved_chunk_count", "Retrieved chunks", None,
         (("evidence", "retrieved_chunk_count"),)),
        ("source_chunk_count", "Source chunks", None,
         (("evidence", "source_chunk_count"),)),
        ("token_coverage_at_k", "Source-token coverage@K", "max",
         (("evidence", "token_coverage_at_k"),)),
        ("source_tokens_total", "Source tokens", None,
         (("evidence", "source_tokens_total"),)),
        ("source_tokens_covered", "Retrieved source tokens", None,
         (("evidence", "source_tokens_covered"),)),
        ("retrieved_unique_source_token_count", "Unique retrieved source tokens", None,
         (("evidence", "retrieved_unique_source_token_count"),)),
        ("retrieved_source_token_duplicate_rate", "Retrieved source-token duplication rate", "min",
         (("evidence", "retrieved_source_token_duplicate_rate"),)),
        ("retrieved_token_count", "Retrieved token count", None,
         (("evidence", "retrieved_token_count"),)),
        ("offset_aligned_chunk_fraction", "Retrieved offset-aligned chunk fraction", "max",
         (("evidence", "offset_aligned_chunk_fraction"),)),
    ),
    "prompting": (
        ("generation_executed", "Generation executed", None,
         (("generation_metrics", "generation_executed"), ("generation", "generation_executed"))),
        ("reference_available", "Verified reference available", None,
         (("generation_metrics", "reference_available"), ("generation", "reference_available"))),
        ("reference_has_word_tokens", "Reference has word tokens", None,
         (("generation_metrics", "reference_has_word_tokens"), ("generation", "reference_has_word_tokens"))),
        ("answer_token_count", "Answer token count", None,
         (("generation_metrics", "answer_token_count"), ("generation", "answer_token_count"))),
        ("reference_token_count", "Reference token count", None,
         (("generation_metrics", "reference_token_count"), ("generation", "reference_token_count"))),
        ("structured_output_expected", "Structured output expected", None,
         (("generation_metrics", "structured_output_expected"), ("generation", "structured_output_expected"))),
        ("token_f1", "Answer token F1", "max",
         (("generation_metrics", "token_f1"), ("generation", "token_f1"))),
        ("token_precision", "Answer token precision", "max",
         (("generation_metrics", "token_precision"), ("generation", "token_precision"))),
        ("token_recall", "Answer token recall", "max",
         (("generation_metrics", "token_recall"), ("generation", "token_recall"))),
        ("token_jaccard", "Answer token Jaccard", "max",
         (("generation_metrics", "token_jaccard"), ("generation", "token_jaccard"))),
        ("answer_reference_length_ratio", "Answer/reference length ratio", None,
         (("generation_metrics", "answer_reference_length_ratio"), ("generation", "answer_reference_length_ratio"))),
        ("answer_empty", "Empty answer rate", "min",
         (("generation_metrics", "answer_empty"), ("generation", "answer_empty"))),
        ("structured_output_valid_json", "Valid structured JSON rate", "max",
         (("generation_metrics", "structured_output_valid_json"), ("generation", "structured_output_valid_json"))),
        ("exact_match", "Exact match", "max",
         (("generation_metrics", "exact_match"), ("generation", "exact_match"))),
        ("faithfulness", "Faithfulness (LLM judge)", "max",
         (("ragas", "faithfulness"),)),
        ("answer_relevancy", "Answer relevancy (LLM judge)", "max",
         (("ragas", "answer_relevancy"),)),
        ("context_precision", "Context precision (LLM judge)", "max",
         (("ragas", "context_precision"),)),
        ("context_recall", "Context recall (LLM judge)", "max",
         (("ragas", "context_recall"),)),
    ),
}


def _variant_payloads(phase: str, metrics: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return only the metric payloads evaluated against each independent gold."""
    if phase == "chunking":
        return metrics.get("by_annotator") or {}
    if phase == "embedding":
        embedding = metrics.get("embedding") or metrics.get("embedding_metrics") or {}
        return embedding.get("by_annotator") or {}
    return metrics.get("by_annotator") or {}


def _annotator_metric_specs(phase: str):
    """Metric paths relative to one annotator's payload, never a union gold."""
    if phase == "chunking":
        return tuple(
            (key, key.replace("gold_", "Gold ").replace("_", " ").title(), "max",
             (("gold", key),))
            for key in _CHUNK_GOLD_METRICS
        )
    if phase == "embedding":
        return (
            ("positive_non_gold_similarity_gap", "Gold-positive vs unlabeled-pair cosine gap", "max",
             (("positive_non_gold_similarity_gap",),)),
            ("mean_positive_similarity", "Mean gold-positive cosine similarity", "max",
             (("mean_positive_similarity",),)),
            ("mean_non_gold_pair_similarity", "Mean unlabeled-pair cosine similarity", "min",
             (("mean_non_gold_pair_similarity",),)),
            ("n_positive_pairs", "Gold-positive chunk pairs", None,
             (("n_positive_pairs",),)),
            ("n_non_gold_pairs", "Unlabeled chunk pairs", None,
             (("n_non_gold_pairs",),)),
            ("n_vectors_without_chunk_alignment", "Vectors without gold chunk alignment", "min",
             (("n_vectors_without_chunk_alignment",),)),
            ("n_sampled_candidate_pairs", "Sampled candidate pairs", None,
             (("n_sampled_candidate_pairs",),)),
            ("n_valid_cosine_pairs", "Valid cosine pairs", None,
             (("n_valid_cosine_pairs",),)),
            ("pair_sampling_fraction", "Pair sampling fraction", None,
             (("pair_sampling_fraction",),)),
            ("query_gold_similarity", "Query-to-gold chunk cosine similarity", "max",
             (("query_gold_similarity", "mean_gold_chunk_cosine_similarity"),)),
            ("query_gold_similarity_max", "Maximum query-to-gold chunk cosine similarity", "max",
             (("query_gold_similarity", "max_gold_chunk_cosine_similarity"),)),
            ("query_gold_chunks", "Gold-aligned chunks per query", None,
             (("query_gold_similarity", "n_gold_chunks"),)),
            ("query_gold_vectors_compared", "Gold chunk vectors compared per query", None,
             (("query_gold_similarity", "n_compared_gold_chunks"),)),
        )
    if phase not in {"retrieval", "reranking"}:
        return ()

    specs = []
    levels = (
        ("sentence_strict", "Sentence strict"),
        ("sentence_inclusive", "Sentence inclusive"),
        ("chunk_strict", "Chunk strict"),
        ("chunk_inclusive", "Chunk inclusive"),
        ("sentence", "Sentence"),
        ("chunk", "Chunk"),
    )
    metric_names = (
        ("precision", "Precision@K"),
        ("recall", "Recall@K"),
        ("f1", "F1@K"),
        ("mrr", "MRR@K"),
        ("ndcg", "nDCG@K"),
        ("map", "MAP@K"),
        ("hit_rate", "Hit rate@K"),
    )
    sources = (
        ("retrieval", "After reranking" if phase == "reranking" else "Retrieved"),
        ("candidate_pool", "Candidate pool"),
        ("retrieval_before_reranking", "Before reranking"),
        ("retrieval_before_context_budget", "Before context budget"),
    )
    for source, source_label in sources:
        for level, level_label in levels:
            for metric, metric_label in metric_names:
                if source == "retrieval" and level == "sentence_strict":
                    key = f"sentence_{metric}"
                elif source == "retrieval" and level == "chunk_strict":
                    key = f"chunk_{metric}"
                else:
                    key = f"{source}_{level}_{metric}"
                label = f"{source_label} · {level_label} · {metric_label}"
                specs.append((key, label, "max", (
                    (source, level, "metrics", metric),
                    (source, level, metric),
                )))
    evidence_fields = (
        ("evidence_coverage_at_k", "Evidence coverage@K"),
        ("evidence_complete_recall_at_k", "Evidence complete recall@K"),
        ("gold_sentence_recovery_rate_at_k", "Gold sentence recovery@K"),
        ("evidence_mrr", "Evidence MRR"),
        ("first_relevant_evidence_rank", "First relevant evidence rank"),
        ("first_complete_evidence_rank", "First complete evidence rank"),
        ("evidence_fragmentation_mean_chunks", "Mean chunks per recovered evidence"),
        ("evidence_fragmentation_mean_chunks_to_complete", "Mean chunks to complete evidence"),
        ("duplicate_evidence_rate", "Duplicate evidence rate@K"),
        ("gold_token_precision_at_k", "Gold-token precision@K"),
        ("gold_token_recall_at_k", "Gold-token recall@K"),
        ("gold_source_offsets_coverage", "Gold source-offset coverage"),
        ("unique_gold_sentences_at_k", "Unique gold sentences retrieved@K"),
        ("n_gold_evidences", "Gold evidences evaluated"),
    )
    evidence_aliases = {
        "evidence_coverage_at_k": "evidence_coverage",
        "evidence_complete_recall_at_k": "evidence_complete_recall",
        "duplicate_evidence_rate": "duplicate_evidence_rate",
    }
    for key, label in evidence_fields:
        metric_key = evidence_aliases.get(
            key,
            key if key.startswith("evidence_") else f"evidence_{key}",
        )
        specs.append((metric_key, label, "max", (("evidence", key),)))
        specs.append((
            f"before_budget_{metric_key}",
            f"Before context budget · {label}",
            "max",
            (("evidence_before_context_budget", key),),
        ))
    for policy in ("strict", "inclusive"):
        for key, label in (
            ("evidence_coverage_at_k", "Evidence coverage"),
            ("evidence_complete_recall_at_k", "Evidence complete recall"),
            ("gold_sentence_recovery_rate_at_k", "Gold sentence recovery"),
            ("evidence_mrr", "Evidence MRR"),
            ("duplicate_evidence_rate", "Duplicate evidence rate"),
            ("gold_token_gain_dcg", "Gold-token gain DCG"),
            ("gold_token_gain_ndcg", "Gold-token gain nDCG"),
            ("first_relevant_evidence_rank", "First relevant evidence rank"),
            ("first_complete_evidence_rank", "First complete evidence rank"),
            ("evidence_fragmentation_mean_chunks", "Mean chunks per recovered evidence"),
            ("evidence_fragmentation_mean_chunks_to_complete", "Mean chunks to complete evidence"),
            ("unique_gold_sentences_at_k", "Unique gold sentences retrieved"),
            ("n_gold_evidences", "Gold evidences evaluated"),
        ):
            policy_metric_key = key.removeprefix("evidence_").removesuffix("_at_k")
            specs.append((
                f"evidence_{policy}_{policy_metric_key}",
                f"Evidence {label} · {policy}",
                "max",
                (("evidence", f"gold_evidence_{policy}", key),),
            ))
            specs.append((
                f"before_budget_evidence_{policy}_{policy_metric_key}",
                f"Before context budget · Evidence {label} · {policy}",
                "max",
                (("evidence_before_context_budget", f"gold_evidence_{policy}", key),),
            ))
    if phase == "reranking":
        for level, level_label in levels:
            for metric, metric_label in metric_names:
                specs.append((
                    f"reranking_delta_{level}_{metric}",
                    f"Reranking delta · {level_label} · {metric_label}",
                    "max",
                    (("retrieval_deltas", level, metric),),
                ))
    return tuple(specs)


def _display_annotator_name(annotator: str) -> str:
    normalized = str(annotator or "").strip().lower()
    if "claude" in normalized:
        return "Claude"
    if "gpt" in normalized or "openai" in normalized:
        return "GPT"
    return str(annotator or "unknown")


def _metric_summary(
    observations: Sequence[tuple[str, float]],
    *,
    total: int,
    label: str,
    direction: str | None,
    annotator: str | None = None,
) -> dict[str, Any]:
    values = [value for _, value in observations]
    annotator_label = _display_annotator_name(annotator) if annotator else None
    return {
        "label": label + (f" · {annotator_label}" if annotator_label else ""),
        "direction": direction,
        "annotator": annotator,
        "annotator_label": annotator_label,
        "mean": _mean(values),
        "median": median(values) if values else None,
        "std": pstdev(values) if len(values) > 1 else (0.0 if values else None),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "count": len(values),
        "total": total,
        "values": values[:2000],
        "task_ids": [task_id for task_id, _ in observations[:2000]],
    }


def _phase_metric_summary(
    phase: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Summarize common and annotator-specific gold metrics without pooling qrels."""
    summary: dict[str, dict[str, Any]] = {}
    common_specs = _PHASE_DIAGNOSTIC_SPECS.get(phase, ())
    gold_specs = _annotator_metric_specs(phase)
    annotator_observations: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    annotator_totals: dict[str, int] = defaultdict(int)
    common_by_key: dict[str, list[tuple[str, float]]] = defaultdict(list)
    common_totals: dict[str, int] = defaultdict(int)

    gold_spec_keys = {key for key, _label, _direction, _paths in gold_specs}
    for record in records:
        metrics = record.get("metrics") or {}
        task_id = str(record.get("example_id") or record.get("task_id") or "")
        variants = _variant_payloads(phase, metrics)
        is_multi = len(variants) > 1

        for key, label, direction, paths in common_specs:
            # Every metric tied to annotation gold is sourced from the
            # per-annotator payload below. This avoids reading the empty
            # canonical gold for conflicting annotations and also exposes
            # the full metric family for single-gold tasks.
            if variants and key in gold_spec_keys:
                continue
            common_totals[key] += 1
            value = _first_metric(metrics, paths)
            if value is not None:
                common_by_key[key].append((task_id, value))

        if len(variants) == 1:
            annotator, payload = next(iter(variants.items()))
            name = str(annotator or "unknown")
            annotator_totals[name] += 1
            for key, _label, _direction, paths in gold_specs:
                common_totals[key] += 1
                value = _first_metric(payload, paths)
                if value is not None:
                    common_by_key[key].append((task_id, value))
            continue

        if not is_multi:
            continue
        for annotator, payload in variants.items():
            name = str(annotator or "unknown")
            annotator_totals[name] += 1
            for key, _label, _direction, paths in gold_specs:
                value = _first_metric(payload, paths)
                if value is not None:
                    annotator_observations[name][key].append((task_id, value))

    common_summary_specs: dict[str, tuple[str, str | None]] = {}
    for key, label, direction, _paths in (*common_specs, *gold_specs):
        common_summary_specs.setdefault(key, (label, direction))
    for key, (label, direction) in common_summary_specs.items():
        summary[key] = _metric_summary(
            common_by_key[key],
            total=common_totals[key],
            label=label,
            direction=direction,
        )
    for key, label, direction, _paths in gold_specs:
        for annotator, by_metric in sorted(annotator_observations.items()):
            # A metric may be absent for one annotator in a task even when
            # that annotator's gold exists; the denominator remains the number
            # of tasks for which that annotator had a variant.
            observations = by_metric.get(key, [])
            if not observations:
                continue
            safe_annotator = re.sub(r"[^a-zA-Z0-9_-]+", "_", annotator).strip("_") or "unknown"
            summary[f"{key}__annotator__{safe_annotator}"] = _metric_summary(
                observations,
                total=annotator_totals[annotator],
                label=label,
                direction=direction,
                annotator=annotator,
            )
    return summary


def _query_processing_diagnostics(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize transform outcomes and expose representative errors to the UI."""
    attempted = 0
    succeeded = 0
    failed = 0
    passthrough = 0
    fallback = 0
    cache_hits = 0
    errors: list[dict[str, Any]] = []

    for record in records:
        metrics = record.get("metrics") or {}
        block = (
            metrics.get("query_processing")
            or metrics.get("query_processing_metrics")
            or {}
        )
        transform_status = str(block.get("transform_status") or "")
        strategy = str(record.get("strategy") or block.get("strategy") or "").lower()
        explicit_attempted = block.get("transform_attempted")
        transform_success = block.get("transform_success")
        try:
            transform_succeeded = float(transform_success) == 1.0
        except (TypeError, ValueError):
            transform_succeeded = False

        # Older artifacts did not persist transform_attempted/status. Recover
        # their semantics from strategy + transform_success/error so opening an
        # existing experiment does not mislabel every LLM failure as baseline.
        if explicit_attempted is None:
            is_attempted = (
                strategy not in {"none", "baseline", ""}
                and (
                    transform_success is not None
                    or bool(block.get("transform_error"))
                )
            )
            is_passthrough = strategy in {"none", "baseline", ""}
        else:
            is_attempted = bool(explicit_attempted)
            is_passthrough = transform_status == "passthrough"

        attempted += int(is_attempted)
        succeeded += int(is_attempted and transform_succeeded)
        failed += int(
            transform_status == "failed"
            or record.get("status") == "failed"
            or (is_attempted and not transform_succeeded)
        )
        passthrough += int(is_passthrough)
        fallback += int(
            bool(block.get("transform_fallback_used"))
            or (is_attempted and not transform_succeeded)
        )
        cache_hits += int(bool(block.get("transform_cache_hit")))

        error = block.get("transform_error")
        if error and len(errors) < 5:
            errors.append({
                "task_id": str(record.get("example_id") or record.get("task_id") or ""),
                "error_type": str(block.get("transform_error_type") or ""),
                "message": str(error)[:400],
            })

    total = len(records)
    if attempted:
        summary = (
            f"{succeeded}/{attempted} riuscite · {failed}/{attempted} fallite"
            f" · {fallback} fallback · {cache_hits} cache hit"
        )
    else:
        summary = f"Baseline passthrough · {passthrough}/{total} task"

    first_error = errors[0] if errors else None
    error_summary = None
    if first_error:
        prefix = (
            f"{first_error['error_type']}: "
            if first_error.get("error_type") else ""
        )
        error_summary = (
            f"Task {first_error['task_id']}: {prefix}{first_error['message']}"
        )

    return {
        "tasks": total,
        "transform_attempts": attempted,
        "successful_transforms": succeeded,
        "failed_transforms": failed,
        "transform_success_rate": succeeded / attempted if attempted else None,
        "passthrough_tasks": passthrough,
        "fallback_tasks": fallback,
        "cache_hits": cache_hits,
        "summary": summary,
        "error_summary": error_summary,
        "error_examples": errors,
    }

def _read_stage_records(root: Path, store_path: Path, stage: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Read an artifact or immutable parent reference without leaving results/."""
    reference = stage.get("artifact_ref")
    if isinstance(reference, Mapping):
        source_id = str(reference.get("experiment_id") or "")
        relative = Path(str(reference.get("artifact") or ""))
        if (
            not source_id
            or Path(source_id).name != source_id
            or relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
        ):
            raise ValueError("Invalid analytics artifact reference.")
        source_root = (root / source_id).resolve()
        artifact_path = (source_root / relative).resolve()
        if source_root not in artifact_path.parents:
            raise ValueError("Analytics artifact reference escapes its source store.")
    else:
        relative = Path(str(stage.get("artifact") or ""))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Invalid analytics artifact path.")
        store_root = store_path.resolve()
        artifact_path = (store_root / relative).resolve()
        if store_root not in artifact_path.parents:
            raise ValueError("Analytics artifact path escapes its store.")
    if not artifact_path.is_file():
        return []
    from ragbench.storage.parquet import read_records

    return read_records(artifact_path)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _mean(values: Sequence[Any]) -> float | None:
    numbers = [number for value in values if (number := _number(value)) is not None]
    return mean(numbers) if numbers else None


def _path_value(value: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = value
    for part in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _first_number(value: Mapping[str, Any], paths: Sequence[Sequence[str]]) -> float | None:
    for path in paths:
        result = _number(_path_value(value, path))
        if result is not None:
            return result
    return None


def _first_metric(value: Mapping[str, Any], paths: Sequence[Sequence[str]]) -> float | None:
    for path in paths:
        candidate = _path_value(value, path)
        if isinstance(candidate, bool):
            return float(candidate)
        result = _number(candidate)
        if result is not None:
            return result
    return None


def _config_label(node: Mapping[str, Any]) -> str:
    from ragbench.core.configuration import format_configuration_label

    return format_configuration_label(
        node.get("strategy"),
        node.get("configuration"),
        fallback=str(node.get("configuration_id") or "configurazione"),
    )


def _technique_token(value: Any) -> str:
    token = re.sub(r"[^a-z0-9]+", "-", str(value or "unknown").strip().lower())
    token = token.strip("-") or "unknown"
    # The dashboard uses concise action labels rather than config-internal names.
    return {"rewriting": "rewrite"}.get(token, token)


def _phase_chart_label(
    row: Mapping[str, Any],
    rows_by_node_id: Mapping[str, Mapping[str, Any]],
) -> str:
    """Short technique-only labels; downstream phases show their full pipeline."""
    phase = str(row.get("phase") or "")
    strategy = row.get("strategy")
    if phase in {"chunking", "embedding", "query_processing"}:
        return _technique_token(strategy)

    phase_order = {
        "retrieval": ("chunking", "query_processing", "retrieval"),
        "reranking": ("chunking", "query_processing", "retrieval", "reranking"),
        "prompting": (
            "chunking", "query_processing", "retrieval", "reranking", "prompting"
        ),
    }.get(phase)
    if phase_order is None:
        return _technique_token(strategy)

    strategies: dict[str, str] = {}
    visited: set[str] = set()
    pending = [str(row.get("node_id") or "")]
    while pending:
        node_id = pending.pop()
        if not node_id or node_id in visited:
            continue
        visited.add(node_id)
        ancestor = rows_by_node_id.get(node_id)
        if ancestor is None:
            continue
        ancestor_phase = str(ancestor.get("phase") or "")
        ancestor_strategy = ancestor.get("strategy")
        if ancestor_phase in phase_order and ancestor_strategy:
            strategies.setdefault(ancestor_phase, str(ancestor_strategy))
        pending.extend(str(value) for value in (ancestor.get("parent_node_ids") or []))

    labels = []
    for component in phase_order:
        value = strategies.get(component)
        if value is None:
            value = "none" if component in {"query_processing", "reranking"} else "unknown"
        labels.append(_technique_token(value))
    return "-".join(labels)


def _stage_for_artifact(stages: Mapping[str, Any], artifact_id: str | None):
    if not artifact_id:
        return None, None
    for name, stage in stages.items():
        if stage.get("artifact_id") == artifact_id:
            return str(name), stage
    return None, None


def _chunking_annotator_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float | None]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record in records:
        metrics = record.get("metrics") or {}
        by_annotator = metrics.get("by_annotator") or {}
        if by_annotator:
            for annotator, variant_metrics in by_annotator.items():
                gold = (variant_metrics or {}).get("gold") or {}
                for metric in _CHUNK_GOLD_METRICS:
                    number = _number(gold.get(metric))
                    if number is not None:
                        values[str(annotator)][metric].append(number)
        else:
            gold = ((metrics.get("chunking") or metrics.get("chunking_metrics") or {}).get("gold") or {})
            for metric in _CHUNK_GOLD_METRICS:
                number = _number(gold.get(metric))
                if number is not None:
                    values["canonical"][metric].append(number)
    return {
        annotator: {
            metric: _mean(metric_values)
            for metric, metric_values in per_metric.items()
        }
        for annotator, per_metric in values.items()
    }


def _chunking_primary(records: Sequence[Mapping[str, Any]]) -> float | None:
    """Macro mean over tasks; each task's persisted gold-variant mean is used."""
    per_task = []
    for record in records:
        metrics = record.get("metrics") or {}
        block = metrics.get("chunking") or metrics.get("chunking_metrics") or {}
        gold = block.get("gold") or {}
        value = _number(gold.get("gold_span_integrity_single_chunk"))
        if value is not None:
            per_task.append(value)
    return _mean(per_task)


def _phase_primary(phase: str, metrics: Mapping[str, Any]) -> tuple[str, str, float | None]:
    candidates: dict[str, tuple[str, str, tuple[tuple[str, ...], ...]]] = {
        "embedding": (
            "Invalid vector rate",
            "min",
            (("embedding_metrics", "invalid_vector_rate"), ("embedding", "invalid_vector_rate")),
        ),
        "query_processing": (
            "Transform success rate",
            "max",
            (("query_processing_metrics", "transform_success"),
             ("query_processing", "transform_success")),
        ),
        "retrieval": (
            "Sentence nDCG (strict)",
            "max",
            (("retrieval", "sentence_strict", "metrics", "ndcg"),
             ("retrieval", "sentence_strict", "ndcg"),
             ("retrieval", "sentence", "metrics", "ndcg")),
        ),
        "reranking": (
            "Sentence nDCG (strict)",
            "max",
            (("retrieval", "sentence_strict", "metrics", "ndcg"),
             ("retrieval", "sentence_strict", "ndcg"),
             ("retrieval", "sentence", "metrics", "ndcg")),
        ),
        "prompting": (
            "Answer token F1",
            "max",
            (("generation", "token_f1"),
             ("generation_metrics", "token_f1")),
        ),
    }
    label, direction, paths = candidates.get(
        phase, ("Metrica primaria", "max", ())
    )
    return label, direction, _first_metric(metrics, paths)


def _configuration_metric_records(
    root: Path,
    store_path: Path,
    stages: Mapping[str, Any],
    node: Mapping[str, Any],
    phase: str,
    configuration_id: str,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Resolve per-task metrics with deterministic fallbacks and diagnostics."""
    by_artifact = {
        str(stage.get("artifact_id")): (str(name), stage)
        for name, stage in stages.items()
        if stage.get("artifact_id")
    }
    candidates: list[tuple[str, Mapping[str, Any]]] = []
    pointer = str(node.get("metrics_artifact_id") or "")
    if pointer and pointer in by_artifact:
        candidates.append(by_artifact[pointer])

    for artifact_id in node.get("output_artifact_ids") or []:
        candidate = by_artifact.get(str(artifact_id))
        if candidate and "metrics" in candidate[0].split("/", 1)[-1]:
            candidates.append(candidate)

    exact_name = f"{phase}/metrics_{configuration_id}"
    exact_stage = stages.get(exact_name)
    if isinstance(exact_stage, Mapping):
        candidates.append((exact_name, exact_stage))

    for name, stage in stages.items():
        if (
            str(name).startswith(f"{phase}/metrics_")
            and isinstance(stage, Mapping)
            and str(stage.get("configuration_id") or "") == configuration_id
        ):
            candidates.append((str(name), stage))

    aggregate_name = f"{phase}/metrics"
    aggregate_stage = stages.get(aggregate_name)
    if isinstance(aggregate_stage, Mapping):
        candidates.append((aggregate_name, aggregate_stage))

    seen: set[tuple[str, str]] = set()
    attempted: list[str] = []
    errors: list[str] = []
    for name, stage in candidates:
        artifact_id = str(stage.get("artifact_id") or "")
        identity = (name, artifact_id)
        if identity in seen:
            continue
        seen.add(identity)
        attempted.append(name)
        try:
            records = _read_stage_records(root, store_path, stage)
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        if not records:
            continue

        tagged = [
            record for record in records
            if record.get("configuration_id") is not None
        ]
        if tagged:
            selected = [
                record for record in tagged
                if str(record.get("configuration_id")) == configuration_id
            ]
        elif (
            str(stage.get("configuration_id") or "") in {"", configuration_id}
            or name == exact_name
        ):
            selected = records
        else:
            selected = []

        if selected:
            recovered = bool(pointer) and artifact_id != pointer
            diagnostic = None
            if recovered:
                diagnostic = (
                    f"Metriche recuperate da '{name}': il collegamento metrics_artifact_id "
                    "del nodo era assente o non disponibile."
                )
            elif not pointer:
                diagnostic = (
                    f"Metriche recuperate da '{name}': il nodo non aveva "
                    "metrics_artifact_id registrato."
                )
            return selected, name, diagnostic

    if errors:
        diagnostic = (
            "Impossibile leggere gli artifact metrici registrati. "
            + " | ".join(errors[:3])
        )
    elif not candidates:
        diagnostic = (
            "Nessun artifact metrico associato alla configurazione nel lineage "
            "né nella fase aggregata."
        )
    elif attempted:
        diagnostic = (
            "Gli artifact metrici registrati sono stati trovati ma non contengono "
            f"righe per configuration_id='{configuration_id}'. "
            f"Artifact controllati: {', '.join(attempted)}."
        )
    else:
        diagnostic = "Nessun artifact metrico leggibile per questa configurazione."
    return [], None, diagnostic


def _annotator_primary_metrics(
    phase: str,
    metrics_summary: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Expose the phase's primary gold metric per annotator, without pooling."""
    metric_key = {
        "chunking": "gold_span_integrity_single_chunk",
        "retrieval": "sentence_ndcg",
        "reranking": "sentence_ndcg",
    }.get(phase)
    if not metric_key:
        return {}
    prefix = f"{metric_key}__annotator__"
    result = {}
    for key, summary in metrics_summary.items():
        if not key.startswith(prefix) or not summary.get("annotator"):
            continue
        result[str(summary.get("annotator_label") or summary["annotator"])] = {
            "value": summary.get("mean"),
            "count": summary.get("count", 0),
            "total": summary.get("total", 0),
        }
    return result


def build_live_analytics(
    root: str | Path,
    experiment_id: str,
    stores: Sequence[tuple[Path, dict[str, Any]]],
) -> dict[str, Any]:
    """Collect available per-configuration artifacts from root and branches."""
    root_path = Path(root)
    seen_nodes: set[str] = set()
    chunking_rows: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    branch_failures: list[dict[str, Any]] = []

    for store_path, metadata in stores:
        branch_failures.extend(
            dict(item)
            for item in (metadata.get("branch_failures") or [])
            if isinstance(item, Mapping)
        )
        stages = metadata.get("stages") or {}
        by_artifact = {
            str(stage.get("artifact_id")): (str(name), stage)
            for name, stage in stages.items()
            if stage.get("artifact_id")
        }
        # Branch manifests retain ancestor nodes for lineage display. Older
        # runs may also contain sibling nodes because nested metadata was
        # shallow-copied; only process a node in the store that owns it.
        store_experiment_id = str(metadata.get("experiment_id") or store_path.name)
        for node_id, raw_node in (metadata.get("lineage_nodes") or {}).items():
            if not isinstance(raw_node, Mapping):
                continue
            node_owner = str(raw_node.get("experiment_id") or store_experiment_id)
            if node_owner != store_experiment_id:
                continue
            node_id = str(node_id)
            if node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)
            node = dict(raw_node)
            phase = str(node.get("phase") or "")
            if phase not in {"chunking", "embedding", "query_processing", "retrieval", "reranking", "prompting"}:
                continue
            config_id = str(node.get("configuration_id") or "")
            metric_records, metrics_name, metrics_diagnostic = (
                _configuration_metric_records(
                    root_path, store_path, stages, node, phase, config_id
                )
            )
            execution = _mean([
                record.get("execution_time") for record in metric_records
            ])
            config = node.get("configuration") or {}
            strategy = str(
                node.get("strategy")
                or next(
                    (record.get("strategy") for record in metric_records if record.get("strategy")),
                    None,
                )
                or config.get("strategy")
                or ""
            )
            task_shard_index_records: list[dict[str, Any]] = []
            task_shard_index_name = None
            for output_artifact_id in node.get("output_artifact_ids") or []:
                named_stage = by_artifact.get(str(output_artifact_id))
                if not named_stage:
                    continue
                artifact_name, artifact_stage = named_stage
                if artifact_name.split("/", 1)[-1] != "task_shard_index":
                    continue
                task_shard_index_name = artifact_name
                task_shard_index_records = _read_stage_records(
                    root_path, store_path, artifact_stage
                )
                break
            shard_statuses = [
                str(item.get("status") or "pending")
                for item in task_shard_index_records
            ]
            task_shard_completed = sum(
                status in {"completed", "aggregated"} for status in shard_statuses
            )
            task_shard_failed = sum(status == "failed" for status in shard_statuses)
            task_shard_running = sum(status == "running" for status in shard_statuses)
            execution_modes = metadata.get("phase_execution_modes") or {}
            execution_mode = str(
                execution_modes.get(phase)
                or (
                    "question_task_shards"
                    if task_shard_index_records
                    else "legacy_or_unknown"
                )
            )
            row_base = {
                "node_id": node_id,
                "experiment_id": str(metadata.get("experiment_id") or store_path.name),
                "branch": str(metadata.get("branch_configuration_id") or "root"),
                "phase": phase,
                "configuration_id": config_id,
                "strategy": strategy,
                "configuration": dict(config) if isinstance(config, Mapping) else {},
                "parent_node_ids": list(node.get("parent_node_ids") or []),
                "label": _config_label({**node, "strategy": strategy}),
                "status": str(node.get("status") or "pending"),
                "skip_reason": node.get("skip_reason") or node.get("failure_reason"),
                "task_count": len(metric_records),
                "execution_time_mean_s": execution,
                "metrics_artifact": metrics_name,
                "metrics_diagnostic": metrics_diagnostic,
                "execution_mode": execution_mode,
                "task_shard_index_artifact": task_shard_index_name,
                "task_shard_total": len(task_shard_index_records),
                "task_shard_completed": task_shard_completed,
                "task_shard_failed": task_shard_failed,
                "task_shard_running": task_shard_running,
            }

            # Prefer the new persisted dataset-wide technique summary; retain
            # the per-task reconstruction as a compatibility fallback for
            # experiments created before this schema existed.
            technique_summary: dict[str, Any] = {}
            technique_summary_artifact = None
            for output_artifact_id in node.get("output_artifact_ids") or []:
                named_stage = by_artifact.get(str(output_artifact_id))
                if not named_stage:
                    continue
                artifact_name, artifact_stage = named_stage
                short_name = artifact_name.split("/", 1)[-1]
                if short_name in {
                    f"technique_summary_{config_id}",
                    "technique_summaries",
                }:
                    summary_rows = _read_stage_records(
                        root_path, store_path, artifact_stage
                    )
                    technique_summary = next(
                        (
                            item for item in summary_rows
                            if str(item.get("configuration_id") or "") == config_id
                        ),
                        summary_rows[0] if short_name == f"technique_summary_{config_id}" and summary_rows else {},
                    )
                    if technique_summary:
                        technique_summary_artifact = artifact_name
                        break
            row_base["technique_summary_artifact"] = technique_summary_artifact
            row_base["question_trace_artifact"] = next(
                (
                    artifact_name
                    for output_artifact_id in node.get("output_artifact_ids") or []
                    if (named_stage := by_artifact.get(str(output_artifact_id))) is not None
                    for artifact_name, _artifact_stage in [named_stage]
                    if artifact_name.split("/", 1)[-1] == "question_trace"
                ),
                None,
            )
            row_base["execution_order"] = technique_summary.get(
                "execution_order", "legacy_or_unknown"
            )
            row_base["prerequisite_order"] = technique_summary.get(
                "prerequisite_order", "legacy_or_unknown"
            )
            row_base["execution_scope"] = technique_summary.get(
                "execution_scope", "legacy_or_unknown"
            )

            if phase == "embedding":
                output_stages = [
                    (name, stage)
                    for artifact_id in node.get("output_artifact_ids") or []
                    if (name_stage := by_artifact.get(str(artifact_id))) is not None
                    for name, stage in [name_stage]
                ]
                summary_records: list[dict[str, Any]] = []
                for name, stage in output_stages:
                    artifact_name = name.split("/", 1)[-1]
                    if artifact_name in {
                        f"configuration_summary_{config_id}",
                        "configuration_summary",
                    }:
                        summary_records = _read_stage_records(
                            root_path, store_path, stage
                        )
                        break
                summary = next(
                    (
                        item for item in summary_records
                        if str(item.get("configuration_id") or config_id) == config_id
                    ),
                    summary_records[0] if summary_records else {},
                )
                if summary:
                    resource_status = str(
                        summary.get("resource_measurement_status") or ""
                    )
                    computed_texts = _number(
                        summary.get("computed_unique_texts")
                    )
                    cache_hits = _number(summary.get("cache_hits"))
                    batch_count = _number(summary.get("batch_count"))
                    total_unique_texts = _number(summary.get("unique_texts"))
                    document_cache_hits = _number(
                        summary.get("document_embedding_cache_hits")
                    )
                    query_cache_hits = _number(
                        summary.get("query_embedding_cache_hits")
                    )
                    query_embeddings = _number(summary.get("query_embeddings"))
                    row_base["embedding_chunks"] = summary.get("chunks")
                    row_base["embedding_unique_texts"] = total_unique_texts
                    row_base["embedding_computed_unique_texts"] = computed_texts
                    row_base["embedding_cache_hits"] = cache_hits
                    row_base["embedding_document_cache_hits"] = document_cache_hits
                    row_base["embedding_query_cache_hits"] = query_cache_hits
                    row_base["embedding_query_embeddings"] = query_embeddings
                    row_base["embedding_batch_count"] = batch_count
                    if resource_status == "no_embedding_batches_executed_cache_only":
                        computed_count = int(computed_texts or 0)
                        cache_count = int(cache_hits or 0)
                        unique_count = int(total_unique_texts or cache_count + computed_count)
                        batches = int(batch_count or 0)
                        diagnostic = (
                            "Cache-only: "
                            f"{computed_count}/{unique_count} testi unici ricalcolati, "
                            f"{cache_count} cache hit, {batches} batch di inferenza"
                        )
                        if query_cache_hits is not None:
                            diagnostic += (
                                f"; cache query {int(query_cache_hits)}/"
                                f"{int(query_embeddings or 0)}"
                            )
                        if document_cache_hits is not None:
                            diagnostic += (
                                f"; cache documento su {int(document_cache_hits)} documenti"
                            )
                        diagnostic += (
                            ". La cache dei vettori è condivisa tra chunker per testo + modello: "
                            "i testi identici riutilizzano lo stesso embedding. Il modello non è "
                            "stato caricato perché tutti i vettori dei chunk erano già disponibili."
                        )
                        row_base["metrics_diagnostic"] = " · ".join(
                            item for item in (row_base.get("metrics_diagnostic"), diagnostic)
                            if item
                        )

            if phase == "chunking":
                output_stages = [
                    (name, stage)
                    for artifact_id in node.get("output_artifact_ids") or []
                    if (name_stage := by_artifact.get(str(artifact_id))) is not None
                    for name, stage in [name_stage]
                ]
                summary_records: list[dict[str, Any]] = []
                eligibility_records: list[dict[str, Any]] = []
                for name, stage in output_stages:
                    artifact_name = name.split("/", 1)[-1]
                    if artifact_name in {
                        f"summary_{config_id}",
                        "configuration_summary",
                    }:
                        summary_records = _read_stage_records(root_path, store_path, stage)
                    elif artifact_name in {
                        f"eligibility_{config_id}",
                        "eligibility",
                    }:
                        eligibility_records = _read_stage_records(root_path, store_path, stage)
                summary = next(
                    (item for item in summary_records
                     if str(item.get("configuration_id") or config_id) == config_id),
                    summary_records[0] if summary_records else {},
                )
                eligibility = next(
                    (item for item in eligibility_records
                     if str(item.get("configuration_id") or config_id) == config_id),
                    eligibility_records[0] if eligibility_records else {},
                )
                eligible = summary.get("eligible")
                if eligible is None:
                    eligible = eligibility.get("eligible")
                if eligible is None:
                    eligible = row_base["status"] != "skipped"
                minimum_observed = (
                    eligibility.get("minimum_chunks_per_question")
                    if eligibility else None
                )
                required_minimum = eligibility.get("required_minimum") if eligibility else None
                under_minimum_tasks = eligibility.get("under_minimum_tasks") or []
                if not under_minimum_tasks and required_minimum is not None:
                    chunk_counts = eligibility.get("chunk_counts_by_question") or []
                    for question_index, count in enumerate(chunk_counts):
                        try:
                            observed_count = int(count)
                        except (TypeError, ValueError):
                            continue
                        if observed_count < int(required_minimum):
                            task_id = (
                                metric_records[question_index].get("example_id")
                                if question_index < len(metric_records) else None
                            )
                            under_minimum_tasks.append({
                                "task_id": task_id,
                                "question_index": question_index,
                                "n_chunks": observed_count,
                                "required_minimum": int(required_minimum),
                            })
                skip_reason = (
                    row_base["skip_reason"]
                    or eligibility.get("reason")
                )
                if not bool(eligible) and not skip_reason:
                    skip_reason = "Configurazione non idonea; consultare eligibility.parquet."
                if (
                    not bool(eligible)
                    and minimum_observed is not None
                    and required_minimum is not None
                    and "observed" not in str(skip_reason)
                ):
                    skip_reason = (
                        f"{skip_reason}: minimo osservato {minimum_observed}, "
                        f"richiesto {required_minimum}"
                    )
                metrics_summary = (
                    technique_summary.get("metrics_summary")
                    or _phase_metric_summary("chunking", metric_records)
                )
                primary_summary = metrics_summary.get("gold_span_integrity_single_chunk") or {}
                primary = _number(technique_summary.get("primary_metric"))
                if primary is None:
                    primary = _number(primary_summary.get("mean"))
                annotator_primary_metrics = (
                    technique_summary.get("primary_metric_by_annotator")
                    or _annotator_primary_metrics("chunking", metrics_summary)
                )
                annotator_metrics = _chunking_annotator_metrics(metric_records)
                base_metrics = []
                for record in metric_records:
                    data = record.get("metrics") or {}
                    block = data.get("chunking") or data.get("chunking_metrics") or {}
                    base_metrics.append(block)
                structure = {
                    "mean_chunks_per_task": _number(summary.get("mean_chunks_per_task")),
                    "mean_chunk_length": _mean([
                        ((item.get("dimensional") or {}).get("average_chunk_length"))
                        for item in base_metrics
                    ]),
                    "token_duplication_rate": _mean([
                        ((item.get("overlap_redundancy") or {}).get("token_duplication_rate"))
                        for item in base_metrics
                    ]),
                    "gold_duplicate_rate": _mean([
                        (((item.get("gold") or {}).get("gold_duplicate_rate")))
                        for item in base_metrics
                    ]),
                }
                chunking_rows.append({
                    **row_base,
                    "eligible": bool(eligible),
                    "execution_eligible": bool(
                        eligibility.get("execution_eligible", eligible)
                    ) if eligibility else bool(eligible),
                    "included_below_threshold_for_grid_search": bool(
                        eligibility.get("included_below_threshold_for_grid_search", False)
                    ) if eligibility else False,
                    "primary_metric": primary,
                    "primary_metric_task_count": int(primary_summary.get("count") or 0),
                    "mean_gold_span_integrity_single_chunk": primary,
                    "mean_gold_span_coverage": _mean([
                        (((item.get("gold") or {}).get("gold_span_coverage")))
                        for item in base_metrics
                    ]),
                    "mean_gold_span_integrity": _mean([
                        (((item.get("gold") or {}).get("gold_span_integrity")))
                        for item in base_metrics
                    ]),
                    "mean_gold_fragmentation_rate": _mean([
                        (((item.get("gold") or {}).get("gold_sentence_fragmentation_rate")))
                        for item in base_metrics
                    ]),
                    "mean_gold_duplicate_rate": _mean([
                        (((item.get("gold") or {}).get("gold_duplicate_rate")))
                        for item in base_metrics
                    ]),
                    "mean_gold_boundary_break_rate": _mean([
                        (((item.get("gold") or {}).get("gold_boundary_break_rate")))
                        for item in base_metrics
                    ]),
                    "chunking_elapsed_s": _number(
                        summary.get("chunking_elapsed_s")
                    ) or (
                        sum(
                            number for record in metric_records
                            if (number := _number(record.get("execution_time"))) is not None
                        )
                        if metric_records else None
                    ),
                    "total_chunks": summary.get("total_chunks"),
                    "mean_chunks_per_task": structure["mean_chunks_per_task"],
                    "minimum_chunks_per_question": minimum_observed,
                    "required_minimum": required_minimum,
                    "under_minimum_task_count": (
                        eligibility.get("under_minimum_task_count")
                        if eligibility else None
                    ) or len(under_minimum_tasks),
                    "under_minimum_tasks": under_minimum_tasks,
                    "skip_reason": skip_reason,
                    "annotator_metrics": annotator_metrics,
                    "primary_metric_by_annotator": annotator_primary_metrics,
                    "metrics_summary": metrics_summary,
                    **structure,
                })
                continue

            metrics_summary = (
                technique_summary.get("metrics_summary")
                or _phase_metric_summary(phase, metric_records)
            )
            annotator_primary_metrics = (
                technique_summary.get("primary_metric_by_annotator")
                or _annotator_primary_metrics(phase, metrics_summary)
            )
            values = []
            for record in metric_records:
                metrics = record.get("metrics") or {}
                label, direction, value = _phase_primary(phase, metrics)
                if value is not None:
                    values.append(value)
            metric_label, direction, _ = _phase_primary(
                phase,
                (metric_records[0].get("metrics") or {}) if metric_records else {},
            )
            phase_row = {
                **row_base,
                "primary_metric_label": (
                    technique_summary.get("primary_metric_label") or metric_label
                ),
                "primary_metric_direction": (
                    technique_summary.get("primary_metric_direction") or direction
                ),
                "primary_metric": (
                    _number(technique_summary.get("primary_metric"))
                    if technique_summary.get("primary_metric") is not None
                    else _mean(values)
                ),
                "primary_metric_task_count": (
                    int(technique_summary.get("primary_metric_count") or len(values))
                ),
                "execution_time_total_s": sum(
                    number for record in metric_records
                    if (number := _number(record.get("execution_time"))) is not None
                ) if metric_records else None,
                "metrics_summary": metrics_summary,
                "primary_metric_by_annotator": annotator_primary_metrics,
            }
            if annotator_primary_metrics:
                phase_row["primary_metric_task_count_by_annotator"] = {
                    annotator: item.get("count", 0)
                    for annotator, item in annotator_primary_metrics.items()
                }
                annotator_coverage = " · ".join(
                    f"{annotator}: {item.get('count', 0)}/{item.get('total', 0)}"
                    for annotator, item in sorted(annotator_primary_metrics.items())
                )
                phase_row["metrics_diagnostic"] = (
                    f"Metriche gold separate per modello di risposta — {annotator_coverage}."
                )
            elif metric_records and len(values) < len(metric_records):
                partial_coverage = (
                    f"{len(values)}/{len(metric_records)} task hanno un valore per "
                    f"'{metric_label}'; gli altri non sono valutabili o non hanno "
                    "un valore numerico persistito."
                )
                phase_row["metrics_diagnostic"] = " · ".join(
                    dict.fromkeys(
                        item for item in (
                            phase_row.get("metrics_diagnostic"),
                            metrics_diagnostic,
                            partial_coverage,
                        ) if item
                    )
                )
            if phase == "query_processing":
                query_diagnostics = _query_processing_diagnostics(metric_records)
                phase_row["query_processing_diagnostics"] = query_diagnostics
                if query_diagnostics["failed_transforms"]:
                    phase_row["status"] = "failed"
            phase_rows.append(phase_row)

    rows_by_node_id = {
        str(row.get("node_id")): row
        for row in (*chunking_rows, *phase_rows)
        if row.get("node_id")
    }
    chunking_by_configuration = {
        str(row.get("configuration_id")): row
        for row in chunking_rows
        if row.get("configuration_id")
    }

    # Resolve each embedding row back to the exact chunking node that produced
    # its input artifact. An embedding model is shared across chunkers, so the
    # model configuration_id alone is not sufficient to identify a comparison.
    for row in phase_rows:
        if row.get("phase") != "embedding":
            continue
        pending = [str(value) for value in (row.get("parent_node_ids") or [])]
        visited: set[str] = set()
        chunker = None
        while pending:
            parent_id = pending.pop()
            if not parent_id or parent_id in visited:
                continue
            visited.add(parent_id)
            ancestor = rows_by_node_id.get(parent_id)
            if ancestor is None:
                continue
            if ancestor.get("phase") == "chunking":
                chunker = ancestor
                break
            pending.extend(
                str(value) for value in (ancestor.get("parent_node_ids") or [])
            )
        if chunker is None:
            chunker = chunking_by_configuration.get(str(row.get("branch") or ""))
        if chunker is not None:
            row["upstream_chunker_configuration_id"] = str(
                chunker.get("configuration_id") or ""
            )
            row["upstream_chunker_strategy"] = str(
                chunker.get("strategy") or "unknown"
            )
            row["upstream_chunker_label"] = str(
                chunker.get("label") or _config_label(chunker)
            )
            row["upstream_chunker_configuration"] = dict(
                chunker.get("configuration") or {}
            )
            row["chart_label"] = row["upstream_chunker_label"]
        else:
            row["upstream_chunker_configuration_id"] = (
                str(row.get("branch")) if row.get("branch") != "root" else None
            )
            row["upstream_chunker_strategy"] = "unknown"
            row["upstream_chunker_label"] = (
                str(row.get("branch")) if row.get("branch") != "root"
                else "Chunker non identificato"
            )
            row["chart_label"] = row["upstream_chunker_label"]

    for row in (*chunking_rows, *phase_rows):
        if not row.get("chart_label"):
            row["chart_label"] = _phase_chart_label(row, rows_by_node_id)

    expected_chunkers = [
        row for row in chunking_rows
        if row.get("status") == "completed"
        and row.get("execution_eligible", row.get("eligible", True))
    ]
    embedded_chunker_ids = {
        str(row.get("upstream_chunker_configuration_id") or "")
        for row in phase_rows
        if row.get("phase") == "embedding"
        and row.get("status") == "completed"
        and int(row.get("task_count") or 0) > 0
        and row.get("upstream_chunker_configuration_id")
    }
    failure_by_chunker = {
        str(item.get("configuration_id") or ""): item
        for item in branch_failures
        if item.get("upstream_phase") == "chunking"
    }
    embedding_row_by_chunker = {
        str(row.get("upstream_chunker_configuration_id") or ""): row
        for row in phase_rows
        if row.get("phase") == "embedding"
        and row.get("upstream_chunker_configuration_id")
    }
    missing_chunkers = []
    for row in expected_chunkers:
        configuration_id = str(row.get("configuration_id") or "")
        if configuration_id in embedded_chunker_ids:
            continue
        failed_branch = failure_by_chunker.get(configuration_id) or {}
        embedding_row = embedding_row_by_chunker.get(configuration_id) or {}
        missing_chunkers.append({
            "configuration_id": configuration_id,
            "strategy": str(row.get("strategy") or "unknown"),
            "label": str(row.get("label") or configuration_id),
            "embedding_status": (
                str(embedding_row.get("status"))
                if embedding_row else (
                    "failed" if failed_branch else "not_created"
                )
            ),
            "branch_experiment_id": (
                failed_branch.get("experiment_id")
                or embedding_row.get("experiment_id")
            ),
            "failure_reason": (
                failed_branch.get("error")
                or embedding_row.get("skip_reason")
            ),
            "failure_type": failed_branch.get("error_type"),
            "failed_phase": failed_branch.get("phase"),
        })
    embedding_chunker_coverage = {
        "expected": len(expected_chunkers),
        "embedded": len({
            str(row.get("configuration_id") or "")
            for row in expected_chunkers
            if str(row.get("configuration_id") or "") in embedded_chunker_ids
        }),
        "missing": missing_chunkers,
        "chunkers": [
            {
                "configuration_id": str(row.get("configuration_id") or ""),
                "strategy": str(row.get("strategy") or "unknown"),
                "label": str(row.get("label") or row.get("configuration_id") or ""),
                "eligible": bool(row.get("eligible")),
                "execution_eligible": bool(
                    row.get("execution_eligible", row.get("eligible", True))
                ),
                "has_embedding": (
                    str(row.get("configuration_id") or "") in embedded_chunker_ids
                ),
            }
            for row in expected_chunkers
        ],
    }

    chunking_rows.sort(key=lambda row: (
        not bool(row.get("eligible")),
        -(row.get("primary_metric") if row.get("primary_metric") is not None else -1.0),
        row.get("label") or "",
    ))
    return {
        "experiment_id": experiment_id,
        "chunking": chunking_rows,
        "phases": phase_rows,
        "embedding_chunker_coverage": embedding_chunker_coverage,
        "branch_failures": branch_failures,
    }


def _empty_figure(title: str, message: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(
        text=message, x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, align="center",
    )
    fig.update_layout(
        title=title, template="plotly_white",
        xaxis={"visible": False}, yaxis={"visible": False},
        margin={"l": 35, "r": 25, "t": 55, "b": 35},
    )
    return fig


def phase_progress_figure(rows: Sequence[Mapping[str, Any]]):
    import plotly.graph_objects as go

    if not rows:
        return _empty_figure("Avanzamento delle fasi", "In attesa dei primi artefatti...")
    labels, values, colors, descriptions = [], [], [], []
    for row in rows:
        branch = str(row.get("branch") or "root")
        label = f"{row.get('phase')} · {branch}"
        labels.append(label)
        values.append(float(row.get("percent") or 0.0))
        colors.append(_STATUS_COLORS.get(str(row.get("status")), "#64748b"))
        descriptions.append(
            f"{row.get('completed', 0)}/{row.get('total', 0)} configurazioni · "
            f"{row.get('status')}"
        )
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h",
        marker_color=colors, text=[f"{v:.1f}%" for v in values],
        textposition="auto", customdata=descriptions,
        hovertemplate="%{y}<br>%{customdata}<br>Avanzamento %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        title="Avanzamento per fase e branch",
        xaxis={"title": "Configurazioni terminali / selezionate (%)", "range": [0, 100]},
        yaxis={"autorange": "reversed"},
        template="plotly_white", margin={"l": 170, "r": 25, "t": 55, "b": 45},
    )
    return fig


def lineage_figure(nodes: Sequence[Mapping[str, Any]]):
    import plotly.graph_objects as go

    if not nodes:
        return _empty_figure("DAG / Lineage", "I nodi appariranno quando le configurazioni inizieranno.")
    phases = ("chunking", "embedding", "query_processing", "retrieval", "reranking", "prompting")
    phase_x = {phase: index for index, phase in enumerate(phases)}
    positions: dict[str, tuple[int, int]] = {}
    counters: dict[tuple[str, str], int] = {}
    for node in nodes:
        phase = str(node.get("phase") or "")
        branch = str(node.get("experiment") or node.get("branch") or "root")
        group = (phase, branch)
        counters[group] = counters.get(group, 0) + 1
        positions[str(node["node_id"])] = (phase_x.get(phase, 0), -counters[group])
    edge_x, edge_y = [], []
    for node in nodes:
        child_id = str(node.get("node_id"))
        for parent_id in node.get("parent_node_ids") or []:
            if parent_id not in positions:
                continue
            x0, y0 = positions[parent_id]
            x1, y1 = positions[child_id]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
    fig = go.Figure()
    if edge_x:
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line={"width": 1.2, "color": "#94a3b8"},
            hoverinfo="skip", name="Dipendenze",
        ))
    for status, color in _STATUS_COLORS.items():
        selected = [
            node for node in nodes
            if str(node.get("status") or "pending") == status
        ]
        if not selected:
            continue
        ids = [str(node["node_id"]) for node in selected]
        fig.add_trace(go.Scatter(
            x=[positions[node_id][0] for node_id in ids],
            y=[positions[node_id][1] for node_id in ids],
            mode="markers+text",
            text=[
                str(node.get("strategy") or node.get("configuration_id") or "")[:24]
                for node in selected
            ],
            textposition="top center",
            customdata=ids,
            marker={"size": 15, "color": color, "line": {"width": 1, "color": "#334155"}},
            hovertext=[
                f"{node.get('phase')} · {node.get('configuration_id')}"
                f"<br>Stato: {node.get('status')}"
                f"<br>Branch: {node.get('branch') or node.get('experiment')}"
                f"<br>Genitori: {len(node.get('parent_node_ids') or [])}"
                f"<br>Artefatti input: {len(node.get('input_artifact_ids') or [])}"
                f"<br>Artefatti output: {len(node.get('output_artifact_ids') or [])}"
                + (
                    f"<br>Motivo: {node.get('skip_reason')}"
                    if node.get("skip_reason") else ""
                )
                + (
                    f"<br>Errore: {node.get('failure_reason')}"
                    if node.get("failure_reason") else ""
                )
                for node in selected
            ],
            hoverinfo="text", name=status,
        ))
    fig.update_layout(
        title="Dipendenze tra configurazioni e fasi (colore = stato)",
        template="plotly_white",
        xaxis={
            "tickmode": "array", "tickvals": list(range(len(phases))),
            "ticktext": [phase.replace("_", " ").title() for phase in phases],
            "range": [-0.5, len(phases) - 0.5],
        },
        yaxis={"visible": False},
        margin={"l": 15, "r": 20, "t": 55, "b": 70},
        legend={"orientation": "h", "y": -0.18},
        hovermode="closest",
    )
    return fig


def chunking_figures(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    import plotly.graph_objects as go

    if not rows:
        return {
            key: _empty_figure(title, "In attesa del completamento della prima configurazione...")
            for key, title in (
                ("rank", "Ranking chunking · Gold Span Integrity (single chunk)"),
                ("fragmentation", "Frammentazione delle evidenze gold"),
                ("preservation", "Copertura e integrità delle evidenze gold"),
                ("boundary", "Tagli delle frasi gold sui confini dei chunk"),
                ("runtime", "Tempo di esecuzione per configurazione"),
                ("structure", "Struttura dei chunk"),
                ("redundancy", "Ridondanza del corpus e delle evidenze gold"),
            )
        }

    labels = [
        str(row.get("node_id") or row.get("configuration_id") or f"row-{index}")
        for index, row in enumerate(rows)
    ]
    tick_labels = [
        str(row.get("chart_label") or row.get("label") or row.get("configuration_id"))
        for row in rows
    ]
    eligible_idx = [i for i, row in enumerate(rows) if row.get("eligible")]
    skipped_idx = [i for i, row in enumerate(rows) if not row.get("eligible")]

    annotators = sorted({
        annotator
        for row in rows
        for annotator in (row.get("primary_metric_by_annotator") or {})
    })
    rank = go.Figure()
    common_values = [row.get("primary_metric") for row in rows]
    if any(value is not None for value in common_values):
        rank.add_trace(go.Bar(
            name="Gold singolo",
            x=labels,
            y=common_values,
            customdata=[row.get("status") for row in rows],
            hovertemplate="%{x}<br>Gold singolo · integrity: %{y:.4f}<br>Stato: %{customdata}<extra></extra>",
        ))
    for annotator in annotators:
        values = [
            (row.get("primary_metric_by_annotator") or {}).get(annotator, {}).get("value")
            for row in rows
        ]
        counts = [
            (row.get("primary_metric_by_annotator") or {}).get(annotator, {}).get("count", 0)
            for row in rows
        ]
        if any(value is not None for value in values):
            rank.add_trace(go.Bar(
                name=annotator,
                x=labels,
                y=values,
                customdata=counts,
                hovertemplate=(
                    "%{x}<br>" + annotator + " · Gold Span Integrity: %{y:.4f}"
                    "<br>Task valutabili: %{customdata}<extra></extra>"
                ),
            ))
    rank.update_layout(
        title="Ranking chunking · Gold Span Integrity (single chunk) · modelli di risposta separati",
        barmode="group", template="plotly_white",
        yaxis={"title": "Quota di frasi gold preservate in un singolo chunk", "range": [0, 1]},
        xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        margin={"l": 55, "r": 25, "t": 60, "b": 150},
        legend={"orientation": "h", "y": 1.12},
    )


    fragmentation = go.Figure()
    gold_annotators = sorted({
        annotator
        for row in rows
        for annotator in (row.get("annotator_metrics") or {})
    })
    for annotator in gold_annotators:
        values = [
            ((row.get("annotator_metrics") or {}).get(annotator) or {}).get(
                "gold_sentence_fragmentation_rate"
            )
            for row in rows
        ]
        if any(value is not None for value in values):
            fragmentation.add_trace(go.Bar(
                name=annotator, x=labels, y=values,
                customdata=[row.get("status") for row in rows],
                hovertemplate="%{x}<br>Modello risposta: " + annotator
                + "<br>Frammentazione: %{y:.3f}<br>Stato: %{customdata}<extra></extra>",
            ))
    fragmentation.update_layout(
        title="Frammentazione gold per modello di risposta",
        barmode="group", template="plotly_white",
        yaxis={"title": "Gold fragmentation rate", "range": [0, 1]},
        xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        margin={"l": 55, "r": 25, "t": 60, "b": 150},
        legend={"orientation": "h", "y": 1.12},
    ) if gold_annotators else None
    if not gold_annotators:
        fragmentation = _empty_figure("Frammentazione delle evidenze gold", "Metriche gold non ancora disponibili.")

    preservation = go.Figure()
    for annotator in gold_annotators:
        for metric, label in (
            ("gold_span_coverage", "Gold Span Coverage"),
            ("gold_span_integrity", "Gold Integrity · union"),
            ("gold_span_integrity_single_chunk", "Gold Integrity · single chunk"),
        ):
            values = [
                ((row.get("annotator_metrics") or {}).get(annotator) or {}).get(metric)
                for row in rows
            ]
            if any(value is not None for value in values):
                preservation.add_trace(go.Bar(
                    name=f"{annotator} · {label}", x=labels, y=values,
                ))
    if preservation.data:
        preservation.update_layout(
            title="Copertura dell'unione e integrità in un singolo chunk",
            barmode="group", template="plotly_white",
            yaxis={"title": "Quota", "range": [0, 1]},
            xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
            margin={"l": 55, "r": 25, "t": 60, "b": 150},
            legend={"orientation": "h", "y": 1.15},
        )
    else:
        preservation = _empty_figure("Copertura e integrità gold", "Metriche gold non ancora disponibili.")

    boundary = go.Figure()
    for annotator in gold_annotators:
        values = [
            ((row.get("annotator_metrics") or {}).get(annotator) or {}).get(
                "gold_boundary_break_rate"
            )
            for row in rows
        ]
        if any(value is not None for value in values):
            boundary.add_trace(go.Bar(name=annotator, x=labels, y=values))
    if boundary.data:
        boundary.update_layout(
            title="Gold boundary break rate · offset sorgente verificati",
            barmode="group", template="plotly_white",
            yaxis={"title": "Frasi gold tagliate da un confine chunk", "range": [0, 1]},
            xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
            margin={"l": 55, "r": 25, "t": 60, "b": 150},
            legend={"orientation": "h", "y": 1.12},
        )
    else:
        boundary = _empty_figure("Tagli delle frasi gold", "Metriche di confine non ancora disponibili.")

    runtime = go.Figure(go.Bar(
        x=labels,
        y=[row.get("chunking_elapsed_s") for row in rows],
        marker_color=[
            _STATUS_COLORS.get(str(row.get("status")), "#64748b")
            for row in rows
        ],
        customdata=[
            row.get("skip_reason") or row.get("status") for row in rows
        ],
        hovertemplate="%{x}<br>Tempo: %{y:.2f} s<br>%{customdata}<extra></extra>",
    ))
    runtime.update_layout(
        title="Tempo totale di chunking per configurazione",
        template="plotly_white",
        yaxis={"title": "Secondi"},
        xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        margin={"l": 55, "r": 25, "t": 60, "b": 150},
    )

    structure = go.Figure()
    structure.add_trace(go.Bar(
        name="Chunk medi per task",
        x=labels, y=[row.get("mean_chunks_per_task") for row in rows],
        marker_color="#0f766e", yaxis="y",
    ))
    structure.add_trace(go.Scatter(
        name="Lunghezza media chunk",
        x=labels, y=[row.get("mean_chunk_length") for row in rows],
        mode="lines+markers", line={"color": "#d97706", "width": 2},
        yaxis="y2",
    ))
    structure.update_layout(
        title="Numero di chunk e lunghezza media",
        template="plotly_white", barmode="group",
        yaxis={"title": "Chunk medi per domanda"},
        yaxis2={"title": "Lunghezza media (token)", "overlaying": "y", "side": "right"},
        xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        margin={"l": 55, "r": 60, "t": 60, "b": 150},
        legend={"orientation": "h", "y": 1.12},
    )
    redundancy = go.Figure()
    redundancy.add_trace(go.Bar(
        name="Duplicazione parole sorgente",
        x=labels,
        y=[row.get("token_duplication_rate") for row in rows],
        marker_color="#64748b",
    ))
    for annotator in gold_annotators:
        values = [
            ((row.get("annotator_metrics") or {}).get(annotator) or {}).get(
                "gold_duplicate_rate"
            )
            for row in rows
        ]
        if any(value is not None for value in values):
            redundancy.add_trace(go.Bar(
                name=f"Duplicazione gold · {annotator}",
                x=labels, y=values,
            ))
    redundancy.update_layout(
        title="Ridondanza: parole sorgente duplicate e duplicati nelle evidenze gold",
        barmode="group", template="plotly_white",
        yaxis={"title": "Tasso di duplicazione", "range": [0, 1]},
        xaxis={
            "title": "Tecnica di chunking",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        margin={"l": 55, "r": 25, "t": 60, "b": 150},
        legend={"orientation": "h", "y": 1.12},
    )

    return {
        "rank": rank,
        "fragmentation": fragmentation,
        "preservation": preservation,
        "boundary": boundary,
        "runtime": runtime,
        "structure": structure,
        "redundancy": redundancy,
    }


def phase_primary_figure(
    rows: Sequence[Mapping[str, Any]],
    phase: str,
):
    import plotly.graph_objects as go

    selected = [
        row for row in rows
        if row.get("phase") == phase
        and (
            row.get("primary_metric") is not None
            or bool(row.get("primary_metric_by_annotator"))
        )
    ]
    if not selected:
        return _empty_figure(
            f"Metrica primaria · {phase}",
            "Nessuna metrica primaria disponibile per questa fase. I grafici si aggiornano quando vengono salvati gli artefatti.",
        )
    direction = str(selected[0].get("primary_metric_direction") or "max")
    annotators = sorted({
        str(annotator)
        for row in selected
        for annotator in (row.get("primary_metric_by_annotator") or {})
    })
    labels = [
        str(row.get("node_id") or row.get("configuration_id") or f"row-{index}")
        for index, row in enumerate(selected)
    ]
    tick_labels = [
        str(row.get("chart_label") or row.get("label") or row.get("configuration_id"))
        for row in selected
    ]
    fig = go.Figure()
    common_values = [row.get("primary_metric") for row in selected]
    if any(value is not None for value in common_values):
        fig.add_trace(go.Bar(
            name="Gold singolo",
            x=labels,
            y=common_values,
            customdata=[
                f"Task validi: {row.get('primary_metric_task_count', 0)}"
                for row in selected
            ],
            hovertemplate="%{x}<br>Gold singolo: %{y:.4f}<br>%{customdata}<extra></extra>",
        ))
    for annotator in annotators:
        values = [
            (row.get("primary_metric_by_annotator") or {}).get(annotator, {}).get("value")
            for row in selected
        ]
        counts = [
            (row.get("primary_metric_by_annotator") or {}).get(annotator, {}).get("count", 0)
            for row in selected
        ]
        if any(value is not None for value in values):
            fig.add_trace(go.Bar(
                name=annotator,
                x=labels,
                y=values,
                customdata=counts,
                hovertemplate=(
                    "%{x}<br>" + annotator + ": %{y:.4f}"
                    "<br>Task valutabili: %{customdata}<extra></extra>"
                ),
            ))
    fig.update_layout(
        title=f"{selected[0].get('primary_metric_label')} · {phase}",
        template="plotly_white",
        barmode="group",
        xaxis={
            "title": "Tecniche della pipeline",
            "tickmode": "array", "tickvals": labels, "ticktext": tick_labels,
            "tickangle": -25,
        },
        yaxis={"title": selected[0].get("primary_metric_label")},
        margin={"l": 55, "r": 25, "t": 60, "b": 155},
        legend={"orientation": "h", "y": 1.12},
    )
    return fig


def chunking_table_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        under = row.get("under_minimum_tasks") or []
        task_names = ", ".join(
            str(item.get("task_id") or item.get("question_index"))
            for item in under[:5]
        )
        output.append({
            "configurazione": row.get("label"),
            "stato": row.get("status"),
            "idonea": row.get("eligible"),
            "task": row.get("task_count"),
            "chunk_totali": row.get("total_chunks"),
            "min_chunk_per_task": row.get("minimum_chunks_per_question"),
            "soglia": row.get("required_minimum"),
            "task_sotto_soglia": row.get("under_minimum_task_count"),
            "task_esempio": task_names,
            "gold_integrity_single": row.get("primary_metric"),
            "gold_integrity_single_by_annotator": row.get("primary_metric_by_annotator") or {},
            "gold_metrics_by_annotator": row.get("annotator_metrics") or {},
            "metrics_summary": row.get("metrics_summary") or {},
            "gold_fragmentation": row.get("mean_gold_fragmentation_rate"),
            "gold_duplicate_rate": row.get("mean_gold_duplicate_rate"),
            "source_duplicate_rate": row.get("token_duplication_rate"),
            "tempo_s": row.get("chunking_elapsed_s"),
            "motivo": row.get("skip_reason"),
        })
    return output


__all__ = [
    "build_live_analytics",
    "chunking_figures",
    "chunking_table_rows",
    "lineage_figure",
    "phase_primary_figure",
    "phase_progress_figure",
]
