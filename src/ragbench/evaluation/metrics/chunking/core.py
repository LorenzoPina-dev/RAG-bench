"""Chunking-level quality and provenance metrics."""
from __future__ import annotations

import math
import re
from statistics import mean, median, stdev
from typing import Any, Iterable, Mapping, Optional, Sequence

from ..common import _WORD, _metadata, _text, _words, descriptive_stats, percentile
from ragbench.offsets import span_matches_source

def _token_counter():
    try:
        from ragbench.chunking import conta_token
        conta_token("probe")
        return conta_token, "tiktoken_cl100k_base"
    except Exception:
        return lambda text: len(_words(text)), "unicode_word_fallback"

def _merge(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for start, end in sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a)):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result

def _covered(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in _merge(intervals))

def _source_token_spans(documents: Sequence[str]):
    return {
        i: [(m.start(), m.end()) for m in _WORD.finditer(str(document or ""))]
        for i, document in enumerate(documents)
    }

def _exact_chunk_offsets(documents: Sequence[str], chunks: Sequence[Any]):
    spans = _source_token_spans(documents)
    token_ids: set[tuple[int, int]] = set()
    occurrences = 0
    aligned = 0
    for chunk in chunks:
        metadata = _metadata(chunk)
        try:
            doc_idx = int(metadata["doc_idx"])
            start, end = int(metadata["start_offset"]), int(metadata["end_offset"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= doc_idx < len(documents) and 0 <= start < end <= len(documents[doc_idx])):
            continue
        if not span_matches_source(documents[doc_idx][start:end], _text(chunk)):
            continue
        aligned += 1
        local = {
            (doc_idx, index)
            for index, (a, b) in enumerate(spans[doc_idx])
            if a < end and b > start
        }
        occurrences += len(local)
        token_ids.update(local)
    return aligned, occurrences, token_ids, spans

def _exact_chunk_source_ranges(
    documents: Sequence[str], chunks: Sequence[Any]
) -> list[tuple[int, int, int]]:
    """Return exact (document index, start, end) spans only.

    A guessed/reconstructed offset is deliberately excluded: chunk-boundary
    diagnostics must be based on verified source character positions.
    """
    ranges = []
    for chunk in chunks:
        metadata = _metadata(chunk)
        try:
            doc_idx = int(metadata["doc_idx"])
            start = int(metadata["start_offset"])
            end = int(metadata["end_offset"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= doc_idx < len(documents) and 0 <= start < end <= len(documents[doc_idx])):
            continue
        if not span_matches_source(documents[doc_idx][start:end], _text(chunk)):
            continue
        ranges.append((doc_idx, start, end))
    return ranges

def _paragraph_ranges(text: str) -> list[tuple[int, int]]:
    """Character spans of non-empty paragraphs, separators excluded."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"\n\s*\n+", str(text or "")):
        if str(text)[start:match.start()].strip():
            spans.append((start, match.start()))
        start = match.end()
    if str(text)[start:].strip():
        spans.append((start, len(str(text))))
    return spans

def _crosses_boundary(
    ranges: Iterable[tuple[int, int, int]],
    doc_idx: int,
    start: int,
    end: int,
) -> bool:
    """True if a chunk start/end falls strictly inside the span."""
    return any(
        chunk_doc == doc_idx
        and (start < chunk_start < end or start < chunk_end < end)
        for chunk_doc, chunk_start, chunk_end in ranges
    )

def _provenance_integrity(chunks: Sequence[Any], n_documents: int) -> tuple[int, int]:
    """Count chunks with complete, in-range provenance metadata."""
    valid = 0
    total = 0
    for chunk in chunks:
        total += 1
        metadata = _metadata(chunk)
        try:
            doc_idx = int(metadata["doc_idx"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= doc_idx < n_documents):
            continue
        has_id = bool(metadata.get("chunk_id") or metadata.get("node_id"))
        has_document = bool(metadata.get("document_id"))
        has_question = metadata.get("question_id") is not None
        if has_id and has_document and has_question:
            valid += 1
    return valid, total

def calcola_metriche_chunking_comune(
    source_documents: Sequence[str],
    chunks: Sequence[Any],
    *,
    target_chunk_size: Optional[int] = None,
    expected_task_id: str = "",
    alignment: Any = None,
) -> tuple[dict[str, Any], list[tuple[int, int, int]]]:
    """Compute chunk and source structure once, independently of gold labels."""
    docs = [str(x or "") for x in (source_documents or [])]
    chunks = list(chunks or [])
    count_tokens, tokenizer = _token_counter()
    texts = [_text(c) for c in chunks]
    sizes = [int(count_tokens(t)) for t in texts]
    n = len(chunks)
    empty = sum(not t.strip() for t in texts)
    oversize = sum(s > int(target_chunk_size) for s in sizes) if target_chunk_size and target_chunk_size > 0 else None
    source_word_total = sum(len(_WORD.findall(d)) for d in docs)
    within_rate = 1 - oversize / n if oversize is not None and n else None
    dimensional = {
        "chunk_count": n,
        "n_chunks": n, "average_chunk_length": mean(sizes) if sizes else None,
        "median_chunk_length": median(sizes) if sizes else None,
        "p50_chunk_length": median(sizes) if sizes else None,
        "std_chunk_length": stdev(sizes) if len(sizes) > 1 else (0.0 if sizes else None),
        "min_chunk_length": min(sizes) if sizes else None,
        "max_chunk_length": max(sizes) if sizes else None,
        "p25_chunk_length": percentile(sorted(sizes), 25),
        "p75_chunk_length": percentile(sorted(sizes), 75),
        "p90_chunk_length": percentile(sorted(sizes), 90),
        "p95_chunk_length": percentile(sorted(sizes), 95),
        "chunk_length_distribution": descriptive_stats(sizes),
        "target_chunk_size": target_chunk_size,
        "oversize_chunk_count": oversize,
        "oversize_chunk_rate": oversize / n if oversize is not None and n else None,
        "within_target_size_rate": within_rate,
        "size_compliance_rate": within_rate,
        "empty_chunk_count": empty, "empty_chunk_rate": empty / n if n else None,
        "unique_chunk_text_rate": len(set(texts)) / n if n else None,
        "duplicate_content_rate": (
            1.0 - len(set(texts)) / n if n else None
        ),
        "chunks_per_1000_source_tokens": (
            n * 1000.0 / source_word_total if source_word_total else None
        ),
        "tokenizer": tokenizer,
        "source_word_tokenizer": "unicode_word_regex",
    }

    aligned, occurrences, source_ids, _ = _exact_chunk_offsets(docs, chunks)
    source_total = source_word_total
    offsets_complete = bool(n) and aligned == n
    has_verified_offsets = aligned > 0
    duplicate_count = max(0, occurrences - len(source_ids))
    # These are source-word positions (Unicode regex), not cl100k tokens.
    # Compute them over every verified chunk even when another chunk has
    # missing offsets; publish completeness/fraction so partial measurements
    # cannot be mistaken for whole-corpus measurements.
    word_duplication_rate = (
        duplicate_count / occurrences if occurrences else (0.0 if has_verified_offsets else None)
    )
    average_overlap_words = duplicate_count / aligned if aligned else None
    unique_word_coverage = (
        len(source_ids) / source_total
        if has_verified_offsets and source_total
        else (0.0 if n == 0 and source_total else None)
    )
    overlap = {
        "average_overlap_words": average_overlap_words,
        "word_duplication_rate": word_duplication_rate,
        "duplicate_source_word_occurrences": duplicate_count if has_verified_offsets else None,
        "chunk_source_word_occurrences": occurrences if has_verified_offsets else None,
        "unique_source_words_covered": len(source_ids) if has_verified_offsets else None,
        "word_duplication_factor": (
            occurrences / len(source_ids)
            if has_verified_offsets and len(source_ids)
            else None
        ),
        "effective_corpus_size_words": len(source_ids) if has_verified_offsets else None,
        "overlap_ratio_of_verified_chunk_words": word_duplication_rate,
        "source_word_coverage_lower_bound": unique_word_coverage,
        "unique_source_word_coverage": unique_word_coverage,
        # Backwards-compatible aliases. The measured unit is explicitly words.
        "average_overlap_tokens": average_overlap_words,
        "token_duplication_rate": word_duplication_rate,
        "duplicate_source_token_occurrences": duplicate_count if has_verified_offsets else None,
        "chunk_source_token_occurrences": occurrences if has_verified_offsets else None,
        "unique_source_tokens_covered": len(source_ids) if has_verified_offsets else None,
        "token_duplication_factor": (
            occurrences / len(source_ids)
            if has_verified_offsets and len(source_ids)
            else None
        ),
        "effective_corpus_size_tokens": len(source_ids) if has_verified_offsets else None,
        "overlap_ratio_of_chunk_tokens": word_duplication_rate,
        "offset_aligned_chunk_count": aligned,
        "offset_aligned_chunk_fraction": aligned / n if n else None,
        "invalid_offset_rate": (1 - aligned / n) if n else None,
        "source_token_coverage": unique_word_coverage,
        "unique_token_coverage": unique_word_coverage,
        "missing_source_tokens": (
            max(0, source_total - len(source_ids)) if offsets_complete else None
        ),
        "total_source_tokens": source_total,
        "offset_measurement_complete": offsets_complete,
        "offset_measurement_scope": (
            "all_chunks" if offsets_complete else "verified_chunks_only_partial"
        ),
        "overlap_measurement_scope": "verified_source_character_offsets; unit=unicode_words",
        "source_word_tokenizer": "unicode_word_regex",
    }

    exact_ranges = _exact_chunk_source_ranges(docs, chunks)
    provenance_valid, provenance_total = _provenance_integrity(chunks, len(docs))
    sentence_boundary_preservation = None
    sentence_split_rate = None
    paragraph_boundary_preservation = None
    paragraph_split_rate = None
    paragraph_split_evaluable = 0
    sentence_boundary_evaluable = 0
    sentence_split_evaluable = 0
    paragraph_boundary_evaluable = 0
    if alignment is not None:
        sentence_records = list(getattr(alignment, "sentence_records", []) or [])
        exact_sentence_records = [
            sentence for sentence in sentence_records
            if getattr(sentence, "source_start", None) is not None
            and getattr(sentence, "source_end", None) is not None
            and 0 <= int(sentence.source_start) < int(sentence.source_end)
            and int(sentence.doc_idx) < len(docs)
            and span_matches_source(
                docs[int(sentence.doc_idx)][
                    int(sentence.source_start):int(sentence.source_end)
                ],
                sentence.sentence_text,
            )
        ]
        sentence_boundary_evaluable = len(exact_sentence_records)
        if exact_sentence_records and exact_ranges and offsets_complete:
            cut = sum(
                _crosses_boundary(
                    exact_ranges,
                    int(sentence.doc_idx),
                    int(sentence.source_start),
                    int(sentence.source_end),
                )
                for sentence in exact_sentence_records
            )
            sentence_boundary_preservation = 1 - cut / len(exact_sentence_records)
        # Count a sentence as split only if multiple chunks intersect it
        # and no single exact chunk contains it completely. A fully preserved
        # sentence copied into overlapping chunks is duplication, not splitting.
        if exact_sentence_records and exact_ranges and offsets_complete:
            split_count = 0
            for sentence in exact_sentence_records:
                sentence_start = int(sentence.source_start)
                sentence_end = int(sentence.source_end)
                intersecting = [
                    (chunk_start, chunk_end)
                    for chunk_doc, chunk_start, chunk_end in exact_ranges
                    if chunk_doc == int(sentence.doc_idx)
                    and chunk_start < sentence_end
                    and chunk_end > sentence_start
                ]
                contained = any(
                    chunk_start <= sentence_start and chunk_end >= sentence_end
                    for chunk_start, chunk_end in intersecting
                )
                if len(intersecting) >= 2 and not contained:
                    split_count += 1
            sentence_split_rate = split_count / len(exact_sentence_records)
            sentence_split_evaluable = len(exact_sentence_records)
    paragraph_spans = [
        (doc_idx, start, end)
        for doc_idx, document in enumerate(docs)
        for start, end in _paragraph_ranges(document)
    ]
    paragraph_boundary_evaluable = len(paragraph_spans)
    if paragraph_spans and exact_ranges and offsets_complete:
        cut = sum(
            _crosses_boundary(exact_ranges, doc_idx, start, end)
            for doc_idx, start, end in paragraph_spans
        )
        paragraph_split_rate = cut / len(paragraph_spans)
        paragraph_split_evaluable = len(paragraph_spans)
        paragraph_boundary_preservation = 1 - paragraph_split_rate
    integrity = {
        "source_coverage": overlap["source_token_coverage"],
        "missing_source_tokens": overlap["missing_source_tokens"],
        "sentence_boundary_preservation_rate": sentence_boundary_preservation,
        "sentence_split_rate": sentence_split_rate,
        "sentence_boundary_evaluable_sentences": sentence_boundary_evaluable,
        "sentence_split_evaluable_sentences": sentence_split_evaluable,
        "sentence_boundary_offset_coverage": overlap["offset_aligned_chunk_fraction"],
        # This legacy name represents paragraph integrity: paragraphs not cut
        # by any chunk boundary, not the preservation of delimiter positions.
        "paragraph_boundary_preservation_rate": paragraph_boundary_preservation,
        "paragraph_integrity_rate": paragraph_boundary_preservation,
        "paragraph_split_rate": paragraph_split_rate,
        "paragraph_boundary_evaluable_paragraphs": paragraph_boundary_evaluable,
        "paragraph_split_evaluable_paragraphs": paragraph_split_evaluable,
        "document_boundary_integrity_rate": (
            provenance_valid / provenance_total if provenance_total else None
        ),
        "invalid_offset_rate": overlap["invalid_offset_rate"],
        "chunk_provenance_integrity_rate": (
            provenance_valid / provenance_total if provenance_total else None
        ),
        "provenance_valid_chunks": provenance_valid,
        "provenance_total_chunks": provenance_total,
        "paragraph_fragmentation_definition": (
            "Share of source paragraphs crossed by at least one exact chunk boundary; "
            "paragraph_integrity_rate is one minus this value."
        ),
        "scope": "all_source_sentences_and_paragraphs_with_exact_offsets",
    }
    common = {
        "n_documents": len(docs),
        "n_chunks": n,
        "chunking_tokenizer": tokenizer,
        "dimensional": dimensional,
        "overlap_redundancy": overlap,
        "integrity": integrity,
        "expected_task_id": expected_task_id or None,
    }
    return common, exact_ranges


def calcola_metriche_chunking_gold(
    source_documents: Sequence[str],
    chunks: Sequence[Any],
    alignment: Any,
    exact_ranges: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Compute only gold-span metrics using an already shared chunk structure."""
    docs = [str(x or "") for x in (source_documents or [])]
    chunks = list(chunks or [])
    n = len(chunks)
    gold = {
        "evaluable": False, "reason": "ground_truth_alignment_not_available",
        "n_gold_sentences": 0, "gold_tokens": 0, "gold_words": 0,
        "recovered_gold_tokens": None, "recovered_gold_words": None,
        "gold_alignment_success_rate": None,
        "gold_span_coverage": None, "gold_evidence_preservation_rate": None,
        "gold_span_integrity": None,
        "complete_gold_sentence_preservation": None, "gold_sentence_recovery_rate": None,
        "gold_sentence_average_coverage": None,
        "gold_sentence_fragmentation_rate": None, "gold_boundary_break_rate": None,
        "gold_boundary_cut_count": None, "gold_boundary_evaluable_sentences": 0,
        "gold_boundary_offset_coverage": None,
        "gold_boundary_break_reason": "exact_source_offsets_not_available",
        "gold_sentence_fragmentation_count": None,
        "gold_sentence_fragmentation_mean_chunks": None,
        "gold_duplicate_token_occurrences": None, "gold_duplicate_word_occurrences": None,
        "gold_duplicate_rate": None, "gold_word_duplication_rate": None,
        "unmapped_gold_sentence_count": None,
    }
    if alignment is not None:
        ids = list(dict.fromkeys(getattr(alignment, "gold_sentence_ids", []) or []))
        sentence_by_id = {}
        for sentence in getattr(alignment, "sentence_records", []) or []:
            sentence_by_id.setdefault(sentence.sentence_id, sentence)
        chunks_by_id = {c.chunk_id: c for c in (getattr(alignment, "chunks", []) or [])}
        valid_ids = [sid for sid in ids if sid in sentence_by_id]
        total_gold_tokens = recovered_total = complete_union = complete_one = recovered_sentences = 0
        gold_token_occurrences = 0
        fragmented = []
        sentence_details = []
        exact_chunk_ranges = exact_ranges
        boundary_cut_sentence_ids = []
        boundary_offset_sentence_ids = []
        for sid in valid_ids:
            sentence = sentence_by_id[sid]
            total = len(_WORD.findall(sentence.sentence_text))
            total_gold_tokens += total
            intervals, contributors, one_chunk_full = [], 0, False
            for chunk in chunks_by_id.values():
                match = (chunk.sentence_matches or {}).get(sid) or {}
                ranges = [(max(0, int(a)), min(total, int(b))) for a, b in (match.get("matched_intervals") or []) if total and int(b) > int(a)]
                if ranges:
                    contributors += 1
                    intervals.extend(ranges)
                    gold_token_occurrences += min(total, _covered(ranges))
                if match.get("status") == "full" or (total and _covered(ranges) >= total):
                    one_chunk_full = True
            recovered = min(total, _covered(intervals)) if total else 0
            is_recovered = recovered > 0
            union_complete = bool(total and recovered == total)
            recovered_total += recovered
            recovered_sentences += int(is_recovered)
            complete_union += int(union_complete)
            complete_one += int(one_chunk_full)
            if union_complete and not one_chunk_full and contributors >= 2:
                # A sentence reconstructed only by combining multiple chunks
                # is genuinely fragmented; partially lost evidence is not
                # counted as a successful reconstruction.
                fragmented.append(contributors)

            source_doc_idx = getattr(sentence, "doc_idx", None)
            source_start = getattr(sentence, "source_start", None)
            source_end = getattr(sentence, "source_end", None)
            exact_sentence_span = False
            if source_doc_idx is not None and source_start is not None and source_end is not None:
                try:
                    source_doc_idx = int(source_doc_idx)
                    source_start, source_end = int(source_start), int(source_end)
                    exact_sentence_span = (
                        0 <= source_doc_idx < len(docs)
                        and 0 <= source_start < source_end <= len(docs[source_doc_idx])
                        and span_matches_source(
                            docs[source_doc_idx][source_start:source_end],
                            sentence.sentence_text,
                        )
                    )
                except (TypeError, ValueError):
                    exact_sentence_span = False
            boundary_cut = False
            if exact_sentence_span:
                boundary_offset_sentence_ids.append(sid)
                boundary_cut = any(
                    doc_idx == source_doc_idx
                    and (
                        source_start < chunk_start < source_end
                        or source_start < chunk_end < source_end
                    )
                    for doc_idx, chunk_start, chunk_end in exact_chunk_ranges
                )
                if boundary_cut:
                    boundary_cut_sentence_ids.append(sid)

            sentence_details.append({
                "sentence_id": sid, "gold_tokens": total, "recovered_tokens": recovered,
                "coverage": recovered / total if total else None,
                "reconstructed_across_chunks": union_complete,
                "preserved_in_single_chunk": one_chunk_full,
                "n_contributing_chunks": contributors,
                "source_offsets_exact": exact_sentence_span,
                "chunk_boundary_cuts_sentence": boundary_cut if exact_sentence_span else None,
            })
        ambiguous = list(getattr(alignment, "ambiguous_gold_sentence_ids", []) or [])
        unmapped_ids = list(getattr(alignment, "unmapped_gold_sentence_ids", []) or [])
        requested_count = len(set(ids) | set(unmapped_ids))
        mapped_chunk_ids = set(
            (getattr(alignment, "sentence_to_chunks", {}) or {}).keys()
        )
        mapped_unambiguous_count = len(
            (set(valid_ids) - set(ambiguous)) & mapped_chunk_ids
        )
        alignment_success = (
            mapped_unambiguous_count / requested_count if requested_count else None
        )
        evaluable = bool(valid_ids) and bool(getattr(alignment, "evaluable", False)) and not ambiguous
        reason = None
        if ambiguous:
            reason = "ambiguous_duplicate_gold_sentence_ids"
        elif not valid_ids:
            reason = getattr(alignment, "reason", None) or "no_gold_sentences_mapped"
        elif not evaluable:
            reason = getattr(alignment, "reason", None) or "gold_alignment_not_evaluable"
        boundary_offsets_complete = (
            bool(valid_ids)
            and len(boundary_offset_sentence_ids) == len(valid_ids)
            and bool(n)
            and len(exact_chunk_ranges) == n
        )
        boundary_break_rate = (
            len(boundary_cut_sentence_ids) / len(valid_ids)
            if evaluable and boundary_offsets_complete else None
        )
        if not evaluable:
            boundary_reason = f"gold_alignment_not_evaluable:{reason or 'unknown'}"
        elif boundary_offsets_complete:
            boundary_reason = None
        elif len(boundary_offset_sentence_ids) != len(valid_ids):
            boundary_reason = "one_or_more_gold_sentence_source_offsets_unavailable"
        else:
            boundary_reason = "one_or_more_chunk_source_offsets_unavailable"
        gold = {
            "evaluable": evaluable, "reason": reason, "n_gold_sentences": len(valid_ids),
            "gold_tokens": total_gold_tokens,  # legacy alias; measured in Unicode words
            "gold_words": total_gold_tokens,
            "gold_unit": "unicode_word_regex",
            "recovered_gold_tokens": recovered_total if evaluable else None,
            "recovered_gold_words": recovered_total if evaluable else None,
            "gold_alignment_success_rate": alignment_success,
            "gold_span_coverage": recovered_total / total_gold_tokens if evaluable and total_gold_tokens else None,
            "gold_evidence_preservation_rate": recovered_total / total_gold_tokens if evaluable and total_gold_tokens else None,
            "gold_span_integrity": complete_union / len(valid_ids) if evaluable else None,
            "gold_span_integrity_single_chunk": (
                complete_one / len(valid_ids) if evaluable and valid_ids else None
            ),
            "gold_single_chunk_integrity": (
                complete_one / len(valid_ids) if evaluable and valid_ids else None
            ),
            "complete_gold_sentence_preservation": complete_one / len(valid_ids) if evaluable else None,
            "gold_sentence_recovery_rate": recovered_sentences / len(valid_ids) if evaluable else None,
            "gold_partial_or_full_preservation_rate": (
                recovered_sentences / len(valid_ids) if evaluable and valid_ids else None
            ),
            "gold_sentence_average_coverage": (
                mean([item["coverage"] for item in sentence_details if item["coverage"] is not None])
                if evaluable and any(item["coverage"] is not None for item in sentence_details)
                else None
            ),
            "gold_sentence_fragmentation_rate": (
                len(fragmented) / len(valid_ids) if evaluable and valid_ids else None
            ),
            "gold_fragmentation_rate": (
                len(fragmented) / len(valid_ids) if evaluable and valid_ids else None
            ),
            "gold_fragmentation_mean_intersecting_chunks": (
                mean([item["n_contributing_chunks"] for item in sentence_details])
                if evaluable and sentence_details else None
            ),
            "gold_mean_chunks_intersecting_per_sentence": (
                mean([item["n_contributing_chunks"] for item in sentence_details])
                if evaluable and sentence_details else None
            ),
            "gold_boundary_break_rate": boundary_break_rate,
            "gold_single_chunk_failure_rate": (
                1 - complete_one / len(valid_ids)
                if evaluable and valid_ids else None
            ),
            # Deprecated compatibility alias: this is 1-GSI, not a measured
            # geometric boundary cut. Use gold_boundary_break_rate for that.
            "gold_boundary_break_rate_single_chunk": (
                1 - complete_one / len(valid_ids)
                if evaluable and valid_ids else None
            ),
            "gold_boundary_cut_count": (
                len(boundary_cut_sentence_ids)
                if evaluable and boundary_offsets_complete else None
            ),
            "gold_boundary_evaluable_sentences": len(boundary_offset_sentence_ids),
            "gold_boundary_offset_coverage": (
                len(boundary_offset_sentence_ids) / len(valid_ids) if valid_ids else None
            ),
            "gold_boundary_break_reason": boundary_reason,
            "gold_sentence_fragmentation_count": len(fragmented) if evaluable else None,
            "gold_sentence_fragmentation_mean_chunks": (
                mean(fragmented) if fragmented else (0.0 if evaluable else None)
            ),
            "gold_duplicate_token_occurrences": (
                max(0, gold_token_occurrences - recovered_total) if evaluable else None
            ),
            "gold_duplicate_word_occurrences": (
                max(0, gold_token_occurrences - recovered_total) if evaluable else None
            ),
            "gold_duplicate_rate": (
                max(0, gold_token_occurrences - recovered_total) / gold_token_occurrences
                if evaluable and gold_token_occurrences else (0.0 if evaluable else None)
            ),
            "gold_word_duplication_rate": (
                max(0, gold_token_occurrences - recovered_total) / gold_token_occurrences
                if evaluable and gold_token_occurrences else (0.0 if evaluable else None)
            ),
            "unmapped_gold_sentence_count": len(unmapped_ids),
            "unmapped_gold_sentence_rate": (
                len(unmapped_ids) / requested_count if requested_count else None
            ),
            "per_sentence": sentence_details,
            "scope": "all_chunks_for_task_not_retrieval_top_k",
            "fragmentation_definition": (
                "Share of all gold sentences whose complete token span is recoverable "
                "only by unioning at least two chunks; unrecovered/partially recovered "
                "sentences are not counted as reconstructed fragments."
            ),
            "boundary_break_definition": (
                "Share of gold sentences with an exact source span crossed by at least "
                "one exact chunk start/end offset strictly inside the sentence span."
            ),
        }
    return gold


def calcola_metriche_chunking(
    source_documents: Sequence[str],
    chunks: Sequence[Any],
    *,
    target_chunk_size: Optional[int] = None,
    expected_task_id: str = "",
    alignment: Any = None,
) -> dict[str, Any]:
    """Chunk-size stats, source overlap and gold-span preservation."""
    common, exact_ranges = calcola_metriche_chunking_comune(
        source_documents,
        chunks,
        target_chunk_size=target_chunk_size,
        expected_task_id=expected_task_id,
        alignment=alignment,
    )
    gold = calcola_metriche_chunking_gold(
        source_documents, chunks, alignment, exact_ranges
    )
    return {**common, "gold": gold}
