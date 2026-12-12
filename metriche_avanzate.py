"""Metriche avanzate per il benchmark RAG-Bench V2.

Le metriche dipendenti da gold label o da offset non ambigui restano None
quando i dati necessari mancano. I denominatori sono descritti nei docstring.
"""
from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections import Counter
from itertools import combinations
from statistics import mean, median, stdev
from typing import Any, Iterable, Mapping, Optional, Sequence

_WORD = re.compile(r"\w+", re.UNICODE)
_EPS = 1e-12


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    if not 0 <= p <= 100:
        raise ValueError("p deve essere tra 0 e 100")
    if len(values) == 1:
        return float(values[0])
    position = (len(values) - 1) * p / 100
    lo, hi = math.floor(position), math.ceil(position)
    if lo == hi:
        return float(values[lo])
    return float(values[lo] + (values[hi] - values[lo]) * (position - lo))


def descriptive_stats(values: Iterable[Any]) -> dict[str, Any]:
    """Statistiche descrittive; ignora null, NaN e infiniti."""
    clean = sorted(float(x) for x in values if _finite(x))
    if not clean:
        return {key: None for key in ("mean", "median", "std", "min", "max", "p25", "p50", "p75", "p90", "p95")} | {"n": 0}
    return {
        "n": len(clean), "mean": mean(clean), "median": median(clean),
        "std": stdev(clean) if len(clean) > 1 else 0.0,
        "min": clean[0], "max": clean[-1],
        "p25": _percentile(clean, 25), "p50": _percentile(clean, 50),
        "p75": _percentile(clean, 75), "p90": _percentile(clean, 90),
        "p95": _percentile(clean, 95),
    }


def _words(text: Any) -> list[str]:
    return _WORD.findall(str(text or "").casefold())


def _token_counter():
    try:
        from chunking import conta_token
        conta_token("probe")
        return conta_token, "tiktoken_cl100k_base"
    except Exception:
        return lambda text: len(_words(text)), "unicode_word_fallback"


def _text(node: Any) -> str:
    if isinstance(node, Mapping):
        return str(node.get("text") or node.get("content") or "")
    if hasattr(node, "get_content"):
        return str(node.get_content() or "")
    return str(getattr(node, "text", "") or getattr(node, "content", "") or "")


def _metadata(node: Any) -> dict[str, Any]:
    if isinstance(node, Mapping):
        return dict(node.get("metadata") or {})
    return dict(getattr(node, "metadata", {}) or {})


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
        if documents[doc_idx][start:end] != _text(chunk):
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
        if documents[doc_idx][start:end] != _text(chunk):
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


def calcola_metriche_chunking(
    source_documents: Sequence[str], chunks: Sequence[Any], *,
    target_chunk_size: Optional[int] = None,
    expected_task_id: str = "", alignment: Any = None,
) -> dict[str, Any]:
    """Chunk-size stats, source overlap and gold-span preservation.

    gold_span_coverage = unique gold tokens recoverable across all chunks /
    all gold tokens. gold_span_integrity = fraction of gold sentences whose
    entire span is recoverable across the union of chunks. In contrast,
    complete_gold_sentence_preservation requires a single chunk to contain
    the complete gold sentence.
    """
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
        "p25_chunk_length": _percentile(sorted(sizes), 25),
        "p75_chunk_length": _percentile(sorted(sizes), 75),
        "p90_chunk_length": _percentile(sorted(sizes), 90),
        "p95_chunk_length": _percentile(sorted(sizes), 95),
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
    duplicate_count = max(0, occurrences - len(source_ids))
    unique_covered = len(source_ids) if offsets_complete else None
    overlap = {
        "average_overlap_tokens": duplicate_count / n if offsets_complete else None,
        "token_duplication_rate": duplicate_count / occurrences if offsets_complete and occurrences else (0.0 if offsets_complete else None),
        "duplicate_source_token_occurrences": duplicate_count if offsets_complete else None,
        "chunk_source_token_occurrences": occurrences if offsets_complete else None,
        "unique_source_tokens_covered": unique_covered,
        "token_duplication_factor": (
            occurrences / unique_covered
            if offsets_complete and unique_covered
            else None
        ),
        "effective_corpus_size_tokens": (
            unique_covered if offsets_complete
            else (0 if not n and source_total else None)
        ),
        "overlap_ratio_of_chunk_tokens": (
            duplicate_count / occurrences
            if offsets_complete and occurrences
            else (0.0 if offsets_complete and not occurrences else None)
        ),
        "offset_aligned_chunk_count": aligned,
        "offset_aligned_chunk_fraction": aligned / n if n else None,
        "invalid_offset_rate": (1 - aligned / n) if n else None,
        "source_token_coverage": (
            len(source_ids) / source_total
            if offsets_complete and source_total
            else (0.0 if not n and source_total else None)
        ),
        "unique_token_coverage": (
            len(source_ids) / source_total
            if offsets_complete and source_total
            else (0.0 if not n and source_total else None)
        ),
        "missing_source_tokens": (
            max(0, source_total - len(source_ids)) if offsets_complete else None
        ),
        "total_source_tokens": source_total,
        "overlap_measurement_scope": "exact_source_character_offsets_only",
        "source_word_tokenizer": "unicode_word_regex",
    }

    exact_ranges = _exact_chunk_source_ranges(docs, chunks)
    provenance_valid, provenance_total = _provenance_integrity(chunks, len(docs))
    sentence_boundary_preservation = None
    sentence_split_rate = None
    paragraph_boundary_preservation = None
    sentence_boundary_evaluable = 0
    paragraph_boundary_evaluable = 0
    if alignment is not None:
        sentence_records = list(getattr(alignment, "sentence_records", []) or [])
        exact_sentence_records = [
            sentence for sentence in sentence_records
            if getattr(sentence, "source_start", None) is not None
            and getattr(sentence, "source_end", None) is not None
            and 0 <= int(sentence.source_start) < int(sentence.source_end)
            and int(sentence.doc_idx) < len(docs)
            and docs[int(sentence.doc_idx)][int(sentence.source_start):int(sentence.source_end)]
            == sentence.sentence_text
        ]
        sentence_boundary_evaluable = len(exact_sentence_records)
        if exact_sentence_records and exact_ranges:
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
        split_map = getattr(alignment, "sentence_to_chunks", {}) or {}
        if sentence_records:
            split = sum(
                len(split_map.get(sentence.sentence_id, []) or []) >= 2
                for sentence in sentence_records
            )
            sentence_split_rate = split / len(sentence_records)
    paragraph_spans = [
        (doc_idx, start, end)
        for doc_idx, document in enumerate(docs)
        for start, end in _paragraph_ranges(document)
    ]
    paragraph_boundary_evaluable = len(paragraph_spans)
    if paragraph_spans and exact_ranges:
        cut = sum(
            _crosses_boundary(exact_ranges, doc_idx, start, end)
            for doc_idx, start, end in paragraph_spans
        )
        paragraph_boundary_preservation = 1 - cut / len(paragraph_spans)
    integrity = {
        "source_coverage": overlap["source_token_coverage"],
        "missing_source_tokens": overlap["missing_source_tokens"],
        "sentence_boundary_preservation_rate": sentence_boundary_preservation,
        "sentence_split_rate": sentence_split_rate,
        "sentence_boundary_evaluable_sentences": sentence_boundary_evaluable,
        "paragraph_boundary_preservation_rate": paragraph_boundary_preservation,
        "paragraph_boundary_evaluable_paragraphs": paragraph_boundary_evaluable,
        "document_boundary_integrity_rate": (
            provenance_valid / provenance_total if provenance_total else None
        ),
        "invalid_offset_rate": overlap["invalid_offset_rate"],
        "chunk_provenance_integrity_rate": (
            provenance_valid / provenance_total if provenance_total else None
        ),
        "provenance_valid_chunks": provenance_valid,
        "provenance_total_chunks": provenance_total,
        "scope": "all_source_sentences_and_paragraphs_with_exact_offsets",
    }

    gold = {
        "evaluable": False, "reason": "ground_truth_alignment_not_available",
        "n_gold_sentences": 0, "gold_tokens": 0, "recovered_gold_tokens": None,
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
        "gold_duplicate_token_occurrences": None, "gold_duplicate_rate": None,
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
                        and docs[source_doc_idx][source_start:source_end] == sentence.sentence_text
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
            if boundary_offsets_complete else None
        )
        boundary_reason = (
            None if boundary_offsets_complete
            else (
                "one_or_more_gold_sentence_source_offsets_unavailable"
                if len(boundary_offset_sentence_ids) != len(valid_ids)
                else "one_or_more_chunk_source_offsets_unavailable"
            )
        )
        gold = {
            "evaluable": evaluable, "reason": reason, "n_gold_sentences": len(valid_ids),
            "gold_tokens": total_gold_tokens,
            "recovered_gold_tokens": recovered_total if evaluable else None,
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
            "gold_boundary_break_rate": boundary_break_rate,
            "gold_boundary_break_rate_single_chunk": (
                1 - complete_one / len(valid_ids)
                if evaluable and valid_ids else None
            ),
            "gold_boundary_cut_count": (
                len(boundary_cut_sentence_ids) if boundary_offsets_complete else None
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
            "gold_duplicate_rate": (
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

    return {
        "n_documents": len(docs), "n_chunks": n, "chunking_tokenizer": tokenizer,
        "dimensional": dimensional, "overlap_redundancy": overlap,
        "integrity": integrity, "gold": gold,
        "expected_task_id": expected_task_id or None,
    }


def _vector(value: Any) -> Optional[list[float]]:
    try:
        output = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    return output or None


def _cosine(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) != len(b):
        return None
    na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
    if na <= _EPS or nb <= _EPS:
        return None
    return sum(x*y for x, y in zip(a, b)) / (na * nb)


def calcola_metriche_embedding(
    vectors: Sequence[Any], *, n_input_texts: Optional[int] = None,
    nodes: Optional[Sequence[Any]] = None, alignment: Any = None,
) -> dict[str, Any]:
    """Vector validity and gold-overlap positive-versus-unlabeled cosine gap.

    The gap is mean cosine for chunk pairs sharing a mapped gold sentence
    minus mean cosine for pairs sharing none. The latter are unlabeled pairs,
    not human-verified negatives. This is a local diagnostic, not an intrinsic
    embedding benchmark or a human similarity correlation.
    """
    raw = list(vectors or [])
    if nodes is not None and len(nodes) != len(raw):
        raise ValueError(
            "nodes e vectors devono essere allineati uno-a-uno: "
            f"{len(nodes)} nodi vs {len(raw)} vettori."
        )
    expected_dim = None
    valid: list[list[float]] = []
    norms = []
    invalid = zero = dimension_mismatches = 0
    for value in raw:
        vector = _vector(value)
        if vector is None or any(not math.isfinite(x) for x in vector):
            invalid += 1
            continue
        if expected_dim is None:
            expected_dim = len(vector)
        if len(vector) != expected_dim:
            invalid += 1
            dimension_mismatches += 1
            continue
        norm = math.sqrt(sum(x*x for x in vector))
        norms.append(norm)
        zero += int(norm <= _EPS)
        valid.append(vector)
    n_inputs = max(0, int(n_input_texts if n_input_texts is not None else len(raw)))
    margin = pos_mean = neg_mean = None
    pos_n = neg_n = None
    total_pairs = pair_sample_count = valid_pair_count = None
    pair_sampling_seed = 42
    margin_reason = "ground_truth_alignment_not_available"
    alignment_valid = (
        alignment is not None
        and bool(getattr(alignment, "evaluable", False))
        and not bool(getattr(alignment, "ambiguous_gold_sentence_ids", []) or [])
        and bool(getattr(alignment, "gold_sentence_ids", []) or [])
    )
    if nodes is not None and alignment_valid:
        chunk_map = {x.chunk_id: x for x in (getattr(alignment, "chunks", []) or [])}
        gold_ids = set(getattr(alignment, "gold_sentence_ids", []) or [])
        aligned = []
        unmatched_chunk_ids = 0
        for node, value in zip(nodes, raw):
            vector = _vector(value)
            if vector is None or any(not math.isfinite(x) for x in vector) or len(vector) != expected_dim:
                continue
            chunk_id = str(_metadata(node).get("chunk_id") or "")
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                unmatched_chunk_ids += 1
                continue
            sentence_ids = {
                sid for sid, match in (chunk.sentence_matches or {}).items()
                if sid in gold_ids and match.get("status") != "none"
            }
            aligned.append((vector, sentence_ids))
        n = len(aligned)
        total_pairs = n * (n - 1) // 2
        pair_sample_count = min(total_pairs, 100_000)
        pair_sampling_seed = 42
        # Uniform deterministic sample of pair indices. This avoids the
        # quadratic-time walk through every pair when the vector set is large.
        pair_indices = (
            random.Random(pair_sampling_seed).sample(
                range(total_pairs), pair_sample_count
            )
            if pair_sample_count < total_pairs
            else list(range(total_pairs))
        )

        def pair_from_index(pair_index: int) -> tuple[int, int]:
            low, high = 0, n - 2
            while low < high:
                middle = (low + high + 1) // 2
                prefix = middle * (2 * n - middle - 1) // 2
                if prefix <= pair_index:
                    low = middle
                else:
                    high = middle - 1
            i = low
            prefix = i * (2 * n - i - 1) // 2
            return i, i + 1 + (pair_index - prefix)

        positive, negative = [], []
        valid_pair_count = 0
        for pair_index in pair_indices:
            i, j = pair_from_index(pair_index)
            score = _cosine(aligned[i][0], aligned[j][0])
            if score is None:
                continue
            valid_pair_count += 1
            (positive if aligned[i][1] & aligned[j][1] else negative).append(score)
        pos_n, neg_n = len(positive), len(negative)
        if positive and negative:
            pos_mean, neg_mean = mean(positive), mean(negative)
            margin, margin_reason = pos_mean - neg_mean, None
        elif not positive:
            margin_reason = "no_positive_gold_pairs"
        else:
            margin_reason = "no_negative_gold_pairs"
    elif alignment is not None:
        if bool(getattr(alignment, "ambiguous_gold_sentence_ids", []) or []):
            margin_reason = "ambiguous_gold_sentence_alignment"
        elif not bool(getattr(alignment, "evaluable", False)):
            margin_reason = getattr(alignment, "reason", None) or "gold_alignment_not_evaluable"
        else:
            margin_reason = "no_gold_sentence_labels"
    return {
        "n_input_texts": n_inputs, "n_vectors": len(raw), "n_valid_vectors": len(valid),
        "n_missing_vectors": max(0, n_inputs - len(raw)),
        "n_unusable_input_vectors": max(0, n_inputs - len(valid)),
        "n_extra_vectors": max(0, len(raw) - n_inputs),
        "n_invalid_vectors": invalid,
        "invalid_vector_rate": invalid / len(raw) if raw else None,
        "embedding_vector_provision_rate": min(len(raw), n_inputs) / n_inputs if n_inputs else None,
        "valid_embedding_coverage_rate": min(len(valid), n_inputs) / n_inputs if n_inputs else None,
        "dimension_mismatch_count": dimension_mismatches, "embedding_dimension": expected_dim,
        "n_zero_vectors": zero, "zero_vector_rate": zero / len(valid) if valid else None,
        "vector_norm_distribution": descriptive_stats(norms),
        "positive_non_gold_similarity_gap": margin,
        "mean_positive_similarity": pos_mean,
        "mean_non_gold_pair_similarity": neg_mean,
        "n_positive_pairs": pos_n,
        "n_non_gold_pairs": neg_n,
        "positive_non_gold_similarity_gap_reason": margin_reason,
        # Deprecated aliases retained for compatibility; the comparison
        # group contains unlabeled pairs, not verified negative examples.
        "positive_negative_margin": margin,
        "mean_negative_similarity": neg_mean,
        "n_negative_pairs": neg_n,
        "n_vectors_without_chunk_alignment": unmatched_chunk_ids if alignment_valid and nodes is not None else None,
        "positive_negative_margin_reason": margin_reason,
        "n_total_candidate_pairs": total_pairs,
        "n_sampled_candidate_pairs": pair_sample_count,
        "n_valid_cosine_pairs": valid_pair_count,
        "pair_sampling_fraction": (
            pair_sample_count / total_pairs if pair_sample_count is not None and total_pairs else None
        ),
        "pair_sampling_seed": pair_sampling_seed if alignment_valid and nodes is not None else None,
        "pair_sampling_strategy": "uniform_without_replacement" if alignment_valid and nodes is not None else None,
        "similarity_scope": "positive_gold_overlap_vs_unlabeled_non_gold_pairs",
        "similarity_interpretation": (
            "Pairs sharing a mapped gold sentence are positive; pairs sharing none "
            "are unlabeled comparisons, not verified negatives."
        ),
    }


def calcola_metriche_query_processing(
    original_query: str, transformed_query: str,
    subquestions: Optional[Sequence[str]],
    subquery_result_ids: Optional[Sequence[Sequence[str]]],
) -> dict[str, Any]:
    """Expansion ratio uses normalized word-token counts; subquery duplicates
    count repeated unique chunk IDs across distinct subquery result lists.
    """
    original, transformed = _words(original_query), _words(transformed_query)
    questions = [str(q).strip() for q in (subquestions or []) if str(q).strip()]
    normalized_questions = [" ".join(_words(q)) for q in questions]
    unique_questions = list(dict.fromkeys(normalized_questions))
    duplicate_queries = len(normalized_questions) - len(unique_questions)
    result_lists = [
        list(dict.fromkeys(str(x) for x in ids if x not in (None, "")))
        for ids in (subquery_result_ids or [])
    ]
    occurrences = sum(len(x) for x in result_lists)
    unique_ids = set(x for ids in result_lists for x in ids)
    duplicates = max(0, occurrences - len(unique_ids))
    subquery_tokens = sum(len(_words(q)) for q in questions)

    pairwise_jaccard = []
    pairwise_overlap = []
    for left_index, right_index in combinations(range(len(result_lists)), 2):
        left, right = set(result_lists[left_index]), set(result_lists[right_index])
        union = left | right
        intersection = left & right
        pairwise_jaccard.append(len(intersection) / len(union) if union else 0.0)
        pairwise_overlap.append(len(intersection) / min(len(left), len(right)) if min(len(left), len(right)) else 0.0)

    seen_before: set[str] = set()
    subquery_details = []
    for index, ids in enumerate(result_lists):
        current = set(ids)
        marginal = current - seen_before
        subquery_details.append({
            "subquery_index": index,
            "result_count": len(ids),
            "marginal_unique_result_count": len(marginal),
            "marginal_unique_contribution_rate": len(marginal) / len(ids) if ids else None,
            "overlap_with_previous_subqueries": len(current & seen_before),
        })
        seen_before.update(current)

    return {
        "original_query_tokens": len(original), "transformed_query_tokens": len(transformed),
        "query_token_delta": len(transformed) - len(original),
        "query_expansion_ratio": len(transformed) / len(original) if original else None,
        "number_generated_subqueries": len(unique_questions),
        "number_generated_subqueries_raw": len(questions),
        "duplicate_subquery_count": duplicate_queries,
        "duplicate_subquery_rate": duplicate_queries / len(questions) if questions else None,
        "subquery_token_count_total": subquery_tokens,
        "subquery_expansion_ratio": subquery_tokens / len(original) if original else None,
        "subquery_result_occurrences": occurrences, "subquery_unique_result_count": len(unique_ids),
        "duplicate_results_across_subqueries": duplicates,
        "duplicate_result_rate_across_subqueries": duplicates / occurrences if occurrences else None,
        "subquery_result_overlap_rate": duplicates / occurrences if occurrences else None,
        "pairwise_subquery_result_jaccard_mean": mean(pairwise_jaccard) if pairwise_jaccard else None,
        "pairwise_subquery_result_overlap_mean": mean(pairwise_overlap) if pairwise_overlap else None,
        "subquery_details": subquery_details,
        "query_transform_changed": str(original_query or "").strip() != str(transformed_query or "").strip(),
    }


def _kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        return None
    concordant = discordant = ties_x = ties_y = 0
    for i, j in combinations(range(len(x)), 2):
        a, b = x[i] - x[j], y[i] - y[j]
        if a == 0 and b == 0:
            continue
        if a == 0:
            ties_x += 1
        elif b == 0:
            ties_y += 1
        elif a * b > 0:
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else None


def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 2:
        return None
    def ranks(values):
        order = sorted((value, i) for i, value in enumerate(values))
        output = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and order[end][0] == order[start][0]:
                end += 1
            rank = ((start + 1) + end) / 2
            for _, index in order[start:end]:
                output[index] = rank
            start = end
        return output
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    dx, dy = [v - mx for v in rx], [v - my for v in ry]
    denominator = math.sqrt(sum(v*v for v in dx) * sum(v*v for v in dy))
    return sum(a*b for a, b in zip(dx, dy)) / denominator if denominator else None


def calcola_metriche_reranking(
    candidate_ids: Optional[Sequence[str]], selected_ids: Optional[Sequence[str]], *, k: int,
) -> dict[str, Any]:
    """Compare initial and reranked order without inventing dropped-item ranks.

    Rank correlations and rank displacement use only candidates retained in
    both initial and reranked lists. Top-k set overlap and retention measure
    candidate selection separately.
    """
    if k < 1:
        raise ValueError("K deve essere >= 1")
    candidates = list(dict.fromkeys(str(x) for x in (candidate_ids or []) if x not in (None, "")))
    selected_raw = [str(x) for x in (selected_ids or []) if x not in (None, "")]
    selected = list(dict.fromkeys(selected_raw))
    pool = set(candidates)
    outside = [x for x in selected if x not in pool]
    valid = [x for x in selected if x in pool]
    n = len(candidates)
    result = {
        "candidate_pool_size": n, "final_retrieved_count": len(valid),
        "selected_unique_count": len(selected), "duplicate_selected_count": len(selected_raw) - len(selected),
        "selected_outside_candidate_pool_count": len(outside),
        "reranker_pool_integrity": not outside,
        "retained_candidate_fraction": len(valid) / n if n else None, "top_k": k,
        "top_k_jaccard": None,
        "top_k_overlap_count": None,
        "top_k_retention_precision": None,
        "top_k_retention_recall": None,
        "kendall_tau_b_retained_candidates": None,
        "spearman_rank_correlation_retained_candidates": None,
        "n_common_candidates": len(valid),
        "rank_correlation_scope": "intersection_of_initial_and_reranked_candidate_sets",
        "mean_absolute_rank_displacement_retained": None, "reranking_reason": None,
    }
    if not n:
        result["reranking_reason"] = "empty_candidate_pool"
        return result
    if outside:
        result["reranking_reason"] = "selected_chunk_outside_candidate_pool"
        return result
    base_top, new_top = set(candidates[:k]), set(valid[:k])
    union = base_top | new_top
    result["top_k_jaccard"] = len(base_top & new_top) / len(union) if union else 1.0
    # Keep absolute positions in the original candidate pool. Compressing
    # ranks after removing candidates hides real movement (e.g. original rank
    # 20 becoming reranked rank 1 would incorrectly look like rank 1 -> 1).
    retained_initial_rank = {x: i + 1 for i, x in enumerate(candidates)}
    retained_reranked_rank = {x: i + 1 for i, x in enumerate(valid)}
    retained_initial_ranks = [retained_initial_rank[x] for x in valid]
    retained_reranked_ranks = [retained_reranked_rank[x] for x in valid]
    result["top_k_overlap_count"] = len(base_top & new_top)
    result["top_k_retention_precision"] = (
        len(base_top & new_top) / len(new_top) if new_top else None
    )
    result["top_k_retention_recall"] = (
        len(base_top & new_top) / len(base_top) if base_top else None
    )
    result["kendall_tau_b_retained_candidates"] = _kendall_tau_b(
        retained_initial_ranks, retained_reranked_ranks
    )
    result["spearman_rank_correlation_retained_candidates"] = _spearman(
        retained_initial_ranks, retained_reranked_ranks
    )
    result["mean_absolute_rank_displacement_retained"] = (
        mean(abs(retained_initial_rank[x] - retained_reranked_rank[x]) for x in valid)
        if valid else None
    )
    return result


def _normalize_answer(text: Any) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return " ".join(_WORD.findall(text))


def calcola_metriche_generazione(
    answer: str, verified_reference: Optional[str], *,
    structured_output: bool = False, generation_enabled: bool = True,
) -> dict[str, Any]:
    """Exact match and multiset token P/R/F1 against verified reference only.

    When generation is disabled (e.g. retrieval-only runs), quality metrics are
    not applicable. An empty answer is not treated as a failed generation.
    """
    answer_text, reference = str(answer or ""), str(verified_reference or "")
    pred, gold = _words(answer_text), _words(reference)
    reference_available = bool(reference.strip())
    has_reference = reference_available and bool(gold)
    reference_reason = (
        None if has_reference
        else (
            "verified_reference_answer_unavailable"
            if not reference_available
            else "verified_reference_has_no_word_tokens"
        )
    )
    result = {
        "generation_executed": bool(generation_enabled),
        "reference_available": reference_available,
        "reference_has_word_tokens": bool(gold) if reference_available else None,
        "answer_empty": not bool(answer_text.strip()) if generation_enabled else None,
        "answer_token_count": len(pred) if generation_enabled else None,
        "reference_token_count": len(gold) if has_reference else None,
        "answer_reference_length_ratio": len(pred) / len(gold) if generation_enabled and has_reference and gold else None,
        "exact_match": None, "token_precision": None, "token_recall": None, "token_f1": None,
        "token_jaccard": None,
        "generation_metrics_reason": (
            "generation_disabled" if not generation_enabled else reference_reason
        ),
        "structured_output_expected": bool(structured_output),
        "structured_output_valid_json": None,
    }
    if not generation_enabled:
        return result
    if has_reference:
        overlap = sum((Counter(pred) & Counter(gold)).values())
        precision = overlap / len(pred) if pred else 0.0
        recall = overlap / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        union = sum((Counter(pred) | Counter(gold)).values())
        result.update({
            "exact_match": float(_normalize_answer(answer_text) == _normalize_answer(reference)),
            "token_precision": precision, "token_recall": recall, "token_f1": f1,
            "token_jaccard": overlap / union if union else 1.0,
        })
    if structured_output:
        try:
            json.loads(answer_text)
            result["structured_output_valid_json"] = True
        except (TypeError, ValueError):
            result["structured_output_valid_json"] = False
    return result
