"""Evidence coverage and source-offset diagnostics."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional

from ragbench.retrieval import RetrievedChunk


def diagnostiche_evidenza(
    alignment: Any,
    retrieved: List[RetrievedChunk],
    source_documents: Optional[List[str]] = None,
    requested_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate retrieved evidence with interval unions and original-source offsets.

    Evidence recall is based on gold sentence token intervals. Gold-token
    precision/recall at source level are only emitted when all gold spans have
    unambiguous exact source offsets. Missing offsets are never guessed.
    """
    retrieved_by_id = {}
    for item in retrieved:
        retrieved_by_id.setdefault(item.chunk_id, item)
    retrieved = list(retrieved_by_id.values())
    by_id = {chunk.chunk_id: chunk for chunk in alignment.chunks}
    gold_ids = list(dict.fromkeys(alignment.gold_sentence_ids))

    def merge(intervals):
        out: List[tuple[int, int]] = []
        for start, end in sorted(
            (int(a), int(b)) for a, b in intervals if int(b) > int(a)
        ):
            if out and start <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        return out

    def covered(intervals) -> int:
        return sum(end - start for start, end in merge(intervals))

    total_chunks = len(alignment.chunks)
    unique_retrieved_ids = list(dict.fromkeys(chunk.chunk_id for chunk in retrieved))
    chunk_coverage = (
        len(unique_retrieved_ids) / total_chunks if total_chunks else None
    )

    source_documents = (
        [str(value or "") for value in source_documents]
        if source_documents is not None else None
    )
    source_token_total = source_token_covered = offset_known = 0
    intervals_by_document: Dict[int, List[tuple[int, int]]] = {}
    token_spans_by_document: Dict[int, List[tuple[int, int]]] = {}
    retrieved_source_token_ids: set[tuple[int, int]] = set()
    source_token_occurrences: Dict[tuple[int, int], int] = {}
    if source_documents is not None:
        for doc_idx, text in enumerate(source_documents):
            token_spans_by_document[doc_idx] = [
                (match.start(), match.end())
                for match in re.finditer(r"\w+", text, re.UNICODE)
            ]
            source_token_total += len(token_spans_by_document[doc_idx])

        for result in retrieved:
            metadata = result.metadata or {}
            start_offset, end_offset, doc_idx = (
                metadata.get("start_offset"), metadata.get("end_offset"),
                metadata.get("doc_idx"),
            )
            if start_offset is None or end_offset is None or doc_idx is None:
                continue
            try:
                start_offset, end_offset, doc_idx = (
                    int(start_offset), int(end_offset), int(doc_idx)
                )
            except (TypeError, ValueError):
                continue
            if (
                doc_idx < 0 or doc_idx >= len(source_documents)
                or start_offset < 0 or end_offset <= start_offset
                or end_offset > len(source_documents[doc_idx])
                or source_documents[doc_idx][start_offset:end_offset] != result.text
            ):
                continue
            offset_known += 1
            intervals_by_document.setdefault(doc_idx, []).append(
                (start_offset, end_offset)
            )
            for token_index, (token_start, token_end) in enumerate(
                token_spans_by_document[doc_idx]
            ):
                if token_start < end_offset and token_end > start_offset:
                    key = (doc_idx, token_index)
                    retrieved_source_token_ids.add(key)
                    source_token_occurrences[key] = source_token_occurrences.get(key, 0) + 1

        source_token_covered = len(retrieved_source_token_ids)

    offset_fraction = offset_known / len(retrieved) if retrieved else None
    retrieved_offsets_complete = offset_known == len(retrieved)
    corpus_token_coverage = (
        source_token_covered / source_token_total
        if source_documents is not None and source_token_total and retrieved_offsets_complete
        else (
            0.0
            if source_documents is not None and source_token_total and not retrieved
            else None
        )
    )
    retrieved_token_count = 0
    try:
        from ragbench.chunking import conta_token
        retrieved_token_count = sum(conta_token(chunk.text) for chunk in retrieved)
        retrieved_tokenizer = "tiktoken_cl100k_base"
    except Exception:
        retrieved_token_count = sum(
            len(re.findall(r"\w+", chunk.text, re.UNICODE)) for chunk in retrieved
        )
        retrieved_tokenizer = "unicode_word_fallback"
    duplicate_source_tokens = max(
        0, sum(source_token_occurrences.values()) - len(retrieved_source_token_ids)
    )
    source_token_duplicate_rate = (
        duplicate_source_tokens / sum(source_token_occurrences.values())
        if retrieved_offsets_complete and source_token_occurrences else (
            0.0 if retrieved_offsets_complete and not retrieved else None
        )
    )

    # Gold lexical tokens are mapped to exact source spans. A partially mapped
    # gold collection is reported, but precision/recall remain null because
    # the denominator would otherwise silently omit unaligned gold evidence.
    sentence_by_id = {}
    for sentence in alignment.sentence_records:
        sentence_by_id.setdefault(sentence.sentence_id, sentence)
    gold_source_token_ids: set[tuple[int, int]] = set()
    mapped_gold_sentence_ids = set()
    if source_documents is not None:
        for sentence_id in gold_ids:
            sentence = sentence_by_id.get(sentence_id)
            if sentence is None:
                continue
            doc_idx = int(sentence.doc_idx)
            start = getattr(sentence, "source_start", None)
            end = getattr(sentence, "source_end", None)
            if (
                start is None or end is None or doc_idx < 0
                or doc_idx >= len(source_documents)
            ):
                continue
            start, end = int(start), int(end)
            if (
                start < 0 or end <= start or end > len(source_documents[doc_idx])
                or source_documents[doc_idx][start:end] != sentence.sentence_text
            ):
                continue
            mapped_gold_sentence_ids.add(sentence_id)
            for token_index, (token_start, token_end) in enumerate(
                token_spans_by_document[doc_idx]
            ):
                if token_start < end and token_end > start:
                    gold_source_token_ids.add((doc_idx, token_index))

    gold_offsets_complete = bool(gold_ids) and len(mapped_gold_sentence_ids) == len(gold_ids)
    retrieved_gold_source_tokens = (
        retrieved_source_token_ids & gold_source_token_ids
    )
    # Precision/recall need complete offsets for every retrieved chunk too;
    # otherwise unaligned retrieved text would disappear from the denominator.
    gold_token_precision = (
        len(retrieved_gold_source_tokens) / len(retrieved_source_token_ids)
        if gold_offsets_complete and retrieved_offsets_complete and retrieved_source_token_ids
        else (
            0.0 if gold_offsets_complete and retrieved_offsets_complete and not retrieved
            else None
        )
    )
    gold_token_recall = (
        len(retrieved_gold_source_tokens) / len(gold_source_token_ids)
        if gold_offsets_complete and retrieved_offsets_complete and gold_source_token_ids
        else None
    )

    def evaluate_evidence(*, inclusive: bool) -> Dict[str, Any]:
        per_evidence = []
        raw_contributions = 0
        total_unique_gold_tokens = 0
        first_ranks = []
        complete_ranks = []
        chunks_to_complete_values = []

        for sentence_id in gold_ids:
            sentence = sentence_by_id.get(sentence_id)
            total_tokens = (
                len(re.findall(r"\w+", sentence.sentence_text, re.UNICODE))
                if sentence else 0
            )
            cumulative = []
            n_contributing = 0
            first_rank = complete_rank = chunks_to_complete = None

            for rank, result in enumerate(retrieved, 1):
                chunk = by_id.get(result.chunk_id)
                match = (chunk.sentence_matches.get(sentence_id) or {}) if chunk else {}
                if not inclusive and match.get("status") != "full":
                    continue
                intervals = [
                    (max(0, int(a)), min(total_tokens, int(b)))
                    for a, b in (match.get("matched_intervals") or [])
                    if total_tokens and int(b) > int(a)
                ]
                if not intervals:
                    continue
                n_contributing += 1
                if first_rank is None:
                    first_rank = rank
                # Count the union inside each chunk first. Overlapping
                # matcher intervals within one chunk must not inflate the
                # number of independently retrieved evidence tokens.
                raw_contributions += covered(intervals)
                cumulative.extend(intervals)
                if (
                    total_tokens
                    and complete_rank is None
                    and covered(cumulative) >= total_tokens
                ):
                    complete_rank = rank
                    chunks_to_complete = n_contributing

            unique_tokens = min(covered(cumulative), total_tokens) if total_tokens else 0
            total_unique_gold_tokens += unique_tokens
            coverage = unique_tokens / total_tokens if total_tokens else None
            if first_rank is not None:
                first_ranks.append(first_rank)
            if complete_rank is not None:
                complete_ranks.append(complete_rank)
                chunks_to_complete_values.append(chunks_to_complete)

            per_evidence.append({
                "sentence_id": sentence_id,
                "gold_tokens": total_tokens,
                "retrieved_gold_tokens": unique_tokens,
                "coverage": coverage,
                "complete": bool(total_tokens and unique_tokens >= total_tokens),
                "n_contributing_chunks": n_contributing,
                "first_contributing_rank": first_rank,
                "complete_at_rank": complete_rank,
                "chunks_to_complete": chunks_to_complete,
                "matched_token_intervals": merge(cumulative),
            })

        valid = [item for item in per_evidence if item["coverage"] is not None]
        gold_tokens = sum(item["gold_tokens"] for item in valid)
        complete_count = sum(bool(item["complete"]) for item in valid)
        recovered_count = sum(item["retrieved_gold_tokens"] > 0 for item in valid)
        unique_contributors = sum(
            item["n_contributing_chunks"]
            for item in valid if item["retrieved_gold_tokens"] > 0
        )
        duplicate_tokens = max(0, raw_contributions - total_unique_gold_tokens)

        # Gold-token gain nDCG: per-chunk unique gold-token coverage is the
        # graded gain; the ideal ranking sorts all task chunks by that gain.
        # Overlap duplicates across different chunks are deliberately not
        # removed from DCG (their redundancy is measured separately).
        gain_by_chunk = {}
        for chunk in alignment.chunks:
            # matched_intervals are sentence-local token coordinates. They
            # must be unioned within each sentence, then summed across
            # sentences; merging different sentences would collapse offsets
            # that happen to start at zero.
            chunk_gain = 0
            for sentence_id in gold_ids:
                match = (chunk.sentence_matches.get(sentence_id) or {})
                if not inclusive and match.get("status") != "full":
                    continue
                sentence = sentence_by_id.get(sentence_id)
                n_tokens = (
                    len(re.findall(r"\w+", sentence.sentence_text, re.UNICODE))
                    if sentence else 0
                )
                gain_intervals = [
                    (max(0, int(a)), min(n_tokens, int(b)))
                    for a, b in (match.get("matched_intervals") or [])
                    if n_tokens and int(b) > int(a)
                ]
                chunk_gain += min(covered(gain_intervals), n_tokens)
            gain_by_chunk[chunk.chunk_id] = chunk_gain
        gains = [gain_by_chunk.get(item.chunk_id, 0) for item in retrieved]
        dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
        ideal_gains = sorted(gain_by_chunk.values(), reverse=True)[:len(retrieved)]
        idcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(ideal_gains, 1)
        )

        return {
            "evidence_coverage_at_k": (
                total_unique_gold_tokens / gold_tokens if gold_tokens else None
            ),
            "evidence_complete_recall_at_k": (
                complete_count / len(valid) if valid else None
            ),
            "gold_sentence_recovery_rate_at_k": (
                recovered_count / len(valid) if valid else None
            ),
            "evidence_mrr": (
                sum(
                    1.0 / item["first_contributing_rank"]
                    for item in valid if item["first_contributing_rank"] is not None
                ) / len(valid) if valid else None
            ),
            "first_relevant_evidence_rank": (
                min(first_ranks) if first_ranks else None
            ),
            "first_complete_evidence_rank": (
                min(complete_ranks) if complete_ranks else None
            ),
            "evidence_fragmentation_mean_chunks": (
                unique_contributors / recovered_count if recovered_count else None
            ),
            "evidence_fragmentation_mean_chunks_to_complete": (
                sum(chunks_to_complete_values) / len(chunks_to_complete_values)
                if chunks_to_complete_values else None
            ),
            "duplicate_evidence_rate": (
                duplicate_tokens / raw_contributions if raw_contributions else 0.0
            ),
            "unique_gold_sentences_at_k": recovered_count,
            "n_gold_evidences": len(valid),
            "gold_evidence_details": per_evidence,
            "gold_token_gain_dcg": dcg if valid else None,
            "gold_token_gain_ndcg": dcg / idcg if idcg else None,
            "matching_policy": "full_only" if not inclusive else "full_and_partial",
        }

    ambiguous = list(getattr(alignment, "ambiguous_gold_sentence_ids", []) or [])
    if not alignment.evaluable or ambiguous or not gold_ids:
        reason = (
            "ambiguous_duplicate_gold_sentence_ids" if ambiguous
            else getattr(alignment, "reason", None) or "no_evaluable_gold_alignment"
        )
        empty = {
            "evaluable": False,
            "reason": reason,
            "evidence_coverage_at_k": None,
            "evidence_complete_recall_at_k": None,
            "gold_sentence_recovery_rate_at_k": None,
            "evidence_mrr": None,
            "first_relevant_evidence_rank": None,
            "first_complete_evidence_rank": None,
            "evidence_fragmentation_mean_chunks": None,
            "evidence_fragmentation_mean_chunks_to_complete": None,
            "duplicate_evidence_rate": None,
            "unique_gold_sentences_at_k": None,
            "n_gold_evidences": 0,
            "gold_evidence_details": [],
            "gold_token_gain_dcg": None,
            "gold_token_gain_ndcg": None,
        }
        return {
            **empty,
            "gold_evidence_strict": dict(empty),
            "gold_evidence_inclusive": dict(empty),
            "chunk_coverage_at_k": chunk_coverage,
            "requested_k": requested_k,
            "retrieved_chunk_count": len(unique_retrieved_ids),
            "source_chunk_count": total_chunks,
            "token_coverage_at_k": corpus_token_coverage,
            "source_tokens_total": source_token_total,
            "source_tokens_covered": source_token_covered,
            "retrieved_unique_source_token_count": len(retrieved_source_token_ids),
            "retrieved_source_token_duplicate_rate": source_token_duplicate_rate,
            "retrieved_token_count": retrieved_token_count,
            "retrieved_tokenizer": retrieved_tokenizer,
            "gold_token_precision_at_k": None,
            "gold_token_recall_at_k": None,
            "gold_source_offsets_coverage": (
                len(mapped_gold_sentence_ids) / len(gold_ids) if gold_ids else None
            ),
            "gold_token_source_alignment_reason": reason,
            "offset_aligned_chunk_fraction": offset_fraction,
        }

    inclusive = evaluate_evidence(inclusive=True)
    strict = evaluate_evidence(inclusive=False)
    return {
        **inclusive,
        "gold_evidence_strict": {"evaluable": bool(strict["n_gold_evidences"]), **strict},
        "gold_evidence_inclusive": {"evaluable": bool(inclusive["n_gold_evidences"]), **inclusive},
        "chunk_coverage_at_k": chunk_coverage,
        "requested_k": requested_k,
        "retrieved_chunk_count": len(unique_retrieved_ids),
        "source_chunk_count": total_chunks,
        "token_coverage_at_k": corpus_token_coverage,
        "source_tokens_total": source_token_total,
        "source_tokens_covered": source_token_covered,
        "retrieved_unique_source_token_count": len(retrieved_source_token_ids),
        "retrieved_source_token_duplicate_rate": source_token_duplicate_rate,
        "retrieved_token_count": retrieved_token_count,
        "retrieved_tokenizer": retrieved_tokenizer,
        "gold_token_precision_at_k": gold_token_precision,
        "gold_token_recall_at_k": gold_token_recall,
        "gold_source_offsets_coverage": (
            len(mapped_gold_sentence_ids) / len(gold_ids) if gold_ids else None
        ),
        "gold_token_source_alignment_reason": (
            None if gold_offsets_complete else "one_or_more_gold_sentence_source_offsets_unavailable"
        ),
        "offset_aligned_chunk_fraction": offset_fraction,
        "token_coverage_note": (
            "Source token coverage uses Unicode word-token spans on original documents; "
            "only exact source character offsets contribute. Gold token precision/recall "
            "are null unless every gold sentence has an exact source span."
        ),
    }
