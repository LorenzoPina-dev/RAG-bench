"""Whitespace-normalized mapping between chunk text and source offsets.

Chunkers may reconstruct text (sentence joining, overlap junctions) in a form
that differs from the original document only by whitespace.  Raw character
comparison would therefore reject valid chunks, while replacing the chunk text
with the source slice would make the offset check tautological.  The helpers
here map normalized text back to exact source characters and let metrics verify
the mapping without rewriting the chunk.
"""

from __future__ import annotations

from typing import Optional


def collapse_ws(text: str) -> str:
    """Collapse every whitespace run to one space and strip the ends."""

    return " ".join(str(text or "").split())


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and map every output character to its source index."""

    source = str(text or "")
    out: list[str] = []
    index_map: list[int] = []
    i = 0
    length = len(source)
    while i < length:
        char = source[i]
        if char.isspace():
            j = i
            while j < length and source[j].isspace():
                j += 1
            out.append(" ")
            index_map.append(i)
            i = j
        else:
            out.append(char)
            index_map.append(i)
            i += 1
    return "".join(out), index_map


def locate_span(
    norm_source: str,
    norm_chunk: str,
    cursor: int = 0,
) -> tuple[Optional[int], Optional[int], str]:
    """Locate ``norm_chunk`` in ``norm_source`` without ever moving backwards.

    Returns ``(start, end, mode)`` in normalized coordinates.  ``contiguous``
    is an exact normalized substring match; ``anchored`` reconstructs a span
    from a head/tail anchor when the chunk lost a character at a junction.
    Both fallbacks are restricted to positions at or after ``cursor`` so a
    later chunk can never be mapped before an earlier one.
    """

    if not norm_chunk:
        return None, None, "empty"
    start_cursor = max(0, int(cursor))
    position = norm_source.find(norm_chunk, start_cursor)
    if position >= 0:
        return position, position + len(norm_chunk), "contiguous"

    anchor = min(40, max(8, len(norm_chunk) // 2))
    head_pos: Optional[int] = None
    head_len = 0
    for length in range(min(anchor * 2, len(norm_chunk)), 7, -1):
        candidate = norm_chunk[:length]
        position = norm_source.find(candidate, start_cursor)
        if position >= 0:
            head_pos, head_len = position, length
            break
    if head_pos is None:
        return None, None, "not_found"

    tail_pos: Optional[int] = None
    tail_len = 0
    for length in range(min(anchor * 2, len(norm_chunk)), 7, -1):
        candidate = norm_chunk[-length:]
        position = norm_source.find(candidate, head_pos + head_len)
        if position >= 0:
            tail_pos, tail_len = position, length
            break
    if tail_pos is None:
        return None, None, "not_found"
    return head_pos, tail_pos + tail_len, "anchored"


def source_offsets(
    index_map: list[int],
    start: Optional[int],
    end: Optional[int],
) -> tuple[Optional[int], Optional[int]]:
    """Convert normalized coordinates to source character offsets."""

    if start is None or end is None or end <= start or not index_map:
        return None, None
    if start < 0 or end > len(index_map):
        return None, None
    return index_map[start], index_map[end - 1] + 1


def span_matches_source(source_slice: str, chunk_text: str) -> bool:
    """True when a source slice and a chunk differ only by whitespace."""

    return collapse_ws(source_slice) == collapse_ws(chunk_text)
