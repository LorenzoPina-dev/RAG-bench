"""Token counting and sentence-boundary utilities shared by chunkers."""

from __future__ import annotations

import re
from typing import Any

from llama_index.core.utils import get_tokenizer as _get_tokenizer

_TOKENIZER: Any = None
_ABBREVIATIONS = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|No|Fig|Figs|Eq|Eqs|Ref|Refs|"
    r"al|Inc|Ltd|Co|Corp|Dept|Univ|approx|Est|Vol|Vols|pp|Ed|Eds|"
    r"U\.S|U\.K|E\.U|e\.g|i\.e)\.(?=\s)",
    re.IGNORECASE,
)
_PARAGRAPH = re.compile(r"\n\s*\n+")
_SENTENCE_BOUNDARY = re.compile(r"""(?<=[.!?])["')\]]?\s+""")
_PROTECTED_PERIOD = "\u0001"


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = _get_tokenizer()
    return _TOKENIZER


def count_tokens(text: str) -> int:
    return len(get_tokenizer()(text)) if text else 0


def split_sentences(text: str) -> list[str]:
    """Split paragraphs into sentences, preserving sentence boundaries."""
    if not text:
        return []
    normalized = (
        str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    )
    sentences = []
    for paragraph in _PARAGRAPH.split(normalized):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        protected = _ABBREVIATIONS.sub(
            lambda match: match.group(0)[:-1] + _PROTECTED_PERIOD, paragraph
        )
        for sentence in _SENTENCE_BOUNDARY.split(protected):
            sentence = sentence.replace(_PROTECTED_PERIOD, ".").strip()
            if sentence:
                sentences.append(sentence + " ")
    return sentences


conta_token = count_tokens
split_frasi = split_sentences
