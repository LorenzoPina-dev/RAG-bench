"""Answer-generation and structured-output metrics."""
from __future__ import annotations

import json
import unicodedata
from collections import Counter
from typing import Any, Optional

from .common import _WORD, _words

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
