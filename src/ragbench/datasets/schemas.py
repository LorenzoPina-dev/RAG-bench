"""Normalized RAGBench sample schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class DatasetSample:
    sample_id: str
    question: str
    documents: list[str]
    original_generated_response: str
    relevant_sentence_ids: list[str]
    utilized_sentence_ids: list[str]
    verified_reference_answer: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    original_data: dict[str, Any] = field(default_factory=dict)
    task_id: str = ""
    contract_id: Optional[str] = None
    question_template_id: Optional[str] = None
    gold_variants: list[dict[str, Any]] = field(default_factory=list)

    @property
    def response(self) -> str:
        """Compatibility alias for the original generated response."""
        return self.original_generated_response

    @property
    def reference_answer(self) -> Optional[str]:
        """Return the independently verified answer, if available."""
        return self.verified_reference_answer
