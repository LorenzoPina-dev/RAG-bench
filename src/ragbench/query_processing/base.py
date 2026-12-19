"""Shared LlamaIndex and response-parsing helpers for query transforms."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any


def completion_text(response: Any) -> str:
    """Extract user-facing completion text across LlamaIndex/Ollama response shapes.

    Do not use reasoning/thinking fields as query content. Some reasoning models
    expose those separately from the actual answer; only answer/content fields
    are valid transformation output.
    """
    if isinstance(response, str):
        return response.strip()

    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        answer_text = re.sub(
            r"<think>.*?</think>", "", text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if re.search(r"<think>", answer_text, flags=re.IGNORECASE):
            answer_text = re.split(
                r"<think>", answer_text, maxsplit=1, flags=re.IGNORECASE
            )[0]
        if answer_text.strip():
            return answer_text.strip()

    raw = getattr(response, "raw", None)
    candidates: list[Any] = []
    if isinstance(raw, Mapping):
        candidates.extend((raw.get("response"), raw.get("content")))
        message = raw.get("message")
        if isinstance(message, Mapping):
            candidates.append(message.get("content"))
    else:
        raw_response = getattr(response, "response", None)
        candidates.append(raw_response)

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    raw_keys = sorted(str(key) for key in raw) if isinstance(raw, Mapping) else []
    raise ValueError(
        "LLM completion contained no answer text "
        f"(response_type={type(response).__name__}, raw_keys={raw_keys})."
    )


def response_lines(response: Any) -> list[str]:
    """Parse non-empty generated items from text or an LLM completion object.

    Supports plain lines, numbered/bulleted lists, fenced output, common
    response labels and JSON arrays. It deliberately does not treat a model's
    hidden reasoning/thinking field as answer text.
    """
    text = completion_text(response)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"</?(?:answer|output)>", "", text, flags=re.IGNORECASE)
    text = text.strip()

    if text.startswith("["):
        try:
            payload = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            payload = None
        if isinstance(payload, list) and all(isinstance(item, str) for item in payload):
            return [item.strip() for item in payload if item.strip()]

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(chr(96) * 3):
            continue
        line = re.sub(r"^(?:[-*•]\s+|\d{1,3}[.)]\s*)", "", line).strip()
        line = re.sub(
            r"^(?:rewritten query|rewrite|expanded query|search query|query|"
            r"hypothetical document|hypothetical passage|passage|sub-questions?|"
            r"subquestions?|expanded queries|rewrites|query rewrites|hypothetical passages)\s*:\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        line = line.strip(chr(96)).strip()
        if len(line) >= 2 and line[0] == line[-1] and line[0] in {"'", '"'}:
            line = line[1:-1].strip()
        if not line:
            continue
        if re.match(
            r"^(?:here are|sure[,!:]|certainly[,!:]|rewrites:?$|"
            r"expanded queries:?$|hypothetical passages:?)",
            line,
            flags=re.IGNORECASE,
        ):
            continue
        lines.append(line)
    return lines


def require_response_items(
    response: Any,
    *,
    expected_count: int,
    output_name: str,
) -> list[str]:
    """Require the configured number of distinct, non-empty generated items."""
    if expected_count < 1:
        raise ValueError("expected_count must be positive.")
    parsed = response_lines(response)
    # A single generated rewrite or hypothetical passage may legitimately be
    # wrapped across multiple lines. Only keep separate items when the model
    # explicitly emitted a numbered or bulleted list.
    raw_text = completion_text(response)
    has_explicit_items = bool(re.search(
        r"(?m)^\s*(?:[-*•]\s+|\d{1,3}[.)]\s+)",
        raw_text,
    ))
    if expected_count == 1 and len(parsed) > 1 and not has_explicit_items:
        parsed = [" ".join(parsed)]
    unique: list[str] = []
    seen: set[str] = set()
    for item in parsed:
        normalized = " ".join(item.split()).casefold()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(" ".join(item.split()))
    if len(unique) < expected_count:
        raise ValueError(
            f"LLM {output_name} produced {len(unique)} distinct non-empty item(s); "
            f"expected {expected_count}."
        )
    return unique[:expected_count]


class PromptMixinCompat:
    def _get_prompts(self) -> dict[str, Any]:
        return {}

    def _update_prompts(self, prompts: dict[str, Any]) -> None:
        return None


__all__ = ["PromptMixinCompat", "completion_text", "require_response_items", "response_lines"]
