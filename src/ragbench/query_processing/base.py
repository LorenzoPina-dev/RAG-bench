"""Shared LlamaIndex and response-parsing helpers for query transforms."""

from __future__ import annotations

from typing import Any


def response_lines(text: str) -> list[str]:
    return [
        cleaned
        for line in text.splitlines()
        if (cleaned := line.strip().lstrip("-*0123456789.) \t"))
    ]


class PromptMixinCompat:
    def _get_prompts(self) -> dict[str, Any]:
        return {}

    def _update_prompts(self, prompts: dict[str, Any]) -> None:
        return None
