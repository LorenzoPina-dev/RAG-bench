"""Resolve the selected prompt strategy to a LlamaIndex prompt template."""

from __future__ import annotations

from .base import PromptTemplate, validate_prompt_input
from .few_shot import few_shot_prompt
from .structured import structured_prompt
from .zero_shot import zero_shot_prompt

CONTEXT_FORMATTING_PROMPT = PromptTemplate(
    "Answer the question using only the numbered context passages below. "
    "Cite the passage numbers you used.\n\nContext passages:\n{context_str}\n\n"
    "Question: {query_str}\nAnswer:"
)


def build_generation_prompt(
    prompting: str,
    *,
    template: str | None = None,
    examples_count: int = 2,
) -> PromptTemplate:
    validate_prompt_input(prompting, name="prompting")
    if prompting == "zero_shot":
        return zero_shot_prompt(template)
    if prompting == "few_shot":
        if template is not None:
            raise ValueError("Few-shot prompting uses examples_count, not template.")
        return few_shot_prompt(examples_count)
    if prompting == "structured":
        return structured_prompt(template)
    if prompting == "context_formatting":
        if template is not None:
            raise ValueError("context_formatting does not accept a template.")
        return CONTEXT_FORMATTING_PROMPT
    if prompting == "query_decomposition":
        return zero_shot_prompt("context_aware")
    raise ValueError(f"Prompting sconosciuto: {prompting}")


costruisci_prompt = build_generation_prompt

__all__ = ["CONTEXT_FORMATTING_PROMPT", "build_generation_prompt", "costruisci_prompt"]
