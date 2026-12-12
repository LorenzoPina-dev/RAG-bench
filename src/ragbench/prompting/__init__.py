"""Prompt templates and generation helpers."""

from .factory import build_generation_prompt, costruisci_prompt
from .few_shot import few_shot_prompt
from .structured import STRUCTURED_TEMPLATES, structured_prompt
from .templates import (
    CONTEXT_FORMATTING_PROMPT,
    FEW_SHOT_PROMPT,
    STRUCTURED_PROMPT,
)
from .zero_shot import zero_shot_prompt

__all__ = [
    "CONTEXT_FORMATTING_PROMPT",
    "FEW_SHOT_PROMPT",
    "STRUCTURED_PROMPT",
    "STRUCTURED_TEMPLATES",
    "build_generation_prompt",
    "costruisci_prompt",
    "few_shot_prompt",
    "structured_prompt",
    "zero_shot_prompt",
]
