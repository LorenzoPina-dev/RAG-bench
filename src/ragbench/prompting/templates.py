"""Public collection of the supported prompt templates."""

from .few_shot import FEW_SHOT_PROMPT
from .generation import CONTEXT_FORMATTING_PROMPT
from .structured import STRUCTURED_PROMPT, STRUCTURED_TEMPLATES

__all__ = [
    "CONTEXT_FORMATTING_PROMPT",
    "FEW_SHOT_PROMPT",
    "STRUCTURED_PROMPT",
    "STRUCTURED_TEMPLATES",
]
