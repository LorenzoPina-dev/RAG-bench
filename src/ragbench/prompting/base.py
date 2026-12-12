"""Common prompt typing and validation helpers."""

from llama_index.core import PromptTemplate


def validate_prompt_input(value: str, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


__all__ = ["PromptTemplate", "validate_prompt_input"]
