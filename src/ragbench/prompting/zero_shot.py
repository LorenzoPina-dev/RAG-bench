"""Zero-shot prompt variants."""

from llama_index.core import PromptTemplate
from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT


def zero_shot_prompt(template: str | None = None) -> PromptTemplate:
    if template not in (None, "basic", "context_aware"):
        raise ValueError(f"Unknown zero-shot template: {template}")
    if template == "context_aware":
        return PromptTemplate(
            "Answer only from the supplied context. If it is insufficient, "
            "say so clearly.\n\nContext:\n{context_str}\n\n"
            "Question: {query_str}\nAnswer:"
        )
    return DEFAULT_TEXT_QA_PROMPT
