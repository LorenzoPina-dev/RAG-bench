"""Structured answer prompt templates."""

from llama_index.core import PromptTemplate

STRUCTURED_TEMPLATES = {
    "role_based": (
        "You are a careful research assistant. Answer only from the context. "
        "State uncertainty when the context is insufficient.\n\n"
        "Context:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
    ),
    "context_question_instructions": (
        "Instructions: answer the question using only the context; be concise.\n\n"
        "Context:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
    ),
    "citation_required": (
        "Answer using only the numbered context passages and cite each factual "
        "claim with its passage number.\n\nContext:\n{context_str}\n\n"
        "Question: {query_str}\nAnswer:"
    ),
    "json_output": (
        "Use only the context. Return valid JSON with keys answer and evidence.\n\n"
        "Context:\n{context_str}\n\nQuestion: {query_str}\nJSON:"
    ),
    "json_grounding": (
        "Answer using ONLY the provided context. Return valid JSON with keys "
        "'answer' (string), 'grounding' (list of exact supporting quotes from the context), "
        "and 'insufficient_context' (boolean).\n\n"
        "Context:\n{context_str}\n\nQuestion: {query_str}\nJSON:"
    ),
}

STRUCTURED_PROMPT = PromptTemplate(
    "Use only the information in the context to answer.\n"
    "Return the answer in the following format:\n"
    "ANSWER: <concise answer>\n"
    "EVIDENCE: <quotes or excerpts from the context>\n"
    "LIMITATIONS: <what cannot be inferred from the context, or 'none'>\n\n"
    "Context:\n{context_str}\n\nQuestion: {query_str}\n"
)


def structured_prompt(template: str | None = None) -> PromptTemplate:
    if template is None:
        return STRUCTURED_PROMPT
    try:
        return PromptTemplate(STRUCTURED_TEMPLATES[template])
    except KeyError as exc:
        raise ValueError(f"Unknown structured template: {template}") from exc


__all__ = ["STRUCTURED_PROMPT", "STRUCTURED_TEMPLATES", "structured_prompt"]
