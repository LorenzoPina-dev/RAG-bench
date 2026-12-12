"""Few-shot prompt construction with a bounded built-in example set."""

from llama_index.core import PromptTemplate

_FEW_SHOT_EXAMPLES = (
    (
        "Water boils at 100 degrees Celsius at sea level.",
        "At what temperature does water boil at sea level?",
        "At 100 degrees Celsius.",
    ),
    (
        "Photosynthesis takes place in chloroplasts.",
        "Where does photosynthesis take place?",
        "In chloroplasts.",
    ),
    ("The Treaty of Rome was signed in 1957.", "When was it signed?", "In 1957."),
    ("A triangle has three sides.", "How many sides does a triangle have?", "Three."),
    ("The Moon orbits Earth.", "What does the Moon orbit?", "Earth."),
)


def few_shot_prompt(examples_count: int = 2) -> PromptTemplate:
    if not 1 <= examples_count <= len(_FEW_SHOT_EXAMPLES):
        raise ValueError(
            f"examples_count must be between 1 and {len(_FEW_SHOT_EXAMPLES)}."
        )
    examples = [
        f"Example {index}\nContext: {context}\nQuestion: {question}\nAnswer: {answer}"
        for index, (context, question, answer) in enumerate(
            _FEW_SHOT_EXAMPLES[:examples_count], start=1
        )
    ]
    return PromptTemplate(
        "Answer using only the provided context.\n\n"
        + "\n\n".join(examples)
        + "\n\nContext:\n{context_str}\n\nQuestion: {query_str}\nAnswer:"
    )


FEW_SHOT_PROMPT = few_shot_prompt()


__all__ = ["FEW_SHOT_PROMPT", "few_shot_prompt"]
