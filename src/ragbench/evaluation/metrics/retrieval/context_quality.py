"""Context precision and recall metrics from RAGAS."""

from collections.abc import Sequence
from typing import Any

from ..ragas import calcola_metriche_ragas


def context_quality(
    questions: Sequence[str],
    answers: Sequence[str],
    contexts: Sequence[Sequence[str]],
    references: Sequence[str],
    **kwargs: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    summary, per_sample = calcola_metriche_ragas(
        list(questions),
        list(answers),
        [list(context) for context in contexts],
        list(references),
        **kwargs,
    )
    names = ("context_precision", "context_recall")
    return {name: summary.get(name) for name in names}, per_sample
