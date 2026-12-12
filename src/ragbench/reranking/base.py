"""Common reranking protocol."""

from collections.abc import Sequence
from typing import Any, Protocol


class Reranker(Protocol):
    def postprocess_nodes(
        self, nodes: Sequence[Any], query_bundle: Any
    ) -> Sequence[Any]: ...
