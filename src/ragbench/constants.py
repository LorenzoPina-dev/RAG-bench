"""Shared, stable names for benchmark phases and dataset splits."""

PHASES = (
    "chunking",
    "query_processing",
    "retrieval",
    "reranking",
    "prompting",
)
SPLITS = ("train", "validation", "test")
PRIMARY_SUBSETS = ("techqa", "cuad")
