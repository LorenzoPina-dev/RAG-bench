"""RAG-bench: benchmark riproducibile di pipeline RAG."""

from .cli import main


def run() -> None:
    raise SystemExit(main())


__all__ = ["main", "run"]
