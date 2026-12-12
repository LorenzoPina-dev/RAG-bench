class RagBenchError(Exception):
    """Base exception for expected RAGBench errors."""


class ConfigurationError(RagBenchError, ValueError):
    """Raised when an experiment configuration is invalid."""


class ArtifactError(RagBenchError, OSError):
    """Raised when an experiment artifact cannot be read or written."""
