import os

os.environ.setdefault("NLTK_DATA", os.path.expanduser("~/nltk_data"))


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
LLM_BASE_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_THINKING = _bool_env("LLM_THINKING", False)

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))

RAGBENCH_CONFIG = os.getenv("RAGBENCH_CONFIG", "covidqa")
RAGBENCH_SPLIT = os.getenv("RAGBENCH_SPLIT", "test")
NUM_SAMPLES = int(os.getenv("NUM_SAMPLES", "20"))

RAGAS_ENABLED = _bool_env("RAGAS_ENABLED", True)
RAGAS_BATCH_SIZE = int(os.getenv("RAGAS_BATCH_SIZE", "4"))
RAGAS_MAX_TOKENS = int(os.getenv("RAGAS_MAX_TOKENS", "4096"))
RAGAS_TEMPERATURE = float(os.getenv("RAGAS_TEMPERATURE", "0"))

RESULTS_DIR = os.getenv("RESULTS_DIR", "results")

DATASET_DEFAULTS = {
    "chunk_size": 512,
    "chunk_overlap": 102,
    "semantic_buffer_size": 1,
    "semantic_threshold": 85,
}
