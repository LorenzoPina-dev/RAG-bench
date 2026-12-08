import os
from pathlib import Path

# pyarrow (imported by pandas/datasets) can crash on some systems when OpenSSL
# loads a broken pkcs11 engine. Only override when explicitly requested.
_openssl_conf = os.getenv("RAGBENCH_OPENSSL_CONF")
if _openssl_conf:
    os.environ["OPENSSL_CONF"] = _openssl_conf


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Runtime / models
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
LLM_BASE_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_THINKING = _bool_env("LLM_THINKING", False)

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Vector store
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_LOCATION = os.getenv("QDRANT_LOCATION")  # e.g. ":memory:" for tests
QDRANT_PATH = os.getenv("QDRANT_PATH")  # local persistent path

# Dataset
RAGBENCH_DATASET_ID = os.getenv("RAGBENCH_DATASET_ID", "galileo-ai/ragbench")
RAGBENCH_CONFIG = os.getenv("RAGBENCH_CONFIG", "covidqa")
RAGBENCH_SPLIT = os.getenv("RAGBENCH_SPLIT", "validation")
NUM_SAMPLES = int(os.getenv("NUM_SAMPLES", "20"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
SAMPLING_STRATEGY = os.getenv("SAMPLING_STRATEGY", "seeded")  # seeded|first|all

ALL_RAGBENCH_CONFIGS = [
    "covidqa",
    "cuad",
    "delucionqa",
    "emanual",
    "expertqa",
    "finqa",
    "hagrid",
    "hotpotqa",
    "msmarco",
    "pubmedqa",
    "tatqa",
    "techqa",
]
RAGBENCH_CONFIGS = [
    nome.strip()
    for nome in os.getenv("RAGBENCH_CONFIGS", ",".join(ALL_RAGBENCH_CONFIGS)).split(",")
    if nome.strip()
]

# RAGAS
RAGAS_ENABLED = _bool_env("RAGAS_ENABLED", True)
RAGAS_BATCH_SIZE = int(os.getenv("RAGAS_BATCH_SIZE", "4"))
RAGAS_MAX_TOKENS = int(os.getenv("RAGAS_MAX_TOKENS", "4096"))
RAGAS_TEMPERATURE = float(os.getenv("RAGAS_TEMPERATURE", "0"))

# Results / runs
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
RUNS_DIR = os.getenv("RUNS_DIR", os.path.join(RESULTS_DIR, "runs"))

# Chunking experiment
CHUNK_RESULTS_DIR = os.getenv(
    "CHUNK_RESULTS_DIR", os.path.join(RESULTS_DIR, "chunking")
)
CHUNK_METHODS = [
    nome.strip()
    for nome in os.getenv(
        "CHUNK_METHODS",
        "fixed_64_16,recursive_64_16,sentence_window_1,semantic_buffer_1_p85",
    ).split(",")
    if nome.strip()
]
CHUNK_SAVE_TEXT = _bool_env("CHUNK_SAVE_TEXT", True)
CHUNK_GRAPHS = _bool_env("CHUNK_GRAPHS", True)

DATASET_DEFAULTS = {
    "chunk_size": 512,
    "chunk_overlap": 102,
    "semantic_buffer_size": 1,
    "semantic_threshold": 85,
}

# Retrieval mode
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "controlled")  # controlled|global

# Reproducibility
SAVE_FORMAT = os.getenv("SAVE_FORMAT", "json")  # json|jsonl
