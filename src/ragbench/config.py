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

ENABLE_FLASHRANK = _bool_env(
    "ENABLE_FLASHRANK",
    False,
)
# Runtime / models
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")
LLM_BASE_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "600"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))
LLM_CONTEXT_WINDOW = int(os.getenv("LLM_CONTEXT_WINDOW", "8192"))
LLM_THINKING = _bool_env("LLM_THINKING", False)

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Vector store
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_LOCATION = os.getenv("QDRANT_LOCATION")  # e.g. ":memory:" for tests
QDRANT_PATH = os.getenv("QDRANT_PATH")  # local persistent path

# Dataset
RAGBENCH_DATASET_ID = os.getenv("RAGBENCH_DATASET_ID", "galileo-ai/ragbench")
RAGBENCH_CONFIG = os.getenv("RAGBENCH_CONFIG", "techqa")
RAGBENCH_SPLIT = os.getenv("RAGBENCH_SPLIT", "validation")
RAGBENCH_REVISION = os.getenv(
    "RAGBENCH_REVISION", "97808f3e5fd16ede40bbff6c2949af8139b2eb7b"
)
NUM_SAMPLES = int(os.getenv("NUM_SAMPLES", "20"))
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
SAMPLING_STRATEGY = os.getenv("SAMPLING_STRATEGY", "seeded")  # seeded|first|all

ALL_RAGBENCH_CONFIGS = [
    "techqa",
    "cuad",
]
RAGBENCH_CONFIGS = [
    nome.strip()
    for nome in os.getenv("RAGBENCH_CONFIGS", ",".join(ALL_RAGBENCH_CONFIGS)).split(",")
    if nome.strip()
]

# RAGAS
RAGAS_ENABLED = _bool_env("RAGAS_ENABLED", True)
RAGAS_LLM_MODEL = os.getenv("RAGAS_LLM_MODEL", "qwen3.5:4b")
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
    "semantic_threshold": 0.75,
}

# Override del chunker per le fasi successive alla gridsearch di chunking.
# Vuoto = usa il profilo del subset. Es. RAGBENCH_CHUNKER=recursive
# RAGBENCH_CHUNK_SIZE=256 RAGBENCH_CHUNK_OVERLAP=51.
RAGBENCH_CHUNKER = os.getenv("RAGBENCH_CHUNKER", "").strip().lower()
RAGBENCH_CHUNK_SIZE = int(os.getenv("RAGBENCH_CHUNK_SIZE", "0") or 0)
_overlap_env = os.getenv("RAGBENCH_CHUNK_OVERLAP")
RAGBENCH_CHUNK_OVERLAP = int(_overlap_env) if _overlap_env else None
# K e pool del top config, iniettati dopo la selezione del chunker vincente.
RAGBENCH_TOP_K = int(os.getenv("RAGBENCH_TOP_K", "0") or 0)
RAGBENCH_POOL = int(os.getenv("RAGBENCH_POOL", "0") or 0)

# Deduplica righe con stessa (domanda, documenti) prima del campionamento.
# TechQA ripete ogni domanda con due generatori: senza dedup il retrieval
# valuta 304 righe per 152 task distinti.
RAGBENCH_DEDUP_QUESTIONS = os.getenv(
    "RAGBENCH_DEDUP_QUESTIONS", "1"
).strip().lower() in {"1", "true", "yes", "on"}

# Dataset-aware benchmark protocol
MIN_CHUNKS_PER_TASK = int(os.getenv("MIN_CHUNKS_PER_TASK", "20"))
CHUNK_GRID_SIZES = [
    int(value) for value in os.getenv("CHUNK_GRID_SIZES", "64,128,256").split(",")
    if value.strip()
]
CHUNK_GRID_OVERLAP_RATIO = float(os.getenv("CHUNK_GRID_OVERLAP_RATIO", "0.20"))
K_VALUES = [
    int(value) for value in os.getenv("K_VALUES", "1,3,5,10,20").split(",")
    if value.strip()
]

# Retrieval mode: global resta disponibile per analisi legacy, ma è vietata
# dal comando study che esegue il protocollo primario isolato.
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "controlled")  # controlled|per_question|global

# Reproducibility
SAVE_FORMAT = os.getenv("SAVE_FORMAT", "json")  # json|jsonl
