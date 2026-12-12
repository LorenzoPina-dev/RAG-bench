"""Cache persistente di chunk ed embedding per testo di documento.

CuAD riusa lo stesso contratto per più domande (5 domande per contratto,
102 contratti unici su 510 task). Senza cache lo stesso contratto viene
chunkato ed embeddato 5 volte, in ogni configurazione e in ogni fase.

La chiave include il testo del documento, il tipo di chunker, i suoi parametri
e il modello di embedding, quindi la cache è corretta anche cambiando
configurazione. Il file è un pickle con ``{"texts": [...], "embeddings": [...]}``.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _sha(testo: str) -> str:
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()


def cache_root() -> Path:
    radice = os.getenv("RAGBENCH_CHUNK_CACHE_DIR")
    if not radice:
        from ragbench.config import RESULTS_DIR

        radice = str(Path(RESULTS_DIR) / ".chunk-cache")
    percorso = Path(radice)
    percorso.mkdir(parents=True, exist_ok=True)
    return percorso


def chiave(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
) -> str:
    payload = json.dumps(
        {
            "text": _sha(testo),
            "chunker": chunker_type,
            "params": chunker_params,
            "embed_model": embed_model,
        },
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    )
    return _sha(payload)[:40]


def carica(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
) -> Optional[Dict[str, List[Any]]]:
    percorso = cache_root() / f"{chiave(testo, chunker_type, chunker_params, embed_model)}.pkl"
    if not percorso.exists():
        return None
    try:
        with percorso.open("rb") as fh:
            dato = pickle.load(fh)
    except Exception:
        # Cache corrotta o incompatibile: si ricalcola.
        return None
    if not isinstance(dato, dict) or "texts" not in dato:
        return None
    return dato


def salva(
    testo: str,
    chunker_type: str,
    chunker_params: Dict[str, Any],
    embed_model: str,
    texts: Sequence[str],
    metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    embeddings: Optional[Sequence[Sequence[float]]] = None,
) -> None:
    percorso = cache_root() / f"{chiave(testo, chunker_type, chunker_params, embed_model)}.pkl"
    dato = {
        "texts": list(texts),
        "metadatas": [dict(m) for m in metadatas] if metadatas else None,
        "embeddings": list(embeddings) if embeddings else None,
    }
    temporaneo = percorso.with_suffix(".tmp")
    with temporaneo.open("wb") as fh:
        pickle.dump(dato, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporaneo, percorso)
