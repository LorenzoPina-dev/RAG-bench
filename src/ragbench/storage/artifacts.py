"""Artefatti intermedi per livello della pipeline.

Ogni livello (retrieval, reranking, generazione) salva su disco i propri
risultati per domanda, in JSONL. Il livello successivo li carica invece di
rifare il lavoro: ad esempio il reranking riusa il pool di retrieval, e il
prompting riusa i chunk selezionati dal reranking.

La chiave è un hash del contenuto degli input (dataset, campioni, chunker,
strategia, modello, prompt), non del commit git: un ritocco al codice che non
cambia gli ingredienti non invalida i risultati. Quando cambia la semantica di
un livello si incrementa ``VERSIONI``.

Layout::

    <RESULTS_DIR>/.artefatti/<livello>/<chiave>.jsonl
    <RESULTS_DIR>/.artefatti/<livello>/<chiave>.meta.json
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import ragbench.config as config

LIVELLI = ("query_processing", "retrieval", "reranking", "generazione")

# Incrementare quando cambia la semantica del livello (non per refactor).
VERSIONI: Dict[str, int] = {
    "query_processing": 1,
    "retrieval": 2,
    "reranking": 2,
    "generazione": 2,
}


def _hash(payload: Any) -> str:
    testo = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()[:20]


def chiave(livello: str, payload: Dict[str, Any]) -> str:
    """Chiave stabile del livello, sensibile solo agli input dichiarati."""
    if livello not in VERSIONI:
        raise ValueError(f"Livello sconosciuto: {livello}")
    return _hash({"livello": livello, "versione": VERSIONI[livello], **payload})


def firma_corpus(
    *,
    dataset: str,
    revision: Optional[str],
    subset: str,
    split: str,
    sample_ids: Iterable[str],
    chunker: str,
    chunker_kwargs: Dict[str, Any],
    embed_model: str,
) -> str:
    """Identità del corpus chunkato, comune a tutti i livelli."""
    return _hash(
        {
            "dataset": dataset,
            "revision": revision,
            "subset": subset,
            "split": split,
            "samples": list(sample_ids),
            "chunker": chunker,
            "chunker_kwargs": chunker_kwargs,
            "embed_model": embed_model,
        }
    )


class Artefatti:
    """Store JSONL dei risultati intermedi, con una riga per task canonico."""

    def __init__(
        self,
        base: Optional[os.PathLike | str] = None,
        scrivi: bool = True,
    ):
        radice = base or os.getenv("RAGBENCH_ARTEFATTI_DIR")
        if not radice:
            radice = Path(config.RESULTS_DIR) / ".artefatti"
        self.base = Path(radice)
        self.scrivi = scrivi
        self._scritti: Dict[tuple[str, str], bool] = {}

    # ---------- percorsi ----------

    def percorso(self, livello: str, chiave: str) -> Path:
        return self.base / livello / f"{chiave}.jsonl"

    def percorso_meta(self, livello: str, chiave: str) -> Path:
        return self.base / livello / f"{chiave}.meta.json"

    def esiste(self, livello: str, chiave: str) -> bool:
        return self.percorso(livello, chiave).exists()

    # ---------- lettura ----------

    def carica(self, livello: str, chiave: str) -> Dict[str, Dict[str, Any]]:
        """Righe per task_id (sample_id legacy come fallback)."""
        percorso = self.percorso(livello, chiave)
        if not percorso.exists():
            return {}
        righe: Dict[str, Dict[str, Any]] = {}
        with percorso.open(encoding="utf-8") as fh:
            for linea in fh:
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    riga = json.loads(linea)
                except json.JSONDecodeError:
                    # Ultima riga troncata da un'interruzione: la ignoriamo.
                    continue
                chiave_riga = str(
                    riga.get("task_id")
                    or riga.get("sample_id")
                    or riga.get("question_id")
                    or ""
                )
                if chiave_riga:
                    righe[chiave_riga] = riga
        return righe

    def meta(self, livello: str, chiave: str) -> Optional[Dict[str, Any]]:
        percorso = self.percorso_meta(livello, chiave)
        if not percorso.exists():
            return None
        try:
            with percorso.open(encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None

    # ---------- scrittura ----------

    def scrivi_meta(
        self,
        livello: str,
        chiave: str,
        **info: Any,
    ) -> None:
        if not self.scrivi:
            return
        percorso = self.percorso_meta(livello, chiave)
        percorso.parent.mkdir(parents=True, exist_ok=True)
        if percorso.exists():
            return
        with percorso.open("w", encoding="utf-8") as fh:
            json.dump(
                {"livello": livello, "chiave": chiave, **info},
                fh,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

    def aggiungi(
        self,
        livello: str,
        chiave: str,
        riga: Dict[str, Any],
    ) -> None:
        if not self.scrivi:
            return
        percorso = self.percorso(livello, chiave)
        if not self._scritti.get((livello, chiave)):
            percorso.parent.mkdir(parents=True, exist_ok=True)
            self._scritti[(livello, chiave)] = True
        with percorso.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(riga, ensure_ascii=False, default=str) + "\n"
            )

    # ---------- ispezione ----------

    def statistiche(self) -> List[Dict[str, Any]]:
        """Un record per artefatto presente: livello, chiave, righe, dimensione."""
        if not self.base.exists():
            return []
        out: List[Dict[str, Any]] = []
        for livello in LIVELLI:
            cartella = self.base / livello
            if not cartella.exists():
                continue
            for percorso in sorted(cartella.glob("*.jsonl")):
                try:
                    with percorso.open(encoding="utf-8") as fh:
                        righe = sum(1 for linea in fh if linea.strip())
                except OSError:
                    righe = 0
                meta = self.meta(livello, percorso.stem) or {}
                out.append(
                    {
                        "livello": livello,
                        "chiave": percorso.stem,
                        "righe": righe,
                        "bytes": percorso.stat().st_size,
                        "config": meta.get("config"),
                        "esperimento": meta.get("esperimento"),
                        "subset": meta.get("subset"),
                        "retrieval": meta.get("retrieval"),
                        "reranker": meta.get("reranker"),
                        "prompting": meta.get("prompting"),
                        "samples": meta.get("samples"),
                    }
                )
        return out

class StageArtifactAdapter:
    """Adapter di persistenza/serializzazione per i livelli della pipeline.

    Isola il formato riga/chunk-id e l'accesso allo store JSONL dal modulo di
    esecuzione. L'esecuzione decide *cosa* salvare; questo adapter decide *come*.
    """

    def __init__(self, store: Artefatti):
        self.store = store

    def load_rows(self, level: str, key: str) -> Dict[str, Dict[str, Any]]:
        return self.store.carica(level, key)

    def write_meta(self, level: str, key: str, **info: Any) -> None:
        self.store.scrivi_meta(level, key, **info)

    def append(self, level: str, key: str, row: Dict[str, Any]) -> None:
        self.store.aggiungi(level, key, row)

    @staticmethod
    def nodes_to_rows(nodes: List[Any]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for node in nodes:
            item = getattr(node, "node", node)
            metadata = getattr(item, "metadata", None) or {}
            chunk_id = str(metadata.get("chunk_id") or getattr(item, "node_id", ""))
            rows.append({"chunk_id": chunk_id, "score": getattr(node, "score", None)})
        return rows

    @staticmethod
    def rows_to_nodes(rows: List[Dict[str, Any]], nodes_by_chunk: Dict[str, Any]) -> Optional[List[Any]]:
        """Rebuild NodeWithScore list; return None if any referenced chunk is missing."""
        from llama_index.core.schema import NodeWithScore

        if not rows:
            return []
        nodes: List[Any] = []
        for row in rows:
            item = nodes_by_chunk.get(str(row.get("chunk_id")))
            if item is None:
                return None
            nodes.append(NodeWithScore(node=item, score=row.get("score")))
        return nodes

    @staticmethod
    def rows_to_nodes_required(rows: List[Dict[str, Any]], nodes_by_chunk: Dict[str, Any]) -> List[Any]:
        """Resolve rows against current index; raise when a chunk is missing."""
        from llama_index.core.schema import NodeWithScore

        nodes: List[Any] = []
        for row in rows:
            chunk_id = str(row.get("chunk_id") or "")
            item = nodes_by_chunk.get(chunk_id)
            if item is None:
                raise ValueError(f"Stage artifact references unknown chunk_id {chunk_id!r}.")
            nodes.append(NodeWithScore(node=item, score=row.get("score")))
        return nodes

    @staticmethod
    def cached_nodes(row: Optional[Dict[str, Any]], field: str, nodes_by_chunk: Dict[str, Any]) -> Optional[List[Any]]:
        """Return reconstructed nodes for a cached row field, or None on miss/unusable."""
        if row is None:
            return None
        rows = row.get(field) or []
        if not rows:
            return None
        return StageArtifactAdapter.rows_to_nodes(rows, nodes_by_chunk)

    @staticmethod
    def cached_answer(row: Optional[Dict[str, Any]]) -> Optional[str]:
        if row is None or "answer" not in row:
            return None
        return str(row.get("answer") or "")

    @staticmethod
    def make_row(*, sample_id: Optional[str], task_id: Optional[str], question_id: Optional[int], content: Dict[str, Any]) -> Dict[str, Any]:
        """Standard row envelope stored per task."""
        return {
            "sample_id": sample_id,
            "task_id": task_id,
            "question_id": question_id,
            **content,
        }
