"""Schema comune dei risultati di retrieval.

Ogni strategia (dense, sparse, hybrid, reranked) deve restituire oggetti con
gli stessi campi, così le metriche e i report non dipendono dal retriever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class RetrievedChunk:
    document_id: str
    chunk_id: str
    score: Optional[float]
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    sentence_ids: List[str] = field(default_factory=list)
    text: str = ""
    task_id: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "score": self.score,
            "rank": self.rank,
            "metadata": dict(self.metadata),
            "sentence_ids": list(self.sentence_ids),
            "text": self.text,
            "task_id": self.task_id,
        }


def normalizza_risultati(
    nodes: Sequence[Any], start_rank: int = 1
) -> List[RetrievedChunk]:
    """Converte ``NodeWithScore`` (o dict) nello schema comune."""
    out: List[RetrievedChunk] = []
    for offset, node in enumerate(nodes):
        nodo = getattr(node, "node", None)
        if nodo is None:
            # dict o oggetto già normalizzato
            if isinstance(node, RetrievedChunk):
                out.append(node)
                continue
            metadata = dict(getattr(node, "metadata", {}) or {})
            chunk_id = str(
                getattr(node, "chunk_id", None) or metadata.get("chunk_id", "")
            )
            text = str(
                getattr(node, "text", None)
                or (node.get("text") if isinstance(node, dict) else "")
                or ""
            )
            score = getattr(node, "score", None)
        else:
            metadata = dict(getattr(nodo, "metadata", {}) or {})
            chunk_id = str(metadata.get("chunk_id") or getattr(nodo, "node_id", ""))
            text = nodo.get_content() if hasattr(nodo, "get_content") else str(
                getattr(nodo, "text", "")
            )
            score = getattr(node, "score", None)
        doc_id = str(
            metadata.get("document_id")
            or f"q{metadata.get('question_id', -1)}_d{metadata.get('doc_idx', 0)}"
        )
        sentence_ids = [
            str(s) for s in (metadata.get("sentence_ids") or [])
        ]
        out.append(
            RetrievedChunk(
                document_id=doc_id,
                chunk_id=chunk_id,
                score=float(score) if isinstance(score, (int, float)) else None,
                rank=start_rank + offset,
                metadata=metadata,
                sentence_ids=sentence_ids,
                text=text,
                task_id=(str(metadata["task_id"]) if metadata.get("task_id") else None),
            )
        )
    return out


def chunk_ids(risultati: Sequence[RetrievedChunk]) -> List[str]:
    return [r.chunk_id for r in risultati]
