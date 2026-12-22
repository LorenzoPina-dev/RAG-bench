"""Ground Truth Alignment Engine.

Componente indipendente da LlamaIndex che mappa le frasi originali
(``documents_sentences``) ai chunk prodotti da un qualsiasi chunker.

Perché esiste
-------------
Le metriche basate sugli ID dei chunk non sono confrontabili tra chunker
diversi: ogni strategia produce una segmentazione diversa. Questo modulo
mantiene la provenienza a livello di frase e permette di valutare il retrieval
su un'unità comune (la frase originale), oltre che sui chunk.

Il motore non costruisce indici né esegue retrieval: riceve i campioni
normalizzati e i chunk già prodotti e restituisce le mappature.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ragbench.datasets.schemas import DatasetSample
from ragbench.datasets.loader import _campo, normalizza_testo
from ragbench.offsets import (
    collapse_ws,
    locate_span,
    normalize_with_map,
    source_offsets,
)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


# L'allineamento confronta ogni chunk con ogni frase della stessa domanda:
# normalizzazione e tokenizzazione sono chiamate milioni di volte sugli stessi
# testi (ogni contratto CuAD è riusato da 5 domande). La cache è pura e senza
# stato, quindi può essere condivisa senza rischi.
@lru_cache(maxsize=100_000)
def _token(testo: str) -> Tuple[str, ...]:
    return tuple(_TOKEN_RE.findall(normalizza_testo(testo).lower()))


@lru_cache(maxsize=100_000)
def _token_testo(testo: str) -> str:
    """Token concatenati: permette un match pieno in C invece che in Python."""
    return " ".join(_token(testo))


def _min_match_tokens(n: int, min_token_parziale: int = 3) -> int:
    """Lunghezza minima di un blocco contiguo perché un match parziale valga."""
    return min(min_token_parziale, max(2, (n + 3) // 4))


def _kgrammi(token: Sequence[str], k: int) -> frozenset:
    if k <= 0 or len(token) < k:
        return frozenset()
    return frozenset(token[i:i + k] for i in range(len(token) - k + 1))


@dataclass(frozen=True)
class SentenceRecord:
    """Frase originale con identificativo stabile e provenienza."""

    sentence_id: str
    document_id: str
    question_id: str
    doc_idx: int
    sentence_text: str
    original_position: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_start: Optional[int] = None
    source_end: Optional[int] = None

    @property
    def normalized_text(self) -> str:
        return normalizza_testo(self.sentence_text)


@dataclass
class ChunkRecord:
    """Chunk con provenienza e frasi originali contenute."""

    chunk_id: str
    document_id: str
    question_id: str
    doc_idx: int
    text: str
    sentence_ids: List[str] = field(default_factory=list)
    sentence_matches: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    original_position: Optional[int] = None
    chunker: str = ""
    chunker_params: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "question_id": self.question_id,
            "doc_idx": self.doc_idx,
            "text": self.text,
            "sentence_ids": list(self.sentence_ids),
            "sentence_matches": dict(self.sentence_matches),
            "original_position": self.original_position,
            "chunker": self.chunker,
            "chunker_params": dict(self.chunker_params),
            "metadata": dict(self.metadata),
        }


@dataclass
class AlignmentResult:
    """Risultato dell'allineamento per un singolo campione/domanda."""

    question_id: str
    chunks: List[ChunkRecord]
    sentence_records: List[SentenceRecord]
    gold_sentence_ids: List[str]
    utilized_sentence_ids: List[str]
    sentence_to_chunks: Dict[str, List[str]]
    unmatched_chunk_ids: List[str]
    unmapped_gold_sentence_ids: List[str]
    unaligned_sentence_ids: List[str]
    evaluable: bool
    reason: Optional[str] = None
    sentence_coverage_by_id: Dict[str, float] = field(
        default_factory=dict
    )
    ambiguous_gold_sentence_ids: List[str] = field(default_factory=list)

    @property
    def gold_sentence_coverage(self) -> Optional[float]:
        """
        Copertura media stimata delle frasi gold,
        pesata uniformemente per frase.
        """
        if not self.gold_sentence_ids:
            return None
        scores = [
            self.sentence_coverage_by_id.get(sentence_id, 0.0)
            for sentence_id in self.gold_sentence_ids
        ]
        return sum(scores) / len(scores)

    @property
    def gold_chunk_ids(self) -> List[str]:
        """Chunk che contengono almeno una frase gold completa (strict)."""
        gold = set(self.gold_sentence_ids)
        return [
            chunk.chunk_id
            for chunk in self.chunks
            if gold.intersection(chunk.sentence_ids)
        ]

    @property
    def gold_chunk_ids_strict(self) -> List[str]:
        return self.gold_chunk_ids

    @property
    def gold_chunk_ids_inclusive(self) -> List[str]:
        """Chunk che contengono una frase gold completa o parziale.

        Inclusivo = match full/partial, oppure overlap contiguo significativo
        (>=25% della frase e >=3 token) per coprire frasi spezzate.
        """
        gold = set(self.gold_sentence_ids)
        out = []
        for chunk in self.chunks:
            trovato = False
            for sid, match in chunk.sentence_matches.items():
                if sid not in gold:
                    continue
                status = match.get("status")
                cov = float(match.get("coverage") or 0.0)
                matched = int(match.get("matched_tokens") or 0)
                if status in ("full", "partial") or (matched >= 3 and cov >= 0.25):
                    trovato = True
                    break
            if trovato:
                out.append(chunk.chunk_id)
        return out

    def sentence_ranking_groups_strict(self, ranked_chunk_ids: Sequence[str]) -> List[List[str]]:
        mapping = {c.chunk_id: c.sentence_ids for c in self.chunks}
        return ranking_gruppi_frasi_da_chunk(
            ranked_chunk_ids, mapping, self.sentence_records
        )

    def sentence_ranking(self, ranked_chunk_ids: Sequence[str]) -> List[str]:
        return [
            sentence_id
            for group in self.sentence_ranking_groups_strict(ranked_chunk_ids)
            for sentence_id in group
        ]

    def sentence_ranking_strict(self, ranked_chunk_ids: Sequence[str]) -> List[str]:
        return self.sentence_ranking(ranked_chunk_ids)

    def sentence_ranking_groups_inclusive(self, ranked_chunk_ids: Sequence[str]) -> List[List[str]]:
        """Sentence candidates grouped by the first chunk rank that contains them."""
        mapping: Dict[str, List[str]] = {}
        for chunk in self.chunks:
            ids = []
            for sid, match in chunk.sentence_matches.items():
                status = match.get("status")
                cov = float(match.get("coverage") or 0.0)
                matched = int(match.get("matched_tokens") or 0)
                if status in ("full", "partial") or (matched >= 3 and cov >= 0.25):
                    ids.append(sid)
            mapping[chunk.chunk_id] = ids
        return ranking_gruppi_frasi_da_chunk(
            ranked_chunk_ids, mapping, self.sentence_records
        )

    def sentence_ranking_inclusive(self, ranked_chunk_ids: Sequence[str]) -> List[str]:
        return [
            sentence_id
            for group in self.sentence_ranking_groups_inclusive(ranked_chunk_ids)
            for sentence_id in group
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question_id": self.question_id,
            "evaluable": self.evaluable,
            "reason": self.reason,
            "gold_sentence_ids": list(self.gold_sentence_ids),
            "ambiguous_gold_sentence_ids": list(self.ambiguous_gold_sentence_ids),
            "utilized_sentence_ids": list(self.utilized_sentence_ids),
            "gold_sentence_coverage": self.gold_sentence_coverage,
            "unmapped_gold_sentence_ids": list(self.unmapped_gold_sentence_ids),
            "unaligned_sentence_ids": list(self.unaligned_sentence_ids),
            "unmatched_chunk_ids": list(self.unmatched_chunk_ids),
            "chunks": [c.as_dict() for c in self.chunks],
            "sentences": [
                {
                    "sentence_id": s.sentence_id,
                    "document_id": s.document_id,
                    "question_id": s.question_id,
                    "sentence_text": s.sentence_text,
                    "original_position": s.original_position,
                    "source_start": s.source_start,
                    "source_end": s.source_end,
                }
                for s in self.sentence_records
            ],
            "sentence_to_chunks": {
                k: list(v) for k, v in self.sentence_to_chunks.items()
            },
        }


# ============================================================
# Matching frase <-> chunk
# ============================================================


def _run_contiguo_comune(a: List[str], b: List[str]) -> Tuple[int, int, int]:
    """Restituisce (lunghezza, inizio_a, inizio_b) del run contiguo comune."""
    if not a or not b:
        return 0, 0, 0
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    blocco = matcher.find_longest_match(0, len(a), 0, len(b))
    return blocco.size, blocco.a, blocco.b


def abbina_frase_a_chunk(
    chunk_text: str,
    sentence_text: str,
    soglia_parziale: float = 0.25,
    min_token_parziale: int = 3,
) -> Dict[str, Any]:
    """Determina se un chunk contiene (in tutto o in parte) una frase.

        - ``full``: la frase normalizzata è interamente nel chunk.
        - ``partial``: il chunk copre una parte contigua e significativa della
        frase (caso tipico di frase spezzata tra due chunk).
        - ``none``: nessuna corrispondenza affidabile.

        Il match parziale non viene mai usato come gold a livello di chunk: serve
        solo a documentare la frammentazione e a ricostruire la copertura a livello
        di frase.
    """
    sentence_tokens = _token(sentence_text)
    chunk_tokens = _token(chunk_text)

    n = len(sentence_tokens)

    if not sentence_tokens or not chunk_tokens:
        return {
            "status": "none",
            "coverage": 0.0,
            "sentence_tokens": n,
            "matched_tokens": 0,
            "matched_intervals": [],
        }

    full_match = (
        n <= len(chunk_tokens)
        and f" {_token_testo(sentence_text)} " in f" {_token_testo(chunk_text)} "
    )

    if full_match:
        return {
            "status": "full",
            "coverage": 1.0,
            "sentence_tokens": n,
            "matched_tokens": n,
            "matched_intervals": [(0, n)],
        }

    matcher = SequenceMatcher(
        None,
        sentence_tokens,
        chunk_tokens,
        autojunk=False,
    )

    blocks = matcher.get_matching_blocks()

    min_match_tokens = _min_match_tokens(n, min_token_parziale)
    intervals = [
        (block.a, block.a + block.size)
        for block in blocks
        if block.size >= min_match_tokens
    ]

    intervals = _merge_intervalli(intervals)

    matched_tokens = sum(
        end - start
        for start, end in intervals
    )

    coverage = matched_tokens / n

    if (
        matched_tokens >= min_match_tokens
        and coverage >= soglia_parziale
    ):
        status = "partial"

    else:
        status = "none"

    return {
        "status": status,
        "coverage": coverage,
        "sentence_tokens": n,
        "matched_tokens": matched_tokens,
        "matched_intervals": intervals,
    }


def ranking_gruppi_frasi_da_chunk(
    ranked_chunk_ids: Sequence[str],
    chunk_sentences: Dict[str, List[str]],
    sentence_records: Optional[Sequence[SentenceRecord]] = None,
) -> List[List[str]]:
    """Return unique sentence groups; sentences in one chunk are tied.

    Every sentence inherits the first retrieved chunk rank that contains it.
    Within a tied group the original sentence order is retained for stable
    serialization only; metrics must evaluate the group without imposing that
    order as a relevance ranking.
    """
    positions = {
        record.sentence_id: record.original_position
        for record in (sentence_records or [])
    }
    seen: set[str] = set()
    groups: List[List[str]] = []
    for chunk_id in ranked_chunk_ids:
        group = []
        for sentence_id in chunk_sentences.get(chunk_id, []):
            if sentence_id and sentence_id not in seen:
                seen.add(sentence_id)
                group.append(sentence_id)
        if group:
            group.sort(key=lambda sid: positions.get(sid, 10**9))
            groups.append(group)
    return groups


def ranking_frasi_da_chunk(
    ranked_chunk_ids: Sequence[str],
    chunk_sentences: Dict[str, List[str]],
) -> List[str]:
    """Compatibility flattening of the tie-aware sentence ranking."""
    return [
        sentence_id
        for group in ranking_gruppi_frasi_da_chunk(ranked_chunk_ids, chunk_sentences)
        for sentence_id in group
    ]


# ============================================================
# Engine
# ============================================================


class GroundTruthAlignmentEngine:
    """Indice delle frasi originali e allineamento ai chunk.

    Uso tipico::

        engine = GroundTruthAlignmentEngine(campioni)
        result = engine.align(question_id=idx, chunks=nodi)
        risultato.sentence_ranking(retrieved_chunk_ids)

    ``campioni`` può essere una lista di ``DatasetSample`` o di dict/righe HF
    con ``documents_sentences`` e ``all_relevant_sentence_keys``.
    """

    def __init__(self, samples: Iterable[Any]):
        self.samples: List[Any] = list(samples)
        self.sentences_by_question: Dict[str, List[SentenceRecord]] = {}
        self.gold_by_question: Dict[str, List[str]] = {}
        self.utilized_by_question: Dict[str, List[str]] = {}
        self.sentences_by_index: Dict[int, List[SentenceRecord]] = {}
        self.gold_by_index: Dict[int, List[str]] = {}
        self.utilized_by_index: Dict[int, List[str]] = {}
        self._index()

    # ---------- costruzione indice ----------

    def _index(self) -> None:
        for idx, sample in enumerate(self.samples):
            qkey = _question_key(sample, idx)
            sentences = self._estrai_sentenze(sample, qkey)
            gold = list(dict.fromkeys(str(k) for k in (_campo(sample, "all_relevant_sentence_keys", []) or []) if k not in (None, "")))
            util = list(dict.fromkeys(str(k) for k in (_campo(sample, "all_utilized_sentence_keys", []) or []) if k not in (None, "")))
            self.sentences_by_index[idx] = sentences
            self.gold_by_index[idx] = gold
            self.utilized_by_index[idx] = util
            self.sentences_by_question[qkey] = sentences
            self.gold_by_question[qkey] = gold
            self.utilized_by_question[qkey] = util

    @staticmethod
    def _estrai_sentenze(sample: Any, qkey: str) -> List[SentenceRecord]:
        out: List[SentenceRecord] = []
        documents_sentences = _campo(sample, "documents_sentences", []) or []
        source_documents = _campo(sample, "documents", []) or []
        for doc_idx, doc_sentences in enumerate(documents_sentences):
            doc_sentences = doc_sentences or []
            source_text = (
                str(source_documents[doc_idx])
                if doc_idx < len(source_documents) and source_documents[doc_idx] is not None
                else ""
            )
            norm_source, index_map = normalize_with_map(source_text)
            cursor = 0
            for posizione, item in enumerate(doc_sentences):
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                key, text = item[0], item[1]
                if not isinstance(text, str) or not text.strip():
                    continue
                sentence_id = str(key) if key not in (None, "") else f"{doc_idx}_{posizione}"
                position, end_position, _mode = locate_span(
                    norm_source, collapse_ws(text), cursor
                )
                start, end = source_offsets(index_map, position, end_position)
                if position is not None:
                    # Keep searching forward: sentences are sequential but an
                    # anchored span may end inside the next sentence.
                    cursor = position + 1
                out.append(
                    SentenceRecord(
                        sentence_id=sentence_id,
                        document_id=f"{qkey}_d{doc_idx}",
                        question_id=qkey,
                        doc_idx=doc_idx,
                        sentence_text=text,
                        original_position=posizione,
                        metadata={"source": "documents_sentences"},
                        source_start=start,
                        source_end=end,
                    )
                )
        return out

    # ---------- allineamento ----------

    def sentence_records(self, question_id: Any) -> List[SentenceRecord]:
        return self.sentences_by_question.get(str(question_id), [])

    def align_index(
        self,
        sample_index: int,
        chunks: Sequence[Any],
        gold_variant: Optional[Mapping[str, Any]] = None,
    ) -> AlignmentResult:
        """Align chunks against the task gold or one explicit annotator variant."""
        if not (0 <= sample_index < len(self.samples)):
            raise IndexError(f"Campione {sample_index} non presente")
        qkey = _question_key(self.samples[sample_index], sample_index)
        sentence_records = self.sentences_by_index.get(sample_index, [])
        gold = list(self.gold_by_index.get(sample_index, []))
        utilized = list(self.utilized_by_index.get(sample_index, []))
        if gold_variant is not None:
            gold = [str(key) for key in (gold_variant.get("relevant_sentence_ids") or [])]
            utilized = [str(key) for key in (gold_variant.get("utilized_sentence_ids") or [])]
            variant_sentences = gold_variant.get("documents_sentences")
            if variant_sentences is not None:
                variant_sample = {
                    "documents": _campo(self.samples[sample_index], "documents", []) or [],
                    "documents_sentences": variant_sentences,
                }
                sentence_records = self._estrai_sentenze(variant_sample, qkey)
        return self._align_records(qkey, sentence_records, gold, utilized, chunks)

    def align(self, question_id: Any, chunks: Sequence[Any]) -> AlignmentResult:
        """Allinea i chunk di una domanda alle frasi originali.

        ``chunks`` può contenere ``ChunkRecord``, nodi LlamaIndex o dict con
        almeno ``chunk_id`` e ``text``. La provenienza della domanda è letta da
        ``question_id`` (indice o sample id).
        """
        qkey = str(question_id)
        return self._align_records(
            qkey,
            self.sentence_records(qkey),
            list(self.gold_by_question.get(qkey, [])),
            list(self.utilized_by_question.get(qkey, [])),
            chunks,
        )

    def _align_records(
        self,
        qkey: str,
        sentence_records: List[SentenceRecord],
        gold: List[str],
        utilized: List[str],
        chunks: Sequence[Any],
        intervalli_per_frase: Optional[Dict[
            str,
            List[Tuple[int, int]]
        ]] = None,
    ) -> AlignmentResult:
        intervalli_per_frase = intervalli_per_frase or {}
        per_documento: Dict[int, List[SentenceRecord]] = {}
        for sentence in sentence_records:
            per_documento.setdefault(sentence.doc_idx, []).append(sentence)

        # Prefiltro esatto: un match parziale richiede almeno un blocco
        # contiguo di ``min_match_tokens`` token comuni, quindi almeno un
        # k-gramma comune. Se non c'è, ``abbina_frase_a_chunk`` darebbe "none"
        # e possiamo evitare SequenceMatcher (la parte costosa). I k-grammi
        # sono calcolati una volta per frase e una volta per chunk.
        kgram_frasi: Dict[str, Tuple[int, frozenset]] = {}
        for sentence in sentence_records:
            tokens = _token(sentence.sentence_text)
            k = _min_match_tokens(len(tokens))
            kgram_frasi[sentence.sentence_id] = (k, _kgrammi(tokens, k))

        chunk_records: List[ChunkRecord] = []
        sentence_to_chunks: Dict[str, List[str]] = {}
        unmatched: List[str] = []

        for raw in chunks:
            cr = _coerce_chunk(raw, qkey)
            candidate = per_documento.get(cr.doc_idx, [])
            chunk_tokens = _token(cr.text)
            chunk_kgram: Dict[int, frozenset] = {}
            matches: Dict[str, Dict[str, Any]] = {}
            for sentence in candidate:
                k, grams = kgram_frasi[sentence.sentence_id]
                if grams:
                    if k not in chunk_kgram:
                        chunk_kgram[k] = _kgrammi(chunk_tokens, k)
                    if not (grams & chunk_kgram[k]):
                        continue
                esito = abbina_frase_a_chunk(cr.text, sentence.sentence_text)
                if esito["status"] != "none":
                    matches[sentence.sentence_id] = esito

            # Preferisci i match pieni; i parziali restano solo come
            # documentazione della frammentazione.
            pieni = [sid for sid, m in matches.items() if m["status"] == "full"]
            parziali = [
                sid
                for sid, m in matches.items()
                if m["status"] == "partial"
            ]
            cr.sentence_ids = sorted(
                set(pieni),
                key=lambda sid: _posizione_sentence(sentence_records, sid),
            )
            cr.sentence_matches = matches
            if not matches:
                unmatched.append(cr.chunk_id)
            for sid, match in matches.items():
                if match["status"] != "none":
                    sentence_to_chunks.setdefault(
                        sid, []
                    ).append(cr.chunk_id)
                    intervalli_per_frase.setdefault(
                        sid, []
                    ).extend(
                        match.get("matched_intervals", [])
                    )
            chunk_records.append(cr)

        # Frasi gold non mappate a nessun chunk: mapping fallito, non gold
        # automatico.
        all_mapped = set(sentence_to_chunks)
        sentence_coverage_by_id = {}
        for sentence in sentence_records:
            sid = sentence.sentence_id
            intervals = _merge_intervalli(
                intervalli_per_frase.get(sid, [])
            )
            total_tokens = len(_token(sentence.sentence_text))
            covered_tokens = sum(
                end - start
                for start, end in intervals
            )
            coverage = (
                min(covered_tokens / total_tokens, 1.0)
                if total_tokens
                else 0.0
            )
            sentence_coverage_by_id[sid] = coverage

        from collections import Counter
        sentence_id_counts = Counter(sentence.sentence_id for sentence in sentence_records)
        ambiguous_gold = sorted(
            sid for sid in gold if sentence_id_counts.get(sid, 0) > 1
        )
        unmapped_gold = [
            sid
            for sid in gold
            if sentence_coverage_by_id.get(sid, 0.0) == 0.0
        ]
        unaligned = [
            s.sentence_id for s in sentence_records if s.sentence_id not in all_mapped
        ]
        missing_gold_records = sorted(
            sid for sid in gold if sentence_id_counts.get(sid, 0) == 0
        )
        # A gold annotation is evaluable only when every referenced sentence
        # identifies exactly one source sentence. A valid source gold key that
        # no chunk can represent remains evaluable: that is a chunking failure,
        # not an annotation failure.
        evaluable = (
            bool(gold)
            and bool(sentence_records)
            and not ambiguous_gold
            and not missing_gold_records
        )
        reason = None
        if not gold:
            reason = "no_relevant_sentence_annotations"
        elif not sentence_records:
            reason = "no_original_sentences"
        elif ambiguous_gold:
            reason = "ambiguous_duplicate_gold_sentence_ids"
        elif missing_gold_records:
            reason = "gold_sentence_ids_not_present_in_source_annotations"
        return AlignmentResult(
            question_id=qkey,
            chunks=chunk_records,
            sentence_records=sentence_records,
            gold_sentence_ids=gold,
            utilized_sentence_ids=utilized,
            sentence_to_chunks=sentence_to_chunks,
            unmatched_chunk_ids=unmatched,
            unmapped_gold_sentence_ids=unmapped_gold,
            unaligned_sentence_ids=unaligned,
            evaluable=evaluable,
            reason=reason,
            sentence_coverage_by_id=sentence_coverage_by_id,
            ambiguous_gold_sentence_ids=ambiguous_gold,
        )


def _question_key(sample: Any, idx: int) -> str:
    sid = _campo(sample, "id", None)
    if sid not in (None, ""):
        return str(sid)
    if isinstance(sample, DatasetSample):
        return str(sample.sample_id or idx)
    return str(idx)


def _posizione_sentence(sentences: Sequence[SentenceRecord], sentence_id: str) -> int:
    for s in sentences:
        if s.sentence_id == sentence_id:
            return s.original_position
    return 10**9

def _merge_intervalli(
    intervalli: List[Tuple[int, int]]
) -> List[Tuple[int, int]]:
    if not intervalli:
        return []
    intervalli = sorted((start, end) for start, end in intervalli)
    merged = [intervalli[0]]
    for start, end in intervalli[1:]:
        if start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (
                merged[-1][0],
                max(merged[-1][1], end),
            )
    return merged


def _coerce_chunk(raw: Any, qkey: str) -> ChunkRecord:
    """Normalizza nodi LlamaIndex, dict o ChunkRecord in ``ChunkRecord``."""
    if isinstance(raw, ChunkRecord):
        raw.question_id = raw.question_id or qkey
        return raw
    if isinstance(raw, dict):
        metadata = raw.get("metadata") or {}
        chunk_id = str(raw.get("chunk_id") or metadata.get("chunk_id") or "")
        text = str(raw.get("text") or raw.get("content") or "")
        doc_idx = int(raw.get("doc_idx", metadata.get("doc_idx", 0)) or 0)
        question_id = str(raw.get("question_id", metadata.get("question_id", qkey)))
        return ChunkRecord(
            chunk_id=chunk_id,
            document_id=str(
                raw.get("document_id")
                or metadata.get("document_id")
                or f"{question_id}_d{doc_idx}"
            ),
            question_id=question_id,
            doc_idx=doc_idx,
            text=text,
            original_position=raw.get("original_position"),
            chunker=str(raw.get("chunker", "")),
            chunker_params=dict(raw.get("chunker_params") or {}),
            metadata=dict(metadata),
        )

    # Nodo LlamaIndex
    metadata = dict(getattr(raw, "metadata", {}) or {})
    chunk_id = str(metadata.get("chunk_id") or getattr(raw, "node_id", ""))
    text = ""
    if hasattr(raw, "get_content"):
        text = raw.get_content()
    elif hasattr(raw, "text"):
        text = str(raw.text)
    doc_idx = int(metadata.get("doc_idx", 0) or 0)
    question_id = str(metadata.get("question_id", qkey))
    return ChunkRecord(
        chunk_id=chunk_id,
        document_id=str(
            metadata.get("document_id") or f"{question_id}_d{doc_idx}"
        ),
        question_id=question_id,
        doc_idx=doc_idx,
        text=text,
        original_position=metadata.get("original_position"),
        chunker=str(metadata.get("chunker", "")),
        chunker_params=dict(metadata.get("chunker_params") or {}),
        metadata=metadata,
    )
