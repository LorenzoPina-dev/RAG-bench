"""Analisi statica di tutte le partizioni RAGBench.

Lo script serve a scegliere configurazioni di test non banali. Per ogni
coppia ``config``/``split`` calcola:

* numero di domande, documenti, frasi del corpus e loro lunghezze;
* numero di domande con annotazioni gold, frasi gold, documenti gold;
* lunghezza media delle frasi gold e rapporto gold/corpus;
* stima dei chunk prodotti da diversi ``chunk_size``/``overlap``;
* saturazione del retrieval: quanti chunk ha il corpus rispetto a K;
* raccomandazioni su chunk size e K per mantenere le metriche discriminative.

Uso tipico::

    uv run python analizza_dataset.py --max-questions 500
    uv run python analizza_dataset.py --configs techqa,cuad --splits test
    uv run python analizza_dataset.py --token-estimator tiktoken --save-details

Gli output principali finiscono in ``results/dataset_analysis``:
``summary.csv``, ``summary.json``, ``summary.md``, ``recommendations.csv`` e
i grafici in ``plots/``. La cache per partizione permette di riprendere un
run interrotto senza rianalizzare le partizioni gia' completate.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

from ragbench.chunking import split_frasi
from ragbench.config import ALL_RAGBENCH_CONFIGS, RAGBENCH_DATASET_ID, RAGBENCH_REVISION, RANDOM_SEED
from ragbench.datasets.content_identity import content_hash, identity_hash
from ragbench.storage import content_cache
from ragbench.datasets.loader import normalizza_campione, seleziona_indici

PROFILE_VERSION = 2
DEFAULT_CHUNK_SIZES = (64, 128, 256, 512, 1024)
DEFAULT_TOP_KS = (5, 10, 20)
DEFAULT_OVERLAP_RATIO = 0.25
DEFAULT_REFERENCE_CHUNK_SIZE = 512

_PAROLA_RE = re.compile(r"\w+", re.UNICODE)


# ============================================================
# Utility numeriche
# ============================================================


_TEXT_METRIC_MEMORY: dict[tuple[str, str], int] = {}


def _cached_text_integer_metric(
    category: str, text: str, compute: Any, *, metric_version: int = 1
) -> int:
    value = str(text or "")
    if not value:
        return 0
    from ragbench.datasets.content_identity import content_hash

    digest = content_hash(value)
    memory_key = (category, digest)
    if memory_key in _TEXT_METRIC_MEMORY:
        return _TEXT_METRIC_MEMORY[memory_key]
    cache_key = {
        "text_hash": digest,
        "metric": category,
        "metric_version": metric_version,
        **(
            {"tokenizer": "tiktoken_cl100k_base"}
            if category == "tiktoken_cl100k_token_count"
            else {}
        ),
    }
    cached = content_cache.load_analysis_artifact("dataset_text_metric", cache_key)
    if isinstance(cached, int) and cached >= 0:
        result = cached
    else:
        result = int(compute(value))
        content_cache.save_analysis_artifact("dataset_text_metric", cache_key, result)
    _TEXT_METRIC_MEMORY[memory_key] = result
    return result


def conta_parole(testo: str) -> int:
    """Numero di parole regex, con riuso per testo identico."""
    return _cached_text_integer_metric(
        "unicode_word_count", str(testo or ""),
        lambda value: len(_PAROLA_RE.findall(value)),
    )


def conta_frasi_stimate(testo: str) -> int:
    """Numero di frasi prodotto dallo splitter condiviso, persistente per testo."""
    return _cached_text_integer_metric(
        "split_frasi_count", str(testo or ""),
        lambda value: len(split_frasi(value)),
    )


def cached_recursive_chunk_counts(
    samples: Sequence[Any],
    chunk_sizes: Sequence[int],
    *,
    overlap_ratio: float = 0.20,
    dataset_id: str | None = None,
    dataset: str | None = None,
    split: str | None = None,
    revision: str | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Count real recursive chunks with per-cohort, task and document caches.

    The warm cohort lookup uses only the pinned dataset identity and ordered
    task IDs: it returns before reading or hashing document text. When the grid
    changes, a persisted task->document-hashes manifest avoids re-hashing the
    corpus, and unique document/config counts are reused independently.
    """
    task_ids = [
        str(getattr(sample, "task_id", "") or getattr(sample, "sample_id", ""))
        for sample in samples
    ]
    cache_key = {
        "dataset_id": dataset_id,
        "dataset": dataset,
        "split": split,
        "dataset_revision": revision,
        "ordered_task_ids": task_ids,
        "task_count": len(samples),
        "chunk_sizes": [int(size) for size in chunk_sizes],
        "overlap_ratio": float(overlap_ratio),
        "chunker": "recursive",
        "chunk_count_metric_version": 2,
    }
    cached_cohort = content_cache.load_analysis_artifact(
        "study_recursive_chunk_counts", cache_key
    )
    if isinstance(cached_cohort, dict):
        counts = cached_cohort.get("chunk_counts")
        stats = cached_cohort.get("cache_stats")
        if isinstance(counts, dict) and isinstance(stats, dict):
            return counts, {
                **stats,
                "cohort_cache_hit": True,
                "documents_chunked_this_call": 0,
            }

    unique_documents: dict[str, str] = {}
    task_documents: dict[str, list[str]] = {}
    task_manifest_hits = 0
    for sample, task_id in zip(samples, task_ids):
        texts = [
            str(raw_text or "")
            for raw_text in (getattr(sample, "documents", None) or [])
            if str(raw_text or "").strip()
        ]
        task_manifest_key = {
            "dataset_id": dataset_id,
            "dataset": dataset,
            "split": split,
            "dataset_revision": revision,
            "task_id": task_id,
            "task_document_manifest_version": 1,
        }
        cached_hashes = content_cache.load_analysis_artifact(
            "study_task_document_hashes", task_manifest_key
        )
        if (
            isinstance(cached_hashes, list)
            and len(cached_hashes) == len(texts)
            and all(isinstance(value, str) and value for value in cached_hashes)
        ):
            hashes = list(cached_hashes)
            task_manifest_hits += 1
        else:
            hashes = [content_hash(text) for text in texts]
            content_cache.save_analysis_artifact(
                "study_task_document_hashes", task_manifest_key, hashes
            )
        task_documents[task_id] = hashes
        for digest, text in zip(hashes, texts):
            unique_documents.setdefault(digest, text)

    chunk_counts: dict[str, dict[str, int]] = {}
    per_size_stats: dict[str, dict[str, int]] = {}
    for raw_size in chunk_sizes:
        size = int(raw_size)
        overlap = round(size * float(overlap_ratio))
        document_counts: dict[str, int] = {}
        missing: list[str] = []
        for digest in unique_documents:
            document_key = {
                "document_hash": digest,
                "chunker": "recursive",
                "chunk_size": size,
                "chunk_overlap": overlap,
                "splitter_metric_version": 1,
            }
            cached_count = content_cache.load_analysis_artifact(
                "study_recursive_document_chunk_count", document_key
            )
            if isinstance(cached_count, int) and cached_count >= 0:
                document_counts[digest] = cached_count
            else:
                missing.append(digest)

        if missing:
            from llama_index.core.schema import Document
            from ragbench.chunking import crea_splitter

            splitter = crea_splitter(
                "recursive", chunk_size=size, chunk_overlap=overlap
            )
            for digest in missing:
                nodes = splitter.get_nodes_from_documents([
                    Document(text=unique_documents[digest])
                ])
                count = len(nodes)
                document_counts[digest] = count
                content_cache.save_analysis_artifact(
                    "study_recursive_document_chunk_count",
                    {
                        "document_hash": digest,
                        "chunker": "recursive",
                        "chunk_size": size,
                        "chunk_overlap": overlap,
                        "splitter_metric_version": 1,
                    },
                    count,
                )

        chunk_counts[str(size)] = {
            task_id: sum(document_counts[digest] for digest in hashes)
            for task_id, hashes in task_documents.items()
        }
        per_size_stats[str(size)] = {
            "unique_source_documents": len(unique_documents),
            "document_cache_hits": len(unique_documents) - len(missing),
            "document_cache_misses": len(missing),
        }

    stats: dict[str, Any] = {
        "cohort_cache_hit": False,
        "task_document_manifest_hits": task_manifest_hits,
        "task_document_manifest_misses": len(samples) - task_manifest_hits,
        "unique_source_documents": len(unique_documents),
        "by_chunk_size": per_size_stats,
        "documents_chunked_this_call": sum(
            item["document_cache_misses"] for item in per_size_stats.values()
        ),
    }
    content_cache.save_analysis_artifact(
        "study_recursive_chunk_counts",
        cache_key,
        {"chunk_counts": chunk_counts, "cache_stats": stats},
    )
    return chunk_counts, stats


def conta_token_stimati(testo: str, estimator: str = "approx") -> int:
    """Token stimati.

    ``approx`` usa ~4 caratteri per token: e' veloce ed e' sufficiente per
    stimare quanti chunk produce un documento. ``tiktoken`` usa lo stesso
    tokenizer dei chunker ed e' piu' preciso ma piu' lento.
    """
    if not testo:
        return 0
    if estimator == "approx":
        return max(1, math.ceil(len(str(testo)) / 4))
    if estimator == "tiktoken":
        from ragbench.chunking import conta_token

        return _cached_text_integer_metric(
            "tiktoken_cl100k_token_count",
            str(testo),
            lambda value: conta_token(value),
        )
    raise ValueError(f"Token estimator sconosciuto: {estimator}")


def stima_num_chunk(n_tokens: int, chunk_size: int, overlap: int) -> int:
    """Numero di chunk prodotti da un testo con ``n_tokens``.

    Modello a finestra scorrevole con passo ``chunk_size - overlap``. Un testo
    vuoto produce zero chunk; un testo piu' corto del chunk produce un chunk.
    """
    if n_tokens <= 0 or chunk_size <= 0:
        return 0
    if n_tokens <= chunk_size:
        return 1
    passo = max(1, chunk_size - max(0, overlap))
    return 1 + math.ceil((n_tokens - chunk_size) / passo)


def _overlap_per(chunk_size: int, ratio: float) -> int:
    overlap = int(round(chunk_size * ratio))
    return max(0, min(overlap, chunk_size - 1))


def _hash_text(testo: str) -> str:
    return hashlib.blake2b(str(testo).encode("utf-8"), digest_size=8).hexdigest()


def _p90(valori: Sequence[float]) -> Optional[float]:
    if not valori:
        return None
    ordinati = sorted(valori)
    indice = max(0, math.ceil(0.9 * len(ordinati)) - 1)
    return float(ordinati[indice])


def _media(valori: Sequence[float]) -> Optional[float]:
    if not valori:
        return None
    return float(sum(valori) / len(valori))


def _mediana(valori: Sequence[float]) -> Optional[float]:
    if not valori:
        return None
    return float(statistics.median(valori))


def _serie(valori: Sequence[float], prefisso: str) -> Dict[str, Optional[float]]:
    """Statistiche descrittive con nomi coerenti per CSV/JSON."""
    return {
        f"avg_{prefisso}": _media(valori),
        f"median_{prefisso}": _mediana(valori),
        f"p90_{prefisso}": _p90(valori),
        f"max_{prefisso}": float(max(valori)) if valori else None,
        f"min_{prefisso}": float(min(valori)) if valori else None,
    }


# ============================================================
# Profilo di una singola domanda
# ============================================================


def profilo_domanda(
    record: Dict[str, Any],
    sample_id: str,
    chunk_sizes: Sequence[int] = DEFAULT_CHUNK_SIZES,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
    top_ks: Sequence[int] = DEFAULT_TOP_KS,
    token_estimator: str = "approx",
) -> Dict[str, Any]:
    """Calcola le statistiche di una domanda senza costruire indici."""
    sample = normalizza_campione(record, sample_id=sample_id)
    documenti = sample.documents
    frasi = list(sample.metadata.get("sentences", []) or [])

    # Frasi raggruppate per documento. Se il dataset non fornisce
    # ``documents_sentences`` si usa lo splitter del progetto come fallback.
    frasi_per_doc: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for frase in frasi:
        frasi_per_doc[int(frase.get("doc_idx", 0))].append(frase)

    doc_tokens: List[int] = []
    doc_chars: List[int] = []
    doc_words: List[int] = []
    doc_sentences: List[int] = []
    doc_hashes: List[str] = []
    for doc_idx, testo in enumerate(documenti):
        doc_chars.append(len(testo))
        doc_words.append(conta_parole(testo))
        doc_tokens.append(conta_token_stimati(testo, token_estimator))
        doc_hashes.append(_hash_text(testo))
        if frasi_per_doc.get(doc_idx):
            doc_sentences.append(len(frasi_per_doc[doc_idx]))
        else:
            doc_sentences.append(conta_frasi_stimate(testo))

    # Corpus usato per le statistiche: i documenti. Se mancano ma ci sono
    # frasi annotate, si usa il testo delle frasi per non perdere il campione.
    if documenti:
        corpus_chars = sum(doc_chars)
        corpus_words = sum(doc_words)
        corpus_tokens = sum(doc_tokens)
        corpus_sentences = sum(doc_sentences)
    else:
        testo_frasi = " ".join(f["sentence_text"] for f in frasi if f.get("sentence_text"))
        corpus_chars = len(testo_frasi)
        corpus_words = conta_parole(testo_frasi)
        corpus_tokens = conta_token_stimati(testo_frasi, token_estimator)
        corpus_sentences = len(frasi)

    by_sentence_id: Dict[str, Dict[str, Any]] = {}
    for frase in frasi:
        by_sentence_id.setdefault(str(frase["sentence_id"]), frase)

    relevant_keys = [str(k) for k in sample.relevant_sentence_ids]
    utilized_keys = [str(k) for k in sample.utilized_sentence_ids]
    relevant_set = set(relevant_keys)
    utilized_set = set(utilized_keys)
    matched_relevant = relevant_set & set(by_sentence_id)
    matched_utilized = utilized_set & set(by_sentence_id)

    gold_by_doc: Dict[int, int] = defaultdict(int)
    gold_words: List[int] = []
    gold_chars: List[int] = []
    gold_tokens: List[int] = []
    for sentence_id in matched_relevant:
        frase = by_sentence_id[sentence_id]
        testo = str(frase.get("sentence_text") or "")
        gold_by_doc[int(frase.get("doc_idx", 0))] += 1
        gold_words.append(conta_parole(testo))
        gold_chars.append(len(testo))
        gold_tokens.append(conta_token_stimati(testo, token_estimator))

    n_gold = len(matched_relevant)
    gold_ratio = (n_gold / corpus_sentences) if corpus_sentences else 0.0
    utilized_gold = len(utilized_set & relevant_set)

    profilo: Dict[str, Any] = {
        "config": sample.metadata.get("dataset_name"),
        "sample_id": sample.sample_id,
        "question": sample.question,
        "answer": sample.original_generated_response,
        "question_words": conta_parole(sample.question),
        "answer_words": conta_parole(sample.original_generated_response),
        "answer_chars": len(sample.original_generated_response),
        "answer_tokens": conta_token_stimati(sample.original_generated_response, token_estimator),
        "n_documents": len(documenti),
        "n_sentences": corpus_sentences,
        "corpus_chars": corpus_chars,
        "corpus_words": corpus_words,
        "corpus_tokens": corpus_tokens,
        "n_relevant_keys": len(relevant_keys),
        "n_matched_relevant": n_gold,
        "n_missing_relevant": len(relevant_set - set(by_sentence_id)),
        "n_utilized_keys": len(utilized_keys),
        "n_matched_utilized": len(matched_utilized),
        "n_utilized_gold": utilized_gold,
        "n_gold_sentences": n_gold,
        "n_gold_documents": len(gold_by_doc),
        "gold_sentence_ratio": gold_ratio,
        "gold_sentence_words_sum": sum(gold_words),
        "gold_sentence_chars_sum": sum(gold_chars),
        "gold_sentence_tokens_sum": sum(gold_tokens),
        "gold_sentence_words": gold_words,
        "gold_sentence_chars": gold_chars,
        "gold_sentence_tokens": gold_tokens,
        "doc_tokens": doc_tokens,
        "doc_chars": doc_chars,
        "doc_words": doc_words,
        "doc_sentences": doc_sentences,
        "doc_hashes": doc_hashes,
        "question_hash": _hash_text(sample.question),
        "answer_hash": _hash_text(sample.original_generated_response),
        "n_empty_question": int(not sample.question.strip()),
        "n_empty_answer": int(not sample.original_generated_response.strip()),
        "n_empty_documents": sum(1 for d in documenti if not str(d).strip()),
    }

    for chunk_size in chunk_sizes:
        overlap = _overlap_per(chunk_size, overlap_ratio)

        if doc_tokens:
            chunks = sum(
                stima_num_chunk(tokens, chunk_size, overlap) for tokens in doc_tokens
            )
        else:
            chunks = stima_num_chunk(corpus_tokens, chunk_size, overlap)

        gold_chunks_min = 0
        gold_chunks_max = 0
        gold_chunks_est = 0
        for doc_idx, n_gold_doc in gold_by_doc.items():
            if doc_idx < len(doc_tokens):
                n_tokens_doc = doc_tokens[doc_idx]
                n_frasi_doc = doc_sentences[doc_idx] or 1
            else:
                # Frase gold senza documento corrispondente: stima prudente.
                n_tokens_doc = max(1, corpus_tokens // max(1, len(doc_tokens) or 1))
                n_frasi_doc = corpus_sentences or 1
            chunks_doc = stima_num_chunk(n_tokens_doc, chunk_size, overlap)
            if chunks_doc <= 0:
                continue
            gold_chunks_min += 1
            gold_chunks_max += chunks_doc
            quota = min(1.0, n_gold_doc / max(1, n_frasi_doc))
            gold_chunks_est += max(1, min(chunks_doc, math.ceil(quota * chunks_doc)))

        profilo[f"chunks_{chunk_size}"] = chunks
        profilo[f"gold_chunks_min_{chunk_size}"] = gold_chunks_min
        profilo[f"gold_chunks_max_{chunk_size}"] = gold_chunks_max
        profilo[f"gold_chunks_est_{chunk_size}"] = gold_chunks_est
        for k in top_ks:
            profilo[f"trivial_{chunk_size}_k{k}"] = int(chunks <= k)
            profilo[f"trivial_gold_{chunk_size}_k{k}"] = int(gold_chunks_est <= k)

    return profilo


# ============================================================
# Accumulatore di partizione
# ============================================================


@dataclass
class PartitionAccumulator:
    """Aggrega i profili di una partizione in una riga di summary."""

    config: str
    split: str
    chunk_sizes: Sequence[int] = DEFAULT_CHUNK_SIZES
    top_ks: Sequence[int] = DEFAULT_TOP_KS
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO
    reference_chunk_size: int = DEFAULT_REFERENCE_CHUNK_SIZE
    token_estimator: str = "approx"
    save_details: bool = False

    n_questions: int = 0
    n_empty_questions: int = 0
    n_empty_answers: int = 0
    n_empty_documents: int = 0
    n_documents: int = 0
    n_corpus_sentences: int = 0
    n_corpus_chars: int = 0
    n_corpus_words: int = 0
    n_corpus_tokens: int = 0
    n_annotation_questions: int = 0
    n_gold_questions: int = 0
    n_gold_sentences: int = 0
    n_utilized_questions: int = 0
    n_relevant_keys: int = 0
    n_missing_relevant_keys: int = 0
    n_utilized_keys: int = 0
    n_matched_utilized: int = 0
    n_utilized_gold: int = 0

    per_question: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    doc_tokens: List[float] = field(default_factory=list)
    doc_chars: List[float] = field(default_factory=list)
    doc_words: List[float] = field(default_factory=list)
    doc_sentences: List[float] = field(default_factory=list)
    gold_sentence_words: List[float] = field(default_factory=list)
    gold_sentence_chars: List[float] = field(default_factory=list)
    gold_sentence_tokens: List[float] = field(default_factory=list)
    unique_questions: set = field(default_factory=set)
    unique_documents: set = field(default_factory=set)
    details: List[Dict[str, Any]] = field(default_factory=list)

    def add(self, profilo: Dict[str, Any]) -> None:
        self.n_questions += 1
        self.n_empty_questions += int(profilo["n_empty_question"])
        self.n_empty_answers += int(profilo["n_empty_answer"])
        self.n_empty_documents += int(profilo["n_empty_documents"])
        self.n_documents += int(profilo["n_documents"])
        self.n_corpus_sentences += int(profilo["n_sentences"])
        self.n_corpus_chars += int(profilo["corpus_chars"])
        self.n_corpus_words += int(profilo["corpus_words"])
        self.n_corpus_tokens += int(profilo["corpus_tokens"])
        self.n_relevant_keys += int(profilo["n_relevant_keys"])
        self.n_missing_relevant_keys += int(profilo["n_missing_relevant"])
        self.n_utilized_keys += int(profilo["n_utilized_keys"])
        self.n_matched_utilized += int(profilo["n_matched_utilized"])
        self.n_utilized_gold += int(profilo["n_utilized_gold"])
        if profilo["n_relevant_keys"]:
            self.n_annotation_questions += 1
        if profilo["n_gold_sentences"]:
            self.n_gold_questions += 1
            self.per_question["gold_sentences_when_gold"].append(profilo["n_gold_sentences"])
            self.per_question["gold_sentence_ratio_when_gold"].append(
                profilo["gold_sentence_ratio"]
            )
        if profilo["n_utilized_keys"]:
            self.n_utilized_questions += 1

        self.n_gold_sentences += int(profilo["n_gold_sentences"])
        for chiave in (
            "n_documents",
            "n_sentences",
            "corpus_chars",
            "corpus_words",
            "corpus_tokens",
            "question_words",
            "answer_words",
            "answer_chars",
            "answer_tokens",
            "n_gold_sentences",
            "n_gold_documents",
            "gold_sentence_ratio",
        ):
            self.per_question[chiave].append(profilo[chiave])

        self.doc_tokens.extend(profilo["doc_tokens"])
        self.doc_chars.extend(profilo["doc_chars"])
        self.doc_words.extend(profilo["doc_words"])
        self.doc_sentences.extend(profilo["doc_sentences"])
        self.gold_sentence_words.extend(profilo["gold_sentence_words"])
        self.gold_sentence_chars.extend(profilo["gold_sentence_chars"])
        self.gold_sentence_tokens.extend(profilo["gold_sentence_tokens"])
        self.unique_questions.add(profilo["question_hash"])
        self.unique_documents.update(profilo["doc_hashes"])

        for chunk_size in self.chunk_sizes:
            self.per_question[f"chunks_{chunk_size}"].append(profilo[f"chunks_{chunk_size}"])
            if profilo["n_gold_sentences"]:
                self.per_question[f"gold_chunks_est_{chunk_size}"].append(
                    profilo[f"gold_chunks_est_{chunk_size}"]
                )
            self.per_question[f"gold_chunk_fraction_{chunk_size}"].append(
                profilo[f"gold_chunks_est_{chunk_size}"]
                / profilo[f"chunks_{chunk_size}"]
                if profilo[f"chunks_{chunk_size}"]
                else 0.0
            )
            for k in self.top_ks:
                self.per_question[f"trivial_{chunk_size}_k{k}"].append(
                    profilo[f"trivial_{chunk_size}_k{k}"]
                )
                self.per_question[f"trivial_gold_{chunk_size}_k{k}"].append(
                    profilo[f"trivial_gold_{chunk_size}_k{k}"]
                )

        if self.save_details:
            self.details.append(
                {
                    chiave: valore
                    for chiave, valore in profilo.items()
                    if not isinstance(valore, list)
                }
            )

    def summary(self) -> Dict[str, Any]:
        if not self.chunk_sizes:
            raise ValueError("chunk_sizes vuoto")
        ref = self.reference_chunk_size
        if ref not in self.chunk_sizes:
            ref = min(
                self.chunk_sizes,
                key=lambda size: abs(size - self.reference_chunk_size),
            )

        totale_frasi = self.n_corpus_sentences
        totale_documenti = self.n_documents
        totale_gold = self.n_gold_sentences
        gold_ratio = (
            self.n_gold_sentences / self.n_questions if self.n_questions else 0.0
        )

        record: Dict[str, Any] = {
            "status": "ok",
            "config": self.config,
            "split": self.split,
            "n_questions": self.n_questions,
            "n_empty_questions": self.n_empty_questions,
            "n_empty_answers": self.n_empty_answers,
            "n_empty_documents": self.n_empty_documents,
            "n_documents": self.n_documents,
            "n_unique_documents": len(self.unique_documents),
            "document_reuse_ratio": (
                1.0 - len(self.unique_documents) / self.n_documents
                if self.n_documents
                else 0.0
            ),
            "n_unique_questions": len(self.unique_questions),
            "duplicate_question_ratio": (
                1.0 - len(self.unique_questions) / self.n_questions
                if self.n_questions
                else 0.0
            ),
            "n_corpus_sentences": self.n_corpus_sentences,
            "n_questions_with_documents": sum(
                1 for n in self.per_question["n_documents"] if n > 0
            ),
            "n_questions_with_sentences": sum(
                1 for n in self.per_question["n_sentences"] if n > 0
            ),
            "n_annotation_questions": self.n_annotation_questions,
            "annotation_question_ratio": (
                self.n_annotation_questions / self.n_questions if self.n_questions else 0.0
            ),
            "n_gold_questions": self.n_gold_questions,
            "gold_question_ratio": (
                self.n_gold_questions / self.n_questions if self.n_questions else 0.0
            ),
            "n_gold_sentences": self.n_gold_sentences,
            "avg_gold_sentences_per_question": gold_ratio,
            "n_missing_relevant_keys": self.n_missing_relevant_keys,
            "relevant_key_mapping_ratio": (
                (self.n_relevant_keys - self.n_missing_relevant_keys) / self.n_relevant_keys
                if self.n_relevant_keys
                else None
            ),
            "n_utilized_questions": self.n_utilized_questions,
            "n_utilized_keys": self.n_utilized_keys,
            "n_matched_utilized": self.n_matched_utilized,
            "n_utilized_gold": self.n_utilized_gold,
            "utilized_gold_ratio": (
                self.n_utilized_gold / self.n_matched_utilized
                if self.n_matched_utilized
                else None
            ),
            "total_corpus_chars": self.n_corpus_chars,
            "total_corpus_words": self.n_corpus_words,
            "total_corpus_tokens": self.n_corpus_tokens,
            "avg_corpus_sentence_words": (
                self.n_corpus_words / totale_frasi if totale_frasi else None
            ),
            "avg_corpus_sentence_chars": (
                self.n_corpus_chars / totale_frasi if totale_frasi else None
            ),
            "avg_corpus_sentence_tokens": (
                self.n_corpus_tokens / totale_frasi if totale_frasi else None
            ),
            "avg_sentences_per_document": (
                totale_frasi / totale_documenti if totale_documenti else None
            ),
            "avg_gold_sentence_words": (
                sum(self.gold_sentence_words) / len(self.gold_sentence_words)
                if self.gold_sentence_words
                else None
            ),
            "avg_gold_sentence_chars": (
                sum(self.gold_sentence_chars) / len(self.gold_sentence_chars)
                if self.gold_sentence_chars
                else None
            ),
            "avg_gold_sentence_tokens": (
                sum(self.gold_sentence_tokens) / len(self.gold_sentence_tokens)
                if self.gold_sentence_tokens
                else None
            ),
            "gold_sentence_token_total": int(sum(self.gold_sentence_tokens)),
            "reference_chunk_size": ref,
            "token_estimator": self.token_estimator,
        }

        statistiche = {}
        statistiche.update(_serie(self.per_question["n_documents"], "documents_per_question"))
        statistiche.update(_serie(self.per_question["n_sentences"], "corpus_sentences"))
        statistiche.update(_serie(self.per_question["corpus_chars"], "corpus_chars"))
        statistiche.update(_serie(self.per_question["corpus_words"], "corpus_words"))
        statistiche.update(_serie(self.per_question["corpus_tokens"], "corpus_tokens"))
        statistiche.update(_serie(self.per_question["question_words"], "question_words"))
        statistiche.update(_serie(self.per_question["answer_words"], "answer_words"))
        statistiche.update(_serie(self.per_question["answer_chars"], "answer_chars"))
        statistiche.update(_serie(self.per_question["answer_tokens"], "answer_tokens"))
        statistiche.update(
            _serie(
                self.per_question["gold_sentences_when_gold"],
                "gold_sentences_per_gold_question",
            )
        )
        statistiche.update(
            _serie(self.per_question["n_gold_documents"], "gold_documents_per_question")
        )
        statistiche.update(
            _serie(self.per_question["gold_sentence_ratio"], "gold_sentence_ratio")
        )
        statistiche.update(_serie(self.doc_tokens, "doc_tokens"))
        statistiche.update(_serie(self.doc_chars, "doc_chars"))
        statistiche.update(_serie(self.doc_words, "doc_words"))
        statistiche.update(_serie(self.doc_sentences, "doc_sentences"))
        statistiche["avg_gold_sentence_ratio_when_gold"] = (
            _media(self.per_question["gold_sentence_ratio_when_gold"])
            if self.per_question.get("gold_sentence_ratio_when_gold")
            else None
        )
        record.update(statistiche)

        for chunk_size in self.chunk_sizes:
            overlap = _overlap_per(chunk_size, self.overlap_ratio)
            record.update(
                _serie(self.per_question[f"chunks_{chunk_size}"], f"chunks_{chunk_size}")
            )
            record[f"overlap_{chunk_size}"] = overlap
            chunks_doc = [
                stima_num_chunk(tokens, chunk_size, overlap) for tokens in self.doc_tokens
            ]
            record[f"avg_chunks_per_document_{chunk_size}"] = _media(chunks_doc)
            record[f"median_chunks_per_document_{chunk_size}"] = _mediana(chunks_doc)
            record[f"p90_chunks_per_document_{chunk_size}"] = _p90(chunks_doc)
            record[f"avg_gold_chunks_est_{chunk_size}"] = _media(
                self.per_question[f"gold_chunks_est_{chunk_size}"]
            )
            record[f"median_gold_chunks_est_{chunk_size}"] = _mediana(
                self.per_question[f"gold_chunks_est_{chunk_size}"]
            )
            record[f"avg_gold_chunk_fraction_{chunk_size}"] = _media(
                self.per_question[f"gold_chunk_fraction_{chunk_size}"]
            )
            n = self.n_questions or 1
            for k in self.top_ks:
                record[f"trivial_rate_{chunk_size}_k{k}"] = (
                    sum(self.per_question[f"trivial_{chunk_size}_k{k}"]) / n
                )
                record[f"trivial_gold_rate_{chunk_size}_k{k}"] = (
                    sum(self.per_question[f"trivial_gold_{chunk_size}_k{k}"]) / n
                )

        return record


# ============================================================
# Raccomandazioni
# ============================================================


def raccomanda(
    summary: Dict[str, Any],
    chunk_sizes: Sequence[int] = DEFAULT_CHUNK_SIZES,
    top_ks: Sequence[int] = DEFAULT_TOP_KS,
    reference_chunk_size: int = DEFAULT_REFERENCE_CHUNK_SIZE,
    overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
) -> Dict[str, Any]:
    """Traduce le statistiche in una raccomandazione operativa."""
    ref = int(summary.get("reference_chunk_size") or reference_chunk_size)
    if ref not in chunk_sizes:
        ref = min(chunk_sizes, key=lambda size: abs(size - reference_chunk_size))

    k_min = min(top_ks)
    k_max = max(top_ks)
    target = max(10, 2 * k_max)
    flags: List[str] = []
    note: List[str] = []

    n_gold = int(summary.get("n_gold_questions") or 0)
    n_questions = int(summary.get("n_questions") or 0)
    med_ref = summary.get(f"median_chunks_{ref}")
    med_docs = summary.get("median_documents_per_question")
    med_sent = summary.get("median_corpus_sentences")
    avg_gold = summary.get("avg_gold_sentences_per_gold_question")

    if n_gold == 0:
        flags.append("no_gold")
        note.append(
            "Nessuna domanda con frase gold mappata: escludere la partizione "
            "dalle metriche di retrieval supervisionate."
        )
    if not med_sent:
        flags.append("no_sentences")
        note.append("Nessuna frase nel corpus: metriche sentence-level non calcolabili.")
    if med_docs is not None and med_docs <= 1:
        flags.append("single_document")
        note.append(
            "Mediana di un solo documento per domanda: verificare che i chunk "
            "siano abbastanza numerosi per rendere significativi MRR/nDCG."
        )
    if med_ref is not None and med_ref <= k_min:
        flags.append("retrieval_trivial")
        note.append(
            f"Mediana di {med_ref:g} chunk per domanda a chunk_size={ref}: con "
            f"K={k_min} il corpus viene quasi interamente recuperato."
        )
    if med_sent is not None and med_sent <= k_min:
        flags.append("sentence_trivial")
        note.append(
            f"Mediana di {med_sent:g} frasi per domanda: con K={k_min} anche il "
            "ranking sentence-level rischia di saturare."
        )
    if avg_gold is not None and avg_gold < 1:
        flags.append("few_gold_sentences")
        note.append(
            "Meno di una frase gold per domanda in media: metriche sentence-level "
            "molto rumorose."
        )
    if summary.get("avg_corpus_tokens") is not None and summary["avg_corpus_tokens"] <= ref:
        flags.append("corpus_smaller_than_chunk")
        note.append(
            f"Corpus medio ({summary['avg_corpus_tokens']:.0f} token) piu' corto di "
            f"chunk_size={ref}: ogni documento produce un solo chunk."
        )
    if summary.get("n_empty_questions"):
        flags.append("empty_questions")
        note.append(
            f"{summary['n_empty_questions']} domande vuote nel campione: filtrarle."
        )

    # Scegliere il chunk_size piu' grande che lascia almeno ``target`` chunk
    # nel corpus mediano. Se nessuno lo raggiunge, si prende quello con piu'
    # chunk (di solito il piu' piccolo).
    candidati = []
    for size in chunk_sizes:
        med = summary.get(f"median_chunks_{size}")
        if med is not None:
            candidati.append((size, float(med)))
    if not candidati:
        rec_size = ref
        rec_med = 0.0
    else:
        sufficienti = [(size, med) for size, med in candidati if med >= target]
        if sufficienti:
            rec_size, rec_med = max(sufficienti, key=lambda item: item[0])
        else:
            rec_size, rec_med = max(candidati, key=lambda item: (item[1], item[0]))

    # K raccomandato: il piu' grande K tra quelli previsti che lascia almeno
    # 2*K chunk nel corpus mediano.
    k_candidati = [k for k in sorted(top_ks) if rec_med >= 2 * k]
    rec_k = max(k_candidati) if k_candidati else max(1, min(top_ks))

    if n_gold == 0:
        quality = "no_gold"
    elif rec_med <= k_min:
        quality = "trivial"
    elif rec_med >= 2 * rec_k:
        quality = "good"
    else:
        quality = "usable"

    if med_ref is not None and med_ref <= k_min and quality != "trivial":
        note.append(
            f"A chunk_size={ref} il corpus e' saturo; la configurazione "
            f"consigliata usa chunk_size={rec_size}."
        )

    if quality == "good":
        note.append(
            f"Configurazione consigliata: chunk_size={rec_size}, K={rec_k} "
            f"(mediana {rec_med:g} chunk per domanda)."
        )
    elif quality == "usable":
        note.append(
            f"Configurazione minima consigliata: chunk_size={rec_size}, K={rec_k} "
            f"(mediana {rec_med:g} chunk per domanda); aumentare K solo se serve."
        )
    elif quality == "trivial":
        note.append(
            f"Nessun chunk_size tra {list(chunk_sizes)} produce piu' di "
            f"K={k_min} chunk per domanda: usare un'altra partizione per "
            "test discriminativi."
        )

    trivial_rate_ref_k5 = summary.get(f"trivial_rate_{ref}_k{k_min}")
    return {
        "config": summary.get("config"),
        "split": summary.get("split"),
        "n_questions": n_questions,
        "n_gold_questions": n_gold,
        "quality": quality,
        "recommended_chunk_size": rec_size,
        "recommended_overlap": _overlap_per(rec_size, overlap_ratio),
        "recommended_top_k": rec_k,
        "reference_chunk_size": ref,
        "median_chunks_reference": med_ref,
        "trivial_rate_reference_k_min": trivial_rate_ref_k5,
        "flags": ";".join(flags),
        "notes": " ".join(note),
    }


# ============================================================
# Scansione partizioni, cache e dettagli
# ============================================================


def _cache_signature(
    dataset_id: str,
    config: str,
    split: str,
    max_questions: Optional[int],
    seed: int,
    strategy: str,
    chunk_sizes: Sequence[int],
    top_ks: Sequence[int],
    overlap_ratio: float,
    token_estimator: str,
    reference_chunk_size: int,
    dataset_revision: str | None = None,
) -> Dict[str, Any]:
    return {
        "version": PROFILE_VERSION,
        "dataset_revision": dataset_revision or RAGBENCH_REVISION,
        "dataset_id": dataset_id,
        "config": config,
        "split": split,
        "max_questions": max_questions,
        "seed": seed,
        "strategy": strategy,
        "chunk_sizes": list(chunk_sizes),
        "top_ks": list(top_ks),
        "overlap_ratio": overlap_ratio,
        "token_estimator": token_estimator,
        "reference_chunk_size": reference_chunk_size,
    }


def _cache_paths(
    cache_dir: Path, config: str, split: str,
    signature: Mapping[str, Any] | None = None,
) -> Tuple[Path, Path]:
    suffix = f"__{identity_hash(dict(signature))[:16]}" if signature else ""
    base = f"{config}__{split}{suffix}"
    return cache_dir / f"{base}.json", cache_dir / "details" / f"{base}.csv.gz"


def _leggi_cache(path: Path, signature: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    if data.get("signature") != signature:
        return None
    return data.get("summary")


def _scrivi_cache(path: Path, signature: Dict[str, Any], summary: Dict[str, Any]) -> None:
    from ragbench.storage.json import write_json
    write_json(path, {"signature": signature, "summary": summary})


def _leggi_dettagli(path: Path) -> Optional[List[Dict[str, Any]]]:
    if not path.exists():
        return None
    try:
        import csv
        with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except (OSError, EOFError, UnicodeError):
        return None


def _scrivi_dettagli(path: Path, details: Sequence[Dict[str, Any]]) -> None:
    if not details:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    campi = list(details[0].keys())
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=campi, extrasaction="ignore")
        writer.writeheader()
        for riga in details:
            writer.writerow(riga)


def analizza_partizione(
    config: str,
    split: str,
    dataset_id: str,
    max_questions: Optional[int],
    seed: int,
    strategy: str,
    chunk_sizes: Sequence[int],
    top_ks: Sequence[int],
    overlap_ratio: float,
    token_estimator: str,
    reference_chunk_size: int,
    cache_dir: Path,
    save_details: bool,
    refresh: bool,
    quiet: bool,
    dataset_revision: str | None = RAGBENCH_REVISION,
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """Analizza una partizione, usando la cache quando disponibile."""
    signature = _cache_signature(
        dataset_id,
        config,
        split,
        max_questions,
        seed,
        strategy,
        chunk_sizes,
        top_ks,
        overlap_ratio,
        token_estimator,
        reference_chunk_size,
        dataset_revision,
    )
    cache_path, details_path = _cache_paths(cache_dir, config, split, signature)
    if not refresh:
        cached = _leggi_cache(cache_path, signature)
        if cached is not None and not (save_details and not details_path.exists()):
            if not quiet:
                print(f"[cache] {config}/{split}", flush=True)
            cached_details = _leggi_dettagli(details_path) if save_details else None
            return cached, cached_details

    if not quiet:
        print(f"[scan]  {config}/{split}", flush=True)
    dataset = load_dataset(
        dataset_id, config, split=split, revision=dataset_revision or RAGBENCH_REVISION
    )
    indici = seleziona_indici(
        len(dataset),
        max_questions or None,
        seed=seed,
        strategy=strategy,
    )
    if len(indici) != len(dataset):
        dataset = dataset.select(indici)

    accumulatore = PartitionAccumulator(
        config=config,
        split=split,
        chunk_sizes=chunk_sizes,
        top_ks=top_ks,
        overlap_ratio=overlap_ratio,
        reference_chunk_size=reference_chunk_size,
        token_estimator=token_estimator,
        save_details=save_details,
    )
    for posizione, record in enumerate(dataset):
        sample_id = str(record.get("id") or f"{config}_{split}_{indici[posizione]}")
        task_profile_key = {
            "dataset_revision": dataset_revision or RAGBENCH_REVISION,
            "config": config,
            "sample_id": sample_id,
            "record_hash": identity_hash(record),
            "profile_version": PROFILE_VERSION,
            "chunk_sizes": list(chunk_sizes),
            "top_ks": list(top_ks),
            "overlap_ratio": overlap_ratio,
            "token_estimator": token_estimator,
        }
        profilo = None if refresh else content_cache.load_analysis_artifact(
            "dataset_analysis_task", task_profile_key
        )
        if not isinstance(profilo, dict):
            profilo = profilo_domanda(
                record,
                sample_id=sample_id,
                chunk_sizes=chunk_sizes,
                overlap_ratio=overlap_ratio,
                top_ks=top_ks,
                token_estimator=token_estimator,
            )
            content_cache.save_analysis_artifact(
                "dataset_analysis_task", task_profile_key, profilo
            )
        else:
            profilo = dict(profilo)
        # La config reale non e' il sample_id: profilo_domanda la sovrascrive
        # per compatibilita' con i record sintetici.
        profilo["config"] = config
        profilo["split"] = split
        accumulatore.add(profilo)
        if not quiet and (posizione + 1) % 1000 == 0:
            print(f"        {config}/{split}: {posizione + 1} domande", flush=True)

    summary = accumulatore.summary()
    _scrivi_cache(cache_path, signature, summary)
    if save_details:
        _scrivi_dettagli(details_path, accumulatore.details)
    return summary, accumulatore.details


# ============================================================
# Scoperta config/split
# ============================================================


def scopri_configs(
    dataset_id: str, richieste: Optional[str], revision: str | None = RAGBENCH_REVISION
) -> List[str]:
    if richieste:
        return [nome.strip() for nome in richieste.split(",") if nome.strip()]
    key = {"dataset_id": dataset_id, "revision": revision, "discovery_version": 1}
    cached = content_cache.load_analysis_artifact("dataset_config_names", key)
    if isinstance(cached, list) and cached:
        return [str(value) for value in cached]
    try:
        values = list(get_dataset_config_names(dataset_id))
        content_cache.save_analysis_artifact("dataset_config_names", key, values)
        return values
    except Exception as exc:  # rete o dataset non raggiungibile
        print(f"Avviso: config non scoperte ({exc}); uso la lista locale.", file=sys.stderr)
        return list(ALL_RAGBENCH_CONFIGS)


def scopri_splits(
    dataset_id: str, config: str, richiesti: Optional[str],
    revision: str | None = RAGBENCH_REVISION,
) -> List[str]:
    if richiesti:
        return [nome.strip() for nome in richiesti.split(",") if nome.strip()]
    key = {
        "dataset_id": dataset_id, "config": config,
        "revision": revision, "discovery_version": 1,
    }
    cached = content_cache.load_analysis_artifact("dataset_split_names", key)
    if isinstance(cached, list) and cached:
        values = [str(value) for value in cached]
        ordine = {"train": 0, "validation": 1, "test": 2}
        return sorted(values, key=lambda nome: (ordine.get(nome, 99), nome))
    try:
        split = list(get_dataset_split_names(dataset_id, config, revision=revision))
        ordine = {"train": 0, "validation": 1, "test": 2}
        values = sorted(split, key=lambda nome: (ordine.get(nome, 99), nome))
        content_cache.save_analysis_artifact("dataset_split_names", key, values)
        return values
    except Exception as exc:
        print(
            f"Avviso: split non scoperti per {config} ({exc}); uso train/validation/test.",
            file=sys.stderr,
        )
        return ["train", "validation", "test"]


# ============================================================
# Report e grafici
# ============================================================


def _fmt(valore: Any, cifre: int = 2) -> str:
    if valore is None:
        return "-"
    if isinstance(valore, bool):
        return "si" if valore else "no"
    if isinstance(valore, (int,)):
        return str(valore)
    if isinstance(valore, float):
        if math.isnan(valore):
            return "-"
        return f"{valore:.{cifre}f}"
    return str(valore)


def _markdown_table(headers: Sequence[str], righe: Sequence[Sequence[Any]]) -> str:
    def pulisci(valore: Any) -> str:
        return str(valore).replace("|", "\\|").replace("\n", " ")

    linee = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for riga in righe:
        linee.append("| " + " | ".join(pulisci(v) for v in riga) + " |")
    return "\n".join(linee)


def _report_markdown(
    records: Sequence[Dict[str, Any]],
    recommendations: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    output_dir: Path,
) -> str:
    ok = [r for r in records if r.get("status") == "ok"]
    errori = [r for r in records if r.get("status") == "error"]
    ref = meta["reference_chunk_size"]
    k_min = min(meta["top_ks"])
    k_max = max(meta["top_ks"])

    def per_config(riga: Dict[str, Any]) -> str:
        return f"{riga.get('config')}/{riga.get('split')}"

    def valore(riga: Dict[str, Any], chiave: str) -> Any:
        return riga.get(chiave)

    righe_principali = []
    for riga in ok:
        rec = next(
            (
                r
                for r in recommendations
                if r["config"] == riga.get("config") and r["split"] == riga.get("split")
            ),
            {},
        )
        righe_principali.append(
            [
                per_config(riga),
                _fmt(valore(riga, "n_questions"), 0),
                _fmt(valore(riga, "median_documents_per_question"), 1),
                _fmt(valore(riga, "median_corpus_sentences"), 1),
                _fmt(valore(riga, "avg_corpus_tokens"), 0),
                _fmt(100 * (valore(riga, "gold_question_ratio") or 0), 1) + "%",
                _fmt(valore(riga, "avg_gold_sentences_per_gold_question"), 2),
                _fmt(valore(riga, "avg_gold_sentence_tokens"), 1),
                _fmt(valore(riga, f"median_chunks_{ref}"), 1),
                _fmt(100 * (valore(riga, f"trivial_rate_{ref}_k{k_min}") or 0), 1) + "%",
                rec.get("quality", "-"),
                _fmt(rec.get("recommended_chunk_size"), 0),
                _fmt(rec.get("recommended_top_k"), 0),
            ]
        )

    righe_raccomandazioni = [
        [
            per_config(rec),
            rec.get("quality", "-"),
            _fmt(rec.get("recommended_chunk_size"), 0),
            _fmt(rec.get("recommended_top_k"), 0),
            _fmt(rec.get("median_chunks_reference"), 1),
            rec.get("flags", "-") or "-",
            rec.get("notes", "-") or "-",
        ]
        for rec in recommendations
    ]

    buone = [
        rec
        for rec in recommendations
        if rec.get("quality") == "good"
    ]
    banali = [
        rec
        for rec in recommendations
        if rec.get("quality") == "trivial"
    ]
    senza_gold = [
        rec
        for rec in recommendations
        if rec.get("quality") == "no_gold"
    ]
    piu_discriminative = sorted(
        [r for r in ok if r.get(f"median_chunks_{ref}") is not None],
        key=lambda r: r[f"median_chunks_{ref}"],
        reverse=True,
    )[:10]

    righe_top = [
        [
            per_config(r),
            _fmt(r.get("n_questions"), 0),
            _fmt(r.get(f"median_chunks_{ref}"), 1),
            _fmt(r.get("median_corpus_sentences"), 1),
            _fmt(r.get("avg_gold_sentences_per_gold_question"), 2),
        ]
        for r in piu_discriminative
    ]

    testo = [
        "# Analisi partizioni RAGBench",
        "",
        f"- Dataset: `{meta['dataset_id']}`",
        f"- Generato: {meta['generated_at']}",
        f"- Domande analizzate: {sum(r.get('n_questions', 0) for r in ok):,}",
        f"- Partizioni OK: {len(ok)}; errori: {len(errori)}",
        f"- Token estimator: `{meta['token_estimator']}`",
        f"- Chunk size analizzati: {', '.join(str(s) for s in meta['chunk_sizes'])}",
        f"- K analizzati: {', '.join(str(k) for k in meta['top_ks'])}",
        f"- Riferimento: chunk_size={ref}, K={k_min}",
        "",
        "## Sintesi",
        "",
        f"- Partizioni con raccomandazione **good**: {len(buone)}",
        f"- Partizioni **trivial** (corpus troppo piccolo): {len(banali)}",
        f"- Partizioni senza gold: {len(senza_gold)}",
        "",
        "La colonna `Triv.` e' la frazione di domande in cui il numero stimato di",
        f"chunk e' minore o uguale a K={k_min}: valori alti indicano metriche di",
        "retrieval saturate (recall@K vicina a 1 anche con un retriever casuale).",
        "",
        "## Tabella principale",
        "",
        _markdown_table(
            [
                "Partizione",
                "Domande",
                "Doc/Q",
                "Frasi/Q",
                "Token/Q",
                "Gold Q",
                "Gold frasi/Q",
                "Token gold frase",
                f"Chunk/Q @{ref}",
                f"Triv. @{k_min}",
                "Qualita",
                "Chunk cons.",
                "K cons.",
            ],
            righe_principali,
        ),
        "",
        "## Partizioni piu' discriminative",
        "",
        _markdown_table(
            ["Partizione", "Domande", f"Chunk/Q @{ref}", "Frasi/Q", "Gold frasi/Q"],
            righe_top,
        ),
        "",
        "## Raccomandazioni",
        "",
        _markdown_table(
            [
                "Partizione",
                "Qualita",
                "Chunk",
                "K",
                "Chunk/Q rif.",
                "Flag",
                "Note",
            ],
            righe_raccomandazioni,
        ),
        "",
        "## Metriche e definizioni",
        "",
        "- **Doc/Q**: documenti sorgente per domanda (media o mediana indicata).",
        "- **Frasi/Q**: frasi del corpus per domanda; e' il pool massimo del",
        "  ranking sentence-level quando si recupera l'intero corpus.",
        "- **Token/Q**: lunghezza media del corpus; usa ~4 caratteri/token con",
        "  `approx`, oppure tiktoken con `--token-estimator tiktoken`.",
        "- **Gold Q**: domande con almeno una frase gold mappata nel corpus.",
        "- **Gold frasi/Q**: frasi gold per domanda (solo domande gold).",
        "- **Chunk/Q @s**: stima di chunk prodotti da ciascun documento con",
        "  `chunk_size=s` e overlap pari al 25% (configurabile).",
        "- **Triv. @K**: frazione di domande con `Chunk/Q <= K`; se e' alta,",
        "  il corpus e' piu' piccolo di K e recall/precision perdono significato.",
        "- **Gold chunk stimati**: stima dei chunk che contengono almeno una",
        "  frase gold, assumendo una distribuzione uniforme delle frasi gold.",
        "",
        "## File generati",
        "",
        f"- `{output_dir / 'summary.csv'}`",
        f"- `{output_dir / 'summary.json'}`",
        f"- `{output_dir / 'summary.md'}`",
        f"- `{output_dir / 'recommendations.csv'}`",
        f"- `{output_dir / 'plots'}`",
        "",
    ]

    if errori:
        testo.extend(
            [
                "## Errori",
                "",
                _markdown_table(
                    ["Partizione", "Errore"],
                    [
                        [f"{r.get('config')}/{r.get('split')}", r.get("error", "-")]
                        for r in errori
                    ],
                ),
                "",
            ]
        )
    return "\n".join(testo)


def _importa_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except Exception as exc:  # pragma: no cover - dipende dall'ambiente
        print(f"Avviso: grafici non generati ({exc}).", file=sys.stderr)
        return None


def genera_grafici(
    records: Sequence[Dict[str, Any]],
    recommendations: Sequence[Dict[str, Any]],
    output_dir: Path,
    chunk_sizes: Sequence[int],
    top_ks: Sequence[int],
    reference_chunk_size: int,
) -> None:
    """Genera grafici PNG leggibili anche con molte partizioni."""
    plt = _importa_pyplot()
    if plt is None:
        return
    ok = [r for r in records if r.get("status") == "ok"]
    if not ok:
        return
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        pass
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    def etichetta(riga: Dict[str, Any]) -> str:
        return f"{riga['config']}/{riga['split']}"

    ordinati = sorted(ok, key=lambda r: (r["config"], r["split"]))
    labels = [etichetta(r) for r in ordinati]
    altezza = max(5.0, 0.26 * len(ordinati))

    def barh(valori: Sequence[Optional[float]], titolo: str, xlabel: str, nome: str) -> None:
        fig, ax = plt.subplots(figsize=(11, altezza))
        valori_puliti = [0 if v is None else v for v in valori]
        ax.barh(labels, valori_puliti, color="#4C78A8")
        ax.set_title(titolo)
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        fig.savefig(plots_dir / nome, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 1. Domande per partizione
    barh(
        [r.get("n_questions") for r in ordinati],
        "Domande per partizione",
        "Numero di domande",
        "01_domande.png",
    )

    # 2. Profilo del corpus: token e frasi
    fig, assi = plt.subplots(1, 2, figsize=(14, altezza), sharey=True)
    for asse, chiave, titolo in (
        (assi[0], "avg_corpus_tokens", "Token medi del corpus per domanda"),
        (assi[1], "median_corpus_sentences", "Frasi mediane del corpus per domanda"),
    ):
        valori = [0 if r.get(chiave) is None else r[chiave] for r in ordinati]
        asse.barh(labels, valori, color="#54A24B")
        asse.set_title(titolo)
        asse.invert_yaxis()
        asse.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "02_profilo_corpus.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Profilo gold: copertura, frasi gold, lunghezza frasi gold
    fig, assi = plt.subplots(1, 3, figsize=(17, altezza), sharey=True)
    for asse, chiave, titolo, colore in (
        (
            assi[0],
            "gold_question_ratio",
            "Frazione domande con gold",
            "#E45756",
        ),
        (
            assi[1],
            "avg_gold_sentences_per_gold_question",
            "Frasi gold per domanda gold",
            "#F58518",
        ),
        (
            assi[2],
            "avg_gold_sentence_tokens",
            "Token medi per frase gold",
            "#B279A2",
        ),
    ):
        valori = [0 if r.get(chiave) is None else r[chiave] for r in ordinati]
        asse.barh(labels, valori, color=colore)
        asse.set_title(titolo)
        asse.invert_yaxis()
        asse.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "03_profilo_gold.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Heatmap chunk mediani per chunk_size
    matrice = []
    for riga in ordinati:
        matrice.append(
            [
                0 if riga.get(f"median_chunks_{size}") is None else riga[f"median_chunks_{size}"]
                for size in chunk_sizes
            ]
        )
    fig, ax = plt.subplots(figsize=(10, altezza))
    image = ax.imshow(matrice, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(chunk_sizes)))
    ax.set_xticklabels([str(s) for s in chunk_sizes])
    ax.set_yticks(range(len(ordinati)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("chunk_size (token)")
    ax.set_title("Chunk mediani per domanda al variare di chunk_size")
    for i, riga in enumerate(matrice):
        for j, valore in enumerate(riga):
            ax.text(j, i, f"{valore:g}", ha="center", va="center", fontsize=6,
                    color="white" if valore < max(max(r) for r in matrice) * 0.6 else "black")
    fig.colorbar(image, ax=ax, label="chunk mediani / domanda")
    fig.tight_layout()
    fig.savefig(plots_dir / "04_chunk_per_size.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Heatmap saturazione: frazione domande con chunk <= K
    k_grid = sorted(top_ks)
    matrice_triv = []
    for riga in ordinati:
        matrice_triv.append(
            [
                0
                if riga.get(f"trivial_rate_{reference_chunk_size}_k{k}") is None
                else riga[f"trivial_rate_{reference_chunk_size}_k{k}"]
                for k in k_grid
            ]
        )
    fig, ax = plt.subplots(figsize=(8, altezza))
    image = ax.imshow(matrice_triv, aspect="auto", cmap="Reds", vmin=0, vmax=1)
    ax.set_xticks(range(len(k_grid)))
    ax.set_xticklabels([f"K={k}" for k in k_grid])
    ax.set_yticks(range(len(ordinati)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(
        f"Frazione di domande con corpus <= K (chunk_size={reference_chunk_size})"
    )
    for i, riga in enumerate(matrice_triv):
        for j, valore in enumerate(riga):
            ax.text(j, i, f"{valore:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if valore > 0.55 else "black")
    fig.colorbar(image, ax=ax, label="frazione domande")
    fig.tight_layout()
    fig.savefig(plots_dir / "05_saturazione.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Scatter corpus vs chunk: evidenzia le partizioni con poco corpus
    fig, ax = plt.subplots(figsize=(10, 7))
    for riga in ordinati:
        x = riga.get("avg_corpus_tokens")
        y = riga.get(f"median_chunks_{reference_chunk_size}")
        if x is None or y is None:
            continue
        ax.scatter(x, y, s=28, alpha=0.8)
        ax.annotate(
            etichetta(riga),
            (x, y),
            fontsize=6,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.axhline(min(top_ks), color="#E45756", linestyle="--", linewidth=1,
               label=f"K={min(top_ks)}")
    ax.axhline(max(top_ks), color="#E45756", linestyle=":", linewidth=1,
               label=f"K={max(top_ks)}")
    ax.set_xlabel("Token medi del corpus per domanda")
    ax.set_ylabel(f"Chunk mediani per domanda @{reference_chunk_size}")
    ax.set_title("Relazione tra corpus e numero di chunk")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "06_corpus_vs_chunk.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. Documenti per domanda e frasi per documento
    fig, assi = plt.subplots(1, 2, figsize=(14, altezza), sharey=True)
    for asse, chiave, titolo, colore in (
        (
            assi[0],
            "median_documents_per_question",
            "Documenti mediani per domanda",
            "#4C78A8",
        ),
        (
            assi[1],
            "median_doc_sentences",
            "Frasi mediane per documento",
            "#72B7B2",
        ),
    ):
        valori = [0 if r.get(chiave) is None else r[chiave] for r in ordinati]
        asse.barh(labels, valori, color=colore)
        asse.set_title(titolo)
        asse.invert_yaxis()
        asse.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "07_documenti.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 8. Qualita delle partizioni
    qualita = {rec["config"] + "/" + rec["split"]: rec["quality"] for rec in recommendations}
    colori = {"good": "#54A24B", "usable": "#F58518", "trivial": "#E45756", "no_gold": "#B279A2"}
    valori = [qualita.get(label, "no_gold") for label in labels]
    fig, ax = plt.subplots(figsize=(10, altezza))
    ax.barh(labels, [1] * len(labels), color=[colori.get(v, "#999999") for v in valori])
    for i, valore in enumerate(valori):
        ax.text(0.5, i, valore, ha="center", va="center", fontsize=7, color="white")
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_title("Qualita' della partizione per test discriminativi")
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "08_qualita.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================


def _parse_lista_int(valore: str) -> List[int]:
    return [int(parte.strip()) for parte in valore.split(",") if parte.strip()]


def costruisci_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analizza tutte le partizioni RAGBench e genera report/grafici."
    )
    parser.add_argument("--dataset-id", default=RAGBENCH_DATASET_ID)
    parser.add_argument("--revision", default=RAGBENCH_REVISION,
                        help="Revisione Hugging Face immutabile usata per cache e caricamento.")
    parser.add_argument(
        "--configs",
        default=None,
        help="Lista separata da virgole; default: tutte le config del dataset.",
    )
    parser.add_argument(
        "--splits",
        default=None,
        help="Lista separata da virgole; default: tutti gli split disponibili.",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Domande per partizione (0 o assente = tutte).",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--strategy",
        choices=["seeded", "first", "all"],
        default="seeded",
        help="Campionamento deterministico delle domande.",
    )
    parser.add_argument(
        "--chunk-sizes",
        default=",".join(str(s) for s in DEFAULT_CHUNK_SIZES),
        help="Chunk size da stimare, separati da virgola.",
    )
    parser.add_argument(
        "--overlap-ratio",
        type=float,
        default=DEFAULT_OVERLAP_RATIO,
        help="Overlap come frazione del chunk size (default 0.25).",
    )
    parser.add_argument(
        "--top-ks",
        default=",".join(str(k) for k in DEFAULT_TOP_KS),
        help="Valori di K per le stime di saturazione.",
    )
    parser.add_argument(
        "--reference-chunk-size",
        type=int,
        default=DEFAULT_REFERENCE_CHUNK_SIZE,
        help="Chunk size usato per la tabella principale e le raccomandazioni.",
    )
    parser.add_argument(
        "--token-estimator",
        choices=["approx", "tiktoken"],
        default="approx",
        help="approx (~4 char/token, veloce) oppure tiktoken (preciso, lento).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/dataset_analysis",
        help="Cartella dei report.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cartella cache per partizione (default: <output-dir>/cache).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignora la cache e rianalizza le partizioni.",
    )
    parser.add_argument(
        "--save-details",
        action="store_true",
        help="Salva le statistiche per domanda in details/<config>__<split>.csv.gz.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Non generare i grafici Matplotlib.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = costruisci_parser().parse_args(argv)
    chunk_sizes = sorted(set(_parse_lista_int(args.chunk_sizes)))
    top_ks = sorted(set(_parse_lista_int(args.top_ks)))
    if not chunk_sizes or any(size <= 0 for size in chunk_sizes):
        raise SystemExit("--chunk-sizes deve contenere interi positivi")
    if not top_ks or any(k <= 0 for k in top_ks):
        raise SystemExit("--top-ks deve contenere interi positivi")
    if not (0.0 <= args.overlap_ratio < 1.0):
        raise SystemExit("--overlap-ratio deve essere in [0, 1)")
    if args.max_questions is not None and args.max_questions < 0:
        raise SystemExit("--max-questions non puo' essere negativo")

    output_dir = Path(args.output_dir)
    cache_dir = (
        Path(args.cache_dir) if args.cache_dir
        else content_cache.cache_root() / "reports" / "dataset_analysis"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    configs = scopri_configs(args.dataset_id, args.configs, args.revision)
    if not args.quiet:
        print(
            f"Analisi {args.dataset_id}: {len(configs)} config, "
            f"max_questions={args.max_questions or 'tutte'}, "
            f"token_estimator={args.token_estimator}",
            flush=True,
        )

    records: List[Dict[str, Any]] = []
    for config in configs:
        splits = scopri_splits(args.dataset_id, config, args.splits, args.revision)
        for split in splits:
            try:
                summary, _ = analizza_partizione(
                    config=config,
                    split=split,
                    dataset_id=args.dataset_id,
                    max_questions=args.max_questions,
                    seed=args.seed,
                    strategy=args.strategy,
                    chunk_sizes=chunk_sizes,
                    top_ks=top_ks,
                    overlap_ratio=args.overlap_ratio,
                    token_estimator=args.token_estimator,
                    reference_chunk_size=args.reference_chunk_size,
                    cache_dir=cache_dir,
                    save_details=args.save_details,
                    refresh=args.refresh,
                    quiet=args.quiet,
                    dataset_revision=args.revision,
                )
                records.append(summary)
                if not args.quiet:
                    print(
                        f"        ok: {summary.get('n_questions', 0)} domande, "
                        f"{summary.get('n_gold_questions', 0)} con gold",
                        flush=True,
                    )
            except Exception as exc:  # una partizione rotta non blocca le altre
                records.append(
                    {
                        "status": "error",
                        "config": config,
                        "split": split,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"[errore] {config}/{split}: {exc}", file=sys.stderr, flush=True)

    # Le raccomandazioni si calcolano solo per le partizioni valide.
    recommendations = [
        raccomanda(
            record,
            chunk_sizes=chunk_sizes,
            top_ks=top_ks,
            reference_chunk_size=args.reference_chunk_size,
            overlap_ratio=args.overlap_ratio,
        )
        for record in records
        if record.get("status") == "ok"
    ]

    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta = {
        "dataset_id": args.dataset_id,
        "dataset_revision": args.revision,
        "generated_at": generated_at,
        "profile_version": PROFILE_VERSION,
        "max_questions": args.max_questions,
        "sampling_seed": args.seed,
        "sampling_strategy": args.strategy,
        "chunk_sizes": chunk_sizes,
        "top_ks": top_ks,
        "overlap_ratio": args.overlap_ratio,
        "token_estimator": args.token_estimator,
        "reference_chunk_size": args.reference_chunk_size,
        "n_partitions": len(records),
        "n_ok": sum(1 for r in records if r.get("status") == "ok"),
        "n_errors": sum(1 for r in records if r.get("status") == "error"),
    }

    # CSV/JSON: pandas e' gia' una dipendenza del progetto.
    import pandas as pd

    pd.DataFrame(records).to_csv(output_dir / "summary.csv", index=False)
    pd.DataFrame(recommendations).to_csv(
        output_dir / "recommendations.csv", index=False
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"meta": meta, "partitions": records, "recommendations": recommendations},
            handle,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    (output_dir / "summary.md").write_text(
        _report_markdown(records, recommendations, meta, output_dir),
        encoding="utf-8",
    )

    if not args.no_plots:
        genera_grafici(
            records,
            recommendations,
            output_dir,
            chunk_sizes,
            top_ks,
            args.reference_chunk_size,
        )

    if not args.quiet:
        print("")
        print(f"Report: {output_dir / 'summary.md'}")
        print(f"CSV:    {output_dir / 'summary.csv'}")
        print(f"JSON:   {output_dir / 'summary.json'}")
        print(f"Grafici: {output_dir / 'plots'}")
        for rec in recommendations:
            print(
                f"- {rec['config']}/{rec['split']}: {rec['quality']}, "
                f"chunk={rec['recommended_chunk_size']}, K={rec['recommended_top_k']}"
            )
    return 0 if meta["n_errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
