"""Esperimento di sola valutazione del chunking su tutti i subset RAGBench.

Per ogni subset e per ogni strategia di chunking:
  - scarica il dataset;
  - unisce i documenti sorgente in un unico corpus per domanda;
  - applica il chunker;
  - salva i chunk (testo + metadati + flag gold);
  - calcola metriche di copertura delle frasi gold, frammentazione, parole
    mancanti/extra, tempi e memoria;
  - genera grafici e CSV.

Non viene costruito alcun indice vettoriale e non viene eseguito retrieval.
Lo splitter semantico usa gli embedding solo internamente per individuare i
confini tra i chunk (è il suo normale funzionamento), non per indicizzare.
"""

import gc
import gzip
import json
import math
import os
import statistics
import threading
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import config

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import psutil

from chunking import conta_token, crea_splitter, get_default_embed_model
from data import (
    _campo,
    assegna_chunk_ids,
    carica_campioni_normalizzati,
    costruisci_corpus_per_domanda,
    costruisci_documenti,
    estrai_frasi_rilevanti_dettagli,
    estrai_tutte_le_frasi,
)
from ground_truth import GroundTruthAlignmentEngine

CHUNKER_CONFIGS = [
    {
        "nome": "fixed_64_16",
        "chunker": "fixed",
        "chunker_kwargs": {"chunk_size": 64, "chunk_overlap": 16},
    },
    {
        "nome": "recursive_64_16",
        "chunker": "recursive",
        "chunker_kwargs": {"chunk_size": 64, "chunk_overlap": 16},
    },
    {
        "nome": "sentence_window_1",
        "chunker": "sentence",
        "chunker_kwargs": {"sentence_window": 1},
    },
    {
        "nome": "semantic_buffer_1_p85",
        "chunker": "semantic",
        "chunker_kwargs": {"semantic_buffer_size": 1, "semantic_threshold": 85},
    },
]

METRICHE_NUMERICHE = [
    "n_chunks",
    "n_chars",
    "n_words",
    "n_tokens",
    "corpus_words",
    "corpus_tokens",
    "compression_ratio",
    "compression_ratio_tokens",
    "chunk_words_mean",
    "chunk_words_min",
    "chunk_words_max",
    "chunk_tokens_mean",
    "chunk_tokens_median",
    "chunk_tokens_p95",
    "chunk_tokens_min",
    "chunk_tokens_max",
    "n_chunks_over_limit",
    "n_sentences",
    "n_sentences_found",
    "sentence_coverage",
    "n_fallback_sentences",
    "n_fallback_sentences_found",
    "fallback_sentence_coverage",
    "n_gold_sentences",
    "n_gold_sentences_found",
    "n_gold_sentences_missing",
    "gold_sentence_coverage",
    "n_gold_chunks",
    "gold_chunks_per_sentence",
    "gold_chunks_per_found_sentence",
    "sentence_multiplicity_mean",
    "sentence_multiplicity_max",
    "sentences_in_multiple_chunks",
    "sentences_in_multiple_chunks_pct",
    "missing_words_pct",
    "extra_words_pct",
    "extra_words_pct_chunks",
    "gold_word_recall",
    "gold_words_multiset",
    "gold_chunk_words_multiset",
    "missing_words_multiset",
    "extra_words_multiset",
    "missing_words_pct_multiset",
    "extra_words_pct_multiset",
    "extra_words_pct_chunks_multiset",
]


# ============================================================
# Utilità
# ============================================================


def _parole(text: str) -> List[str]:
    import re

    return re.findall(r"\w+", str(text).lower())


def _parole_set(text: str) -> set[str]:
    return set(_parole(text))


def _safe_div(num: float, den: float) -> Optional[float]:
    if not den:
        return None
    return num / den


def _stats(valori: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    puliti = [
        float(v)
        for v in valori
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    if not puliti:
        return {
            "mean": None,
            "median": None,
            "min": None,
            "max": None,
            "std": None,
            "sum": None,
            "count": 0,
        }
    return {
        "mean": statistics.fmean(puliti),
        "median": statistics.median(puliti),
        "min": min(puliti),
        "max": max(puliti),
        "std": statistics.pstdev(puliti) if len(puliti) > 1 else 0.0,
        "sum": sum(puliti),
        "count": len(puliti),
    }


def _percentile(valori: Iterable[Optional[float]], p: float) -> Optional[float]:
    """Percentile lineare (interpolazione tra valori ordinati)."""
    puliti = sorted(
        float(v)
        for v in valori
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    )
    if not puliti:
        return None
    if len(puliti) == 1:
        return puliti[0]
    k = (len(puliti) - 1) * (p / 100.0)
    basso = math.floor(k)
    alto = math.ceil(k)
    if basso == alto:
        return puliti[int(k)]
    return puliti[basso] * (alto - k) + puliti[alto] * (k - basso)


def _misura(fn: Callable[[], Any]) -> Tuple[Any, Dict[str, float]]:
    """Esegue fn e misura tempo CPU, RSS iniziale/finale e picco RSS."""
    process = psutil.Process(os.getpid())
    cpu0 = process.cpu_times()
    rss0 = process.memory_info().rss
    picco = [rss0]
    stop = threading.Event()

    def _campiona():
        while not stop.wait(0.02):
            try:
                picco[0] = max(picco[0], process.memory_info().rss)
            except Exception:
                pass

    thread = threading.Thread(target=_campiona, daemon=True)
    thread.start()
    t0 = time.perf_counter()
    try:
        risultato = fn()
    except Exception:
        stop.set()
        thread.join(timeout=1)
        raise
    wall = time.perf_counter() - t0
    stop.set()
    thread.join(timeout=1)
    cpu1 = process.cpu_times()
    rss1 = process.memory_info().rss
    picco[0] = max(picco[0], rss1)
    cpu_s = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)
    mb = 1024**2
    return risultato, {
        "wall_s": wall,
        "cpu_s": cpu_s,
        "cpu_pct": (cpu_s / wall * 100.0) if wall else 0.0,
        "ram_start_mb": rss0 / mb,
        "ram_end_mb": rss1 / mb,
        "ram_delta_mb": (rss1 - rss0) / mb,
        "ram_peak_mb": picco[0] / mb,
        "ram_peak_delta_mb": (picco[0] - rss0) / mb,
    }


# ============================================================
# Analisi per corpus
# ============================================================


def _analizza_corpus(
    sample: dict,
    question_id: int,
    nodes_q: List[Any],
    corpus_text: str,
    subset: str,
    method: str,
    alignment,
    salva_testo: bool = True,
    chunk_size_limit: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]], List[int]]:
    frasi, valutabile = estrai_frasi_rilevanti_dettagli(sample)
    fallback = not valutabile
    if fallback:
        # Nessun gold a livello di frase: misuriamo solo la conservazione del
        # testo, senza trattare queste frasi come rilevanti.
        frasi = estrai_tutte_le_frasi(sample)
    frasi_rilevanti = [] if fallback else frasi

    # Allineamento frase<->chunk calcolato dall'engine: stessa logica usata
    # dalle metriche di retrieval, nessuna corrispondenza reimplementata qui.
    per_chunk = {}
    if alignment is not None:
        per_chunk = {c.chunk_id: c for c in alignment.chunks}

    chunk_info: List[Dict[str, Any]] = []
    for node in nodes_q:
        text = node.get_content()
        chunk_id = node.metadata.get("chunk_id")
        parole = _parole(text)
        chunk_info.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "n_chars": len(text),
                "n_words": len(parole),
                "n_tokens": conta_token(text),
                "parole": parole,
                "tokens": set(parole),
            }
        )

    chunk_gold_keys: Dict[str, List[str]] = {
        c["chunk_id"]: [] for c in chunk_info
    }
    chunk_fallback_keys: Dict[str, List[str]] = {
        c["chunk_id"]: [] for c in chunk_info
    }
    sentence_rows: List[Dict[str, Any]] = []
    molteplicita: List[int] = []
    trovate = 0
    rilevanti_trovate = 0
    fallback_trovate = 0

    corpus_tokens_union: set[str] = set()
    for c in chunk_info:
        corpus_tokens_union |= c["tokens"]

    for frase in frasi:
        frase_rilevante = not fallback
        matched_ids: List[str] = []
        max_overlap = 0.0
        n_partial = 0
        sentence_id = frase.get("sentence_id", frase.get("key"))
        for c in chunk_info:
            chunk_record = per_chunk.get(c["chunk_id"])
            if chunk_record is None:
                continue
            esito = chunk_record.sentence_matches.get(str(sentence_id))
            if not esito:
                continue
            max_overlap = max(max_overlap, float(esito.get("coverage", 0.0)))
            if esito.get("status") == "full":
                matched_ids.append(c["chunk_id"])
            elif esito.get("status") == "partial":
                n_partial += 1

        contenuta = bool(matched_ids)
        if contenuta:
            trovate += 1
            if frase_rilevante:
                rilevanti_trovate += 1
            else:
                fallback_trovate += 1

        if frase_rilevante:
            molteplicita.append(len(matched_ids))
            for chunk_id in matched_ids:
                chunk_gold_keys[chunk_id].append(frase["key"])
        elif contenuta:
            for chunk_id in matched_ids:
                chunk_fallback_keys[chunk_id].append(frase["key"])

        frase_tokens = _parole_set(frase["text"])
        if frase_tokens:
            word_coverage_frase = len(frase_tokens & corpus_tokens_union) / len(
                frase_tokens
            )
        else:
            word_coverage_frase = None

        sentence_rows.append(
            {
                "subset": subset,
                "method": method,
                "question_id": question_id,
                "corpus_id": f"q{question_id}",
                "sentence_key": frase["key"],
                "doc_idx": frase["doc_idx"],
                "text": frase["text"],
                "is_relevant": frase_rilevante,
                "is_fallback": fallback,
                "n_chunks_containing": len(matched_ids),
                "matched_chunk_ids": matched_ids,
                "is_contained": contenuta,
                "is_partial": (not contenuta) and n_partial > 0,
                "is_split": (not contenuta) and n_partial > 0,
                "n_chunks_partial": n_partial,
                "max_chunk_token_overlap": max_overlap,
                "word_coverage": word_coverage_frase,
            }
        )

    gold_chunk_ids = [
        cid for cid, keys in chunk_gold_keys.items() if keys
    ]
    gold_chunk_ids_set = set(gold_chunk_ids)
    n_gold_chunks = len(gold_chunk_ids)

    if fallback:
        gold_token_list: List[str] = []
        gold_chunk_token_list: List[str] = []
    else:
        gold_token_list = []
        for frase in frasi_rilevanti:
            gold_token_list.extend(_parole(frase["text"]))
        gold_chunk_token_list = []
        for c in chunk_info:
            if c["chunk_id"] in gold_chunk_ids_set:
                gold_chunk_token_list.extend(c["parole"])

    gold_tokens = set(gold_token_list)
    gold_chunk_tokens = set(gold_chunk_token_list)

    missing_tokens = gold_tokens - gold_chunk_tokens
    extra_tokens = gold_chunk_tokens - gold_tokens

    gold_counter = Counter(gold_token_list)
    chunk_counter = Counter(gold_chunk_token_list)
    missing_multi = sum((gold_counter - chunk_counter).values())
    extra_multi = sum((chunk_counter - gold_counter).values())

    chunk_records: List[Dict[str, Any]] = []
    for node, c in zip(nodes_q, chunk_info):
        keys = chunk_gold_keys.get(c["chunk_id"], [])
        metadata = {
            k: v
            for k, v in (node.metadata or {}).items()
            if k not in ("window", "original_text", "relationships")
        }
        record = {
            "subset": subset,
            "method": method,
            "question_id": question_id,
            "corpus_id": f"q{question_id}",
            "chunk_id": c["chunk_id"],
            "n_chars": c["n_chars"],
            "n_words": c["n_words"],
            "n_tokens": c["n_tokens"],
            "is_gold": bool(keys),
            "gold_sentence_keys": keys,
            "fallback_sentence_keys": chunk_fallback_keys.get(
                c["chunk_id"], []
            ),
            "metadata": metadata,
        }
        if salva_testo:
            record["text"] = c["text"]
        chunk_records.append(record)

    n_chunks = len(chunk_info)
    n_words = sum(c["n_words"] for c in chunk_info)
    n_chars = sum(c["n_chars"] for c in chunk_info)
    n_tokens = sum(c["n_tokens"] for c in chunk_info)
    corpus_words = len(_parole(corpus_text))
    corpus_tokens = conta_token(corpus_text)
    chunk_words = [c["n_words"] for c in chunk_info]
    chunk_tokens = [c["n_tokens"] for c in chunk_info]

    n_found = sum(1 for m in molteplicita if m > 0)

    row = {
        "subset": subset,
        "method": method,
        "question_id": question_id,
        "corpus_id": f"q{question_id}",
        "n_source_docs": len(_campo(sample, "documents", []) or []),
        "n_chunks": n_chunks,
        "n_chars": n_chars,
        "n_words": n_words,
        "n_tokens": n_tokens,
        "corpus_words": corpus_words,
        "corpus_tokens": corpus_tokens,
        "compression_ratio": _safe_div(n_words, corpus_words),
        "compression_ratio_tokens": _safe_div(n_tokens, corpus_tokens),
        "chunk_words_mean": _safe_div(n_words, n_chunks),
        "chunk_words_min": min(chunk_words) if chunk_words else None,
        "chunk_words_max": max(chunk_words) if chunk_words else None,
        "chunk_tokens_mean": _safe_div(n_tokens, n_chunks),
        "chunk_tokens_median": (
            statistics.median(chunk_tokens) if chunk_tokens else None
        ),
        "chunk_tokens_p95": _percentile(chunk_tokens, 95),
        "chunk_tokens_min": min(chunk_tokens) if chunk_tokens else None,
        "chunk_tokens_max": max(chunk_tokens) if chunk_tokens else None,
        "n_chunks_over_limit": (
            sum(1 for t in chunk_tokens if t > chunk_size_limit)
            if chunk_size_limit is not None
            else None
        ),
        "chunk_size_limit": chunk_size_limit,
        "gold_fallback": fallback,
        "n_sentences": len(frasi),
        "n_sentences_found": trovate,
        "sentence_coverage": _safe_div(trovate, len(frasi)),
        "n_fallback_sentences": len(frasi) if fallback else 0,
        "n_fallback_sentences_found": fallback_trovate if fallback else 0,
        "fallback_sentence_coverage": (
            _safe_div(fallback_trovate, len(frasi)) if fallback else None
        ),
        "n_gold_sentences": len(frasi_rilevanti),
        "n_gold_sentences_found": rilevanti_trovate,
        "n_gold_sentences_missing": len(frasi_rilevanti) - rilevanti_trovate,
        "gold_sentence_coverage": (
            _safe_div(rilevanti_trovate, len(frasi_rilevanti))
            if frasi_rilevanti
            else None
        ),
        "n_gold_chunks": n_gold_chunks,
        "gold_chunks_per_sentence": (
            _safe_div(n_gold_chunks, len(frasi_rilevanti))
            if frasi_rilevanti
            else None
        ),
        "gold_chunks_per_found_sentence": (
            _safe_div(n_gold_chunks, n_found) if n_found else None
        ),
        "all_gold_sentences_contained": (
            n_found == len(frasi_rilevanti) if frasi_rilevanti else None
        ),
        "sentence_multiplicity_mean": (
            statistics.fmean(molteplicita) if molteplicita else None
        ),
        "sentence_multiplicity_max": (
            max(molteplicita) if molteplicita else None
        ),
        "sentences_in_multiple_chunks": sum(
            1 for m in molteplicita if m > 1
        ),
        "sentences_in_multiple_chunks_pct": _safe_div(
            sum(1 for m in molteplicita if m > 1), len(molteplicita)
        ),
        "gold_words": len(gold_tokens),
        "gold_chunk_words": len(gold_chunk_tokens),
        "missing_words": len(missing_tokens),
        "extra_words": len(extra_tokens),
        "missing_words_pct": _safe_div(len(missing_tokens), len(gold_tokens)),
        "extra_words_pct": _safe_div(len(extra_tokens), len(gold_tokens)),
        "extra_words_pct_chunks": _safe_div(
            len(extra_tokens), len(gold_chunk_tokens)
        ),
        "gold_word_recall": _safe_div(
            len(gold_tokens) - len(missing_tokens), len(gold_tokens)
        ),
        "gold_words_multiset": len(gold_token_list),
        "gold_chunk_words_multiset": len(gold_chunk_token_list),
        "missing_words_multiset": missing_multi,
        "extra_words_multiset": extra_multi,
        "missing_words_pct_multiset": _safe_div(
            missing_multi, len(gold_token_list)
        ),
        "extra_words_pct_multiset": _safe_div(
            extra_multi, len(gold_token_list)
        ),
        "extra_words_pct_chunks_multiset": _safe_div(
            extra_multi, len(gold_chunk_token_list)
        ),
    }
    return row, chunk_records, sentence_rows, molteplicita


# ============================================================
# Aggregazione
# ============================================================


def _aggrega(
    righe: List[Dict[str, Any]],
    metriche_tempo: Dict[str, Dict[str, float]],
    lunghezze_chunk: List[int],
    lunghezze_token: List[int],
    chunk_size_limite: Optional[int] = None,
) -> Dict[str, Any]:
    subset = righe[0]["subset"] if righe else ""
    method = righe[0]["method"] if righe else ""
    agg: Dict[str, Any] = {
        "subset": subset,
        "method": method,
        "n_corpora": len(righe),
        "chunk_size_limit": chunk_size_limite,
    }

    for colonna in METRICHE_NUMERICHE:
        valori = [r.get(colonna) for r in righe]
        stats = _stats(valori)
        for nome, valore in stats.items():
            agg[f"{colonna}_{nome}"] = valore

    gold_sentences = sum(r["n_gold_sentences"] for r in righe)
    gold_found = sum(r["n_gold_sentences_found"] for r in righe)
    gold_missing = sum(r["n_gold_sentences_missing"] for r in righe)
    sentences = sum(r["n_sentences"] for r in righe)
    sentences_found = sum(r["n_sentences_found"] for r in righe)
    fallback_sentences = sum(r["n_fallback_sentences"] for r in righe)
    fallback_found = sum(r["n_fallback_sentences_found"] for r in righe)
    corpora_fallback = sum(1 for r in righe if r["gold_fallback"])
    corpora_con_gold = sum(1 for r in righe if r["n_gold_sentences"] > 0)
    corpora_tutti_contenuti = sum(
        1 for r in righe if r["all_gold_sentences_contained"] is True
    )

    gold_words = sum(r["gold_words"] for r in righe)
    gold_chunk_words = sum(r["gold_chunk_words"] for r in righe)
    missing_words = sum(r["missing_words"] for r in righe)
    extra_words = sum(r["extra_words"] for r in righe)
    gold_words_multi = sum(r["gold_words_multiset"] for r in righe)
    gold_chunk_words_multi = sum(
        r["gold_chunk_words_multiset"] for r in righe
    )
    missing_words_multi = sum(r["missing_words_multiset"] for r in righe)
    extra_words_multi = sum(r["extra_words_multiset"] for r in righe)
    n_chunks = sum(r["n_chunks"] for r in righe)
    n_words = sum(r["n_words"] for r in righe)
    n_tokens = sum(r["n_tokens"] for r in righe)
    corpus_words = sum(r["corpus_words"] for r in righe)
    corpus_tokens = sum(r["corpus_tokens"] for r in righe)

    agg.update(
        {
            "gold_sentences_total": gold_sentences,
            "gold_sentences_found_total": gold_found,
            "gold_sentences_missing_total": gold_missing,
            "gold_sentence_coverage_total": _safe_div(gold_found, gold_sentences),
            "sentences_total": sentences,
            "sentences_found_total": sentences_found,
            "sentence_coverage_total": _safe_div(sentences_found, sentences),
            "fallback_sentences_total": fallback_sentences,
            "fallback_sentences_found_total": fallback_found,
            "fallback_sentence_coverage_total": _safe_div(
                fallback_found, fallback_sentences
            ),
            "corpora_fallback": corpora_fallback,
            "corpora_fallback_pct": _safe_div(corpora_fallback, len(righe)),
            "corpora_con_gold": corpora_con_gold,
            "corpora_tutti_gold_contenuti": corpora_tutti_contenuti,
            "corpora_tutti_gold_contenuti_pct": _safe_div(
                corpora_tutti_contenuti, corpora_con_gold
            ),
            "n_gold_chunks_total": sum(r["n_gold_chunks"] for r in righe),
            "gold_chunks_per_sentence_total": _safe_div(
                sum(r["n_gold_chunks"] for r in righe), gold_sentences
            ),
            "sentences_in_multiple_chunks_total": sum(
                r["sentences_in_multiple_chunks"] for r in righe
            ),
            "sentences_in_multiple_chunks_pct_total": _safe_div(
                sum(r["sentences_in_multiple_chunks"] for r in righe),
                gold_found,
            ),
            "gold_words_total": gold_words,
            "gold_chunk_words_total": gold_chunk_words,
            "missing_words_total": missing_words,
            "extra_words_total": extra_words,
            "missing_words_pct_total": _safe_div(missing_words, gold_words),
            "extra_words_pct_total": _safe_div(extra_words, gold_words),
            "extra_words_pct_chunks_total": _safe_div(
                extra_words, gold_chunk_words
            ),
            "gold_word_recall_total": _safe_div(
                gold_words - missing_words, gold_words
            ),
            "gold_words_multiset_total": gold_words_multi,
            "gold_chunk_words_multiset_total": gold_chunk_words_multi,
            "missing_words_multiset_total": missing_words_multi,
            "extra_words_multiset_total": extra_words_multi,
            "missing_words_pct_multiset_total": _safe_div(
                missing_words_multi, gold_words_multi
            ),
            "extra_words_pct_multiset_total": _safe_div(
                extra_words_multi, gold_words_multi
            ),
            "extra_words_pct_chunks_multiset_total": _safe_div(
                extra_words_multi, gold_chunk_words_multi
            ),
            "n_chunks_total": n_chunks,
            "n_words_total": n_words,
            "n_tokens_total": n_tokens,
            "corpus_words_total": corpus_words,
            "corpus_tokens_total": corpus_tokens,
            "compression_ratio_total": _safe_div(n_words, corpus_words),
            "compression_ratio_tokens_total": _safe_div(n_tokens, corpus_tokens),
            "chunk_words_mean_overall": _safe_div(n_words, n_chunks),
            "chunk_words_median_overall": (
                statistics.median(lunghezze_chunk) if lunghezze_chunk else None
            ),
            "chunk_words_min_overall": min(lunghezze_chunk)
            if lunghezze_chunk
            else None,
            "chunk_words_max_overall": max(lunghezze_chunk)
            if lunghezze_chunk
            else None,
            "chunk_tokens_mean_overall": _safe_div(n_tokens, n_chunks),
            "chunk_tokens_median_overall": (
                statistics.median(lunghezze_token) if lunghezze_token else None
            ),
            "chunk_tokens_p95_overall": _percentile(lunghezze_token, 95),
            "chunk_tokens_min_overall": min(lunghezze_token)
            if lunghezze_token
            else None,
            "chunk_tokens_max_overall": max(lunghezze_token)
            if lunghezze_token
            else None,
            "n_chunks_over_limit_total": (
                sum(r["n_chunks_over_limit"] or 0 for r in righe)
                if chunk_size_limite is not None
                else None
            ),
        }
    )

    for nome, valori in metriche_tempo.items():
        for chiave, valore in valori.items():
            agg[f"{nome}_{chiave}"] = valore

    wall = metriche_tempo.get("chunking", {}).get("wall_s")
    if wall:
        agg["chunks_per_second"] = n_chunks / wall
        agg["chars_per_second"] = sum(r["n_chars"] for r in righe) / wall
        agg["words_per_second"] = n_words / wall
        agg["tokens_per_second"] = n_tokens / wall

    return agg


# ============================================================
# Salvataggio
# ============================================================


def _apri_jsonl_gz(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8")


def _scrivi_jsonl(handle, record: Dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _salva_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, default=str)


def _salva_csv(path: str, righe: List[Dict[str, Any]]) -> None:
    if not righe:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(righe).to_csv(path, index=False)


# ============================================================
# Grafici per subset
# ============================================================


def _metodi_presenti(risultati: Dict[str, Dict[str, Any]]) -> List[str]:
    ordine = [c["nome"] for c in CHUNKER_CONFIGS]
    return [m for m in ordine if m in risultati]


def _griglia_metodi(n: int, figsize=(14, 8)):
    righe = 2 if n > 1 else 1
    colonne = 2 if n > 2 else 1
    fig, axes = plt.subplots(righe, colonne, figsize=figsize, squeeze=False)
    assi = list(axes.flat)
    for ax in assi[n:]:
        ax.axis("off")
    return fig, assi[:n]


def _grafico_chunk_per_corpus(subset, risultati, outdir):
    metodi = _metodi_presenti(risultati)
    fig, assi = _griglia_metodi(len(metodi), figsize=(15, 8))
    for ax, method in zip(assi, metodi):
        righe = risultati[method]["righe"]
        x = [r["question_id"] for r in righe]
        y = [r["n_chunks"] for r in righe]
        if len(x) <= 200:
            ax.bar(x, y, width=0.9)
        else:
            ax.plot(x, y, linewidth=0.8)
            ax.fill_between(x, y, alpha=0.2)
        ax.set_title(
            f"{method} - chunk per corpus (media {statistics.fmean(y):.1f})"
            if y
            else method
        )
        ax.set_xlabel("corpus (question_id)")
        ax.set_ylabel("numero chunk")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Chunk generati per corpus - {subset}")
    fig.tight_layout()
    path = os.path.join(outdir, f"chunks_per_corpus__{subset}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_gold_vs_chunk(subset, risultati, outdir):
    metodi = _metodi_presenti(risultati)
    fig, assi = _griglia_metodi(len(metodi), figsize=(15, 8))
    for ax, method in zip(assi, metodi):
        righe = [r for r in risultati[method]["righe"] if r["n_gold_sentences"]]
        x = [r["n_gold_sentences"] for r in righe]
        y = [r["n_gold_chunks"] for r in righe]
        if x:
            ax.scatter(x, y, s=18, alpha=0.7)
            lim = max(max(x), max(y)) * 1.05
            ax.plot([0, lim], [0, lim], linestyle="--", color="gray", linewidth=1)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ratio = statistics.fmean(
                r["gold_chunks_per_sentence"]
                for r in righe
                if r["gold_chunks_per_sentence"] is not None
            )
            ax.set_title(f"{method} - gold chunk/frase (media {ratio:.2f})")
        else:
            ax.set_title(f"{method} - nessuna frase gold")
        ax.set_xlabel("frasi gold")
        ax.set_ylabel("chunk gold")
        ax.grid(alpha=0.2)
    fig.suptitle(f"Frasi gold vs chunk gold - {subset}")
    fig.tight_layout()
    path = os.path.join(outdir, f"gold_vs_chunks__{subset}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_gold_coverage(subset, risultati, outdir):
    metodi = _metodi_presenti(risultati)
    copertura = []
    tutti_pct = []
    trovati = []
    mancanti = []
    for method in metodi:
        agg = risultati[method]["aggregato"]
        copertura.append((agg.get("gold_sentence_coverage_total") or 0) * 100)
        tutti_pct.append(
            (agg.get("corpora_tutti_gold_contenuti_pct") or 0) * 100
        )
        trovati.append(agg.get("gold_sentences_found_total") or 0)
        mancanti.append(agg.get("gold_sentences_missing_total") or 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    x = range(len(metodi))
    width = 0.38
    ax1.bar([i - width / 2 for i in x], copertura, width, label="frasi gold trovate")
    ax1.bar(
        [i + width / 2 for i in x],
        tutti_pct,
        width,
        label="corpora con tutte le frasi",
    )
    ax1.set_xticks(list(x), metodi, rotation=25, ha="right")
    ax1.set_ylabel("percentuale")
    ax1.set_ylim(0, 105)
    ax1.legend()
    ax1.grid(axis="y", alpha=0.2)
    ax1.set_title("Copertura frasi gold")

    ax2.bar(metodi, trovati, label="trovate")
    ax2.bar(metodi, mancanti, bottom=trovati, label="mancanti")
    ax2.set_ylabel("frasi gold")
    ax2.tick_params(axis="x", rotation=25)
    ax2.legend()
    ax2.grid(axis="y", alpha=0.2)
    ax2.set_title("Frasi gold trovate/mancanti")
    fig.suptitle(f"Copertura gold - {subset}")
    fig.tight_layout()
    path = os.path.join(outdir, f"gold_coverage__{subset}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_parole_mancanti_extra(subset, risultati, outdir):
    metodi = _metodi_presenti(risultati)
    x = list(range(len(metodi)))
    width = 0.27

    def _valori(chiave):
        return [
            (risultati[m]["aggregato"].get(chiave) or 0) * 100
            for m in metodi
        ]

    pannelli = [
        (
            "missing_words_pct_total",
            "extra_words_pct_total",
            "extra_words_pct_chunks_total",
            "Conteggio per tipo di parola (set)",
        ),
        (
            "missing_words_pct_multiset_total",
            "extra_words_pct_multiset_total",
            "extra_words_pct_chunks_multiset_total",
            "Conteggio per occorrenza (multiset)",
        ),
    ]
    fig, assi = plt.subplots(1, 2, figsize=(16, 5))
    for ax, (chiave_missing, chiave_extra, chiave_extra_chunk, titolo) in zip(
        assi, pannelli
    ):
        mancanti = _valori(chiave_missing)
        extra = _valori(chiave_extra)
        extra_chunk = _valori(chiave_extra_chunk)
        ax.bar([i - width for i in x], mancanti, width, label="mancanti / parole gold")
        ax.bar(x, extra, width, label="extra / parole gold")
        ax.bar(
            [i + width for i in x],
            extra_chunk,
            width,
            label="extra / parole chunk gold",
        )
        ax.set_xticks(x, metodi, rotation=25, ha="right")
        ax.set_ylabel("percentuale")
        ax.set_title(titolo)
        ax.grid(axis="y", alpha=0.2)
        ax.legend()
    fig.suptitle(f"Parole mancanti ed extra nei chunk gold - {subset}")
    fig.tight_layout()
    path = os.path.join(outdir, f"missing_extra_words__{subset}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafico_frammentazione(subset, risultati, outdir):
    metodi = _metodi_presenti(risultati)
    fig, ax = plt.subplots(figsize=(13, 5))
    classi = [0, 1, 2, 3, 4]
    etichette = ["0", "1", "2", "3", "4+"]
    width = 0.8 / max(len(metodi), 1)
    for idx, method in enumerate(metodi):
        conteggi = Counter()
        for m in risultati[method]["molteplicita"]:
            conteggi[min(m, 4)] += 1
        valori = [conteggi.get(c, 0) for c in classi]
        posizioni = [i + (idx - (len(metodi) - 1) / 2) * width for i in range(len(classi))]
        ax.bar(posizioni, valori, width, label=method)
    ax.set_xticks(range(len(classi)), etichette)
    ax.set_xlabel("numero di chunk che contengono la frase gold")
    ax.set_ylabel("numero di frasi")
    ax.set_title(f"Frammentazione frasi gold - {subset}")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = os.path.join(outdir, f"fragmentation__{subset}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _grafici_subset(subset, risultati, outdir):
    _grafico_chunk_per_corpus(subset, risultati, outdir)
    _grafico_gold_vs_chunk(subset, risultati, outdir)
    _grafico_gold_coverage(subset, risultati, outdir)
    _grafico_parole_mancanti_extra(subset, risultati, outdir)
    _grafico_frammentazione(subset, risultati, outdir)


# ============================================================
# Grafici globali
# ============================================================


def _pivot(df: pd.DataFrame, valore: str, index="subset", columns="method"):
    if valore not in df.columns:
        return None
    tabella = df.pivot_table(
        index=index, columns=columns, values=valore, aggfunc="mean"
    )
    return tabella.sort_index()


def _heatmap(df: pd.DataFrame, valore: str, titolo: str, path: str) -> None:
    tabella = _pivot(df, valore)
    if tabella is None or tabella.empty:
        return
    fig, ax = plt.subplots(
        figsize=(max(6, len(tabella.columns) * 2.2), max(4, len(tabella) * 0.5))
    )
    data = tabella.to_numpy(dtype=float)
    im = ax.imshow(data, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(tabella.columns)), tabella.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(tabella.index)), tabella.index)
    vmax = max(abs(v) for v in data.flatten() if not math.isnan(v)) or 1.0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if math.isnan(val):
                testo = "-"
            elif vmax <= 1.5:
                testo = f"{val:.3f}"
            else:
                testo = f"{val:.2f}"
            ax.text(
                j,
                i,
                testo,
                ha="center",
                va="center",
                color="white" if val < vmax * 0.55 else "black",
                fontsize=8,
            )
    ax.set_title(titolo)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _barre_globali(df: pd.DataFrame, valore: str, titolo: str, path: str, ylabel: str) -> None:
    tabella = _pivot(df, valore)
    if tabella is None or tabella.empty:
        return
    ax = tabella.plot.bar(figsize=(16, 6), rot=30)
    ax.set_title(titolo)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("subset")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _grafici_globali(df: pd.DataFrame, risultato_globali: Dict[str, Any], outdir: str) -> None:
    if df.empty:
        return
    _barre_globali(
        df,
        "n_chunks_mean",
        "Chunk medi per corpus",
        os.path.join(outdir, "riepilogo_chunks_per_corpus.png"),
        "chunk / corpus",
    )
    _barre_globali(
        df,
        "gold_sentence_coverage_total",
        "Copertura totale frasi gold",
        os.path.join(outdir, "riepilogo_gold_coverage.png"),
        "percentuale (0-1)",
    )
    _barre_globali(
        df,
        "gold_chunks_per_sentence_total",
        "Rapporto chunk gold / frasi gold",
        os.path.join(outdir, "riepilogo_gold_chunks_per_sentence.png"),
        "chunk gold / frase gold",
    )
    _barre_globali(
        df,
        "missing_words_pct_total",
        "Parole gold mancanti (percentuale)",
        os.path.join(outdir, "riepilogo_missing_words.png"),
        "percentuale (0-1)",
    )
    _barre_globali(
        df,
        "extra_words_pct_total",
        "Parole extra nei chunk gold (percentuale)",
        os.path.join(outdir, "riepilogo_extra_words.png"),
        "percentuale (0-1)",
    )
    _barre_globali(
        df,
        "chunking_wall_s",
        "Tempo di chunking",
        os.path.join(outdir, "riepilogo_chunking_time.png"),
        "secondi",
    )
    _barre_globali(
        df,
        "chunking_ram_peak_delta_mb",
        "Picco memoria RAM durante il chunking",
        os.path.join(outdir, "riepilogo_chunking_memory.png"),
        "MB",
    )
    _barre_globali(
        df,
        "chunks_per_second",
        "Throughput di chunking",
        os.path.join(outdir, "riepilogo_chunks_per_second.png"),
        "chunk / secondo",
    )
    _barre_globali(
        df,
        "chunk_tokens_median_overall",
        "Token per chunk (mediana)",
        os.path.join(outdir, "riepilogo_chunk_tokens.png"),
        "token / chunk",
    )
    _barre_globali(
        df,
        "fallback_sentence_coverage_total",
        "Conservazione frasi nei subset senza gold",
        os.path.join(outdir, "riepilogo_fallback_retention.png"),
        "percentuale (0-1)",
    )

    _heatmap(
        df,
        "n_chunks_mean",
        "Media chunk per corpus",
        os.path.join(outdir, "heatmap_chunks_per_corpus.png"),
    )
    _heatmap(
        df,
        "gold_sentence_coverage_total",
        "Copertura frasi gold",
        os.path.join(outdir, "heatmap_gold_coverage.png"),
    )
    _heatmap(
        df,
        "gold_chunks_per_sentence_total",
        "Chunk gold per frase gold",
        os.path.join(outdir, "heatmap_gold_chunks_per_sentence.png"),
    )
    _heatmap(
        df,
        "missing_words_pct_total",
        "Parole gold mancanti",
        os.path.join(outdir, "heatmap_missing_words.png"),
    )
    _heatmap(
        df,
        "extra_words_pct_total",
        "Parole extra nei chunk gold",
        os.path.join(outdir, "heatmap_extra_words.png"),
    )
    _heatmap(
        df,
        "missing_words_pct_multiset_total",
        "Parole gold mancanti (multiset)",
        os.path.join(outdir, "heatmap_missing_words_multiset.png"),
    )
    _heatmap(
        df,
        "extra_words_pct_multiset_total",
        "Parole extra nei chunk gold (multiset)",
        os.path.join(outdir, "heatmap_extra_words_multiset.png"),
    )
    _heatmap(
        df,
        "chunking_wall_s",
        "Tempo di chunking (s)",
        os.path.join(outdir, "heatmap_chunking_time.png"),
    )
    _heatmap(
        df,
        "chunk_tokens_max_mean",
        "Token massimi per chunk",
        os.path.join(outdir, "heatmap_chunk_tokens_max.png"),
    )

    lunghezze = risultato_globali.get("lunghezze_chunk", {})
    metodi = [m for m in lunghezze if lunghezze[m]]
    if metodi:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.boxplot([lunghezze[m] for m in metodi], tick_labels=metodi)
        ax.set_ylabel("parole per chunk")
        ax.set_title("Distribuzione lunghezza chunk")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(
            os.path.join(outdir, "riepilogo_chunk_lengths.png"), dpi=150
        )
        plt.close(fig)

    lunghezze_token = risultato_globali.get("lunghezze_token", {})
    metodi_token = [m for m in lunghezze_token if lunghezze_token[m]]
    if metodi_token:
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.boxplot(
            [lunghezze_token[m] for m in metodi_token], tick_labels=metodi_token
        )
        ax.set_ylabel("token per chunk")
        ax.set_title("Distribuzione token per chunk (tiktoken cl100k)")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(
            os.path.join(outdir, "riepilogo_chunk_tokens_boxplot.png"), dpi=150
        )
        plt.close(fig)

    _grafico_frammentazione_globali(df, outdir)


def _grafico_frammentazione_globali(df: pd.DataFrame, outdir: str) -> None:
    colonna = "gold_chunks_per_sentence_total"
    tabella = _pivot(df, colonna)
    if tabella is None or tabella.empty:
        return
    ax = tabella.plot.bar(figsize=(16, 6), rot=30)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_title("Quanti chunk gold per ogni frase gold (1.0 = un chunk per frase)")
    ax.set_ylabel("chunk gold / frase gold")
    ax.set_xlabel("subset")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(
        os.path.join(outdir, "riepilogo_fragmentation.png"), dpi=150
    )
    plt.close()


# ============================================================
# Main
# ============================================================


def _config_metodi() -> List[Dict[str, Any]]:
    richiesti = set(config.CHUNK_METHODS)
    if not richiesti:
        return CHUNKER_CONFIGS
    return [c for c in CHUNKER_CONFIGS if c["nome"] in richiesti]


def _processa_metodo(
    subset: str,
    cfg: Dict[str, Any],
    samples,
    documents,
    corpus_texts: Dict[int, str],
    load_metrics: Dict[str, float],
    build_metrics: Dict[str, float],
    percorsi: Dict[str, str],
) -> Dict[str, Any]:
    method = cfg["nome"]
    chunk_size_limite = cfg["chunker_kwargs"].get("chunk_size")

    def _crea():
        return crea_splitter(
            cfg["chunker"],
            embed_model=(
                None
                if cfg["chunker"] != "semantic"
                else get_default_embed_model()
            ),
            **cfg["chunker_kwargs"],
        )

    splitter, setup_metrics = _misura(_crea)
    nodes, chunk_metrics = _misura(
        lambda: splitter.get_nodes_from_documents(documents)
    )
    nodes = assegna_chunk_ids(list(nodes))

    buckets: Dict[int, List[Any]] = defaultdict(list)
    for node in nodes:
        qid = int(node.metadata.get("question_id", -1))
        buckets[qid].append(node)

    # Un solo engine per metodo: evita di ricostruire l'indice delle frasi per
    # ogni domanda e garantisce la stessa logica di matching delle metriche.
    engine = GroundTruthAlignmentEngine(samples)

    chunk_path = os.path.join(
        percorsi["chunks"], f"{subset}__{method}.jsonl.gz"
    )
    sentence_path = os.path.join(
        percorsi["sentence"], f"{subset}__{method}.jsonl.gz"
    )

    righe_metodo: List[Dict[str, Any]] = []
    lunghezze_metodo: List[int] = []
    lunghezze_token_metodo: List[int] = []
    molteplicita_metodo: List[int] = []

    def _analizza_e_salva():
        with _apri_jsonl_gz(chunk_path) as chunk_handle, _apri_jsonl_gz(
            sentence_path
        ) as sentence_handle:
            for qid in range(len(samples)):
                alignment = engine.align_index(qid, buckets.get(qid, []))
                row, chunk_records, sentence_rows, molteplicita = (
                    _analizza_corpus(
                        samples[qid],
                        qid,
                        buckets.get(qid, []),
                        corpus_texts[qid],
                        subset,
                        method,
                        alignment=alignment,
                        salva_testo=config.CHUNK_SAVE_TEXT,
                        chunk_size_limit=chunk_size_limite,
                    )
                )
                for record in chunk_records:
                    _scrivi_jsonl(chunk_handle, record)
                    lunghezze_metodo.append(record["n_words"])
                    lunghezze_token_metodo.append(record["n_tokens"])
                for record in sentence_rows:
                    _scrivi_jsonl(sentence_handle, record)
                righe_metodo.append(row)
                molteplicita_metodo.extend(molteplicita)

    _, analysis_metrics = _misura(_analizza_e_salva)

    metriche_tempo = {
        "setup_chunker": setup_metrics,
        "chunking": chunk_metrics,
        "analisi_e_salvataggio": analysis_metrics,
    }
    aggregato = _aggrega(
        righe_metodo,
        metriche_tempo,
        lunghezze_metodo,
        lunghezze_token_metodo,
        chunk_size_limite,
    )
    aggregato.update(
        {
            "subset": subset,
            "method": method,
            "chunker": cfg["chunker"],
            "chunker_kwargs": json.dumps(cfg["chunker_kwargs"]),
            "split": config.RAGBENCH_SPLIT,
            "num_campioni": len(samples),
            "load_wall_s": load_metrics["wall_s"],
            "load_ram_peak_mb": load_metrics["ram_peak_mb"],
            "corpus_build_wall_s": build_metrics["wall_s"],
            "corpus_build_ram_peak_mb": build_metrics["ram_peak_mb"],
        }
    )

    del nodes, splitter
    gc.collect()

    return {
        "config": cfg,
        "righe": righe_metodo,
        "aggregato": aggregato,
        "molteplicita": molteplicita_metodo,
        "lunghezze": lunghezze_metodo,
        "lunghezze_token": lunghezze_token_metodo,
        "chunk_metrics": chunk_metrics,
    }


def main():
    subsets = config.RAGBENCH_CONFIGS
    metodi = _config_metodi()
    if not subsets:
        raise SystemExit("Nessun subset configurato in RAGBENCH_CONFIGS.")
    if not metodi:
        raise SystemExit("Nessun metodo di chunking valido in CHUNK_METHODS.")

    base_dir = config.CHUNK_RESULTS_DIR
    chunks_dir = os.path.join(base_dir, "chunks")
    sentence_dir = os.path.join(base_dir, "sentence_matches")
    per_corpus_dir = os.path.join(base_dir, "per_corpus")
    subset_dir = os.path.join(base_dir, "subset_metrics")
    grafici_dir = os.path.join(base_dir, "grafici")
    for directory in (
        chunks_dir,
        sentence_dir,
        per_corpus_dir,
        subset_dir,
        grafici_dir,
    ):
        os.makedirs(directory, exist_ok=True)

    manifest = {
        "split": config.RAGBENCH_SPLIT,
        "num_samples": config.NUM_SAMPLES,
        "subsets": subsets,
        "methods": [m["nome"] for m in metodi],
        "chunker_configs": metodi,
        "results_dir": base_dir,
        "embed_model": config.EMBED_MODEL,
        "note": (
            "Nessun embedding/retrieval: i chunk non vengono indicizzati. "
            "Lo splitter semantico usa gli embedding solo per i confini. "
            "Versione rigorosa: un Document per documento sorgente (niente "
            "[DOC i]), chunk_size sui soli token di contenuto, finestra "
            "sentence_window espansa nel testo, match gold a frase intera."
        ),
        "metric_semantics": {
            "gold_*": "solo subset con all_relevant_sentence_keys",
            "sentence_*/fallback_*": "conservazione su tutte le frasi",
            "chunk_tokens_*": "token tiktoken cl100k del testo del chunk",
        },
    }
    _salva_json(os.path.join(base_dir, "manifest.json"), manifest)

    aggregati: List[Dict[str, Any]] = []
    righe_corpus: List[Dict[str, Any]] = []
    lunghezze_globali: Dict[str, List[int]] = defaultdict(list)
    lunghezze_token_globali: Dict[str, List[int]] = defaultdict(list)
    errori: List[Dict[str, str]] = []

    for subset in subsets:
        print(f"\n{'=' * 70}\nSubset: {subset}\n{'=' * 70}", flush=True)
        try:
            dataset, load_metrics = _misura(
                lambda: carica_campioni_normalizzati(
                    config=subset,
                    split=config.RAGBENCH_SPLIT,
                    num_samples=config.NUM_SAMPLES,
                )
            )
        except Exception as exc:
            print(f"  ERRORE caricamento {subset}: {exc}", flush=True)
            errori.append({"subset": subset, "errore": repr(exc)})
            continue

        samples = dataset
        print(f"  campioni: {len(samples)}", flush=True)
        documents, build_metrics = _misura(
            lambda: costruisci_documenti(samples)
        )
        corpus_texts = costruisci_corpus_per_domanda(samples)

        percorsi = {
            "chunks": chunks_dir,
            "sentence": sentence_dir,
            "per_corpus": per_corpus_dir,
        }
        risultati_subset: Dict[str, Dict[str, Any]] = {}
        for cfg in metodi:
            method = cfg["nome"]
            print(f"  - chunking: {method}", flush=True)
            try:
                dati = _processa_metodo(
                    subset,
                    cfg,
                    samples,
                    documents,
                    corpus_texts,
                    load_metrics,
                    build_metrics,
                    percorsi,
                )
            except Exception as exc:
                print(f"    ERRORE {method}: {exc}", flush=True)
                errori.append(
                    {
                        "subset": subset,
                        "method": method,
                        "errore": repr(exc),
                    }
                )
                gc.collect()
                continue

            aggregato = dati["aggregato"]
            risultati_subset[method] = {
                "config": dati["config"],
                "righe": dati["righe"],
                "aggregato": aggregato,
                "molteplicita": dati["molteplicita"],
            }
            aggregati.append(aggregato)
            righe_corpus.extend(dati["righe"])
            lunghezze_globali[method].extend(dati["lunghezze"])
            lunghezze_token_globali[method].extend(dati["lunghezze_token"])

            _salva_csv(
                os.path.join(per_corpus_dir, f"{subset}__{method}.csv"),
                dati["righe"],
            )
            chunk_metrics = dati["chunk_metrics"]
            print(
                f"    chunk={aggregato['n_chunks_total']} "
                f"corpora={aggregato['n_corpora']} "
                f"tempo={chunk_metrics['wall_s']:.2f}s "
                f"picco={chunk_metrics['ram_peak_delta_mb']:.1f}MB",
                flush=True,
            )
            print(
                f"    token/chunk med={aggregato['chunk_tokens_median_overall']} "
                f"max={aggregato['chunk_tokens_max_overall']} "
                f"limite={aggregato['chunk_size_limit']} "
                f"oltre={aggregato['n_chunks_over_limit_total']}",
                flush=True,
            )
            print(
                f"    gold coverage="
                f"{aggregato['gold_sentence_coverage_total']} "
                f"(fallback retention="
                f"{aggregato['fallback_sentence_coverage_total']}) "
                f"chunk gold/frase="
                f"{aggregato['gold_chunks_per_sentence_total']} "
                f"missing words="
                f"{aggregato['missing_words_pct_total']}",
                flush=True,
            )

        _salva_json(
            os.path.join(subset_dir, f"{subset}.json"),
            {
                "subset": subset,
                "split": config.RAGBENCH_SPLIT,
                "num_campioni": len(samples),
                "load": load_metrics,
                "corpus_build": build_metrics,
                "metodi": {
                    method: {
                        "config": dati["config"],
                        "aggregato": dati["aggregato"],
                    }
                    for method, dati in risultati_subset.items()
                },
            },
        )

        if config.CHUNK_GRAPHS and risultati_subset:
            _grafici_subset(subset, risultati_subset, grafici_dir)

        del dataset, documents, samples, corpus_texts, risultati_subset
        gc.collect()

    _salva_csv(os.path.join(base_dir, "riepilogo.csv"), aggregati)
    _salva_csv(os.path.join(base_dir, "per_corpus.csv"), righe_corpus)
    errori_path = os.path.join(base_dir, "errori.csv")
    if errori:
        _salva_csv(errori_path, errori)
    else:
        pd.DataFrame(columns=["subset", "method", "errore"]).to_csv(
            errori_path, index=False
        )

    if config.CHUNK_GRAPHS and aggregati:
        _grafici_globali(
            pd.DataFrame(aggregati),
            {
                "lunghezze_chunk": lunghezze_globali,
                "lunghezze_token": lunghezze_token_globali,
            },
            grafici_dir,
        )

    print(f"\nRisultati salvati in {base_dir}")
    print(f"  riepilogo: {os.path.join(base_dir, 'riepilogo.csv')}")
    print(f"  chunk: {chunks_dir}")
    print(f"  grafici: {grafici_dir}")
    if errori:
        print(f"  errori: {len(errori)} (vedi errori.csv)")


if __name__ == "__main__":
    main()
