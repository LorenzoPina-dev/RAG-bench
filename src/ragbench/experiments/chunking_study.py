"""Studio dedicato alla qualità del chunking (senza retrieval, Qdrant o LLM).

Il modulo esegue ogni tecnica di chunking su più dimensioni, salva tutti i
risultati per task e produce gli aggregati di dataset (media, mediana, dev.
standard, P25/P75/P90/P95, task valutabili/non valutabili). Per CuAD aggiunge
aggregazioni per contratto e per template.

Protocollo TechQA
-----------------
TechQA contiene due righe per la stessa domanda (annotazioni GPT e Claude) che
disagree su ``all_relevant_sentence_keys``. Lo studio *non* unisce le
annotazioni: calcola le metriche gold separatamente per ogni variante e salva
la sensibilità a livello di task (media, minimo, massimo, range). Il valore
``gold_*`` di primo livello è la media sulle varianti valutabili; i campi
``gold_*_min/max/range`` rendono esplicita la discrepanza.

La soglia ``min_chunks`` non è una metrica di qualità: è un criterio di
ammissibilità del task nel benchmark. Viene riportata a parte in ``cohort.json``.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ragbench.chunking import conta_token, crea_splitter
from ragbench.config import (
    CHUNK_GRID_OVERLAP_RATIO,
    MIN_CHUNKS_PER_TASK,
    RESULTS_DIR,
    DATASET_DEFAULTS,
    EMBED_MODEL,
    RAGBENCH_REVISION,
    RAGBENCH_DATASET_ID,
)
from ragbench.offsets import (
    collapse_ws,
    locate_span,
    normalize_with_map,
    source_offsets,
)
from ragbench.datasets.normalization import normalize_text
from ragbench.datasets.loader import (
    assegna_chunk_ids,
    carica_ragbench,
    normalizza_campione,
)
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine
from llama_index.core import Document
from llama_index.core.schema import TextNode
from ragbench.evaluation.metrics import calcola_metriche_chunking, descriptive_stats

STUDY_SCHEMA_VERSION = "chunking-study-v2"
DEFAULT_METHODS = ("recursive",)
DEFAULT_SIZES = (64, 128, 256)
_MAIN_METHODS = {"fixed", "recursive", "semantic"}
_ONE_SHOT_METHODS = {"sentence", "sentence_window", "sentence_oracle", "sentence_window_oracle"}
_ORACLE_METHODS = {"sentence_oracle", "sentence_window_oracle"}

GOLD_METRICS = (
    "gold_span_coverage",
    "gold_span_integrity",
    "gold_span_integrity_single_chunk",
    "gold_single_chunk_integrity",
    "complete_gold_sentence_preservation",
    "gold_sentence_recovery_rate",
    "gold_partial_or_full_preservation_rate",
    "gold_sentence_fragmentation_rate",
    "gold_fragmentation_rate",
    "gold_fragmentation_mean_intersecting_chunks",
    "gold_mean_chunks_intersecting_per_sentence",
    "gold_sentence_fragmentation_mean_chunks",
    "gold_boundary_break_rate",
    "gold_boundary_break_rate_single_chunk",
    "gold_single_chunk_failure_rate",
    "gold_duplicate_rate",
    "gold_word_duplication_rate",
    "gold_evidence_preservation_rate",
    "gold_alignment_success_rate",
    "gold_sentence_average_coverage",
    "unmapped_gold_sentence_count",
    "unmapped_gold_sentence_rate",
)

# Colonne che descrivono la configurazione o il task, non una metrica.
_ID_COLUMNS = {
    "dataset", "split", "config", "config_hash", "method", "chunk_size",
    "chunk_overlap", "task_id", "sample_id", "primary_sample_id",
    "contract_id", "question_template_id", "document_cluster_id",
    "n_documents", "n_variants", "gold_evaluable", "gold_task_evaluable",
    "gold_consensus_evaluable", "gold_conflict", "gold_strict_evaluable",
    "gold_source_sentence_conflict", "gold_annotation_agreement",
    "gold_source_sentence_agreement", "annotation_jaccard",
    "primary_annotator_model", "oracle_segmentation_annotator_model",
    "oracle_segmentation_sample_id",
    "gold_evaluable_variants", "gold_non_evaluable_variants",
    "gold_evaluable_variant_ids", "gold_non_evaluable_variant_ids",
    "gold_variants", "chunking_method_family", "offset_alignment_coverage",
    "chunk_length_tokenizer", "offset_measurement_complete",
    "offset_measurement_scope", "common_cohort_eligible",
    "cohort_exclusion_reasons", "size_semantics", "segmentation_source",
}

_HTML_OR_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Configurazioni
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkingConfig:
    """Una configurazione di chunking riproducibile."""

    method: str
    chunk_size: Optional[int]
    chunk_overlap: int = 0
    params: Tuple[Tuple[str, Any], ...] = ()
    name: str = ""

    @property
    def size_semantics(self) -> str:
        """What ``chunk_size`` means for this method."""

        if self.method in {"fixed", "recursive"}:
            return "target"
        if self.method == "semantic":
            return "max_cap"
        if self.method == "hierarchical":
            return "leaf_target"
        return "none"

    @property
    def config_hash(self) -> str:
        payload = {
            "method": self.method,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "params": dict(self.params),
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def splitter_kwargs(self) -> Dict[str, Any]:
        # Metadata-only settings belong in the manifest, not in the chunker API.
        kwargs = {
            key: value for key, value in self.params
            if key not in {"embedding_model", "segmentation", "total_sentences"}
        }
        if self.method in {"fixed", "recursive"}:
            kwargs["chunk_size"] = int(self.chunk_size)
            kwargs["chunk_overlap"] = int(self.chunk_overlap)
        return kwargs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.name,
            "config_hash": self.config_hash,
            "method": self.method,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "size_semantics": self.size_semantics,
            "params": dict(self.params),
        }


def _normalizza_metodi(methods: Optional[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for method in methods or DEFAULT_METHODS:
        metodo = str(method).strip().lower()
        if not metodo:
            continue
        if metodo not in _MAIN_METHODS | _ONE_SHOT_METHODS | {"hierarchical"}:
            raise ValueError(
                f"Metodo di chunking sconosciuto: {metodo}. "
                "Validi: fixed, recursive, semantic, sentence, sentence_window, sentence_oracle, sentence_window_oracle, hierarchical."
            )
        if metodo not in out:
            out.append(metodo)
    if not out:
        raise ValueError("Serve almeno un metodo di chunking.")
    return out


def build_chunking_configs(
    methods: Optional[Sequence[str]] = None,
    sizes: Optional[Sequence[int]] = None,
    *,
    overlap_ratio: float = CHUNK_GRID_OVERLAP_RATIO,
    sentence_windows: Sequence[int] = (1, 2, 3),
    hierarchical_sizes: Optional[Sequence[int]] = None,
) -> List[ChunkingConfig]:
    """Costruisce la griglia metodo × dimensione.

    ``fixed``/``recursive`` usano ``chunk_size`` come target e implementano
    l'overlap richiesto.  ``semantic`` usa la dimensione come *limite massimo*:
    non implementa overlap, quindi il campo ``chunk_overlap`` resta 0 e il nome
    non contiene un suffisso ``_oNN`` fuorviante.  ``sentence`` e
    ``sentence_window`` non hanno un target di dimensione; le finestre sono
    nominate con il numero totale di frasi coperte (``2 * window + 1``).
    ``hierarchical`` produce solo le foglie, quindi il nome lo dichiara.
    """
    metodi = _normalizza_metodi(methods)
    dimensioni = [int(size) for size in (sizes or DEFAULT_SIZES) if int(size) > 0]
    if not dimensioni and any(m in _MAIN_METHODS for m in metodi):
        raise ValueError("Le dimensioni devono essere interi positivi.")
    ratio = float(overlap_ratio)
    if not 0 <= ratio < 1:
        raise ValueError("overlap_ratio deve essere in [0, 1).")

    configs: List[ChunkingConfig] = []
    for method in metodi:
        if method in {"fixed", "recursive"}:
            for size in dimensioni:
                overlap = int(round(size * ratio))
                configs.append(
                    ChunkingConfig(
                        method=method,
                        chunk_size=int(size),
                        chunk_overlap=overlap,
                        name=f"{method}_{size}_o{overlap}",
                    )
                )
        elif method == "semantic":
            for size in dimensioni:
                configs.append(
                    ChunkingConfig(
                        method="semantic",
                        chunk_size=int(size),
                        chunk_overlap=0,
                        params=(
                            ("max_chunk_size", int(size)),
                            ("similarity_threshold", float(DATASET_DEFAULTS["semantic_threshold"])),
                            ("buffer_size", int(DATASET_DEFAULTS["semantic_buffer_size"])),
                            ("embedding_model", EMBED_MODEL),
                            ("overlap_support", "none"),
                        ),
                        name=f"semantic_{size}",
                    )
                )
        elif method in {"sentence", "sentence_oracle"}:
            oracle = method == "sentence_oracle"
            configs.append(
                ChunkingConfig(
                    method=method,
                    chunk_size=None,
                    params=(
                        ("sentences_per_chunk", 1),
                        ("segmentation", "dataset_sentences_oracle" if oracle else "regex"),
                    ),
                    name=method,
                )
            )
        elif method in {"sentence_window", "sentence_window_oracle"}:
            oracle = method == "sentence_window_oracle"
            for window in sentence_windows:
                window = int(window)
                if window < 1:
                    continue
                total = 2 * window + 1
                configs.append(
                    ChunkingConfig(
                        method=method,
                        chunk_size=None,
                        params=(
                            ("sentence_window", window),
                            ("window_size", window),
                            ("total_sentences", total),
                            ("overlap_sentences", 2 * window),
                            ("segmentation", "dataset_sentences_oracle" if oracle else "regex"),
                        ),
                        name=(f"sentence_window_oracle_{total}" if oracle else f"sentence_window_{total}"),
                    )
                )
        elif method == "hierarchical":
            livelli = sorted(
                (
                    {int(x) for x in hierarchical_sizes}
                    if hierarchical_sizes
                    else {int(size) for size in dimensioni}
                ),
                reverse=True,
            )
            if len(livelli) < 2:
                raise ValueError(
                    "hierarchical richiede almeno due dimensioni (es. --sizes 64,128,256)."
                )
            # LlamaIndex richiede chunk_sizes decrescenti, foglia = più piccola.
            foglia = min(livelli)
            overlap = int(round(foglia * ratio))
            configs.append(
                ChunkingConfig(
                    method="hierarchical",
                    chunk_size=foglia,
                    chunk_overlap=overlap,
                    params=(
                        ("chunk_sizes", tuple(livelli)),
                        ("chunk_overlap", overlap),
                        ("leaf_only", True),
                    ),
                    name=f"hierarchical_leaf_{'-'.join(map(str, livelli))}",
                )
            )
    return configs


# ---------------------------------------------------------------------------
# Mappatura testo normalizzato -> span esatti nel documento originale
# ---------------------------------------------------------------------------


def _collapse_ws(text: str) -> str:
    return collapse_ws(text)


def _normalize_with_map(text: str) -> Tuple[str, List[int]]:
    """Collassa ogni sequenza di whitespace e mappa ogni carattere all'originale."""
    return normalize_with_map(text)


def _locate_span(
    norm_source: str, norm_chunk: str, cursor: int
) -> Tuple[Optional[int], Optional[int], str]:
    """Trova lo span del chunk nel testo normalizzato, in avanti."""
    return locate_span(norm_source, norm_chunk, cursor)


def _map_nodes_to_source(
    source_text: str, nodes: Sequence[Any]
) -> List[Dict[str, Any]]:
    """Mappa i nodi a slice esatte del sorgente, senza riscrivere il testo.

    Il testo del nodo resta quello prodotto dal chunker: le metriche verificano
    poi che la slice corrispondente coincida a meno di whitespace.  Una mappa
    non trovata resta con offset ``None`` e non contribuisce alle metriche di
    offset/confine.
    """
    norm_source, index_map = normalize_with_map(source_text)
    spans: List[Dict[str, Any]] = []
    cursor = 0
    for node in nodes:
        raw_text = ""
        if hasattr(node, "get_content"):
            raw_text = node.get_content()
        elif hasattr(node, "text"):
            raw_text = str(getattr(node, "text") or "")
        norm_chunk = collapse_ws(raw_text)
        if not norm_chunk:
            spans.append(
                {
                    "text": str(raw_text),
                    "source_text": "",
                    "start": None,
                    "end": None,
                    "alignment": "empty",
                }
            )
            continue

        # Prefer offsets emitted by the chunker. Sentence windows may move
        # backwards in the source, so a forward-only text search is unsafe.
        node_start = getattr(node, "start_char_idx", None)
        node_end = getattr(node, "end_char_idx", None)
        direct = False
        try:
            direct_start, direct_end = int(node_start), int(node_end)
            direct = (
                0 <= direct_start < direct_end <= len(source_text)
                and collapse_ws(source_text[direct_start:direct_end]) == norm_chunk
            )
        except (TypeError, ValueError):
            direct = False
        if direct:
            start, end = direct_start, direct_end
            mode = "node_offsets"
        else:
            position, end_position, mode = locate_span(norm_source, norm_chunk, cursor)
            start, end = source_offsets(index_map, position, end_position)
        if start is None or end is None:
            spans.append(
                {
                    "text": str(raw_text),
                    "source_text": "",
                    "start": None,
                    "end": None,
                    "alignment": "not_found",
                }
            )
            continue
        spans.append(
            {
                "text": str(raw_text),
                "source_text": source_text[start:end],
                "start": start,
                "end": end,
                "alignment": mode,
            }
        )
        # Text-search fallbacks advance monotonically; authoritative node
        # offsets may move backwards (sentence windows).
        if mode != "node_offsets" and position is not None:
            cursor = position + 1
    return spans


# ---------------------------------------------------------------------------
# Campionamento risorse
# ---------------------------------------------------------------------------


class _PeakSampler:
    """Campiona RSS e CPU del processo in un thread separato (best-effort)."""

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = max(0.01, float(interval_s))
        self.peak_ram_mb: Optional[float] = None
        self.peak_cpu_percent: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._process = None

    def _sample(self) -> None:
        try:
            import psutil  # type: ignore
        except Exception:
            return
        try:
            process = psutil.Process(os.getpid())
            process.cpu_percent(None)
        except Exception:
            return
        while not self._stop.wait(self.interval_s):
            try:
                rss = process.memory_info().rss / (1024 * 1024)
                cpu = process.cpu_percent(None)
            except Exception:
                break
            self.peak_ram_mb = rss if self.peak_ram_mb is None else max(self.peak_ram_mb, rss)
            self.peak_cpu_percent = (
                cpu if self.peak_cpu_percent is None else max(self.peak_cpu_percent, cpu)
            )

    def __enter__(self) -> "_PeakSampler":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "peak_ram_mb": self.peak_ram_mb,
            "peak_cpu_percent": self.peak_cpu_percent,
            "sampling_interval_s": self.interval_s,
        }


# ---------------------------------------------------------------------------
# Preparazione task e varianti
# ---------------------------------------------------------------------------


def _hash_text(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def _sentences_signature(sample: Any) -> str:
    sentences = (getattr(sample, "metadata", {}) or {}).get("sentences") or []
    payload = [
        (
            int(item.get("doc_idx", 0) or 0),
            str(item.get("sentence_id") or ""),
            str(item.get("sentence_text") or ""),
        )
        for item in sentences
    ]
    return hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()


def _sentences_by_doc(sample: Any) -> Dict[int, List[str]]:
    """Raggruppa le frasi annotate del campione per indice documento."""

    grouped: Dict[int, List[str]] = {}
    sentences = (getattr(sample, "metadata", {}) or {}).get("sentences") or []
    for item in sentences:
        text = str(item.get("sentence_text") or "").strip()
        if not text:
            continue
        doc_idx = int(item.get("doc_idx", 0) or 0)
        grouped.setdefault(doc_idx, []).append(text)
    return grouped


def _task_gold_keys(sample: Any) -> Tuple[str, ...]:
    return tuple(sorted(str(k) for k in (sample.relevant_sentence_ids or [])))


def _group_tasks(samples: Sequence[Any]) -> Dict[str, List[Any]]:
    grouped: Dict[str, List[Any]] = {}
    for sample in samples:
        grouped.setdefault(str(sample.task_id), []).append(sample)
    return grouped


def _document_dependency_clusters(
    grouped: Mapping[str, Sequence[Any]],
) -> Dict[str, str]:
    """Connected components of tasks sharing at least one exact source document.

    A task with multiple source documents belongs to one component that joins
    every other task sharing any of those documents. This conservatively keeps
    transitive document dependence inside the same bootstrap cluster.
    """
    parent = {str(task_id): str(task_id) for task_id in grouped}

    def find(task_id: str) -> str:
        root = task_id
        while parent[root] != root:
            root = parent[root]
        while parent[task_id] != task_id:
            next_task = parent[task_id]
            parent[task_id] = root
            task_id = next_task
        return root

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left == root_right:
            return
        first, second = sorted((root_left, root_right))
        parent[second] = first

    first_task_by_document: Dict[str, str] = {}
    for task_id in sorted(grouped):
        variants = grouped[task_id]
        if not variants:
            continue
        documents = getattr(variants[0], "documents", None) or []
        for document in documents:
            if document is None or not str(document).strip():
                continue
            document_hash = _hash_text(normalize_text(document))
            previous = first_task_by_document.get(document_hash)
            if previous is None:
                first_task_by_document[document_hash] = str(task_id)
            else:
                union(str(task_id), previous)

    members_by_root: Dict[str, List[str]] = {}
    for task_id in sorted(parent):
        members_by_root.setdefault(find(task_id), []).append(task_id)
    cluster_by_task: Dict[str, str] = {}
    for members in members_by_root.values():
        cluster_id = _hash_text("|".join(members))
        for task_id in members:
            cluster_by_task[task_id] = cluster_id
    return cluster_by_task


def _variant_sort_key(sample: Any) -> Tuple[str, str, str]:
    metadata = getattr(sample, "metadata", {}) or {}
    return (
        str(metadata.get("annotating_model_name") or ""),
        str(metadata.get("generation_model_name") or ""),
        str(sample.sample_id or ""),
    )


def _variant_with_documents(sample: Any, documents: Sequence[str]) -> Any:
    """Copia la variante forzando gli stessi documenti del task."""
    clone = copy.copy(sample)
    clone.documents = [str(document) for document in documents]
    return clone


# ---------------------------------------------------------------------------
# Metriche per task
# ---------------------------------------------------------------------------


def _numeric_flat(value: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            out.update(_numeric_flat(child, name))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        out[prefix] = value
    return out


def _flatten_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for section in ("dimensional", "overlap_redundancy", "integrity"):
        flat.update(_numeric_flat(metrics.get(section) or {}))
    flat["n_documents"] = metrics.get("n_documents")
    flat["n_chunks"] = metrics.get("n_chunks")
    # Alias espliciti richiesti dalla lista metriche.
    overlap = metrics.get("overlap_redundancy") or {}
    dimensional = metrics.get("dimensional") or {}
    # Overlap/coverage are measured in source words using Unicode regex;
    # chunk lengths are measured separately with the declared model tokenizer.
    flat["average_overlap_words"] = overlap.get("average_overlap_words")
    flat["word_duplication_rate"] = overlap.get("word_duplication_rate")
    flat["unique_source_word_coverage"] = overlap.get("unique_source_word_coverage")
    flat["offset_measurement_complete"] = overlap.get("offset_measurement_complete")
    flat["offset_measurement_scope"] = overlap.get("offset_measurement_scope")
    flat["offset_aligned_chunk_fraction"] = overlap.get("offset_aligned_chunk_fraction")
    # Backwards-compatible names; these legacy fields are word-based.
    flat["average_overlap"] = overlap.get("average_overlap_words")
    flat["overlap_ratio"] = overlap.get("overlap_ratio_of_verified_chunk_words")
    flat["token_duplication_rate"] = overlap.get("word_duplication_rate")
    flat["unique_token_coverage"] = overlap.get("unique_source_word_coverage")
    flat["effective_corpus_size"] = overlap.get("effective_corpus_size_words")
    flat["chunk_length_tokenizer"] = dimensional.get("tokenizer")
    return flat


def _aggregate_gold(
    gold_results: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Aggrega le metriche gold delle varianti (nessuna unione).

    Ritorna ``(campi_task, dettaglio_varianti)``. I campi di primo livello sono
    la media sulle varianti valutabili; ``_min/_max/_range`` misurano la
    sensibilità. Se nessuna variante è valutabile, tutti i valori sono ``None``.
    """
    evaluable = [
        gold for gold in gold_results if bool(gold.get("evaluable", False))
    ]
    task_fields: Dict[str, Any] = {
        "gold_evaluable": bool(evaluable),
        "gold_evaluable_variants": len(evaluable),
        "gold_non_evaluable_variants": len(gold_results) - len(evaluable),
        "n_variants": len(gold_results),
    }
    variants: List[Dict[str, Any]] = []
    for gold in gold_results:
        item = {
            "evaluable": bool(gold.get("evaluable", False)),
            "reason": gold.get("reason"),
        }
        for metric in GOLD_METRICS:
            value = gold.get(metric)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                item[metric] = float(value)
            else:
                item[metric] = None
        if gold.get("n_gold_sentences") is not None:
            item["n_gold_sentences"] = gold.get("n_gold_sentences")
        variants.append(item)

    for metric in GOLD_METRICS:
        values = [
            float(gold[metric])
            for gold in evaluable
            if isinstance(gold.get(metric), (int, float))
            and not isinstance(gold.get(metric), bool)
        ]
        if values:
            task_fields[metric] = mean(values)
            task_fields[f"{metric}_min"] = min(values)
            task_fields[f"{metric}_max"] = max(values)
            task_fields[f"{metric}_range"] = max(values) - min(values)
        else:
            task_fields[metric] = None
            task_fields[f"{metric}_min"] = None
            task_fields[f"{metric}_max"] = None
            task_fields[f"{metric}_range"] = None
    return task_fields, {"variants": variants}


def _gold_conflict(variants: Sequence[Any]) -> bool:
    """Whether annotators disagree on relevant sentence IDs."""
    signatures = {_task_gold_keys(sample) for sample in variants}
    return len(signatures) > 1


def _sentence_source_conflict(variants: Sequence[Any]) -> bool:
    """Whether variants disagree on source sentence IDs/text/segmentation."""
    return len({_sentences_signature(sample) for sample in variants}) > 1


def _gold_annotation_jaccard(variants: Sequence[Any]) -> Optional[float]:
    """Mean pairwise Jaccard similarity between annotators' relevant sentence IDs."""
    from itertools import combinations

    if len(variants) < 2 or _sentence_source_conflict(variants):
        return None
    sets = [set(_task_gold_keys(sample)) for sample in variants]
    scores = []
    for left, right in combinations(sets, 2):
        union = left | right
        # Agreement over two empty annotations is undefined: there is no
        # positive or negative evidence to compare.
        if union:
            scores.append(len(left & right) / len(union))
    return mean(scores) if scores else None


def _alignment_for_variant(base_alignment: Any, variant: Any) -> Any:
    """Deriva l'allineamento della variante da quello calcolato sui documenti.

    Il matching chunk↔frase non dipende dal gold: si riusa quello del task e si
    sostituiscono solo gli identificativi gold, evitando di ricalcolare
    SequenceMatcher per ogni variante.
    """
    from collections import Counter

    gold = [str(k) for k in (variant.relevant_sentence_ids or [])]
    sentence_records = list(getattr(base_alignment, "sentence_records", []) or [])
    counts = Counter(sentence.sentence_id for sentence in sentence_records)
    ambiguous = sorted({sid for sid in gold if counts.get(sid, 0) > 1})
    missing = sorted({sid for sid in gold if counts.get(sid, 0) == 0})
    coverage = getattr(base_alignment, "sentence_coverage_by_id", {}) or {}
    unmapped = [sid for sid in gold if coverage.get(sid, 0.0) == 0.0]
    evaluable = bool(gold) and bool(sentence_records) and not ambiguous and not missing
    reason = None
    if not sentence_records:
        reason = "no_original_sentences"
    elif not gold:
        reason = "no_relevant_sentence_annotations"
    elif ambiguous:
        reason = "ambiguous_duplicate_gold_sentence_ids"
    elif missing:
        reason = "gold_sentence_ids_not_present_in_source_annotations"
    elif not evaluable:
        reason = getattr(base_alignment, "reason", None) or "gold_alignment_not_evaluable"
    return replace(
        base_alignment,
        gold_sentence_ids=gold,
        utilized_sentence_ids=[str(k) for k in (variant.utilized_sentence_ids or [])],
        unmapped_gold_sentence_ids=unmapped,
        ambiguous_gold_sentence_ids=ambiguous,
        evaluable=evaluable,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Studio
# ---------------------------------------------------------------------------



def _source_code_fingerprints() -> Dict[str, str]:
    """Hash the implementation modules that can affect chunking-study results."""
    from importlib.util import find_spec

    modules = (
        "ragbench.experiments.chunking_study",
        "ragbench.experiments.chunking_report",
        "ragbench.chunking.factory",
        "ragbench.chunking.base",
        "ragbench.chunking.fixed",
        "ragbench.chunking.recursive",
        "ragbench.chunking.sentence",
        "ragbench.chunking.semantic",
        "ragbench.chunking.metadata",
        "ragbench.chunking.tokenizer",
        "ragbench.evaluation.metrics.chunking.core",
        "ragbench.evaluation.validation.ground_truth",
        "ragbench.offsets",
        "ragbench.datasets.loader",
        "ragbench.datasets.normalization",
        "ragbench.datasets.validation",
        "ragbench.datasets.huggingface",
        "ragbench.datasets.splitting",
        "ragbench.config",
        "ragbench.analysis.statistical_tests",
    )
    fingerprints: Dict[str, str] = {}
    for module_name in modules:
        try:
            spec = find_spec(module_name)
            origin = getattr(spec, "origin", None) if spec else None
            if origin and Path(origin).is_file():
                fingerprints[module_name] = hashlib.sha256(
                    Path(origin).read_bytes()
                ).hexdigest()
        except (ImportError, ValueError, OSError):
            continue
    return fingerprints


def _package_version(distribution: str) -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version(distribution)
    except Exception:
        return None



def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    import pandas as pd

    pd.DataFrame(list(rows)).to_csv(path, index=False)


def _aggregate_long(
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    split: str,
) -> List[Dict[str, Any]]:
    """Aggregate structural metrics on all tasks and gold metrics on valid tasks.

    The retrieval common cohort is reported as a secondary comparison only;
    it must never shrink structural chunking or performance summaries.
    """
    numeric_columns: List[str] = []
    seen: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if key in _ID_COLUMNS or key in seen:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                seen.add(key)
                numeric_columns.append(key)

    def is_gold_metric(name: str) -> bool:
        return (
            name in GOLD_METRICS
            or name.startswith("gold_")
            or name.startswith("unmapped_gold_")
        )

    def finite_values(group: Sequence[Mapping[str, Any]], metric: str):
        return [
            float(row[metric])
            for row in group
            if isinstance(row.get(metric), (int, float))
            and not isinstance(row.get(metric), bool)
        ]

    out: List[Dict[str, Any]] = []
    by_config: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(str(row.get("config")), []).append(row)

    for config, group in by_config.items():
        evaluable = [
            row for row in group
            if bool(row.get("gold_task_evaluable", row.get("gold_evaluable")))
        ]
        common = [row for row in group if bool(row.get("common_cohort_eligible"))]
        first = group[0]

        for metric in numeric_columns:
            gold_metric = is_gold_metric(metric)
            offset_metric = metric in {
                "word_duplication_rate",
                "unique_source_word_coverage",
                "average_overlap_words",
                "token_duplication_rate",
                "unique_token_coverage",
                "average_overlap",
                "overlap_ratio",
                "source_coverage",
                "sentence_boundary_preservation_rate",
                "sentence_split_rate",
                "paragraph_integrity_rate",
                "paragraph_boundary_preservation_rate",
                "paragraph_split_rate",
                "gold_boundary_break_rate",
            }
            metric_rows = evaluable if gold_metric else group
            common_metric_rows = (
                [row for row in common if bool(row.get("gold_task_evaluable", row.get("gold_evaluable")))]
                if gold_metric
                else common
            )
            if offset_metric:
                metric_rows = [
                    row for row in metric_rows
                    if row.get("offset_measurement_complete") is True
                ]
                common_metric_rows = [
                    row for row in common_metric_rows
                    if row.get("offset_measurement_complete") is True
                ]
            values = finite_values(metric_rows, metric)
            common_values = finite_values(common_metric_rows, metric)
            stats = descriptive_stats(values)
            stats_common = descriptive_stats(common_values)
            out.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "config": config,
                    "method": first.get("method"),
                    "chunk_size": first.get("chunk_size"),
                    "chunk_overlap": first.get("chunk_overlap"),
                    "size_semantics": first.get("size_semantics"),
                    "segmentation_source": first.get("segmentation_source"),
                    "metric": metric,
                    "metric_scope": (
                        "gold_evaluable_tasks_with_complete_offsets"
                        if gold_metric and offset_metric
                        else ("gold_evaluable_tasks" if gold_metric
                              else ("all_tasks_with_complete_offsets" if offset_metric
                                    else "all_selected_tasks"))
                    ),
                    "n": len(values),
                    "mean": stats.get("mean"),
                    "median": stats.get("median"),
                    "std": stats.get("std"),
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "p25": stats.get("p25"),
                    "p75": stats.get("p75"),
                    "p90": stats.get("p90"),
                    "p95": stats.get("p95"),
                    "n_tasks": len(group),
                    "n_gold_evaluable_tasks": len(evaluable),
                    "n_non_evaluable_tasks": len(group) - len(evaluable),
                    "n_common_cohort_tasks": len(common),
                    "n_common_cohort_values": len(common_values),
                    "mean_common_cohort": stats_common.get("mean"),
                    "median_common_cohort": stats_common.get("median"),
                    "n_gold_evaluable_variants": sum(
                        int(row.get("gold_evaluable_variants") or 0)
                        for row in group
                    ),
                    "n_gold_non_evaluable_variants": sum(
                        int(row.get("gold_non_evaluable_variants") or 0)
                        for row in group
                    ),
                    "n_gold_values": len(values) if gold_metric else 0,
                    "n_offset_complete_tasks": sum(row.get("offset_measurement_complete") is True for row in group),
                }
            )
    return out

def _as_bool_series(values):
    """Parse persisted booleans without treating the string 'False' as True."""
    import pandas as pd

    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    normalized = values.astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y"})


def _group_aggregate(
    rows: Sequence[Mapping[str, Any]],
    group_key: str,
    *,
    dataset: str,
    split: str,
) -> List[Dict[str, Any]]:
    """Aggregate CuAD by contract/template with explicit metric populations."""
    import pandas as pd

    if not rows:
        return []
    frame = pd.DataFrame(list(rows))
    if group_key not in frame.columns or frame[group_key].isna().all():
        return []

    numeric_columns = [
        column
        for column in frame.columns
        if column not in _ID_COLUMNS
        and pd.api.types.is_numeric_dtype(frame[column])
    ]

    def is_gold_metric(name: str) -> bool:
        return name in GOLD_METRICS or name.startswith("gold_") or name.startswith("unmapped_gold_")

    offset_metrics = {
        "word_duplication_rate", "unique_source_word_coverage",
        "average_overlap_words", "token_duplication_rate",
        "unique_token_coverage", "average_overlap", "overlap_ratio",
        "source_coverage", "sentence_boundary_preservation_rate",
        "sentence_split_rate", "paragraph_integrity_rate",
        "paragraph_boundary_preservation_rate", "paragraph_split_rate",
        "gold_boundary_break_rate",
    }

    records: List[Dict[str, Any]] = []
    for (config, group_value), group in frame.groupby(["config", group_key], dropna=True):
        first = group.iloc[0]
        if "gold_task_evaluable" in group:
            gold_evaluable = group[_as_bool_series(group["gold_task_evaluable"])]
        elif "gold_evaluable" in group:
            gold_evaluable = group[_as_bool_series(group["gold_evaluable"])]
        else:
            gold_evaluable = group.iloc[0:0]
        if "offset_measurement_complete" in group:
            offset_complete = group[_as_bool_series(group["offset_measurement_complete"])]
        else:
            offset_complete = group.iloc[0:0]

        record: Dict[str, Any] = {
            "dataset": dataset,
            "split": split,
            "config": config,
            "method": first.get("method"),
            "chunk_size": first.get("chunk_size"),
            "chunk_overlap": first.get("chunk_overlap"),
            "size_semantics": first.get("size_semantics"),
            "segmentation_source": first.get("segmentation_source"),
            group_key: group_value,
            "n_tasks": int(len(group)),
            "n_gold_evaluable_tasks": int(len(gold_evaluable)),
            "n_offset_complete_tasks": int(len(offset_complete)),
        }
        for metric in numeric_columns:
            subset = gold_evaluable if is_gold_metric(metric) else group
            if metric in offset_metrics:
                subset = (
                    subset[_as_bool_series(subset["offset_measurement_complete"])]
                    if "offset_measurement_complete" in subset
                    else subset.iloc[0:0]
                )
            values = pd.to_numeric(subset[metric], errors="coerce").dropna()
            record[metric] = float(values.mean()) if not values.empty else None
            record[f"{metric}_n"] = int(values.count())
        records.append(record)
    return records


def _chunk_records_for_task(
    *,
    dataset: str,
    split: str,
    task_id: str,
    config: ChunkingConfig,
    nodes: Sequence[Any],
    include_text: bool,
) -> Iterable[Dict[str, Any]]:
    for node in nodes:
        metadata = getattr(node, "metadata", {}) or {}
        text = node.get_content() if hasattr(node, "get_content") else str(getattr(node, "text", ""))
        record = {
            "dataset": dataset,
            "split": split,
            "task_id": task_id,
            "config": config.name,
            "method": config.method,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "size_semantics": config.size_semantics,
            "segmentation_source": metadata.get("segmentation_source"),
            "chunk_id": metadata.get("chunk_id"),
            "document_id": metadata.get("document_id"),
            "doc_idx": metadata.get("doc_idx"),
            "start_offset": metadata.get("start_offset"),
            "end_offset": metadata.get("end_offset"),
            "offset_alignment": metadata.get("offset_alignment"),
            "offset_mapping": metadata.get("offset_mapping"),
            "n_tokens": conta_token(text),
        }
        if include_text:
            record["text"] = text
        yield record


def run_chunking_study(
    dataset: str,
    *,
    split: str = "validation",
    methods: Optional[Sequence[str]] = None,
    sizes: Optional[Sequence[int]] = None,
    samples: int = 0,
    seed: int = 42,
    min_chunks: int = MIN_CHUNKS_PER_TASK,
    outdir: Optional[str] = None,
    overlap_ratio: float = CHUNK_GRID_OVERLAP_RATIO,
    dedup_questions: bool = False,
    dataset_id: Optional[str] = None,
    revision: Optional[str] = None,
    include_chunk_text: bool = True,
    resume: bool = False,
    generate_report: bool = True,
    log: Optional[callable] = None,
) -> Dict[str, Any]:
    """Esegue lo studio di chunking per un dataset e salva tutti i risultati.

    Ritorna il manifest dello studio, inclusi i percorsi dei file prodotti.
    """
    if dataset not in {"techqa", "cuad"}:
        raise ValueError("dataset deve essere 'techqa' oppure 'cuad'.")
    if samples < 0:
        raise ValueError("samples deve essere >= 0 (0 = tutti i task).")
    if min_chunks < 1:
        raise ValueError("min_chunks deve essere >= 1.")

    def _log(message: str) -> None:
        if log:
            log(message)

    configs = build_chunking_configs(
        methods,
        sizes,
        overlap_ratio=overlap_ratio,
    )
    started = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = (
        Path(outdir)
        if outdir
        else Path(RESULTS_DIR) / dataset / "chunking_study"
    )
    study_dir = root if outdir else root / stamp
    study_dir.mkdir(parents=True, exist_ok=True)

    _log(f"[{dataset}] caricamento dataset {dataset_id or 'default'} split={split}")
    effective_dataset_id = dataset_id or RAGBENCH_DATASET_ID
    effective_revision = revision or RAGBENCH_REVISION
    raw_dataset = carica_ragbench(
        config=dataset,
        split=split,
        num_samples=0,
        dataset_id=effective_dataset_id,
        seed=seed,
        strategy="all",
        revision=effective_revision,
        dedup_questions=False,
    )
    from ragbench.datasets.validation import audit_records

    source_audit, canonical_records = audit_records(
        raw_dataset, dataset=dataset, split=split
    )
    # Preserve the raw annotation rows. _group_tasks below deduplicates the
    # retrieval task identity while retaining every annotator/generator variant.
    # Canonical records are used only for the audit, never as the gold source.
    hf_dataset = raw_dataset
    samples_raw = [
        normalizza_campione(dict(row), dataset=dataset, split=split)
        for row in hf_dataset
    ]
    grouped = _group_tasks(samples_raw)
    all_task_ids = sorted(grouped)
    selected_ids = list(all_task_ids)
    if samples and samples < len(all_task_ids):
        rng = random.Random(seed)
        selected_ids = sorted(rng.sample(all_task_ids, samples))
    # Build dependency components on the actual selected study population,
    # not on unselected tasks that could create artificial transitive links.
    document_dependency_clusters = _document_dependency_clusters(
        {task_id: grouped[task_id] for task_id in selected_ids}
    )
    source_task_records = {
        str(row.get("task_id")): row for row in source_audit["task_records"]
    }
    selected_source_records = [
        source_task_records[task_id]
        for task_id in selected_ids
        if task_id in source_task_records
    ]
    selected_source_evaluable_rows = sum(
        int(row.get("gold_evaluable_variants") or 0)
        for row in selected_source_records
    )
    selected_source_aligned_rows = sum(
        int(row.get("gold_source_aligned_variants") or 0)
        for row in selected_source_records
    )
    selected_source_rows = sum(
        int(row.get("raw_variant_count") or 1)
        for row in selected_source_records
    )
    selected_source_aligned_task_count = sum(
        int(row.get("gold_source_aligned_variants") or 0) > 0
        for row in selected_source_records
    )
    selected_consensus_evaluable_task_count = sum(
        bool(row.get("gold_evaluable"))
        for row in selected_source_records
    )
    _log(
        f"[{dataset}] righe={len(samples_raw)} task={len(all_task_ids)} "
        f"selezionati={len(selected_ids)} varianti_medie="
        f"{mean(len(grouped[t]) for t in selected_ids) if selected_ids else 0:.2f}"
    )

    annotation_fingerprint_payload = [
        {
            "task_id": task_id,
            "sample_id": str(variant.sample_id or ""),
            "annotator": (getattr(variant, "metadata", {}) or {}).get("annotating_model_name"),
            "gold_sentence_ids": sorted(str(value) for value in (variant.relevant_sentence_ids or [])),
            "source_sentence_signature": _sentences_signature(variant),
        }
        for task_id in selected_ids
        for variant in sorted(grouped[task_id], key=_variant_sort_key)
    ]
    dataset_fingerprint = _hash_text(
        json.dumps(
            {
                "task_ids": all_task_ids,
                "annotation_variants": annotation_fingerprint_payload,
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    )
    manifest: Dict[str, Any] = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "dataset": dataset,
        "split": split,
        "dataset_id": effective_dataset_id,
        "revision": effective_revision,
        "dataset_fingerprint": dataset_fingerprint,
        "config_fingerprints": {config.name: config.config_hash for config in configs},
        "embedding_model": EMBED_MODEL,
        "embedding_model_revision": "unpinned_by_current_embedding_adapter",
        "environment": {
            "python": __import__("sys").version,
            "platform": __import__("platform").platform(),
            "processor": __import__("platform").processor() or None,
            "cpu_count": os.cpu_count(),
            "source_revision": (
                os.getenv("GITHUB_SHA")
                or os.getenv("RAGBENCH_GIT_COMMIT")
                or None
            ),
        },
        "source_code_fingerprints": _source_code_fingerprints(),
        "software_versions": {
            package: _package_version(package)
            for package in (
                "ragbench",
                "llama-index-core",
                "llama-index-embeddings-huggingface",
                "sentence-transformers",
                "tiktoken",
                "numpy",
                "pandas",
                "pyarrow",
                "datasets",
            )
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "requested_samples": samples,
        "dedup_questions_requested": bool(dedup_questions),
        "task_deduplication_policy": (
            "group_by_stable_task_id_preserving_all_annotation_variants"
        ),
        "n_raw_rows": source_audit["summary"]["raw_rows"],
        "n_input_records": len(samples_raw),
        "n_tasks_available": len(all_task_ids),
        "n_tasks_selected": len(selected_ids),
        "source_gold_evaluability": {
            "evaluable_rows": source_audit["summary"]["gold_evaluable_rows"],
            "non_evaluable_rows": source_audit["summary"]["gold_non_evaluable_rows"],
            "source_aligned_rows": source_audit["summary"]["gold_source_aligned_rows"],
            "source_unaligned_rows": source_audit["summary"]["gold_source_unaligned_rows"],
            "n_rows": source_audit["summary"]["raw_rows"],
            # Dataset-audit task counts require a single non-conflicting
            # canonical gold set; they are consensus counts, not variant-level.
            "consensus_evaluable_tasks": source_audit["summary"]["gold_evaluable_tasks"],
            "consensus_non_evaluable_tasks": source_audit["summary"]["gold_non_evaluable_tasks"],
            "evaluable_tasks": source_audit["summary"]["gold_evaluable_tasks"],
            "non_evaluable_tasks": source_audit["summary"]["gold_non_evaluable_tasks"],
            "n_tasks": source_audit["summary"]["unique_tasks"],
            "selected_evaluable_rows": selected_source_evaluable_rows,
            "selected_non_evaluable_rows": (
                selected_source_rows - selected_source_evaluable_rows
            ),
            "selected_source_aligned_rows": selected_source_aligned_rows,
            "selected_source_unaligned_rows": (
                selected_source_evaluable_rows - selected_source_aligned_rows
            ),
            "selected_source_aligned_annotation_variants": selected_source_aligned_rows,
            "selected_tasks_with_source_aligned_variants": selected_source_aligned_task_count,
            "selected_consensus_evaluable_tasks": selected_consensus_evaluable_task_count,
            "selected_rows": selected_source_rows,
            "selected_tasks": len(selected_ids),
        },
        "methods": [config.method for config in configs],
        "sizes": [config.chunk_size for config in configs if config.chunk_size],
        "configs": [config.to_dict() for config in configs],
        "overlap_ratio": overlap_ratio,
        "min_chunks_for_benchmark_eligibility": min_chunks,
        "notes": [
            f"La soglia di {min_chunks} chunk è un criterio di ammissibilità del task, "
            "non una metrica di qualità del chunking.",
            "TechQA: le metriche gold sono calcolate per variante di "
            "annotazione, senza unione; i campi _min/_max/_range riportano la "
            "sensibilità a livello di task.",
            "Gold Span Coverage misura l'unione dei chunk; Gold Span Integrity "
            "misura la presenza integrale in un singolo chunk.",
            "Semantic: chunk_size è un limite massimo, non un target; il "
            "chunker non implementa overlap e il campo chunk_overlap resta 0.",
            "Sentence e sentence_window usano segmentazione regex autonoma; "
            "sentence_oracle e sentence_window_oracle usano le frasi annotate "
            "del dataset e sono upper-bound diagnostici.",
            "sentence_window_N copre fino a N frasi totali (2*window+1), meno "
            "ai bordi del documento.",
            "Hierarchical produce solo i nodi foglia: i livelli superiori non "
            "sono valutati né indicizzati.",
            "Gli offset sono verificati per uguaglianza a meno di whitespace; "
            "gli overlap sono calcolati sulle parole sorgente verificate e "
            "riportano la frazione di chunk con offset validi.",
            "La latenza semantic include il chunking con embedding; il costo "
            "esclusivo dell'inferenza degli embedding non è strumentato separatamente.",
        ],
        "files": {},
        "errors": [],
    }

    study_identity = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "dataset": dataset,
        "split": split,
        "dataset_id": effective_dataset_id,
        "revision": effective_revision,
        "seed": seed,
        "requested_samples": samples,
        "selected_task_ids": selected_ids,
        "min_chunks": min_chunks,
        "overlap_ratio": overlap_ratio,
        "config_fingerprints": manifest["config_fingerprints"],
        "software_versions": manifest["software_versions"],
        "source_code_fingerprints": manifest["source_code_fingerprints"],
        "environment": manifest["environment"],
        "embedding_model": manifest["embedding_model"],
        "embedding_model_revision": manifest["embedding_model_revision"],
        "include_chunk_text": include_chunk_text,
    }
    manifest["study_fingerprint"] = _hash_text(
        json.dumps(study_identity, sort_keys=True, ensure_ascii=False, default=str)
    )
    manifest_path = study_dir / "manifest.json"
    if resume and task_metrics_path.exists():
        if not manifest_path.exists():
            raise ValueError(
                "Impossibile riprendere: task_metrics.jsonl esiste ma manca manifest.json."
            )
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            previous_manifest.get("schema_version") != STUDY_SCHEMA_VERSION
            or previous_manifest.get("study_fingerprint") != manifest["study_fingerprint"]
        ):
            raise ValueError(
                "La run esistente non corrisponde a schema/config/dataset/seed correnti. "
                "Usare una nuova directory oppure ripristinare la configurazione originale."
            )
    _write_json(manifest_path, manifest)

    rows: List[Dict[str, Any]] = []
    config_runtime: Dict[str, Dict[str, Any]] = {}
    chunk_counts: Dict[str, Dict[str, int]] = {config.name: {} for config in configs}
    gold_evaluable_ids: set[str] = set()
    gold_consensus_evaluable_ids: set[str] = set()
    strict_evaluable_ids: set[str] = set()

    # Ripresa: salta le coppie (config, task) già presenti.
    completed: set[Tuple[str, str]] = set()
    task_metrics_path = study_dir / "task_metrics.jsonl"
    if resume and task_metrics_path.exists():
        with task_metrics_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                rows.append(row)
                completed.add((str(row.get("config")), str(row.get("task_id"))))
                chunk_counts.setdefault(str(row.get("config")), {})[
                    str(row.get("task_id"))
                ] = int(row.get("n_chunks") or 0)
                if row.get("gold_task_evaluable", row.get("gold_evaluable")):
                    gold_evaluable_ids.add(str(row.get("task_id")))
                if row.get("gold_consensus_evaluable"):
                    gold_consensus_evaluable_ids.add(str(row.get("task_id")))
                if row.get("gold_strict_evaluable"):
                    strict_evaluable_ids.add(str(row.get("task_id")))
        _log(f"[{dataset}] ripresa: {len(completed)} coppie config/task già calcolate")

    mode = "a" if completed else "w"
    metrics_handle = task_metrics_path.open(mode, encoding="utf-8")
    chunk_artifacts_path = study_dir / "chunks.jsonl.gz"
    if resume and completed and not chunk_artifacts_path.exists():
        metrics_handle.close()
        raise ValueError(
            "Impossibile riprendere: task_metrics.jsonl contiene task completati "
            "ma chunks.jsonl.gz non esiste."
        )
    chunks_mode = "at" if resume and completed else "wt"
    chunks_handle = gzip.open(
        chunk_artifacts_path, chunks_mode, encoding="utf-8"
    )

    semantic_model = None
    semantic_model_initialization_s = 0.0
    if any(config.method == "semantic" for config in configs):
        from ragbench.chunking import get_default_embed_model

        model_started = time.perf_counter()
        semantic_model = get_default_embed_model()
        semantic_model_initialization_s = time.perf_counter() - model_started
        manifest["semantic_model_initialization_s"] = semantic_model_initialization_s
        _write_json(manifest_path, manifest)

    try:
        for config_index, config in enumerate(configs, start=1):
            _log(
                f"[{dataset}] config {config_index}/{len(configs)}: {config.name}"
            )
            embed_model = semantic_model if config.method == "semantic" else None
            splitter = crea_splitter(
                config.method,
                embed_model=embed_model,
                **config.splitter_kwargs(),
            )

            # Cache dei chunk per singolo documento: CuAD riusa lo stesso
            # contratto per più task, quindi si evita di risegmentarlo.
            doc_cache: Dict[Tuple[str, ...], Dict[str, Any]] = {}
            alignment_cache: Dict[Tuple[str, str, str], Any] = {}
            config_started = time.perf_counter()
            config_embedding_inference_s = 0.0
            config_embedding_batch_calls = 0
            config_embeddings_created = 0
            config_cache_hits = 0
            config_cache_misses = 0
            sampler = _PeakSampler()

            with sampler:
                for task_index, task_id in enumerate(selected_ids, start=1):
                    if (config.name, task_id) in completed:
                        continue
                    variants = sorted(grouped[task_id], key=_variant_sort_key)
                    primary = variants[0]
                    documents = [
                        str(text)
                        for text in (getattr(primary, "documents", None) or [])
                        if str(text).strip()
                    ]
                    if not documents:
                        manifest["errors"].append(
                            {
                                "config": config.name,
                                "task_id": task_id,
                                "error": "task_without_documents",
                            }
                        )
                        continue
                    doc_hashes = tuple(_hash_text(document) for document in documents)
                    dataset_sentences: Dict[int, List[str]] = {}
                    if config.method in _ORACLE_METHODS:
                        dataset_sentences = _sentences_by_doc(primary)

                    spans_by_doc: List[List[Dict[str, Any]]] = []
                    latency_s = 0.0
                    cold_estimated_latency_s = 0.0
                    embedding_inference_s = 0.0
                    cold_estimated_embedding_inference_s = 0.0
                    embedding_batch_calls = 0
                    embeddings_created = 0
                    source_tokens_total = 0
                    cold_estimated_source_tokens = 0
                    uncached_chunk_count = 0
                    cold_estimated_chunk_count = 0
                    chunk_cache_hits = 0
                    chunk_cache_misses = 0
                    for doc_idx, document in enumerate(documents):
                        segmentation_fingerprint = (
                            _sentences_signature(primary)
                            if config.method in _ORACLE_METHODS
                            else "natural"
                        )
                        cache_key = (
                            _hash_text(document),
                            config.config_hash,
                            segmentation_fingerprint,
                        )
                        cached = doc_cache.get(cache_key)
                        cache_hit = cached is not None
                        if cached is None:
                            chunk_cache_misses += 1
                            doc_started = time.perf_counter()
                            doc_metadata: Dict[str, Any] = {
                                "doc_idx": doc_idx,
                                "num_source_docs": len(documents),
                            }
                            if dataset_sentences.get(doc_idx):
                                doc_metadata["source_sentences"] = list(
                                    dataset_sentences[doc_idx]
                                )
                            doc = Document(
                                text=document,
                                metadata=doc_metadata,
                            )
                            embedding_before = float(
                                getattr(splitter, "embedding_inference_time_s", 0.0)
                            )
                            embedding_calls_before = int(
                                getattr(splitter, "embedding_batch_calls", 0)
                            )
                            embeddings_before = int(
                                getattr(splitter, "embeddings_created", 0)
                            )
                            nodes = list(
                                splitter.get_nodes_from_documents(
                                    [doc], show_progress=False
                                )
                            )
                            spans = _map_nodes_to_source(document, nodes)
                            elapsed = time.perf_counter() - doc_started
                            cached = {
                                "spans": spans,
                                "latency_s": elapsed,
                                "embedding_inference_s": max(
                                    0.0,
                                    float(getattr(splitter, "embedding_inference_time_s", 0.0))
                                    - embedding_before,
                                ),
                                "embedding_batch_calls": max(
                                    0,
                                    int(getattr(splitter, "embedding_batch_calls", 0))
                                    - embedding_calls_before,
                                ),
                                "embeddings_created": max(
                                    0,
                                    int(getattr(splitter, "embeddings_created", 0))
                                    - embeddings_before,
                                ),
                                "n_tokens": conta_token(document),
                            }
                            doc_cache[cache_key] = cached
                        if cache_hit:
                            chunk_cache_hits += 1
                        else:
                            latency_s += float(cached["latency_s"])
                            embedding_inference_s += float(cached.get("embedding_inference_s") or 0.0)
                            embedding_batch_calls += int(cached.get("embedding_batch_calls") or 0)
                            embeddings_created += int(cached.get("embeddings_created") or 0)
                            source_tokens_total += int(cached.get("n_tokens") or 0)
                            uncached_chunk_count += len(cached["spans"])
                        # Cold estimate is the per-document cost measured on the
                        # first cache miss, reused only as an estimate, never
                        # counted again in actual incremental runtime.
                        cold_estimated_latency_s += float(cached["latency_s"])
                        cold_estimated_embedding_inference_s += float(
                            cached.get("embedding_inference_s") or 0.0
                        )
                        cold_estimated_source_tokens += int(cached.get("n_tokens") or 0)
                        cold_estimated_chunk_count += len(cached["spans"])
                        spans_by_doc.append(cached["spans"])

                    config_embedding_inference_s += embedding_inference_s
                    config_embedding_batch_calls += embedding_batch_calls
                    config_embeddings_created += embeddings_created
                    config_cache_hits += chunk_cache_hits
                    config_cache_misses += chunk_cache_misses

                    nodes = []
                    for doc_idx, spans in enumerate(spans_by_doc):
                        for span in spans:
                            if config.method in _ONE_SHOT_METHODS:
                                segmentation_source = (
                                    "dataset_sentences_oracle"
                                    if config.method in _ORACLE_METHODS
                                    and bool(dataset_sentences.get(doc_idx))
                                    else "regex"
                                )
                            else:
                                segmentation_source = "n/a"
                            metadata = {
                                "task_id": task_id,
                                "config_hash": config.config_hash,
                                "question_id": 0,
                                "sample_id": str(primary.sample_id or ""),
                                "doc_idx": doc_idx,
                                "document_id": f"{task_id}_d{doc_idx}",
                                "num_source_docs": len(documents),
                                "chunker": config.method,
                                "chunker_type": config.method,
                                "chunker_params": config.splitter_kwargs(),
                                "chunk_size": config.chunk_size,
                                "chunk_overlap": config.chunk_overlap,
                                "size_semantics": config.size_semantics,
                                "segmentation_source": segmentation_source,
                                "start_offset": span.get("start"),
                                "end_offset": span.get("end"),
                                "offset_alignment": (
                                    "exact_source_slice"
                                    if span.get("alignment") in {"contiguous", "node_offsets"}
                                    else (
                                        "anchored_source_slice"
                                        if span.get("alignment") == "anchored"
                                        else "not_exact_or_not_unique_source_substring"
                                    )
                                ),
                                "offset_mapping": span.get("alignment"),
                            }
                            nodes.append(
                                TextNode(text=span["text"], metadata=metadata)
                            )
                    nodes = assegna_chunk_ids(nodes)
                    segmentation_sources = {
                        str((getattr(node, "metadata", {}) or {}).get(
                            "segmentation_source"
                        ))
                        for node in nodes
                    }
                    segmentation_sources -= {"None", "n/a"}
                    task_segmentation = (
                        "mixed"
                        if len(segmentation_sources) > 1
                        else next(iter(segmentation_sources), "n/a")
                    )

                    gold_results: List[Dict[str, Any]] = []
                    variant_metric_results: List[Dict[str, Any]] = []
                    first_metrics: Optional[Dict[str, Any]] = None
                    for variant in variants:
                        # Source sentence annotations can differ between annotators.
                        # Build each alignment from that variant instead of reusing
                        # the primary variant's sentence index.
                        alignment_key = (
                            "|".join(doc_hashes),
                            _sentences_signature(variant),
                            config.config_hash,
                        )
                        variant_alignment = alignment_cache.get(alignment_key)
                        if variant_alignment is None:
                            engine = GroundTruthAlignmentEngine(
                                [_variant_with_documents(variant, documents)]
                            )
                            variant_alignment = engine.align_index(0, nodes)
                            alignment_cache[alignment_key] = variant_alignment
                        metrics = calcola_metriche_chunking(
                            documents,
                            nodes,
                            target_chunk_size=config.chunk_size,
                            expected_task_id=task_id,
                            alignment=variant_alignment,
                        )
                        if first_metrics is None:
                            first_metrics = metrics
                        variant_metric_results.append(metrics)
                        gold_results.append(metrics.get("gold") or {})

                    first_metrics = first_metrics or calcola_metriche_chunking(
                        documents,
                        nodes,
                        target_chunk_size=config.chunk_size,
                        expected_task_id=task_id,
                    )
                    task_row: Dict[str, Any] = {
                        "dataset": dataset,
                        "split": split,
                        "config": config.name,
                        "config_hash": config.config_hash,
                        "method": config.method,
                        "chunk_size": config.chunk_size,
                        "chunk_overlap": config.chunk_overlap,
                        "size_semantics": config.size_semantics,
                        "segmentation_source": task_segmentation,
                        "task_id": task_id,
                        "document_cluster_id": document_dependency_clusters[task_id],
                        "sample_id": str(primary.sample_id or ""),
                        "primary_sample_id": str(primary.sample_id or ""),
                        "primary_annotator_model": (
                            getattr(primary, "metadata", {}) or {}
                        ).get("annotating_model_name"),
                        "oracle_segmentation_annotator_model": (
                            (getattr(primary, "metadata", {}) or {}).get("annotating_model_name")
                            if config.method in _ORACLE_METHODS and bool(dataset_sentences) else None
                        ),
                        "oracle_segmentation_sample_id": (
                            str(primary.sample_id or "")
                            if config.method in _ORACLE_METHODS and bool(dataset_sentences) else None
                        ),
                        "contract_id": getattr(primary, "contract_id", None),
                        "question_template_id": getattr(
                            primary, "question_template_id", None
                        ),
                        "n_documents": len(documents),
                        "n_variants": len(variants),
                        "gold_conflict": _gold_conflict(variants),
                        "gold_source_sentence_conflict": _sentence_source_conflict(variants),
                        "gold_annotation_agreement": (
                            not _gold_conflict(variants) if len(variants) >= 2 else None
                        ),
                        "annotation_jaccard": _gold_annotation_jaccard(variants),
                        "gold_source_sentence_agreement": (
                            not _sentence_source_conflict(variants)
                            if len(variants) >= 2 else None
                        ),
                        "gold_strict_evaluable": bool(
                            len(variants) == 1 and gold_results
                            and bool(gold_results[0].get("evaluable"))
                        ),
                        # Incremental cost is measured only when this task
                        # actually caused document chunking (cache misses).
                        "chunking_latency_s": latency_s,
                        "chunking_incremental_latency_s": latency_s,
                        "chunking_uncached_estimated_s": cold_estimated_latency_s,
                        "chunking_cold_estimated_s": cold_estimated_latency_s,
                        "average_chunking_latency_s": (
                            latency_s / len(documents) if documents else None
                        ),
                        "chunk_cache_hit_documents": chunk_cache_hits,
                        "chunk_cache_miss_documents": chunk_cache_misses,
                        "source_tokens": source_tokens_total,
                        "source_tokens_cold_estimate": cold_estimated_source_tokens,
                        "chunks_created_incrementally": uncached_chunk_count,
                        "chunks_uncached_estimate": cold_estimated_chunk_count,
                        "chunking_throughput_tokens_per_s": (
                            source_tokens_total / latency_s if latency_s > 0 else None
                        ),
                        "chunking_uncached_estimated_throughput_tokens_per_s": (
                            cold_estimated_source_tokens / cold_estimated_latency_s
                            if cold_estimated_latency_s > 0 else None
                        ),
                        "chunking_uncached_estimated_chunks_per_s": (
                            cold_estimated_chunk_count / cold_estimated_latency_s
                            if cold_estimated_latency_s > 0 else None
                        ),
                        "chunking_cold_estimated_throughput_tokens_per_s": (
                            cold_estimated_source_tokens / cold_estimated_latency_s
                            if cold_estimated_latency_s > 0 else None
                        ),
                        "chunks_generated_per_second": (
                            uncached_chunk_count / latency_s if latency_s > 0 else None
                        ),
                        "semantic_chunking_with_embeddings_s": (
                            latency_s if config.method == "semantic" else None
                        ),
                        "semantic_embedding_inference_s": (
                            embedding_inference_s if config.method == "semantic" else None
                        ),
                        "semantic_embedding_inference_cold_estimate_s": (
                            cold_estimated_embedding_inference_s
                            if config.method == "semantic" else None
                        ),
                        "semantic_embedding_batch_calls": (
                            embedding_batch_calls if config.method == "semantic" else None
                        ),
                        "semantic_embeddings_created": (
                            embeddings_created if config.method == "semantic" else None
                        ),
                        "semantic_embedding_cost_s": (
                            embedding_inference_s if config.method == "semantic" else None
                        ),
                    }
                    task_row.update(_flatten_metrics(first_metrics))
                    # Sentence-boundary metrics depend on each annotation
                    # variant's source sentence index. Aggregate those variants
                    # explicitly instead of silently reporting the first one.
                    for metric_name in (
                        "sentence_boundary_preservation_rate",
                        "sentence_split_rate",
                        "sentence_boundary_evaluable_sentences",
                        "sentence_split_evaluable_sentences",
                    ):
                        values = [
                            float((result.get("integrity") or {}).get(metric_name))
                            for result in variant_metric_results
                            if isinstance((result.get("integrity") or {}).get(metric_name), (int, float))
                            and not isinstance((result.get("integrity") or {}).get(metric_name), bool)
                        ]
                        task_row[metric_name] = mean(values) if values else None
                        task_row[f"{metric_name}_min"] = min(values) if values else None
                        task_row[f"{metric_name}_max"] = max(values) if values else None
                        task_row[f"{metric_name}_n_variants"] = len(values)
                    gold_fields, variants_detail = _aggregate_gold(gold_results)
                    task_row.update(gold_fields)
                    # Any source-aligned annotation variant contributes to the
                    # gold cohort. Disagreement remains visible as sensitivity data
                    # and is not an automatic reason to discard the task.
                    task_row["gold_task_evaluable"] = bool(task_row.get("gold_evaluable"))
                    task_row["gold_consensus_evaluable"] = bool(
                        len(variants) >= 2
                        and len(gold_results) == len(variants)
                        and all(bool(gold.get("evaluable")) for gold in gold_results)
                        and not task_row.get("gold_conflict")
                        and not task_row.get("gold_source_sentence_conflict")
                    )
                    for detail, variant in zip(variants_detail["variants"], variants):
                        detail["sample_id"] = str(variant.sample_id or "")
                        detail["annotating_model_name"] = (
                            getattr(variant, "metadata", {}) or {}
                        ).get("annotating_model_name")
                        detail["gold_sentence_ids"] = list(variant.relevant_sentence_ids or [])
                        detail["sentence_source_signature"] = _sentences_signature(variant)
                    task_row["gold_variants"] = variants_detail["variants"]
                    task_row["gold_evaluable_variant_ids"] = [
                        str(variant.sample_id)
                        for variant, gold in zip(variants, gold_results)
                        if bool(gold.get("evaluable"))
                    ]
                    task_row["gold_non_evaluable_variant_ids"] = [
                        str(variant.sample_id)
                        for variant, gold in zip(variants, gold_results)
                        if not bool(gold.get("evaluable"))
                    ]
                    rows.append(task_row)
                    metrics_handle.write(json.dumps(task_row, ensure_ascii=False) + "\n")
                    chunk_counts[config.name][task_id] = int(
                        task_row.get("n_chunks") or 0
                    )
                    if task_row.get("gold_task_evaluable"):
                        gold_evaluable_ids.add(task_id)
                    if task_row.get("gold_consensus_evaluable"):
                        gold_consensus_evaluable_ids.add(task_id)
                    if task_row.get("gold_strict_evaluable"):
                        strict_evaluable_ids.add(task_id)

                    if chunks_handle is not None:
                        for record in _chunk_records_for_task(
                            dataset=dataset,
                            split=split,
                            task_id=task_id,
                            config=config,
                            nodes=nodes,
                            include_text=include_chunk_text,
                        ):
                            chunks_handle.write(
                                json.dumps(record, ensure_ascii=False) + "\n"
                            )
                    if task_index % 25 == 0 or task_index == len(selected_ids):
                        _log(
                            f"[{dataset}] {config.name}: {task_index}/"
                            f"{len(selected_ids)} task"
                        )

            config_runtime[config.name] = {
                "wall_clock_s": time.perf_counter() - config_started,
                "n_documents": len(doc_cache),
                "n_tasks": len(selected_ids),
                "document_chunk_cache_hits": config_cache_hits,
                "document_chunk_cache_misses": config_cache_misses,
                "semantic_model_initialization_s": (
                    semantic_model_initialization_s if config.method == "semantic" else None
                ),
                "semantic_embedding_inference_s": (
                    config_embedding_inference_s if config.method == "semantic" else None
                ),
                "semantic_embedding_batch_calls": (
                    config_embedding_batch_calls if config.method == "semantic" else None
                ),
                "semantic_embeddings_created": (
                    config_embeddings_created if config.method == "semantic" else None
                ),
                **sampler.as_dict(),
            }
    finally:
        metrics_handle.close()
        if chunks_handle is not None:
            chunks_handle.close()

    # Coorte comune: la soglia è un criterio di ammissibilità, non qualità.
    from ragbench.datasets.splitting import select_common_cohort, select_individual_cohorts

    evaluable_for_cohort = sorted(gold_evaluable_ids)
    common_cohort = {}
    individual_cohorts = {}
    if chunk_counts and evaluable_for_cohort:
        try:
            common_cohort = select_common_cohort(
                chunk_counts,
                evaluable_for_cohort,
                min_chunks=min_chunks,
            )
            individual_cohorts = select_individual_cohorts(
                chunk_counts,
                evaluable_for_cohort,
                min_chunks=min_chunks,
            )
        except ValueError as exc:
            manifest["errors"].append({"error": f"cohort: {exc}"})
    common_ids = set(common_cohort.get("common_cohort") or [])
    for row in rows:
        task_id = str(row.get("task_id") or "")
        row["common_cohort_eligible"] = task_id in common_ids
        row["cohort_exclusion_reasons"] = (
            (common_cohort.get("excluded") or {}).get(task_id, [])
        )
    # Retain this subset for downstream retrieval eligibility. Chunking
    # quality reports and structural summaries must use every selected task.
    comparison_rows = [
        row for row in rows if row.get("common_cohort_eligible")
    ]
    report_rows = rows
    above_threshold = {
        config_name: {
            "n_tasks_total": len(counts),
            "n_tasks_at_or_above_min_chunks": sum(
                1 for value in counts.values() if int(value) >= min_chunks
            ),
            "n_tasks_below_min_chunks": sum(
                1 for value in counts.values() if int(value) < min_chunks
            ),
        }
        for config_name, counts in chunk_counts.items()
    }
    _write_json(
        study_dir / "cohort.json",
        {
            "min_chunks_per_task": min_chunks,
            "is_quality_metric": False,
            "is_benchmark_eligibility_criterion": True,
            "note": (
                "La soglia dei 20 chunk è un criterio di ammissibilità del task "
                "nel benchmark, non una misura della qualità del chunking."
            ),
            "gold_evaluable_task_ids": evaluable_for_cohort,
            "strict_single_variant_evaluable_task_ids": sorted(strict_evaluable_ids),
            "variant_level_evaluable_task_ids": sorted(gold_evaluable_ids),
            "consensus_evaluable_task_ids": sorted(gold_consensus_evaluable_ids),
            "common_cohort_task_ids": sorted(common_ids),
            "above_threshold_by_config": above_threshold,
            "common_cohort": common_cohort,
            "individual_cohorts": individual_cohorts,
        },
    )

    # Persist raw per-task rows and cohort-limited aggregates separately.
    _log(f"[{dataset}] aggregazione e salvataggio risultati")
    _write_csv(study_dir / "task_metrics.csv", rows)
    _write_json(study_dir / "task_metrics.json", rows)

    # Annotation agreement is a dataset property, not a chunker metric.
    # Export it once per task, with one additional row per source annotation.
    annotation_quality_rows: List[Dict[str, Any]] = []
    annotation_variant_rows: List[Dict[str, Any]] = []
    annotation_seen: set[str] = set()
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if not task_id or task_id in annotation_seen:
            continue
        annotation_seen.add(task_id)
        variants = list(row.get("gold_variants") or [])
        annotation_quality_rows.append({
            "dataset": dataset,
            "split": split,
            "task_id": task_id,
            "n_variants": row.get("n_variants"),
            "gold_conflict": row.get("gold_conflict"),
            "gold_source_sentence_conflict": row.get("gold_source_sentence_conflict"),
            "annotation_agreement": row.get("gold_annotation_agreement"),
            "source_sentence_agreement": row.get("gold_source_sentence_agreement"),
            "annotation_jaccard": row.get("annotation_jaccard"),
            "gold_evaluable_variants": row.get("gold_evaluable_variants"),
            "gold_non_evaluable_variants": row.get("gold_non_evaluable_variants"),
            "gold_consensus_evaluable": row.get("gold_consensus_evaluable"),
            "sample_ids": json.dumps(
                [str(item.get("sample_id") or "") for item in variants],
                ensure_ascii=False,
            ),
            "annotators": json.dumps(
                [item.get("annotating_model_name") for item in variants],
                ensure_ascii=False,
            ),
        })
        for item in variants:
            annotation_variant_rows.append({
                "dataset": dataset,
                "split": split,
                "task_id": task_id,
                "sample_id": item.get("sample_id"),
                "annotating_model_name": item.get("annotating_model_name"),
                "gold_sentence_ids": json.dumps(
                    item.get("gold_sentence_ids") or [], ensure_ascii=False
                ),
                "sentence_source_signature": item.get("sentence_source_signature"),
                "gold_evaluable": item.get("evaluable"),
                "gold_evaluation_reason": item.get("reason"),
                "gold_span_coverage": item.get("gold_span_coverage"),
                "gold_span_integrity_single_chunk": item.get(
                    "gold_span_integrity_single_chunk"
                ),
                "gold_sentence_fragmentation_rate": item.get(
                    "gold_sentence_fragmentation_rate"
                ),
            })
    annotation_quality_path = study_dir / "annotation_quality.csv"
    annotation_variants_path = study_dir / "annotation_variants.csv"
    _write_csv(annotation_quality_path, annotation_quality_rows)
    _write_csv(annotation_variants_path, annotation_variant_rows)
    manifest["files"]["annotation_quality"] = str(annotation_quality_path)
    manifest["files"]["annotation_variants"] = str(annotation_variants_path)

    with task_metrics_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    aggregates = _aggregate_long(rows, dataset=dataset, split=split)
    _write_csv(study_dir / "dataset_aggregates_long.csv", aggregates)
    _write_json(study_dir / "dataset_aggregates.json", aggregates)
    _write_csv(study_dir / "configs.csv", [config.to_dict() for config in configs])
    _write_json(
        study_dir / "configs.json", [config.to_dict() for config in configs]
    )
    _write_json(study_dir / "runtime.json", config_runtime)

    if dataset == "cuad":
        # Chunking aggregates use every selected task; retrieval eligibility is
        # a separate downstream cohort and must not shrink CuAD structural results.
        per_contract = _group_aggregate(
            rows, "contract_id", dataset=dataset, split=split
        )
        per_template = _group_aggregate(
            rows, "question_template_id", dataset=dataset, split=split
        )
        _write_csv(study_dir / "per_contract.csv", per_contract)
        _write_csv(study_dir / "per_template.csv", per_template)
        _write_json(study_dir / "per_contract.json", per_contract)
        _write_json(study_dir / "per_template.json", per_template)
        manifest["files"]["per_contract"] = str(study_dir / "per_contract.csv")
        manifest["files"]["per_template"] = str(study_dir / "per_template.csv")

    # One row per config: structural/performance metrics use every selected task;
    # gold metrics use each task's mean over its source-aligned annotation variants.
    summary: List[Dict[str, Any]] = []
    for config in configs:
        group = [row for row in rows if row.get("config") == config.name]
        comparison = [row for row in group if row.get("common_cohort_eligible")]
        evaluable = [
            row for row in group
            if row.get("gold_task_evaluable", row.get("gold_evaluable"))
        ]

        def task_mean(source_rows, column):
            values = [
                float(row[column])
                for row in source_rows
                if isinstance(row.get(column), (int, float))
                and not isinstance(row.get(column), bool)
            ]
            return mean(values) if values else None

        runtime = config_runtime.get(config.name) or {}
        summary.append(
            {
                "dataset": dataset,
                "split": split,
                "config": config.name,
                "config_hash": config.config_hash,
                "method": config.method,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "size_semantics": config.size_semantics,
                "params": dict(config.params),
                "n_tasks": len(group),
                "n_gold_evaluable_tasks": len(evaluable),
                "n_gold_consensus_evaluable_tasks": sum(
                    bool(row.get("gold_consensus_evaluable")) for row in group
                ),
                "n_non_evaluable_tasks": len(group) - len(evaluable),
                "n_common_cohort_tasks": len(comparison),
                "n_gold_evaluable_variants": sum(
                    int(row.get("gold_evaluable_variants") or 0) for row in group
                ),
                "n_gold_non_evaluable_variants": sum(
                    int(row.get("gold_non_evaluable_variants") or 0) for row in group
                ),
                "mean_chunk_count": task_mean(group, "n_chunks"),
                "mean_chunk_length": task_mean(group, "average_chunk_length"),
                "mean_gold_span_coverage": task_mean(evaluable, "gold_span_coverage"),
                "mean_gold_span_integrity_single_chunk": task_mean(
                    evaluable, "gold_span_integrity_single_chunk"
                ),
                "mean_common_cohort_chunk_count": task_mean(comparison, "n_chunks"),
                "mean_common_cohort_gold_span_coverage": task_mean(
                    [row for row in comparison if row.get("gold_task_evaluable")],
                    "gold_span_coverage",
                ),
                "tasks_at_or_above_min_chunks": sum(
                    1 for row in group if int(row.get("n_chunks") or 0) >= min_chunks
                ),
                "wall_clock_s": runtime.get("wall_clock_s"),
                "peak_ram_mb": runtime.get("peak_ram_mb"),
            }
        )
    _write_csv(study_dir / "config_summary.csv", summary)
    _write_json(study_dir / "config_summary.json", summary)

    manifest["files"].update(
        {
            "manifest": str(study_dir / "manifest.json"),
            "task_metrics_csv": str(study_dir / "task_metrics.csv"),
            "task_metrics_jsonl": str(study_dir / "task_metrics.jsonl"),
            "task_metrics_json": str(study_dir / "task_metrics.json"),
            "dataset_aggregates_csv": str(study_dir / "dataset_aggregates_long.csv"),
            "dataset_aggregates_json": str(study_dir / "dataset_aggregates.json"),
            "config_summary_csv": str(study_dir / "config_summary.csv"),
            "config_summary_json": str(study_dir / "config_summary.json"),
            "configs_csv": str(study_dir / "configs.csv"),
            "cohort_json": str(study_dir / "cohort.json"),
            "runtime_json": str(study_dir / "runtime.json"),
            "chunks_jsonl_gz": str(study_dir / "chunks.jsonl.gz"),
        }
    )
    manifest["n_task_config_rows"] = len(rows)
    manifest["n_gold_evaluable_tasks"] = len(gold_evaluable_ids)
    manifest["n_gold_non_evaluable_tasks"] = max(
        0, len(set(selected_ids)) - len(gold_evaluable_ids)
    )
    primary_config_name = configs[0].name if configs else None
    primary_rows = [
        row for row in rows if row.get("config") == primary_config_name
    ]
    manifest["n_gold_evaluable_variants"] = sum(
        int(row.get("gold_evaluable_variants") or 0) for row in primary_rows
    )
    manifest["n_gold_non_evaluable_variants"] = sum(
        int(row.get("gold_non_evaluable_variants") or 0) for row in primary_rows
    )
    manifest["n_common_cohort_tasks"] = len(common_ids)
    manifest["n_strict_single_variant_evaluable_tasks"] = len(strict_evaluable_ids)
    manifest["n_gold_consensus_evaluable_tasks"] = len(gold_consensus_evaluable_ids)
    manifest["gold_evaluability_policy"] = (
        "A task is gold-evaluable when at least one original annotation variant "
        "is source-aligned; annotation variants remain separate and disagreements "
        "are reported, not used as exclusion criteria."
    )
    manifest["runtime_s"] = time.perf_counter() - started
    manifest["config_runtime"] = config_runtime
    manifest["cohort"] = common_cohort
    manifest["above_threshold_by_config"] = above_threshold

    if generate_report and report_rows:
        try:
            from ragbench.experiments.chunking_report import genera_report_chunking

            report = genera_report_chunking(
                study_dir, rows=report_rows, manifest=manifest
            )
            manifest["files"]["report_dir"] = report.get("report_dir")
            manifest["report"] = {
                key: value
                for key, value in report.items()
                if key not in {"figures", "tables", "warnings"}
            }
            manifest["report"]["n_figures"] = len(report.get("figures") or [])
            manifest["report"]["n_tables"] = len(report.get("tables") or [])
            manifest["report"]["warnings"] = report.get("warnings") or []
        except Exception as exc:  # pragma: no cover - report non blocca lo studio
            manifest["errors"].append({"error": f"report: {exc}"})
    elif generate_report:
        manifest["errors"].append(
            {"error": "report: nessun task nella coorte comune"}
        )

    _write_json(study_dir / "manifest.json", manifest)
    manifest["study_dir"] = str(study_dir)
    return manifest
