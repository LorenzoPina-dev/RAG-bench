"""Runner delle pipeline RAG e valutazione di un esperimento."""

from __future__ import annotations

import math
import time
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from llama_index.core import QueryBundle, get_response_synthesizer# type: ignore
from llama_index.core.response_synthesizers.type import ResponseMode # type: ignore
from llama_index.core.schema import NodeWithScore # type: ignore
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters# type: ignore
from llama_index.retrievers.bm25 import BM25Retriever# type: ignore

import config
from artefatti import Artefatti, chiave, firma_corpus
from cache import BM25Cache
from framework_base import (
    IndiceRAG,
    Settings,
    costruisci_postprocessors,
    costruisci_prompt,
    costruisci_query_transform,
    costruisci_retriever,
    get_llm,
)
from ground_truth import GroundTruthAlignmentEngine
from metrics import (
    PerformanceProfiler,
    aggrega_metriche,
    calcola_metriche_ragas,
    valuta_retrieval_campione,
)
from metriche_avanzate import (
    calcola_metriche_chunking,
    calcola_metriche_embedding,
    calcola_metriche_query_processing,
    calcola_metriche_reranking,
    calcola_metriche_generazione,
    descriptive_stats,
)
from retrieval import RetrievedChunk, normalizza_risultati
from runs import RunStore


def diagnostiche_evidenza(
    alignment: Any,
    retrieved: List[RetrievedChunk],
    source_documents: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate retrieved evidence with interval unions and original-source offsets.

    Evidence recall is based on gold sentence token intervals. Gold-token
    precision/recall at source level are only emitted when all gold spans have
    unambiguous exact source offsets. Missing offsets are never guessed.
    """
    retrieved_by_id = {}
    for item in retrieved:
        retrieved_by_id.setdefault(item.chunk_id, item)
    retrieved = list(retrieved_by_id.values())
    by_id = {chunk.chunk_id: chunk for chunk in alignment.chunks}
    gold_ids = list(dict.fromkeys(alignment.gold_sentence_ids))

    def merge(intervals):
        out: List[tuple[int, int]] = []
        for start, end in sorted(
            (int(a), int(b)) for a, b in intervals if int(b) > int(a)
        ):
            if out and start <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], end))
            else:
                out.append((start, end))
        return out

    def covered(intervals) -> int:
        return sum(end - start for start, end in merge(intervals))

    total_chunks = len(alignment.chunks)
    unique_retrieved_ids = list(dict.fromkeys(chunk.chunk_id for chunk in retrieved))
    chunk_coverage = (
        len(unique_retrieved_ids) / total_chunks if total_chunks else None
    )

    source_documents = (
        [str(value or "") for value in source_documents]
        if source_documents is not None else None
    )
    source_token_total = source_token_covered = offset_known = 0
    intervals_by_document: Dict[int, List[tuple[int, int]]] = {}
    token_spans_by_document: Dict[int, List[tuple[int, int]]] = {}
    retrieved_source_token_ids: set[tuple[int, int]] = set()
    source_token_occurrences: Dict[tuple[int, int], int] = {}
    if source_documents is not None:
        for doc_idx, text in enumerate(source_documents):
            token_spans_by_document[doc_idx] = [
                (match.start(), match.end())
                for match in re.finditer(r"\w+", text, re.UNICODE)
            ]
            source_token_total += len(token_spans_by_document[doc_idx])

        for result in retrieved:
            metadata = result.metadata or {}
            start_offset, end_offset, doc_idx = (
                metadata.get("start_offset"), metadata.get("end_offset"),
                metadata.get("doc_idx"),
            )
            if start_offset is None or end_offset is None or doc_idx is None:
                continue
            try:
                start_offset, end_offset, doc_idx = (
                    int(start_offset), int(end_offset), int(doc_idx)
                )
            except (TypeError, ValueError):
                continue
            if (
                doc_idx < 0 or doc_idx >= len(source_documents)
                or start_offset < 0 or end_offset <= start_offset
                or end_offset > len(source_documents[doc_idx])
                or source_documents[doc_idx][start_offset:end_offset] != result.text
            ):
                continue
            offset_known += 1
            intervals_by_document.setdefault(doc_idx, []).append(
                (start_offset, end_offset)
            )
            for token_index, (token_start, token_end) in enumerate(
                token_spans_by_document[doc_idx]
            ):
                if token_start < end_offset and token_end > start_offset:
                    key = (doc_idx, token_index)
                    retrieved_source_token_ids.add(key)
                    source_token_occurrences[key] = source_token_occurrences.get(key, 0) + 1

        source_token_covered = len(retrieved_source_token_ids)

    offset_fraction = offset_known / len(retrieved) if retrieved else None
    retrieved_offsets_complete = offset_known == len(retrieved)
    corpus_token_coverage = (
        source_token_covered / source_token_total
        if source_documents is not None and source_token_total and retrieved_offsets_complete
        else (
            0.0
            if source_documents is not None and source_token_total and not retrieved
            else None
        )
    )
    retrieved_token_count = 0
    try:
        from chunking import conta_token
        retrieved_token_count = sum(conta_token(chunk.text) for chunk in retrieved)
        retrieved_tokenizer = "tiktoken_cl100k_base"
    except Exception:
        retrieved_token_count = sum(
            len(re.findall(r"\w+", chunk.text, re.UNICODE)) for chunk in retrieved
        )
        retrieved_tokenizer = "unicode_word_fallback"
    duplicate_source_tokens = max(
        0, sum(source_token_occurrences.values()) - len(retrieved_source_token_ids)
    )
    source_token_duplicate_rate = (
        duplicate_source_tokens / sum(source_token_occurrences.values())
        if retrieved_offsets_complete and source_token_occurrences else (
            0.0 if retrieved_offsets_complete and not retrieved else None
        )
    )

    # Gold lexical tokens are mapped to exact source spans. A partially mapped
    # gold collection is reported, but precision/recall remain null because
    # the denominator would otherwise silently omit unaligned gold evidence.
    sentence_by_id = {}
    for sentence in alignment.sentence_records:
        sentence_by_id.setdefault(sentence.sentence_id, sentence)
    gold_source_token_ids: set[tuple[int, int]] = set()
    mapped_gold_sentence_ids = set()
    if source_documents is not None:
        for sentence_id in gold_ids:
            sentence = sentence_by_id.get(sentence_id)
            if sentence is None:
                continue
            doc_idx = int(sentence.doc_idx)
            start = getattr(sentence, "source_start", None)
            end = getattr(sentence, "source_end", None)
            if (
                start is None or end is None or doc_idx < 0
                or doc_idx >= len(source_documents)
            ):
                continue
            start, end = int(start), int(end)
            if (
                start < 0 or end <= start or end > len(source_documents[doc_idx])
                or source_documents[doc_idx][start:end] != sentence.sentence_text
            ):
                continue
            mapped_gold_sentence_ids.add(sentence_id)
            for token_index, (token_start, token_end) in enumerate(
                token_spans_by_document[doc_idx]
            ):
                if token_start < end and token_end > start:
                    gold_source_token_ids.add((doc_idx, token_index))

    gold_offsets_complete = bool(gold_ids) and len(mapped_gold_sentence_ids) == len(gold_ids)
    retrieved_gold_source_tokens = (
        retrieved_source_token_ids & gold_source_token_ids
    )
    # Precision/recall need complete offsets for every retrieved chunk too;
    # otherwise unaligned retrieved text would disappear from the denominator.
    gold_token_precision = (
        len(retrieved_gold_source_tokens) / len(retrieved_source_token_ids)
        if gold_offsets_complete and retrieved_offsets_complete and retrieved_source_token_ids
        else (
            0.0 if gold_offsets_complete and retrieved_offsets_complete and not retrieved
            else None
        )
    )
    gold_token_recall = (
        len(retrieved_gold_source_tokens) / len(gold_source_token_ids)
        if gold_offsets_complete and retrieved_offsets_complete and gold_source_token_ids
        else None
    )

    def evaluate_evidence(*, inclusive: bool) -> Dict[str, Any]:
        per_evidence = []
        raw_contributions = 0
        total_unique_gold_tokens = 0
        first_ranks = []
        complete_ranks = []
        chunks_to_complete_values = []

        for sentence_id in gold_ids:
            sentence = sentence_by_id.get(sentence_id)
            total_tokens = (
                len(re.findall(r"\w+", sentence.sentence_text, re.UNICODE))
                if sentence else 0
            )
            cumulative = []
            n_contributing = 0
            first_rank = complete_rank = chunks_to_complete = None

            for rank, result in enumerate(retrieved, 1):
                chunk = by_id.get(result.chunk_id)
                match = (chunk.sentence_matches.get(sentence_id) or {}) if chunk else {}
                if not inclusive and match.get("status") != "full":
                    continue
                intervals = [
                    (max(0, int(a)), min(total_tokens, int(b)))
                    for a, b in (match.get("matched_intervals") or [])
                    if total_tokens and int(b) > int(a)
                ]
                if not intervals:
                    continue
                n_contributing += 1
                if first_rank is None:
                    first_rank = rank
                # Count the union inside each chunk first. Overlapping
                # matcher intervals within one chunk must not inflate the
                # number of independently retrieved evidence tokens.
                raw_contributions += covered(intervals)
                cumulative.extend(intervals)
                if (
                    total_tokens
                    and complete_rank is None
                    and covered(cumulative) >= total_tokens
                ):
                    complete_rank = rank
                    chunks_to_complete = n_contributing

            unique_tokens = min(covered(cumulative), total_tokens) if total_tokens else 0
            total_unique_gold_tokens += unique_tokens
            coverage = unique_tokens / total_tokens if total_tokens else None
            if first_rank is not None:
                first_ranks.append(first_rank)
            if complete_rank is not None:
                complete_ranks.append(complete_rank)
                chunks_to_complete_values.append(chunks_to_complete)

            per_evidence.append({
                "sentence_id": sentence_id,
                "gold_tokens": total_tokens,
                "retrieved_gold_tokens": unique_tokens,
                "coverage": coverage,
                "complete": bool(total_tokens and unique_tokens >= total_tokens),
                "n_contributing_chunks": n_contributing,
                "first_contributing_rank": first_rank,
                "complete_at_rank": complete_rank,
                "chunks_to_complete": chunks_to_complete,
                "matched_token_intervals": merge(cumulative),
            })

        valid = [item for item in per_evidence if item["coverage"] is not None]
        gold_tokens = sum(item["gold_tokens"] for item in valid)
        complete_count = sum(bool(item["complete"]) for item in valid)
        recovered_count = sum(item["retrieved_gold_tokens"] > 0 for item in valid)
        unique_contributors = sum(
            item["n_contributing_chunks"]
            for item in valid if item["retrieved_gold_tokens"] > 0
        )
        duplicate_tokens = max(0, raw_contributions - total_unique_gold_tokens)

        # Gold-token gain nDCG: per-chunk unique gold-token coverage is the
        # graded gain; the ideal ranking sorts all task chunks by that gain.
        # Overlap duplicates across different chunks are deliberately not
        # removed from DCG (their redundancy is measured separately).
        gain_by_chunk = {}
        for chunk in alignment.chunks:
            # matched_intervals are sentence-local token coordinates. They
            # must be unioned within each sentence, then summed across
            # sentences; merging different sentences would collapse offsets
            # that happen to start at zero.
            chunk_gain = 0
            for sentence_id in gold_ids:
                match = (chunk.sentence_matches.get(sentence_id) or {})
                if not inclusive and match.get("status") != "full":
                    continue
                sentence = sentence_by_id.get(sentence_id)
                n_tokens = (
                    len(re.findall(r"\w+", sentence.sentence_text, re.UNICODE))
                    if sentence else 0
                )
                gain_intervals = [
                    (max(0, int(a)), min(n_tokens, int(b)))
                    for a, b in (match.get("matched_intervals") or [])
                    if n_tokens and int(b) > int(a)
                ]
                chunk_gain += min(covered(gain_intervals), n_tokens)
            gain_by_chunk[chunk.chunk_id] = chunk_gain
        gains = [gain_by_chunk.get(item.chunk_id, 0) for item in retrieved]
        dcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, 1))
        ideal_gains = sorted(gain_by_chunk.values(), reverse=True)[:len(retrieved)]
        idcg = sum(
            gain / math.log2(rank + 1)
            for rank, gain in enumerate(ideal_gains, 1)
        )

        return {
            "evidence_coverage_at_k": (
                total_unique_gold_tokens / gold_tokens if gold_tokens else None
            ),
            "evidence_complete_recall_at_k": (
                complete_count / len(valid) if valid else None
            ),
            "gold_sentence_recovery_rate_at_k": (
                recovered_count / len(valid) if valid else None
            ),
            "evidence_mrr": (
                sum(
                    1.0 / item["first_contributing_rank"]
                    for item in valid if item["first_contributing_rank"] is not None
                ) / len(valid) if valid else None
            ),
            "first_relevant_evidence_rank": (
                min(first_ranks) if first_ranks else None
            ),
            "first_complete_evidence_rank": (
                min(complete_ranks) if complete_ranks else None
            ),
            "evidence_fragmentation_mean_chunks": (
                unique_contributors / recovered_count if recovered_count else None
            ),
            "evidence_fragmentation_mean_chunks_to_complete": (
                sum(chunks_to_complete_values) / len(chunks_to_complete_values)
                if chunks_to_complete_values else None
            ),
            "duplicate_evidence_rate": (
                duplicate_tokens / raw_contributions if raw_contributions else 0.0
            ),
            "unique_gold_sentences_at_k": recovered_count,
            "n_gold_evidences": len(valid),
            "gold_evidence_details": per_evidence,
            "gold_token_gain_dcg": dcg if valid else None,
            "gold_token_gain_ndcg": dcg / idcg if idcg else None,
            "matching_policy": "full_only" if not inclusive else "full_and_partial",
        }

    ambiguous = list(getattr(alignment, "ambiguous_gold_sentence_ids", []) or [])
    if not alignment.evaluable or ambiguous or not gold_ids:
        reason = (
            "ambiguous_duplicate_gold_sentence_ids" if ambiguous
            else getattr(alignment, "reason", None) or "no_evaluable_gold_alignment"
        )
        empty = {
            "evaluable": False,
            "reason": reason,
            "evidence_coverage_at_k": None,
            "evidence_complete_recall_at_k": None,
            "gold_sentence_recovery_rate_at_k": None,
            "evidence_mrr": None,
            "first_relevant_evidence_rank": None,
            "first_complete_evidence_rank": None,
            "evidence_fragmentation_mean_chunks": None,
            "evidence_fragmentation_mean_chunks_to_complete": None,
            "duplicate_evidence_rate": None,
            "unique_gold_sentences_at_k": None,
            "n_gold_evidences": 0,
            "gold_evidence_details": [],
            "gold_token_gain_dcg": None,
            "gold_token_gain_ndcg": None,
        }
        return {
            **empty,
            "gold_evidence_strict": dict(empty),
            "gold_evidence_inclusive": dict(empty),
            "chunk_coverage_at_k": chunk_coverage,
            "token_coverage_at_k": corpus_token_coverage,
            "source_tokens_total": source_token_total,
            "source_tokens_covered": source_token_covered,
            "retrieved_unique_source_token_count": len(retrieved_source_token_ids),
            "retrieved_source_token_duplicate_rate": source_token_duplicate_rate,
            "retrieved_token_count": retrieved_token_count,
            "retrieved_tokenizer": retrieved_tokenizer,
            "gold_token_precision_at_k": None,
            "gold_token_recall_at_k": None,
            "gold_source_offsets_coverage": (
                len(mapped_gold_sentence_ids) / len(gold_ids) if gold_ids else None
            ),
            "gold_token_source_alignment_reason": reason,
            "offset_aligned_chunk_fraction": offset_fraction,
        }

    inclusive = evaluate_evidence(inclusive=True)
    strict = evaluate_evidence(inclusive=False)
    return {
        **inclusive,
        "gold_evidence_strict": {"evaluable": bool(strict["n_gold_evidences"]), **strict},
        "gold_evidence_inclusive": {"evaluable": bool(inclusive["n_gold_evidences"]), **inclusive},
        "chunk_coverage_at_k": chunk_coverage,
        "token_coverage_at_k": corpus_token_coverage,
        "source_tokens_total": source_token_total,
        "source_tokens_covered": source_token_covered,
        "retrieved_unique_source_token_count": len(retrieved_source_token_ids),
        "retrieved_source_token_duplicate_rate": source_token_duplicate_rate,
        "retrieved_token_count": retrieved_token_count,
        "retrieved_tokenizer": retrieved_tokenizer,
        "gold_token_precision_at_k": gold_token_precision,
        "gold_token_recall_at_k": gold_token_recall,
        "gold_source_offsets_coverage": (
            len(mapped_gold_sentence_ids) / len(gold_ids) if gold_ids else None
        ),
        "gold_token_source_alignment_reason": (
            None if gold_offsets_complete else "one_or_more_gold_sentence_source_offsets_unavailable"
        ),
        "offset_aligned_chunk_fraction": offset_fraction,
        "token_coverage_note": (
            "Source token coverage uses Unicode word-token spans on original documents; "
            "only exact source character offsets contribute. Gold token precision/recall "
            "are null unless every gold sentence has an exact source span."
        ),
    }


def seleziona_con_budget_contesto(
    nodi: List[Any],
    budget_tokens: Optional[int],
    token_counter=None,
) -> tuple[List[Any], Optional[Dict[str, Any]]]:
    """Apply a deterministic rank-prefix context budget without truncation.

    The first chunk that would exceed the budget and every lower-ranked chunk
    are dropped. Token count is measured on the joined context, including the
    two-newline separators used by the context assembly. The source chunks are
    never edited.
    """
    if budget_tokens is None:
        return list(nodi), None
    if budget_tokens < 1:
        raise ValueError("context_budget_tokens deve essere >= 1")

    if token_counter is None:
        from chunking import conta_token
        token_counter = conta_token

    selected = []
    dropped = []
    selected_texts = []
    for node_with_score in nodi:
        node = getattr(node_with_score, "node", node_with_score)
        chunk_text = node.get_content()
        candidate_texts = [*selected_texts, chunk_text]
        candidate_context = "\n\n".join(candidate_texts)
        candidate_tokens = int(token_counter(candidate_context))
        chunk_id = str((getattr(node, "metadata", {}) or {}).get("chunk_id") or "")
        if candidate_tokens > budget_tokens:
            dropped = [
                str((getattr(getattr(item, "node", item), "metadata", {}) or {}).get("chunk_id") or "")
                for item in nodi[len(selected):]
            ]
            break
        selected.append(node_with_score)
        selected_texts.append(chunk_text)

    used_tokens = int(token_counter("\n\n".join(selected_texts))) if selected_texts else 0
    report = {
        "budget_tokens": int(budget_tokens),
        "used_tokens": used_tokens,
        "remaining_tokens": max(0, int(budget_tokens) - used_tokens),
        "selected_chunk_ids": [
            str((getattr(getattr(item, "node", item), "metadata", {}) or {}).get("chunk_id") or "")
            for item in selected
        ],
        "dropped_chunk_ids": dropped,
        "policy": "rank_prefix_drop_tail",
        "truncated": False,
        "tokenizer": "LlamaIndex get_tokenizer (tiktoken cl100k_base)",
    }
    return selected, report


@dataclass
class ConfigEsperimento:
    nome: str
    chunker: str = "recursive"
    chunker_kwargs: Dict[str, Any] = field(default_factory=dict)
    retrieval: str = "hybrid"
    top_k: int = 5
    candidate_k: Optional[int] = None
    sparse_top_k: Optional[int] = None
    reranker: Optional[str] = None
    rerank_top_n: int = 3
    query_transform: Optional[str] = None
    prompting: str = "zero_shot"
    retrieval_mode: str = "controlled"
    retrieval_only: bool = False
    context_budget_tokens: Optional[int] = None

    @property
    def k_effettivo(self) -> int:
        if self.reranker not in (None, "none", "baseline"):
            return self.rerank_top_n
        return self.top_k

    @property
    def pool_size(self) -> int:
        """Dimensione del candidate pool prima del reranking."""
        return self.candidate_k or max(self.top_k, self.rerank_top_n)


@dataclass
class EsitoPipeline:
    retrieved: List[RetrievedChunk]
    answer: str
    transformed_query: str
    timings: Dict[str, Optional[float]] = field(default_factory=dict)
    subquestions: Optional[List[str]] = None
    cache_hit: bool = False
    context_budget: Optional[Dict[str, Any]] = None
    candidate_ids: Optional[List[str]] = None
    query_processing_metrics: Optional[Dict[str, Any]] = None
    reranking_metrics: Optional[Dict[str, Any]] = None
    pre_budget_retrieved: Optional[List[RetrievedChunk]] = None
    retrieval_cache_hit: bool = False
    reranking_cache_hit: bool = False
    generation_cache_hit: Optional[bool] = None


class PipelineRAG:
    def __init__(
        self,
        indice: IndiceRAG,
        cfg: ConfigEsperimento,
        samples: Optional[List[Any]] = None,
        dataset_config: Optional[str] = None,
        scrivi_artefatti: bool = True,
        esperimento: str = "",
    ):
        self.indice = indice
        self.cfg = cfg
        self.samples = samples or []
        self.dataset_config = dataset_config or config.RAGBENCH_CONFIG
        self.esperimento = esperimento
        self._bm25 = BM25Cache()
        self._retrievers: Dict[Any, Any] = {}
        self._nodi_per_domanda: Dict[int, List[Any]] = {}
        for node in self.indice.nodes:
            qid = int(node.metadata.get("question_id", -1))
            self._nodi_per_domanda.setdefault(qid, []).append(node)
        # Mappa chunk_id -> nodo, per ricostruire i risultati intermedi salvati.
        self._nodi_per_chunk: Dict[str, Any] = {}
        for node in self.indice.nodes:
            chunk_id = str((node.metadata or {}).get("chunk_id") or "")
            if chunk_id:
                self._nodi_per_chunk[chunk_id] = node
        self._sample_ids = {
            idx: str(sample.sample_id)
            for idx, sample in enumerate(self.samples)
        }
        self._task_ids = {
            idx: str(getattr(sample, "task_id", "") or "")
            for idx, sample in enumerate(self.samples)
        }
        self._artifact_ids = {
            idx: self._task_ids[idx] or self._sample_ids[idx]
            for idx in self._sample_ids
        }
        self._alignments: Dict[int, Any] = dict(
            getattr(indice, "alignments", None) or {}
        )
        self._indici_temporanei: Dict[int, Any] = {}
        self._engine = getattr(indice, "alignment_engine", None) or (
            GroundTruthAlignmentEngine(self.samples) if self.samples else None
        )
        self.postprocessors = costruisci_postprocessors(
            cfg.reranker, top_n=cfg.rerank_top_n
        )
        self.query_transform = costruisci_query_transform(cfg.query_transform)
        self.prompt = costruisci_prompt(cfg.prompting)
        if cfg.retrieval_only:
            self.synthesizer = None
        else:
            Settings.llm = get_llm()
            self.synthesizer = get_response_synthesizer(
                llm=Settings.llm,
                text_qa_template=self.prompt,
                response_mode=ResponseMode.COMPACT,
            )

        self._artefatti = Artefatti(scrivi=scrivi_artefatti)
        self._chiavi = self._chiavi_livelli()
        self._righe = {
            livello: self._artefatti.carica(livello, chiave)
            for livello, chiave in self._chiavi.items()
        }

    # ---------- artefatti ----------

    def _chiavi_livelli(self) -> Dict[str, str]:
        """Chiavi stabili dei tre livelli, sensibili solo agli ingredienti."""
        corpus = firma_corpus(
            dataset=config.RAGBENCH_DATASET_ID,
            revision=config.RAGBENCH_REVISION,
            subset=self.dataset_config,
            split=config.RAGBENCH_SPLIT,
            sample_ids=[
                self._artifact_ids[idx] for idx in sorted(self._artifact_ids)
            ],
            chunker=self.cfg.chunker,
            chunker_kwargs=self.cfg.chunker_kwargs,
            embed_model=config.EMBED_MODEL,
        )
        retrieval = chiave(
            "retrieval",
            {
                "corpus": corpus,
                "retrieval": self.cfg.retrieval,
                "pool": self.cfg.pool_size,
                "sparse_top_k": self.cfg.sparse_top_k,
                "mode": self.cfg.retrieval_mode,
                "query_transform": self.cfg.query_transform,
                "llm": config.LLM_MODEL,
                "embed_model": config.EMBED_MODEL,
            },
        )
        reranking = chiave(
            "reranking",
            {
                "retrieval": retrieval,
                "reranker": self.cfg.reranker,
                "rerank_top_n": self.cfg.rerank_top_n,
                "top_k": self.cfg.top_k,
            },
        )
        generazione = chiave(
            "generazione",
            {
                "reranking": reranking,
                "prompting": self.cfg.prompting,
                "retrieval_only": self.cfg.retrieval_only,
                "llm": config.LLM_MODEL,
                "context_window": config.LLM_CONTEXT_WINDOW,
                "context_budget_tokens": self.cfg.context_budget_tokens,
            },
        )
        result = {
            "retrieval": retrieval,
            "reranking": reranking,
            "generazione": generazione,
        }
        info = {
            "subset": self.dataset_config,
            "split": config.RAGBENCH_SPLIT,
            "esperimento": self.esperimento,
            "config": self.cfg.nome,
            "samples": len(self.samples),
            "retrieval": self.cfg.retrieval,
            "pool": self.cfg.pool_size,
            "reranker": self.cfg.reranker,
            "query_transform": self.cfg.query_transform,
            "prompting": self.cfg.prompting,
        }
        for livello, valore in result.items():
            self._artefatti.scrivi_meta(livello, valore, **info)
        return result

    def _riga(self, livello: str, sample_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """Riga salvata del livello per un campione, se disponibile."""
        if not sample_id:
            return None
        righe = getattr(self, "_righe", None) or {}
        return (righe.get(livello) or {}).get(sample_id)

    def _salva(self, livello: str, riga: Dict[str, Any]) -> None:
        self._artefatti.aggiungi(livello, self._chiavi[livello], riga)

    def _registra(
        self,
        livello: str,
        sample_id: Optional[str],
        question_id: Optional[int],
        contenuto: Dict[str, Any],
    ) -> None:
        """Salva la riga del livello e la tiene in memoria per i riusi successivi."""
        righe = getattr(self, "_righe", None)
        if not sample_id or righe is None:
            return
        riga = {
            "sample_id": getattr(self, "_sample_ids", {}).get(question_id, sample_id),
            "task_id": getattr(self, "_task_ids", {}).get(question_id) or sample_id,
            "question_id": question_id,
            **contenuto,
        }
        self._salva(livello, riga)
        righe[livello][sample_id] = riga

    @staticmethod
    def _righe_da_nodi(nodi: List[Any]) -> List[Dict[str, Any]]:
        """Forma serializzabile di un elenco di ``NodeWithScore``."""
        righe: List[Dict[str, Any]] = []
        for nodo in nodi:
            node = getattr(nodo, "node", nodo)
            metadata = getattr(node, "metadata", None) or {}
            chunk_id = str(metadata.get("chunk_id") or getattr(node, "node_id", ""))
            righe.append(
                {"chunk_id": chunk_id, "score": getattr(nodo, "score", None)}
            )
        return righe

    def _nodi_da_righe(self, righe: List[Dict[str, Any]]) -> Optional[List[Any]]:
        """Ricostruisce i nodi salvati; None se un chunk non esiste più."""
        if not righe:
            return []
        nodi = []
        for voce in righe:
            nodo = self._nodi_per_chunk.get(str(voce.get("chunk_id")))
            if nodo is None:
                return None
            nodi.append(NodeWithScore(node=nodo, score=voce.get("score")))
        return nodi

    # ---------- retrieval ----------

    def _filtri(self, question_id: int):
        return MetadataFilters(
            filters=[ExactMatchFilter(key="question_id", value=question_id)]
        )

    def _nodi_domanda(self, question_id: int) -> List[Any]:
        return self._nodi_per_domanda.get(question_id, [])

    def _verifica_isolamento_task(self, nodes: List[Any], question_id: int) -> None:
        """Fail closed if any candidate/result belongs to another task."""
        expected_task = getattr(self, "_task_ids", {}).get(question_id)
        for node_with_score in nodes:
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            actual_question = metadata.get("question_id")
            if actual_question is None or int(actual_question) != question_id:
                raise RuntimeError(
                    "Retrieval contamination: candidate has question_id="
                    f"{actual_question}, expected={question_id}"
                )
            actual_task = metadata.get("task_id")
            if expected_task and str(actual_task or "") != expected_task:
                raise RuntimeError(
                    "Retrieval contamination: candidate task_id does not match "
                    f"the active task ({expected_task}); got {actual_task!r}."
                )

    def _retriever_per_domanda(self, question_id: int):
        chiave = self.cfg.retrieval, question_id, self.cfg.pool_size
        if chiave in self._retrievers:
            return self._retrievers[chiave]

        retriever = costruisci_retriever(
            self.indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=self._filtri(question_id),
        )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever_per_question(self, question_id: int):
        """Indice temporaneo con solo i nodi della domanda.

        La collezione viene creata, interrogata e cancellata per ogni domanda:
        nessun punto di altre domande esiste nel corpus al momento della query.
        """
        from framework_base import costruisci_indice_da_nodi

        nodi = self._nodi_domanda(question_id)
        if not nodi:
            raise ValueError(f"Nessun nodo per la domanda {question_id}")
        indice = costruisci_indice_da_nodi(
            nodi,
            alignment_engine=self._engine,
            alignments={question_id: self._alignments.get(question_id)},
        )
        self._indici_temporanei[question_id] = indice
        return costruisci_retriever(
            indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=None,
        )

    def _chiudi_indice_temporaneo(self, question_id: int) -> None:
        indice = self._indici_temporanei.pop(question_id, None)
        if indice is not None:
            indice.chiudi()

    def _retriever_globale(self):
        chiave = ("global", self.cfg.retrieval, self.cfg.pool_size)
        if chiave in self._retrievers:
            return self._retrievers[chiave]

        retriever = costruisci_retriever(
            self.indice,
            strategy=self.cfg.retrieval,
            top_k=self.cfg.pool_size,
            sparse_top_k=self.cfg.sparse_top_k or self.cfg.pool_size,
            filters=None,
        )
        self._retrievers[chiave] = retriever
        return retriever

    def _retriever(self, question_id: Optional[int]):
        if question_id is None:
            return self._retriever_globale()
        if self.cfg.retrieval_mode == "controlled":
            return self._retriever_per_domanda(question_id)
        if self.cfg.retrieval_mode == "per_question":
            return self._retriever_per_question(question_id)
        if self.cfg.retrieval_mode == "global":
            return self._retriever_globale()
        raise ValueError(f"retrieval_mode sconosciuto: {self.cfg.retrieval_mode}")

    # ---------- alignment ----------

    def alignment_for(self, question_id: int):
        if self._engine is None:
            raise ValueError("PipelineRAG richiede samples per l'allineamento")
        if question_id not in self._alignments:
            self._alignments[question_id] = self._engine.align_index(
                question_id, self._nodi_domanda(question_id)
            )
        return self._alignments[question_id]

    # ---------- esecuzione ----------

    def esegui(self, question: str, question_id: Optional[int] = None) -> EsitoPipeline:
        original_bundle = QueryBundle(query_str=question)
        qid = int(question_id) if question_id is not None else None
        sid = getattr(self, "_artifact_ids", {}).get(qid) if qid is not None else None
        timings: Dict[str, Optional[float]] = {}
        retrieval_cache_hit = False
        reranking_cache_hit = False
        generation_cache_hit: Optional[bool] = None

        # Livello generazione: risposta già calcolata per questa configurazione.
        riga_gen = self._riga("generazione", sid)
        if riga_gen is not None:
            nodi = self._nodi_da_righe(riga_gen.get("selected") or [])
            if nodi is not None:
                if qid is not None and self.cfg.retrieval_mode in ("controlled", "per_question"):
                    self._verifica_isolamento_task(nodi, qid)
                riga_retr_cached = self._riga("retrieval", sid)
                candidati_cached = (
                    self._nodi_da_righe(riga_retr_cached.get("candidates") or [])
                    if riga_retr_cached is not None else None
                )
                candidate_ids_cached = (
                    [str((getattr(x, "node", x).metadata or {}).get("chunk_id") or "")
                     for x in candidati_cached]
                    if candidati_cached is not None else None
                )
                retrieval_cache_hit = candidati_cached is not None
                reranking_cache_hit = True
                generation_cache_hit = None if self.cfg.retrieval_only else True
                rerank_cached = (
                    calcola_metriche_reranking(
                        candidate_ids_cached,
                        [
                            str((getattr(x, "node", x).metadata or {}).get("chunk_id") or "")
                            for x in self._nodi_da_righe(
                                riga_gen.get("pre_budget_selected") or riga_gen.get("selected") or []
                            ) or []
                        ],
                        k=self.cfg.k_effettivo,
                    )
                    if candidate_ids_cached is not None else None
                )
                pre_budget_nodes = self._nodi_da_righe(
                    riga_gen.get("pre_budget_selected") or riga_gen.get("selected") or []
                )
                query_cached = (
                    calcola_metriche_query_processing(
                        question,
                        riga_retr_cached.get("query_str") or question,
                        riga_retr_cached.get("subquestions") or [],
                        riga_retr_cached.get("subquery_result_ids") or [],
                    )
                    if riga_retr_cached is not None else None
                )
                timings.update(
                    {
                        "query_processing_s": None,
                        "retrieval_s": None,
                        "rerank_s": None,
                        "generation_s": None,
                    }
                )
                return EsitoPipeline(
                    retrieved=normalizza_risultati(nodi),
                    answer=riga_gen.get("answer", ""),
                    transformed_query=riga_gen.get("transformed_query", question),
                    timings=timings,
                    subquestions=riga_gen.get("subquestions"),
                    cache_hit=True,
                    context_budget=riga_gen.get("context_budget"),
                    candidate_ids=candidate_ids_cached,
                    query_processing_metrics=query_cached,
                    reranking_metrics=rerank_cached,
                    pre_budget_retrieved=(
                        normalizza_risultati(pre_budget_nodes)
                        if pre_budget_nodes is not None else None
                    ),
                    retrieval_cache_hit=retrieval_cache_hit,
                    reranking_cache_hit=reranking_cache_hit,
                    generation_cache_hit=generation_cache_hit,
                )

        # Livello retrieval: pool di candidati già calcolato per la stessa query.
        riga_retr = self._riga("retrieval", sid)
        candidati = None
        transformed_query = question
        subquestions = None
        subquery_result_ids: List[List[str]] = []
        riuso = False
        if riga_retr is not None:
            candidati = self._nodi_da_righe(riga_retr.get("candidates") or [])
            if candidati is not None:
                transformed_query = riga_retr.get("query_str") or question
                subquestions = riga_retr.get("subquestions")
                subquery_result_ids = riga_retr.get("subquery_result_ids") or []
                timings.update({"query_processing_s": None, "retrieval_s": None})
                riuso = True
                retrieval_cache_hit = True
            else:
                riga_retr = None

        if candidati is None:
            retrieval_bundle = original_bundle
            t0 = time.perf_counter()
            if self.query_transform is not None:
                retrieval_bundle = self.query_transform.run(original_bundle)
                subquestions = getattr(
                    self.query_transform, "last_subquestions", None
                )
            timings["query_processing_s"] = time.perf_counter() - t0
            transformed_query = retrieval_bundle.query_str

            retriever = self._retriever(question_id)
            t0 = time.perf_counter()
            try:
                if subquestions and len(subquestions) > 1:
                    candidati, subquery_result_ids = _retrieve_rrf(
                        retriever, subquestions, self.cfg.pool_size,
                        return_diagnostics=True,
                    )
                else:
                    candidati = retriever.retrieve(retrieval_bundle)
            finally:
                if self.cfg.retrieval_mode == "per_question":
                    self._chiudi_indice_temporaneo(question_id)
            timings["retrieval_s"] = time.perf_counter() - t0
            # Pool identico per baseline e reranker.
            candidati = list(candidati)[: self.cfg.pool_size]
        if qid is not None and self.cfg.retrieval_mode in ("controlled", "per_question"):
            self._verifica_isolamento_task(candidati, qid)
        self._registra(
            "retrieval",
            sid,
            qid,
            {
                "query_str": transformed_query,
                "subquestions": subquestions,
                "subquery_result_ids": subquery_result_ids,
                "candidates": self._righe_da_nodi(candidati),
            },
        )

        # Livello reranking: selezione già calcolata per questo pool/reranker.
        riga_rer = self._riga("reranking", sid)
        selezionati = (
            self._nodi_da_righe(riga_rer.get("selected") or [])
            if riga_rer is not None
            else None
        )
        if selezionati is None:
            t0 = time.perf_counter()
            if self.postprocessors:
                selezionati = list(candidati)
                for postprocessor in self.postprocessors:
                    selezionati = postprocessor.postprocess_nodes(
                        selezionati, query_bundle=original_bundle
                    )
                selezionati = list(selezionati)[: self.cfg.rerank_top_n]
            else:
                # Baseline: primi top_k dello stesso pool, senza reranking.
                selezionati = list(candidati)[: self.cfg.top_k]
            timings["rerank_s"] = (
                time.perf_counter() - t0 if self.postprocessors else 0.0
            )
            self._registra(
                "reranking",
                sid,
                qid,
                {
                    "selected": self._righe_da_nodi(selezionati),
                    "candidate_ids": [
                        str((getattr(item, "node", item).metadata or {}).get("chunk_id") or "")
                        for item in candidati
                    ],
                },
            )
        else:
            timings["rerank_s"] = None
            riuso = True
            reranking_cache_hit = True

        if qid is not None and self.cfg.retrieval_mode in ("controlled", "per_question"):
            self._verifica_isolamento_task(selezionati, qid)

        candidate_ids = [
            str((getattr(item, "node", item).metadata or {}).get("chunk_id") or "")
            for item in candidati
        ]
        reranked_ids = [
            str((getattr(item, "node", item).metadata or {}).get("chunk_id") or "")
            for item in selezionati
        ]
        if len(set(reranked_ids) - set(candidate_ids)):
            raise RuntimeError("Reranker ha introdotto chunk fuori dal candidate pool.")
        reranking_metrics = calcola_metriche_reranking(
            candidate_ids, reranked_ids, k=self.cfg.k_effettivo
        )
        query_processing_metrics = calcola_metriche_query_processing(
            question, transformed_query, subquestions, subquery_result_ids
        )
        pre_budget_nodi = list(selezionati)
        selezionati, context_budget_report = seleziona_con_budget_contesto(
            selezionati, self.cfg.context_budget_tokens
        )
        if qid is not None and self.cfg.retrieval_mode in ("controlled", "per_question"):
            self._verifica_isolamento_task(selezionati, qid)

        if self.cfg.retrieval_only or self.synthesizer is None:
            answer = ""
            timings["generation_s"] = 0.0
            generation_cache_hit = None
        else:
            t0 = time.perf_counter()
            response = self.synthesizer.synthesize(original_bundle, nodes=selezionati)
            timings["generation_s"] = time.perf_counter() - t0
            answer = str(response)
            generation_cache_hit = False
        self._registra(
            "generazione",
            sid,
            qid,
            {
                "answer": answer,
                "transformed_query": transformed_query,
                "subquestions": subquestions,
                "selected": self._righe_da_nodi(selezionati),
                "pre_budget_selected": self._righe_da_nodi(pre_budget_nodi),
                "context_budget": context_budget_report,
            },
        )
        return EsitoPipeline(
            retrieved=normalizza_risultati(selezionati),
            answer=answer,
            transformed_query=transformed_query,
            timings=timings,
            subquestions=subquestions,
            cache_hit=riuso,
            context_budget=context_budget_report,
            candidate_ids=candidate_ids,
            query_processing_metrics=query_processing_metrics,
            reranking_metrics=reranking_metrics,
            pre_budget_retrieved=normalizza_risultati(pre_budget_nodi),
            retrieval_cache_hit=retrieval_cache_hit,
            reranking_cache_hit=reranking_cache_hit,
            generation_cache_hit=generation_cache_hit,
        )


def _retrieve_rrf(
    retriever,
    subquestions: List[str],
    limit: int,
    k_rrf: int = 60,
    *,
    return_diagnostics: bool = False,
):
    """Retrieve for each subquery and fuse with RRF, preserving provenance."""
    scores: Dict[str, float] = {}
    nodes_by_id: Dict[str, Any] = {}
    per_subquery_ids: List[List[str]] = []
    for subquery_index, subquery in enumerate(subquestions):
        results = retriever.retrieve(QueryBundle(query_str=subquery))
        ids = []
        for rank, node_with_score in enumerate(results, 1):
            node = getattr(node_with_score, "node", node_with_score)
            metadata = getattr(node, "metadata", {}) or {}
            key = str(metadata.get("chunk_id") or getattr(node, "node_id", id(node)))
            ids.append(key)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k_rrf + rank)
            if key not in nodes_by_id:
                nodes_by_id[key] = node_with_score
        per_subquery_ids.append(list(dict.fromkeys(ids)))

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    output = []
    for key, rrf_score in ordered[:limit]:
        node_with_score = nodes_by_id[key]
        if hasattr(node_with_score, "score"):
            node_with_score.score = rrf_score
        output.append(node_with_score)
    if return_diagnostics:
        diagnostics = {
            "subquery_result_ids": per_subquery_ids,
            "unique_candidate_count": len(scores),
            "duplicate_result_occurrences": sum(map(len, per_subquery_ids)) - len(scores),
            "fusion": "reciprocal_rank_fusion",
            "rrf_constant": k_rrf,
        }
        return output, per_subquery_ids
    return output


def config_dict_run(
    cfg: ConfigEsperimento,
    dataset: Optional[str] = None,
    dataset_subset: Optional[str] = None,
    split: Optional[str] = None,
    num_samples: Optional[int] = None,
    sampling_seed: Optional[int] = None,
    embedding_model: Optional[str] = None,
    llm: Optional[str] = None,
) -> Dict[str, Any]:
    """Dizionario canonico per l'hashing e il manifest della run."""
    return {
        "esperimento": asdict(cfg),
        "k_effettivo": cfg.k_effettivo,
        "dataset": dataset if dataset is not None else config.RAGBENCH_DATASET_ID,
        "dataset_revision": config.RAGBENCH_REVISION,
        "sampling_strategy": config.SAMPLING_STRATEGY,
        "dataset_subset": (
            dataset_subset if dataset_subset is not None else config.RAGBENCH_CONFIG
        ),
        "split": split if split is not None else config.RAGBENCH_SPLIT,
        "num_samples": num_samples if num_samples is not None else config.NUM_SAMPLES,
        "sampling_seed": (
            sampling_seed if sampling_seed is not None else config.RANDOM_SEED
        ),
        "embedding_model": (
            embedding_model if embedding_model is not None else config.EMBED_MODEL
        ),
        "llm": llm if llm is not None else config.LLM_MODEL,
        "llm_context_window": config.LLM_CONTEXT_WINDOW,
        "ragas_llm": config.RAGAS_LLM_MODEL,
        "ragas_enabled": config.RAGAS_ENABLED,
    }


def _stampa_riepilogo(risultato: Dict[str, Any]) -> None:
    print(f"\n== {risultato['config']['nome']} (K={risultato['k_effettivo']}) ==")
    for livello in ("chunk_strict", "chunk_inclusive", "sentence_strict", "sentence_inclusive"):
        blocco = (risultato.get("retrieval") or {}).get(livello) or {}
        if not blocco:
            continue
        print(
            f"  {livello}: valutabili={blocco.get('n_valutabili', 0)} "
            f"non_valutabili={blocco.get('n_non_valutabili', 0)}"
        )
        metriche = blocco.get("metriche") or {}
        for nome in ("precision", "recall", "mrr", "ndcg", "map", "hit_rate"):
            media = (metriche.get(nome) or {}).get("mean")
            if media is not None:
                print(f"    {nome}: {media:.4f}")
    for nome, valore in risultato.get("ragas", {}).items():
        print(f"  ragas {nome}: {'n/a' if valore is None else f'{valore:.4f}'}")


def _aggrega_strutture_metriche(righe: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate task metrics without treating booleans/metadata as numbers.

    Numeric leaves expose applicable/missing counts. Boolean leaves become
    explicit true rates. String leaves are categorical metadata distributions.
    Lists and other structured values are deliberately not averaged.
    """
    def walk(values: List[Any]) -> Any:
        dictionaries = [value for value in values if isinstance(value, dict)]
        if dictionaries:
            keys = sorted({key for value in dictionaries for key in value})
            return {
                key: walk([
                    value.get(key) if isinstance(value, dict) else None
                    for value in values
                ])
                for key in keys
            }

        present = [value for value in values if value is not None]
        if present and all(isinstance(value, bool) for value in present):
            true_count = sum(present)
            return {
                "n": len(present),
                "n_total": len(values),
                "n_missing": len(values) - len(present),
                "true_count": true_count,
                "true_rate": true_count / len(present) if present else None,
            }

        numerics = [
            float(value) for value in present
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not isinstance(value, complex)
            and math.isfinite(float(value))
        ]
        if numerics:
            return {
                **descriptive_stats(numerics),
                "n_total": len(values),
                "n_missing": len(values) - len(numerics),
            }

        strings = [str(value) for value in present if isinstance(value, str)]
        if strings:
            counts = dict(sorted(Counter(strings).items()))
            return {
                "n": len(strings),
                "n_total": len(values),
                "n_missing": len(values) - len(strings),
                "n_unique": len(counts),
                "value_counts": counts,
            }

        return {
            "n": 0,
            "n_total": len(values),
            "n_missing": len(values),
        }

    return walk(righe)


def _latency_scope(cfg: ConfigEsperimento, esito: EsitoPipeline) -> str:
    """Classify comparable latency scopes without collapsing stage cache hits."""
    if cfg.retrieval_only:
        return (
            "retrieval_only_partial_artifact_reuse"
            if esito.retrieval_cache_hit or esito.reranking_cache_hit
            else "retrieval_only"
        )
    if (
        esito.retrieval_cache_hit
        and esito.reranking_cache_hit
        and esito.generation_cache_hit is True
    ):
        return "cached_pipeline_output"
    if (
        esito.retrieval_cache_hit
        or esito.reranking_cache_hit
        or esito.generation_cache_hit is True
    ):
        return "partial_artifact_reuse"
    return "full_pipeline"


def _delta_metriche_retrieval(
    baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Dict[str, Optional[float]]]:
    """Delta candidato meno baseline, appaiato all'interno dello stesso task."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for level in (
        "chunk", "sentence", "chunk_strict", "chunk_inclusive",
        "sentence_strict", "sentence_inclusive",
    ):
        left = (baseline.get(level) or {}).get("metrics") or {}
        right = (candidate.get(level) or {}).get("metrics") or {}
        out[level] = {}
        for metric in ("precision", "recall", "mrr", "map", "ndcg", "hit_rate"):
            a, b = left.get(metric), right.get(metric)
            out[level][metric] = (
                float(b) - float(a)
                if isinstance(a, (int, float)) and isinstance(b, (int, float))
                else None
            )
    return out


def valuta_su_dataset(
    pipeline: PipelineRAG,
    samples: List[Any],
    esperimento: str,
    salva: bool = True,
    esegui_ragas: Optional[bool] = None,
    run_id: Optional[str] = None,
    dataset_config: Optional[str] = None,
    dataset_load_and_audit_s: Optional[float] = None,
    dataset_load_and_normalize_s: Optional[float] = None,
) -> Dict[str, Any]:
    cfg = pipeline.cfg
    k = cfg.k_effettivo
    profiler = PerformanceProfiler()
    profiler.imposta("n_samples", len(samples))
    profiler.imposta("dataset_load_and_audit_s", dataset_load_and_audit_s)
    profiler.imposta(
        "dataset_load_and_audit_scope",
        "HuggingFace load_dataset plus canonicalization and dataset audit",
    )
    profiler.imposta("dataset_load_and_normalize_s", dataset_load_and_normalize_s)
    profiler.imposta(
        "dataset_load_and_normalize_scope",
        "dataset load plus in-memory normalization and sampling",
    )
    profiler.imposta("n_index_nodes", len(pipeline.indice.nodes))
    profiler.imposta(
        "n_source_documents",
        sum(len(sample.documents) for sample in samples),
    )
    profiler.imposta("num_query_valutate", len(samples))

    dettagli: List[Dict[str, Any]] = []
    valutazioni: List[Dict[str, Any]] = []
    evidence_diagnostics_all: List[Dict[str, Any]] = []
    chunking_diagnostics_all: List[Dict[str, Any]] = []
    embedding_diagnostics_all: List[Dict[str, Any]] = []
    query_processing_diagnostics_all: List[Dict[str, Any]] = []
    reranking_diagnostics_all: List[Dict[str, Any]] = []
    generation_diagnostics_all: List[Dict[str, Any]] = []
    candidate_pool_evaluations: List[Dict[str, Any]] = []
    before_budget_evaluations: List[Dict[str, Any]] = []
    before_reranking_evaluations: List[Dict[str, Any]] = []
    before_budget_evidence_all: List[Dict[str, Any]] = []
    reranking_deltas_all: List[Dict[str, Any]] = []
    embedding_build_metrics = getattr(
        getattr(pipeline, "_engine", None), "embedding_build_metrics", None
    ) or {}
    domande, risposte, contesti, riferimenti = [], [], [], []
    latenze: List[float] = []
    token_retrieved: List[int] = []
    chunk_per_domanda: Dict[int, int] = {}
    for node in pipeline.indice.nodes:
        qid = int(node.metadata.get("question_id", -1))
        chunk_per_domanda[qid] = chunk_per_domanda.get(qid, 0) + 1
    profiler.inizia()
    for idx, sample in enumerate(samples):
        question = sample.question
        reference = sample.verified_reference_answer
        alignment = pipeline.alignment_for(idx)

        t0 = time.perf_counter()
        esito = pipeline.esegui(question, question_id=idx)
        totale = time.perf_counter() - t0
        latency_scope = _latency_scope(cfg, esito)
        latenze.append(totale)
        profiler.registra("total_observed", totale)
        profiler.registra(f"total_{latency_scope}", totale)
        if latency_scope == "full_pipeline":
            profiler.registra("total", totale)
        for fase, secondi in esito.timings.items():
            if secondi is not None:
                profiler.registra(fase.removesuffix("_s"), secondi)

        retrieved_ids = [r.chunk_id for r in esito.retrieved]
        if cfg.retrieval_mode in ("controlled", "per_question"):
            valutazione = valuta_retrieval_campione(
                retrieved_ids,
                alignment,
                k=k,
            )
        else:
            reason = "global_mode_requires_pooled_qrels"
            levels = (
                "chunk",
                "sentence",
                "chunk_strict",
                "chunk_inclusive",
                "sentence_strict",
                "sentence_inclusive",
            )
            valutazione = {
                level: {
                    "level": level,
                    "evaluable": False,
                    "reason": reason,
                    "metrics": {},
                }
                for level in levels
            }
            valutazione["evaluation_scope"] = (
                "global_without_pooled_relevance_judgments"
            )
        valutazioni.append(valutazione)
        evidence_diagnostics = diagnostiche_evidenza(
            alignment, esito.retrieved, source_documents=sample.documents
        )
        evidence_diagnostics_all.append(evidence_diagnostics)

        task_nodes = [
            node for node in pipeline.indice.nodes
            if int((node.metadata or {}).get("question_id", -1)) == idx
        ]
        target_chunk_size = (
            cfg.chunker_kwargs.get("chunk_size")
            or cfg.chunker_kwargs.get("max_chunk_size")
        )
        chunking_diagnostics = calcola_metriche_chunking(
            sample.documents,
            task_nodes,
            target_chunk_size=int(target_chunk_size) if target_chunk_size else None,
            expected_task_id=str(getattr(sample, "task_id", "") or ""),
            alignment=alignment,
        )
        chunking_diagnostics_all.append(chunking_diagnostics)

        task_vector_nodes = [
            node for node in task_nodes
            if getattr(node, "embedding", None) is not None
        ]
        task_vectors = [list(node.embedding) for node in task_vector_nodes]
        embedding_diagnostics = calcola_metriche_embedding(
            task_vectors,
            n_input_texts=len(task_nodes),
            nodes=task_vector_nodes,
            alignment=alignment,
        )
        embedding_diagnostics["embedding_model"] = config.EMBED_MODEL
        embedding_diagnostics["embedding_latency_scope"] = (
            "index_build; see run.embedding_build_metrics"
        )
        embedding_diagnostics_all.append(embedding_diagnostics)

        query_processing_diagnostics = (
            esito.query_processing_metrics
            or calcola_metriche_query_processing(
                question, esito.transformed_query, esito.subquestions, []
            )
        )
        query_processing_diagnostics_all.append(query_processing_diagnostics)

        reranking_diagnostics = esito.reranking_metrics or {
            "candidate_pool_size": None,
            "final_retrieved_count": len(esito.pre_budget_retrieved or esito.retrieved),
            "reranker_pool_integrity": None,
            "reason": "candidate_pool_not_available_from_legacy_cache",
        }
        reranking_diagnostics_all.append(reranking_diagnostics)

        generation_diagnostics = calcola_metriche_generazione(
            esito.answer,
            reference,
            structured_output=(cfg.prompting == "structured"),
            generation_enabled=not cfg.retrieval_only,
        )
        generation_diagnostics_all.append(generation_diagnostics)

        candidate_pool_evaluation = None
        before_reranking_evaluation = None
        before_budget_evaluation = None
        reranking_delta = None
        before_budget_evidence = None
        if (
            cfg.retrieval_mode in ("controlled", "per_question")
            and esito.candidate_ids is not None
        ):
            candidate_pool_evaluation = valuta_retrieval_campione(
                esito.candidate_ids, alignment, k=cfg.pool_size
            )
            before_reranking_evaluation = valuta_retrieval_campione(
                esito.candidate_ids[:k], alignment, k=k
            )
        pre_budget_results = (
            esito.pre_budget_retrieved
            if esito.pre_budget_retrieved is not None
            else esito.retrieved
        )
        pre_budget_ids = [item.chunk_id for item in pre_budget_results]
        if cfg.retrieval_mode in ("controlled", "per_question"):
            before_budget_evaluation = valuta_retrieval_campione(
                pre_budget_ids, alignment, k=k
            )
            before_budget_evidence = diagnostiche_evidenza(
                alignment, pre_budget_results, source_documents=sample.documents
            )
        if before_reranking_evaluation is not None and before_budget_evaluation is not None:
            reranking_delta = _delta_metriche_retrieval(
                before_reranking_evaluation, before_budget_evaluation
            )
            reranking_deltas_all.append(reranking_delta)
        candidate_pool_evaluations.append(candidate_pool_evaluation or {})
        before_reranking_evaluations.append(before_reranking_evaluation or {})
        before_budget_evaluations.append(before_budget_evaluation or {})
        before_budget_evidence_all.append(before_budget_evidence or {})

        context_texts = [r.text for r in esito.retrieved]
        domande.append(question)
        risposte.append(esito.answer)
        contesti.append(context_texts)
        riferimenti.append(reference)
        try:
            from chunking import conta_token

            token_retrieved.append(sum(conta_token(t) for t in context_texts))
        except Exception:
            # Fallback coerente e dichiarato: non sostituire la mancata
            # disponibilità del tokenizer con un conteggio pari a zero.
            token_retrieved.append(sum(
                len(re.findall(r"\w+", text, re.UNICODE))
                for text in context_texts
            ))

        task_metadata = sample.metadata.get("task", {}) if sample.metadata else {}
        dettagli.append({
            "question_id": idx,
            "sample_id": sample.sample_id,
            "task_id": str(getattr(sample, "task_id", "") or ""),
            "contract_id": getattr(sample, "contract_id", None),
            "question_template_id": getattr(sample, "question_template_id", None),
            "source_record_ids": task_metadata.get("source_record_ids", [sample.sample_id]),
            "response_variants": task_metadata.get("response_variants", []),
            "annotation_conflict": bool(task_metadata.get("annotation_conflict", False)),
            "n_chunks_question": chunk_per_domanda.get(idx, 0),
            "context_budget": esito.context_budget,
            "context_budget_tokens": cfg.context_budget_tokens,
            "question": question,
            "original_generated_response":
                sample.original_generated_response,
            "verified_reference_answer": reference,
            "answer": esito.answer,
            # Mantiene il campo legacy, ma ora contiene solo il gold verificato.
            "reference": reference,
            "transformed_query": esito.transformed_query,
            "subquestions": esito.subquestions,
            "retrieved_ids": retrieved_ids,
            "retrieved": [r.as_dict() for r in esito.retrieved],
            "gold_chunk_ids": alignment.gold_chunk_ids,
            "gold_sentence_ids": alignment.gold_sentence_ids,
            "gold_sentence_coverage": alignment.gold_sentence_coverage,
            "chunking_metrics": chunking_diagnostics,
            "embedding_metrics": embedding_diagnostics,
            "query_processing_metrics": query_processing_diagnostics,
            "reranking_metrics": reranking_diagnostics,
            "generation_metrics": generation_diagnostics,
            "candidate_pool_retrieval": candidate_pool_evaluation,
            "retrieval_before_reranking": before_reranking_evaluation,
            "retrieval_before_context_budget": before_budget_evaluation,
            "evidence_before_context_budget": before_budget_evidence,
            "retrieval_deltas": reranking_delta,
            "candidate_ids": esito.candidate_ids,
            "evidence_diagnostics": evidence_diagnostics,
            "retrieval": valutazione,
            "timings": esito.timings,
            "total_latency_s": totale,
            "artifact_cache_hit": esito.cache_hit,
            "retrieval_cache_hit": esito.retrieval_cache_hit,
            "reranking_cache_hit": esito.reranking_cache_hit,
            "generation_cache_hit": esito.generation_cache_hit,
            "latency_scope": latency_scope,
            "trace_original": sample.metadata.get("trace_original", {}),
            "original_utilized_sentence_ids": sample.utilized_sentence_ids,
            "original_relevant_sentence_ids": sample.relevant_sentence_ids,
        })
        print(f"  [{idx + 1}/{len(samples)}] {cfg.nome}")
    profiler.termina()
    profiler.imposta(
        "retrieved_tokens_mean",
        (sum(token_retrieved) / len(token_retrieved)) if token_retrieved else None,
    )
    profiler.imposta("retrieved_tokens_estimated", True)
    profiler.imposta("retrieved_tokens_estimation_scope", "retrieved_context_text_only")
    profiler.imposta("generated_tokens_mean", None)
    profiler.imposta("generated_tokens_reason", "model_usage_not_exposed_by_llamaindex_ollama")

    # Token estimates are deliberately separate from model-reported usage:
    # these exclude system prompt/template overhead and may differ from the
    # tokenizer actually used internally by the served LLM.
    try:
        from chunking import conta_token
        token_counter = conta_token
        estimation_tokenizer = "tiktoken_cl100k_base"
    except Exception:
        token_counter = lambda value: len(re.findall(r"\w+", str(value or ""), re.UNICODE))
        estimation_tokenizer = "unicode_word_fallback"
    question_token_counts = [int(token_counter(question)) for question in domande]
    # The execution mode is controlled by the experiment config. Some test
    # pipelines intentionally expose only the EsitoPipeline interface and do
    # not own a synthesizer attribute.
    generation_enabled = not cfg.retrieval_only
    answer_token_counts = (
        [int(token_counter(answer)) for answer in risposte]
        if generation_enabled else []
    )
    context_token_total = sum(token_retrieved)
    question_token_total = sum(question_token_counts)
    answer_token_total = sum(answer_token_counts) if generation_enabled else None
    profiler.imposta("token_estimation_tokenizer", estimation_tokenizer)
    profiler.imposta("estimated_question_tokens_total", question_token_total)
    profiler.imposta(
        "estimated_question_tokens_mean",
        question_token_total / len(question_token_counts) if question_token_counts else None,
    )
    profiler.imposta("estimated_retrieved_context_tokens_total", context_token_total)
    profiler.imposta(
        "estimated_question_plus_context_tokens_total",
        question_token_total + context_token_total,
    )
    profiler.imposta("estimated_answer_tokens_total", answer_token_total)
    profiler.imposta(
        "estimated_answer_tokens_mean",
        answer_token_total / len(answer_token_counts) if answer_token_counts else None,
    )
    profiler.imposta("estimated_token_counts_are_model_usage", False)

    def latency_sum(scope: str) -> tuple[int, float]:
        selected = [
            detail for detail in dettagli
            if detail.get("latency_scope") == scope
            and isinstance(detail.get("total_latency_s"), (int, float))
            and math.isfinite(float(detail["total_latency_s"]))
        ]
        return len(selected), sum(float(detail["total_latency_s"]) for detail in selected)

    for scope in (
        "full_pipeline", "cached_pipeline_output", "partial_artifact_reuse",
        "retrieval_only", "retrieval_only_partial_artifact_reuse",
    ):
        count, elapsed = latency_sum(scope)
        safe_scope = scope.replace("-", "_")
        profiler.imposta(f"{safe_scope}_queries_per_second", count / elapsed if elapsed > 0 else None)
        profiler.imposta(f"{safe_scope}_query_count", count)
        profiler.imposta(f"{safe_scope}_latency_sum_s", elapsed)

    full_count, full_elapsed = latency_sum("full_pipeline")
    full_retrieved_chunks = sum(
        len(detail.get("retrieved_ids") or [])
        for detail in dettagli if detail.get("latency_scope") == "full_pipeline"
    )
    profiler.imposta(
        "full_pipeline_retrieved_chunks_per_second",
        full_retrieved_chunks / full_elapsed if full_elapsed > 0 else None,
    )
    generation_elapsed = sum(
        float((detail.get("timings") or {}).get("generation_s") or 0.0)
        for detail in dettagli if detail.get("generation_cache_hit") is False
    )
    generated_in_this_run = sum(
        count for count, detail in zip(answer_token_counts, dettagli)
        if detail.get("generation_cache_hit") is False
    )
    profiler.imposta(
        "estimated_generated_tokens_per_second",
        generated_in_this_run / generation_elapsed
        if generation_enabled and generation_elapsed > 0 else None,
    )
    profiler.imposta(
        "estimated_generated_tokens_in_uncached_answers",
        generated_in_this_run if generation_enabled else None,
    )
    for stage_name in ("retrieval", "reranking", "generation"):
        stage_hits = [
            detail.get(f"{stage_name}_cache_hit")
            for detail in dettagli
            if isinstance(detail.get(f"{stage_name}_cache_hit"), bool)
        ]
        profiler.imposta(
            f"{stage_name}_cache_hit_rate",
            sum(stage_hits) / len(stage_hits) if stage_hits else None,
        )
        profiler.imposta(f"{stage_name}_cache_hit_observations", len(stage_hits))

    evidence_metric_names = (
        "evidence_coverage_at_k",
        "evidence_complete_recall_at_k",
        "gold_sentence_recovery_rate_at_k",
        "evidence_mrr",
        "first_relevant_evidence_rank",
        "first_complete_evidence_rank",
        "evidence_fragmentation_mean_chunks",
        "evidence_fragmentation_mean_chunks_to_complete",
        "duplicate_evidence_rate",
        "unique_gold_sentences_at_k",
        "n_gold_evidences",
        "chunk_coverage_at_k",
        "token_coverage_at_k",
        "offset_aligned_chunk_fraction",
        "retrieved_token_count",
        "gold_token_gain_dcg",
        "gold_token_gain_ndcg",
        "source_tokens_total",
        "source_tokens_covered",
        "retrieved_unique_source_token_count",
        "retrieved_source_token_duplicate_rate",
        "gold_token_precision_at_k",
        "gold_token_recall_at_k",
        "gold_source_offsets_coverage",
    )
    evidence_aggregate = {}
    for metric_name in evidence_metric_names:
        values = [
            float(item[metric_name])
            for item in evidence_diagnostics_all
            if isinstance(item.get(metric_name), (int, float))
        ]
        evidence_aggregate[metric_name] = {
            "n": len(values),
            "mean": sum(values) / len(values) if values else None,
        }

    # Micro aggregation pools evidence tokens/sentences before division;
    # it is intentionally distinct from the macro mean across tasks above.
    for policy in ("strict", "inclusive"):
        evidence_rows = [
            detail
            for item in evidence_diagnostics_all
            for detail in (
                (item.get(f"gold_evidence_{policy}") or {}).get("gold_evidence_details") or []
            )
            if isinstance(detail.get("gold_tokens"), (int, float))
        ]
        gold_tokens_total = sum(int(row["gold_tokens"]) for row in evidence_rows)
        covered_tokens_total = sum(int(row.get("retrieved_gold_tokens") or 0) for row in evidence_rows)
        valid_evidence_count = len(evidence_rows)
        complete_count = sum(bool(row.get("complete")) for row in evidence_rows)
        recovered_count = sum(int(row.get("retrieved_gold_tokens") or 0) > 0 for row in evidence_rows)
        evidence_aggregate[f"micro_{policy}_gold_token_coverage"] = {
            "n": valid_evidence_count,
            "mean": covered_tokens_total / gold_tokens_total if gold_tokens_total else None,
        }
        evidence_aggregate[f"micro_{policy}_complete_recall"] = {
            "n": valid_evidence_count,
            "mean": complete_count / valid_evidence_count if valid_evidence_count else None,
        }
        evidence_aggregate[f"micro_{policy}_sentence_recovery_rate"] = {
            "n": valid_evidence_count,
            "mean": recovered_count / valid_evidence_count if valid_evidence_count else None,
        }
    # Publish strict and inclusive evidence scores as separate task-macro
    # summaries. The legacy top-level evidence fields retain inclusive policy.
    for policy in ("strict", "inclusive"):
        blocks = [
            item.get(f"gold_evidence_{policy}") or {}
            for item in evidence_diagnostics_all
        ]
        eligible = [block for block in blocks if block.get("evaluable")]
        summary = _aggrega_strutture_metriche(eligible)
        summary["n_evaluable_tasks"] = len(eligible)
        summary["n_non_evaluable_tasks"] = len(blocks) - len(eligible)
        retrieval_key = f"macro_{policy}"
        evidence_aggregate[retrieval_key] = summary

    retrieval_aggregato = {
        "evidence": evidence_aggregate,
        "chunk": aggrega_metriche(valutazioni, "chunk"),
        "sentence": aggrega_metriche(valutazioni, "sentence"),
        "chunk_strict": aggrega_metriche(valutazioni, "chunk_strict"),
        "chunk_inclusive": aggrega_metriche(valutazioni, "chunk_inclusive"),
        "sentence_strict": aggrega_metriche(valutazioni, "sentence_strict"),
        "sentence_inclusive": aggrega_metriche(valutazioni, "sentence_inclusive"),
        "candidate_pool": {
            level: aggrega_metriche(candidate_pool_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
        "before_reranking_top_k": {
            level: aggrega_metriche(before_reranking_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
        "before_context_budget": {
            level: aggrega_metriche(before_budget_evaluations, level)
            for level in ("chunk", "sentence", "chunk_strict", "chunk_inclusive",
                          "sentence_strict", "sentence_inclusive")
        },
    }
    reranking_delta_aggregate = _aggrega_strutture_metriche(reranking_deltas_all)
    chunking_aggregate = _aggrega_strutture_metriche(chunking_diagnostics_all)
    embedding_aggregate = _aggrega_strutture_metriche(embedding_diagnostics_all)
    query_processing_aggregate = _aggrega_strutture_metriche(query_processing_diagnostics_all)
    reranking_aggregate = _aggrega_strutture_metriche(reranking_diagnostics_all)
    generation_aggregate = _aggrega_strutture_metriche(generation_diagnostics_all)
    before_budget_evidence_aggregate = _aggrega_strutture_metriche(
        [item for item in before_budget_evidence_all if item]
    )
    retrieval_aggregato["evidence"]["before_context_budget"] = before_budget_evidence_aggregate
    retrieval_aggregato["reranking_deltas"] = reranking_delta_aggregate

    ragas_enabled = (
        False
        if cfg.retrieval_only
        else (config.RAGAS_ENABLED if esegui_ragas is None else esegui_ragas)
    )
    ragas_metrics: Dict[str, Optional[float]] = {}
    ragas_reason = None
    if ragas_enabled:
        print(f"  RAGAS su {len(domande)} campioni...")
        ragas_started = time.perf_counter()
        try:
            ragas_metrics, ragas_per_sample = calcola_metriche_ragas(
                domande,
                risposte,
                contesti,
                riferimenti,
                batch_size=config.RAGAS_BATCH_SIZE,
            )
            if len(ragas_per_sample) != len(dettagli):
                raise ValueError(
                    "Numero di risultati RAGAS diverso "
                    "dal numero di campioni."
                )
            for dettaglio, scores in zip(
                dettagli, ragas_per_sample
            ):
                dettaglio["ragas"] = scores
        except Exception as exc:  # RAGAS non deve far fallire il benchmark
            ragas_metrics = {}
            ragas_per_sample = []
            ragas_reason = f"ragas_error: {type(exc).__name__}: {exc}"
            print(f"  RAGAS non disponibile: {ragas_reason}")
        finally:
            profiler.imposta(
                "evaluation_judge_duration_s", time.perf_counter() - ragas_started
            )
    else:
        ragas_reason = "retrieval_only" if cfg.retrieval_only else "ragas_disabled"
        profiler.imposta("evaluation_judge_duration_s", None)

    per_question_index_builds = (
        getattr(pipeline._engine, "per_question_index_build_observations", []) or []
    )
    if per_question_index_builds:
        embedding_build_metrics = dict(embedding_build_metrics)
        build_times = [
            float(item["index_construction_s"])
            for item in per_question_index_builds
            if isinstance(item.get("index_construction_s"), (int, float))
            and math.isfinite(float(item["index_construction_s"]))
        ]
        embedding_build_metrics.update({
            "per_question_index_build_observations": len(per_question_index_builds),
            "per_question_index_construction_s_total": sum(build_times),
            "per_question_index_construction_s_mean": (
                sum(build_times) / len(build_times) if build_times else None
            ),
            "per_question_index_construction_s_p90": percentile(build_times, 90),
            "per_question_indexed_chunks_total": sum(
                int(item.get("n_indexed_chunks") or 0)
                for item in per_question_index_builds
            ),
            "per_question_estimated_vector_bytes_total": sum(
                int(item.get("estimated_embedding_vector_bytes_float32") or 0)
                for item in per_question_index_builds
            ),
            "per_question_estimated_text_bytes_total": sum(
                int(item.get("estimated_chunk_text_bytes_utf8") or 0)
                for item in per_question_index_builds
            ),
            "per_question_index_build_scope": "per_query_temporary_index_construction_included_in_retrieval_latency",
        })

    risultato = {
        "esperimento": esperimento,
        "config": asdict(cfg),
        "k_effettivo": k,
        "candidate_pool": cfg.pool_size,
        "retrieval_mode": cfg.retrieval_mode,
        "num_campioni": len(samples),
        "task_ids": [str(getattr(sample, "task_id", "") or "") for sample in samples],
        "cohort_hash": __import__("hashlib").sha256(
            "\n".join(sorted(str(getattr(sample, "task_id", "") or "") for sample in samples)).encode("utf-8")
        ).hexdigest(),
        "retrieval": retrieval_aggregato,
        "chunking": chunking_aggregate,
        "embedding": embedding_aggregate,
        "embedding_build_metrics": embedding_build_metrics,
        "query_processing": query_processing_aggregate,
        "reranking": reranking_aggregate,
        "generation_metrics": generation_aggregate,
        "ragas": ragas_metrics,
        "ragas_reason": ragas_reason,
        "performance": profiler.riepilogo(),
        "dettagli": dettagli,
    }

    _stampa_riepilogo(risultato)

    if salva:
        store = RunStore()
        run_id = run_id or store.nuovo_run_id(esperimento)
        subset = dataset_config or config.RAGBENCH_CONFIG
        manifest = store.crea(
            experiment_name=esperimento,
            dataset=config.RAGBENCH_DATASET_ID,
            dataset_subset=subset,
            split=config.RAGBENCH_SPLIT,
            sampling_seed=config.RANDOM_SEED,
            num_samples=len(samples),
            embedding_model=config.EMBED_MODEL,
            llm=config.LLM_MODEL,
            chunker=cfg.chunker,
            retriever=cfg.retrieval,
            reranker=cfg.reranker,
            config_dict=config_dict_run(cfg, dataset_subset=subset,num_samples=len(samples)),
            run_id=run_id,
            dataset_revision=config.RAGBENCH_REVISION,
            task_ids=[str(getattr(sample, "task_id", "") or "") for sample in samples],
            cohort_hash=risultato["cohort_hash"],
            contract_ids=sorted({str(sample.contract_id) for sample in samples if getattr(sample, "contract_id", None)}),
            template_ids=sorted({str(sample.question_template_id) for sample in samples if getattr(sample, "question_template_id", None)}),
        )
        risultato["run_id"] = run_id
        risultato["manifest"] = manifest.to_dict()
        store.salva_risultati(run_id, risultato, dettagli)
        store.salva_legacy(esperimento, risultato, run_id)
        print(f"  run salvata: {store.percorso(run_id)}")

    return risultato
