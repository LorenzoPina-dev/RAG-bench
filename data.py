import re
from typing import Any, Iterable, List

from datasets import Dataset, load_dataset
from llama_index.core import Document
from llama_index.core.schema import BaseNode

from config import NUM_SAMPLES, RAGBENCH_CONFIG, RAGBENCH_SPLIT

_DOC_KEY_RE = re.compile(r"^(\d+)")


def carica_ragbench(
    config: str = RAGBENCH_CONFIG,
    split: str = RAGBENCH_SPLIT,
    num_samples: int | None = NUM_SAMPLES,
) -> Dataset:
    dataset = load_dataset("rungalileo/ragbench", config, split=split)
    if num_samples is not None and num_samples > 0:
        dataset = dataset.select(range(min(num_samples, len(dataset))))
    return dataset


def _normalizza_testo(testo: str) -> str:
    return " ".join(str(testo).split())


def costruisci_documenti(samples: Dataset) -> list[Document]:
    """Costruisce un documento-corpus per domanda unendo i 4 documenti."""
    documents = []
    for question_idx, sample in enumerate(samples):
        parti = []
        for doc_idx, text in enumerate(sample["documents"]):
            parti.append(f"[DOC {doc_idx}]\n{text}")
        corpus = "\n\n".join(parti)
        documents.append(
            Document(
                text=corpus,
                metadata={
                    "corpus_id": f"q{question_idx}",
                    "question_id": question_idx,
                    "num_source_docs": len(sample["documents"]),
                },
            )
        )
    return documents


def _testi_frasi_rilevanti(sample: dict) -> list[str]:
    relevant_keys = set(sample.get("all_relevant_sentence_keys") or [])
    frasi = []
    for doc_sentences in sample.get("documents_sentences") or []:
        for item in doc_sentences:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            key, text = item[0], item[1]
            if key in relevant_keys and isinstance(text, str) and text.strip():
                frasi.append(text)
    if not frasi:
        # Fallback: se non ci sono chiavi rilevanti, usa tutte le frasi.
        for doc_sentences in sample.get("documents_sentences") or []:
            for item in doc_sentences:
                if isinstance(item, (list, tuple)) and len(item) > 1:
                    text = item[1]
                    if isinstance(text, str) and text.strip():
                        frasi.append(text)
    return frasi


def _chunk_contiene_frase(chunk_text: str, frase: str) -> bool:
    if frase in chunk_text:
        return True
    chunk_norm = _normalizza_testo(chunk_text)
    frase_norm = _normalizza_testo(frase)
    if not frase_norm:
        return False
    if frase_norm in chunk_norm:
        return True
    # Fallback robusto per piccole differenze di whitespace/punteggiatura.
    parole = frase_norm.split()
    if len(parole) >= 6:
        ago = " ".join(parole[:6])
        return ago in chunk_norm
    return False


def assegna_chunk_ids(nodes: List[BaseNode]) -> List[BaseNode]:
    """Assegna un ID chunk deterministico per domanda."""
    contatori: dict[int, int] = {}
    for node in nodes:
        question_id = int(node.metadata.get("question_id", -1))
        idx = contatori.get(question_id, 0)
        node.metadata["chunk_id"] = f"q{question_id}_c{idx}"
        node.metadata.setdefault("corpus_id", f"q{question_id}")
        contatori[question_id] = idx + 1
    return nodes


def estrai_gold_chunk_ids(sample: dict, question_idx: int, nodes: List[BaseNode]) -> list[str]:
    """Chunk gold: contengono almeno una frase in all_relevant_sentence_keys."""
    frasi_rilevanti = _testi_frasi_rilevanti(sample)
    gold = []
    for node in nodes:
        if int(node.metadata.get("question_id", -1)) != question_idx:
            continue
        testo = node.get_content()
        if any(_chunk_contiene_frase(testo, frase) for frase in frasi_rilevanti):
            chunk_id = node.metadata.get("chunk_id")
            if chunk_id:
                gold.append(chunk_id)
    # Fallback estremo: se nessuna frase matcha, considera tutti i chunk della domanda.
    if not gold:
        gold = [
            node.metadata["chunk_id"]
            for node in nodes
            if int(node.metadata.get("question_id", -1)) == question_idx
            and node.metadata.get("chunk_id")
        ]
    return gold


def estrai_relevant_ids(sample: dict, question_idx: int, nodes: List[BaseNode] | None = None) -> list[str]:
    """
    Compatibilità: se vengono passati i nodi restituisce i gold chunk IDs,
    altrimenti restituisce gli ID documento sorgente (vecchio comportamento).
    """
    if nodes is not None:
        return estrai_gold_chunk_ids(sample, question_idx, nodes)
    relevant_keys = sample.get("all_relevant_sentence_keys") or []
    indices = set()
    for key in relevant_keys:
        match = _DOC_KEY_RE.match(str(key))
        if match:
            indices.add(int(match.group(1)))
    if not indices:
        indices = set(range(len(sample["documents"])))
    return [f"q{question_idx}_d{idx}" for idx in sorted(indices)]


def documenti_per_domanda(samples: Dataset) -> dict[int, dict[int, str]]:
    mapping = {}
    for question_idx, sample in enumerate(samples):
        mapping[question_idx] = {
            doc_idx: text for doc_idx, text in enumerate(sample["documents"])
        }
    return mapping


def conta_chunk(nodes: Iterable) -> int:
    return sum(1 for _ in nodes)
