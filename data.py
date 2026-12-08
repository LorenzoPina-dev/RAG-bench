import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from config import (
    NUM_SAMPLES,
    RAGBENCH_CONFIG,
    RAGBENCH_DATASET_ID,
    RAGBENCH_SPLIT,
    RANDOM_SEED,
    SAMPLING_STRATEGY,
)

from datasets import Dataset, load_dataset
from llama_index.core import Document
from llama_index.core.schema import BaseNode

_DOC_KEY_RE = re.compile(r"^(\d+)")
_SPAZI_RE = re.compile(r"\s+")
_PAROLA_RE = re.compile(r"\w+", re.UNICODE)
_NORMALIZZAZIONE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)


def seleziona_indici(
    n: int,
    num_samples: Optional[int] = None,
    seed: int = RANDOM_SEED,
    strategy: str = SAMPLING_STRATEGY,
) -> List[int]:
    """Selezione deterministica degli indici di campionamento.

    ``seeded`` mescola con un seed riproducibile, ``first`` prende i primi N,
    ``all`` restituisce tutto. La stessa lista di indici va riusata per tutte
    le configurazioni di un esperimento.
    """
    if n <= 0:
        return []
    if num_samples is None or num_samples <= 0 or num_samples >= n:
        return list(range(n))
    if strategy == "first":
        return list(range(num_samples))
    if strategy == "all":
        return list(range(n))
    if strategy != "seeded":
        raise ValueError(f"Sampling strategy sconosciuta: {strategy}")
    indici = list(range(n))
    random.Random(seed).shuffle(indici)
    return sorted(indici[:num_samples])


def carica_ragbench(
    config: str = RAGBENCH_CONFIG,
    split: str = RAGBENCH_SPLIT,
    num_samples: int | None = NUM_SAMPLES,
    dataset_id: str = RAGBENCH_DATASET_ID,
    seed: int = RANDOM_SEED,
    strategy: str = SAMPLING_STRATEGY,
) -> Dataset:
    dataset = load_dataset(dataset_id, config, split=split)
    indici = seleziona_indici(len(dataset), num_samples, seed=seed, strategy=strategy)
    if len(indici) != len(dataset):
        dataset = dataset.select(indici)
    return dataset


# ============================================================
# Schema normalizzato per un campione RAGBench
# ============================================================


@dataclass
class DatasetSample:
    """Rappresentazione normalizzata e indipendente dallo schema HF.

    Mantiene i campi necessari alla valutazione sentence-level senza perdere
    i dati originali (``original_data``).
    """

    sample_id: str
    question: str
    documents: List[str]
    reference_answer: str
    relevant_sentence_ids: List[str]
    utilized_sentence_ids: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)
    original_data: Dict[str, Any] = field(default_factory=dict)

    # Alias usato dai vecchi esperimenti.
    @property
    def response(self) -> str:
        return self.reference_answer


def _valore(item: Any) -> Any:
    if item is None:
        return None
    if hasattr(item, "as_py"):
        return item.as_py()
    return item


def _normalizza_lista_documenti(documents: Any) -> List[str]:
    documents = _valore(documents)
    if documents is None:
        return []
    if isinstance(documents, str):
        return [documents] if documents.strip() else []
    out: List[str] = []
    for doc in documents:
        doc = _valore(doc)
        if doc is None:
            continue
        testo = str(doc)
        if testo.strip():
            out.append(testo)
    return out


def estrai_frasi_originali(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Estrae le frasi originali con ID stabile e provenienza.

    L'ID è ``<doc_key>`` (es. ``0a``): stabile, indipendente dal chunker e
    presente in ``all_relevant_sentence_keys`` / ``all_utilized_sentence_keys``.
    ``original_position`` è l'indice della frase nel documento originale.
    """
    frasi: List[Dict[str, Any]] = []
    documents_sentences = _valore(record.get("documents_sentences")) or []
    for doc_idx, doc_sentences in enumerate(documents_sentences):
        doc_sentences = _valore(doc_sentences) or []
        for posizione, item in enumerate(doc_sentences):
            item = _valore(item)
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            key, text = _valore(item[0]), _valore(item[1])
            if not isinstance(text, str) or not text.strip():
                continue
            sentence_id = str(key) if key not in (None, "") else f"{doc_idx}_{posizione}"
            frasi.append(
                {
                    "sentence_id": sentence_id,
                    "document_id": f"doc{doc_idx}",
                    "doc_idx": doc_idx,
                    "question_id": None,
                    "sentence_text": text,
                    "original_position": posizione,
                    "metadata": {"source": "documents_sentences"},
                }
            )
    return frasi


def _chiavi_rilevanti(record: Dict[str, Any], campo: str) -> List[str]:
    valori = _valore(record.get(campo)) or []
    out = []
    for valore in valori:
        valore = _valore(valore)
        if valore is None:
            continue
        testo = str(valore).strip()
        if testo:
            out.append(testo)
    return out


def normalizza_campione(record: Dict[str, Any], sample_id: Optional[str] = None) -> DatasetSample:
    """Converte un record RAGBench in ``DatasetSample`` senza perdere i dati.

    Campi mancanti o nulli diventano stringhe vuote / liste vuote, non
    fallback che rendono tutto rilevante.
    """
    record = {k: _valore(v) for k, v in dict(record).items()}
    sid = str(_valore(record.get("id")) or sample_id or "")
    question = str(_valore(record.get("question")) or "")
    documents = _normalizza_lista_documenti(record.get("documents"))
    reference = str(_valore(record.get("response")) or "")
    rilevanti = _chiavi_rilevanti(record, "all_relevant_sentence_keys")
    utilizzate = _chiavi_rilevanti(record, "all_utilized_sentence_keys")
    frasi = estrai_frasi_originali(record)
    for frase in frasi:
        frase["question_id"] = sid
    metadata = {
        "dataset_name": _valore(record.get("dataset_name")),
        "generation_model_name": _valore(record.get("generation_model_name")),
        "annotating_model_name": _valore(record.get("annotating_model_name")),
        "n_documents": len(documents),
        "n_sentences": len(frasi),
        "has_relevant_annotations": bool(rilevanti),
        "has_utilized_annotations": bool(utilizzate),
        "sentences": frasi,
    }
    return DatasetSample(
        sample_id=sid,
        question=question,
        documents=documents,
        reference_answer=reference,
        relevant_sentence_ids=rilevanti,
        utilized_sentence_ids=utilizzate,
        metadata=metadata,
        original_data=record,
    )


def carica_campioni_normalizzati(
    config: str = RAGBENCH_CONFIG,
    split: str = RAGBENCH_SPLIT,
    num_samples: int | None = NUM_SAMPLES,
    dataset_id: str = RAGBENCH_DATASET_ID,
    seed: int = RANDOM_SEED,
    strategy: str = SAMPLING_STRATEGY,
) -> List[DatasetSample]:
    dataset = carica_ragbench(
        config=config,
        split=split,
        num_samples=num_samples,
        dataset_id=dataset_id,
        seed=seed,
        strategy=strategy,
    )
    campioni: List[DatasetSample] = []
    for idx, record in enumerate(dataset):
        sample_id = str(record.get("id") or f"{config}_{split}_{idx}")
        campioni.append(normalizza_campione(record, sample_id=sample_id))
    return campioni



# ============================================================
# Normalizzazione e matching frase -> chunk
# ============================================================


def normalizza_testo(testo: str) -> str:
    """Normalizza whitespace e caratteri tipografici senza cambiare le parole."""
    testo = str(testo).translate(_NORMALIZZAZIONE)
    return _SPAZI_RE.sub(" ", testo).strip()


def _parole(testo: str) -> List[str]:
    return _PAROLA_RE.findall(normalizza_testo(testo).lower())


def corrispondenza_frase(
    chunk_text: str,
    frase: str,
    soglia_parziale: float = 0.8,
) -> dict:
    """Confronta una frase con un chunk.

    Il match "contenuta" è rigoroso: dopo la normalizzazione l'intera frase
    deve comparire nel chunk. Prima venivano accettate frasi con le prime sei
    parole in comune, il che gonfiava la copertura.

    ``parziale`` è un segnale separato e più prudente: almeno l'80% dei token
    della frase deve comparire nel chunk (minimo 4 token). Serve solo a
    distinguere una frase spezzata da una frase assente.
    """
    chunk_norm = normalizza_testo(chunk_text)
    frase_norm = normalizza_testo(frase)
    if not frase_norm:
        return {
            "contenuta": False,
            "parziale": False,
            "token_coverage": 0.0,
            "n_parole": 0,
        }

    if frase_norm in chunk_norm:
        return {
            "contenuta": True,
            "parziale": True,
            "token_coverage": 1.0,
            "n_parole": len(_parole(frase_norm)),
        }

    parole_frase = _parole(frase_norm)
    if not parole_frase:
        return {
            "contenuta": False,
            "parziale": False,
            "token_coverage": 0.0,
            "n_parole": 0,
        }

    comuni = sum(
        (Counter(parole_frase) & Counter(_parole(chunk_norm))).values()
    )
    copertura = comuni / len(parole_frase)
    return {
        "contenuta": False,
        "parziale": len(parole_frase) >= 4 and copertura >= soglia_parziale,
        "token_coverage": copertura,
        "n_parole": len(parole_frase),
    }


def contiene_frase(chunk_text: str, frase: str) -> bool:
    """True solo se l'intera frase (normalizzata) è nel chunk."""
    return corrispondenza_frase(chunk_text, frase)["contenuta"]


def frase_contenuta_parzialmente(chunk_text: str, frase: str) -> bool:
    return corrispondenza_frase(chunk_text, frase)["parziale"]


# ============================================================
# Documenti e ground truth
# ============================================================


def _campo(sample: Any, nome: str, default: Any = None) -> Any:
    """Legge un campo da DatasetSample, dict o riga HF."""
    if isinstance(sample, DatasetSample):
        if nome in ("question", "documents"):
            return getattr(sample, nome)
        if nome in ("response", "reference_answer"):
            return sample.reference_answer
        if nome in ("all_relevant_sentence_keys", "relevant_sentence_ids"):
            return sample.relevant_sentence_ids
        if nome in ("all_utilized_sentence_keys", "utilized_sentence_ids"):
            return sample.utilized_sentence_ids
        if nome == "documents_sentences":
            grouped: Dict[int, List[List[str]]] = {}
            for frase in sample.metadata.get("sentences", []):
                grouped.setdefault(int(frase.get("doc_idx", 0)), []).append(
                    [frase["sentence_id"], frase["sentence_text"]]
                )
            if not grouped:
                return []
            return [grouped.get(i, []) for i in range(max(grouped) + 1)]
        if nome == "id":
            return sample.sample_id
        return getattr(sample, nome, default)
    if hasattr(sample, "get"):
        valore = sample.get(nome, default)
        return _valore(valore) if valore is not default else default
    return default


def costruisci_documenti(samples: Iterable[Any]) -> list[Document]:
    """Un Document per documento sorgente, con provenienza nei metadati."""
    documents = []
    for question_idx, sample in enumerate(samples):
        testi = _campo(sample, "documents", []) or []
        for doc_idx, testo in enumerate(testi):
            if not str(testo).strip():
                continue
            documents.append(
                Document(
                    text=str(testo),
                    metadata={
                        "corpus_id": f"q{question_idx}",
                        "question_id": question_idx,
                        "sample_id": str(_campo(sample, "id", "") or ""),
                        "doc_idx": doc_idx,
                        "num_source_docs": len(testi),
                    },
                )
            )
    return documents


def costruisci_corpus_per_domanda(samples: Iterable[Any]) -> dict[int, str]:
    """Testo del corpus di ogni domanda, senza marcatori ``[DOC i]``."""
    return {
        question_idx: "\n\n".join(
            str(t) for t in (_campo(sample, "documents", []) or []) if str(t).strip()
        )
        for question_idx, sample in enumerate(samples)
    }


def estrai_frasi_rilevanti_dettagli(sample: Any) -> tuple[list[dict], bool]:
    """Restituisce (frasi, valutabile).

    ``valutabile`` è False quando il campione non ha annotazioni valide: in quel
    caso ``frasi`` è vuota e il campione non deve essere valutato. Non esiste
    più un fallback che rende rilevanti tutte le frasi.
    """
    relevant_keys = set(_campo(sample, "all_relevant_sentence_keys", []) or [])
    if not relevant_keys:
        return [], False

    frasi: list[dict] = []
    documents_sentences = _campo(sample, "documents_sentences", []) or []
    for doc_idx, doc_sentences in enumerate(documents_sentences):
        doc_sentences = _valore(doc_sentences) or []
        for posizione, item in enumerate(doc_sentences):
            item = _valore(item)
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            key, text = _valore(item[0]), _valore(item[1])
            if str(key) in relevant_keys and isinstance(text, str) and text.strip():
                frasi.append(
                    {
                        "key": str(key),
                        "sentence_id": str(key),
                        "doc_idx": doc_idx,
                        "original_position": posizione,
                        "text": normalizza_testo(text),
                    }
                )
    return frasi, bool(frasi)



def estrai_tutte_le_frasi(sample: Any) -> list[dict]:
    """Tutte le frasi originali, anche quando mancano annotazioni gold.

    Serve solo a misurare la conservazione del testo nei subset senza gold;
    non va mai usata come ground truth.
    """
    out: list[dict] = []
    documents_sentences = _campo(sample, "documents_sentences", []) or []
    for doc_idx, doc_sentences in enumerate(documents_sentences):
        doc_sentences = _valore(doc_sentences) or []
        for posizione, item in enumerate(doc_sentences):
            item = _valore(item)
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            key, text = _valore(item[0]), _valore(item[1])
            if not isinstance(text, str) or not text.strip():
                continue
            sentence_id = str(key) if key not in (None, "") else f"{doc_idx}_{posizione}"
            out.append(
                {
                    "key": sentence_id,
                    "sentence_id": sentence_id,
                    "doc_idx": doc_idx,
                    "original_position": posizione,
                    "text": normalizza_testo(text),
                }
            )
    return out


def _testi_frasi_rilevanti(sample: dict) -> list[str]:
    frasi, _ = estrai_frasi_rilevanti_dettagli(sample)
    return [frase["text"] for frase in frasi]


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


def estrai_gold_chunk_ids(
    sample: Any, question_idx: int, nodes: List[BaseNode]
) -> list[str]:
    """Chunk gold: contengono una frase rilevante (match pieno).

    Se il campione non ha annotazioni valide restituisce ``[]``: il campione
    non è valutabile e il chiamante deve registrarlo come tale. Non viene più
    assegnato automaticamente l'intero corpus come gold.
    """
    frasi, valutabile = estrai_frasi_rilevanti_dettagli(sample)
    if not valutabile or not frasi:
        return []
    nodi_domanda = [
        node
        for node in nodes
        if int(node.metadata.get("question_id", -1)) == question_idx
    ]
    gold = []
    for node in nodi_domanda:
        testo = node.get_content()
        for frase in frasi:
            if corrispondenza_frase(testo, frase["text"])["contenuta"]:
                chunk_id = node.metadata.get("chunk_id")
                if chunk_id:
                    gold.append(chunk_id)
                break
    return gold



def estrai_relevant_ids(
    sample: Any, question_idx: int, nodes: List[BaseNode] | None = None
) -> list[str]:
    """Compatibilità: con nodi restituisce i gold chunk IDs, altrimenti gli
    ID documento sorgente ricavati dalle chiavi delle frasi rilevanti.

    Senza annotazioni valide restituisce ``[]`` (campione non valutabile),
    invece di marcare tutti i documenti come rilevanti.
    """
    if nodes is not None:
        return estrai_gold_chunk_ids(sample, question_idx, nodes)
    relevant_keys = _campo(sample, "all_relevant_sentence_keys", []) or []
    indices = set()
    for key in relevant_keys:
        match = _DOC_KEY_RE.match(str(key))
        if match:
            indices.add(int(match.group(1)))
    return [f"q{question_idx}_d{idx}" for idx in sorted(indices)]



def documenti_per_domanda(samples: Iterable[Any]) -> dict[int, dict[int, str]]:
    mapping = {}
    for question_idx, sample in enumerate(samples):
        mapping[question_idx] = {
            doc_idx: text
            for doc_idx, text in enumerate(_campo(sample, "documents", []) or [])
        }
    return mapping


def conta_chunk(nodes: Iterable) -> int:
    return sum(1 for _ in nodes)
