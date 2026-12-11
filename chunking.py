"""Chunker usati dagli esperimenti.

Correzioni rispetto alla prima versione:

* il ``chunk_size`` è un limite sui token del **contenuto** del chunk, non
  include la lunghezza della stringa di metadati (prima LlamaIndex sottraeva i
  metadati dal budget e i chunk da 64 token finivano per contenerne ~45);
* ``sentence_window`` espande davvero la finestra: il testo del nodo è la
  finestra di frasi, non la singola frase (prima ``node.get_content()``
  restituiva solo la frase centrale e la finestra veniva persa);
* lo splitter semantico riceve frasi separate dallo spazio (prima venivano
  concatenate senza separatore, producendo testi tipo ``...ImmunityPassage:``);
* le frasi non vengono più spezzate a ogni newline: i ritorni a capo singoli
  sono trattati come spazi e i paragrafi come unità, evitando chunk da 1-5
  parole su documenti formattati.
"""

import re
from typing import Any, List, Optional

from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SemanticSplitterNodeParser,
    SentenceSplitter,
    SentenceWindowNodeParser,
    TokenTextSplitter,
    get_leaf_nodes,
)
from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.utils import get_tokenizer as _get_tokenizer

from config import DATASET_DEFAULTS, EMBED_MODEL

# ============================================================
# Tokenizzazione
# ============================================================

_TOKENIZER: Any = None


def get_tokenizer():
    """Restituisce il tokenizer usato da LlamaIndex (tiktoken, cl100k_base)."""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = _get_tokenizer()
    return _TOKENIZER


def conta_token(testo: str) -> int:
    """Numero di token del testo con lo stesso tokenizer dei chunker."""
    if not testo:
        return 0
    return len(get_tokenizer()(testo))


# ============================================================
# Segmentazione in frasi
# ============================================================

# Abbreviazioni frequenti: il punto non deve chiudere la frase.
_ABBREVIAZIONI_RE = re.compile(
    r"\b(?:"
    r"Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|No|Fig|Figs|Eq|Eqs|Ref|Refs|"
    r"al|Inc|Ltd|Co|Corp|Dept|Univ|approx|Est|Vol|Vols|pp|Ed|Eds|"
    r"U\.S|U\.K|E\.U|e\.g|i\.e"
    r")\.(?=\s)",
    re.IGNORECASE,
)
_PARAGRAFO_RE = re.compile(r"\n\s*\n+")
_CONFINE_FRASE_RE = re.compile(r"""(?<=[.!?])["')\]]?\s+""")
_PUNTO_PROTETTO = "\u0001"


def split_frasi(text: str) -> List[str]:
    """Divide il testo in frasi, preservando lo spazio finale.

    Lo spazio finale è voluto: ``SemanticSplitterNodeParser`` concatena i
    frammenti con ``"".join(...)`` e senza spazio le frasi si incollerebbero.
    I ritorni a capo singoli sono spazi, quelli doppi separano paragrafi.
    """
    if not text:
        return []

    testo = (
        str(text)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u00a0", " ")
    )
    frasi: List[str] = []
    for paragrafo in _PARAGRAFO_RE.split(testo):
        paragrafo = " ".join(paragrafo.split())
        if not paragrafo:
            continue
        protetto = _ABBREVIAZIONI_RE.sub(
            lambda m: m.group(0)[:-1] + _PUNTO_PROTETTO, paragrafo
        )
        for frase in _CONFINE_FRASE_RE.split(protetto):
            frase = frase.replace(_PUNTO_PROTETTO, ".").strip()
            if frase:
                frasi.append(frase + " ")
    return frasi


# ============================================================
# Splitter con budget token sul solo contenuto
# ============================================================


# LlamaIndex stima i token sommando i frammenti; il testo concatenato può
# valere 1 token in più. Un piccolo margine garantisce il limite dichiarato.
_MARGINE_TOKEN = 1


def _split_con_limite(splitter, text: str) -> List[str]:
    chunk_size = splitter.chunk_size
    budget = max(1, chunk_size - _MARGINE_TOKEN)
    chunks = splitter._split_text(text, chunk_size=budget)
    if any(conta_token(chunk) > chunk_size for chunk in chunks):
        budget = max(1, chunk_size - 2 * _MARGINE_TOKEN)
        chunks = splitter._split_text(text, chunk_size=budget)
    return chunks


class _BudgetContenutoTokenSplitter(TokenTextSplitter):
    """TokenTextSplitter in cui i metadati non consumano il budget token."""

    def split_text_metadata_aware(self, text: str, metadata_str: str) -> List[str]:
        return _split_con_limite(self, text)


class _BudgetContenutoSentenceSplitter(SentenceSplitter):
    """SentenceSplitter in cui i metadati non consumano il budget token."""

    def split_text_metadata_aware(self, text: str, metadata_str: str) -> List[str]:
        return _split_con_limite(self, text)


class _SentenceWindowChunker(SentenceWindowNodeParser):
    """Sentence window in cui il contenuto del nodo è l'intera finestra.

    ``SentenceWindowNodeParser`` salva la finestra nei metadati e lascia nel
    testo la sola frase centrale. Per un confronto onesto il chunk deve essere
    ciò che viene indicizzato/recuperato, cioè la finestra.
    """

    def _parse_nodes(
        self,
        nodes,
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[BaseNode]:
        parsed = super()._parse_nodes(
            nodes, show_progress=show_progress, **kwargs
        )
        for node in parsed:
            finestra = node.metadata.get(self.window_metadata_key)
            if finestra:
                node.text = " ".join(str(finestra).split())
        return parsed


class _SemanticChunker(SemanticSplitterNodeParser):
    """Splitter semantico con testo del chunk normalizzato.

    Il parser di LlamaIndex concatena i frammenti senza separatore; noi gli
    passiamo frasi con lo spazio finale e qui normalizziamo eventuali spazi
    doppi o finali, così il chunk salvato è testo pulito. Se ``max_chunk_size``
    è impostato, i chunk che superano il limite vengono suddivisi rispettando
    i confini di frase.
    """

    def __init__(self, *args: Any, max_chunk_size: Optional[int] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._max_chunk_size = max_chunk_size

    def _parse_nodes(
        self,
        nodes,
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[BaseNode]:
        parsed = super()._parse_nodes(
            nodes, show_progress=show_progress, **kwargs
        )
        for node in parsed:
            node.text = " ".join(node.get_content().split())
        if not self._max_chunk_size:
            return parsed

        fallback = _BudgetContenutoSentenceSplitter(
            chunk_size=self._max_chunk_size,
            chunk_overlap=0,
            chunking_tokenizer_fn=split_frasi,
        )
        out: List[BaseNode] = []
        for node in parsed:
            if conta_token(node.text) <= self._max_chunk_size:
                out.append(node)
                continue
            for pezzo in _split_con_limite(fallback, node.text):
                copia = node.model_copy() if hasattr(node, "model_copy") else node.copy()
                copia.text = pezzo
                out.append(copia)
        return out


class _HierarchicalLeafChunker:
    """Wrapper per HierarchicalNodeParser che espone solo i nodi foglia.

    Evita di indicizzare insieme nodi padre, intermedi e foglia sullo stesso
    indice, che triplicherebbe i duplicati falsando Recall@K e Precision@K.
    """

    def __init__(self, parser: HierarchicalNodeParser):
        self._parser = parser

    def get_nodes_from_documents(self, documents, show_progress: bool = False, **kwargs):
        all_nodes = self._parser.get_nodes_from_documents(
            documents, show_progress=show_progress, **kwargs
        )
        return get_leaf_nodes(all_nodes)
class _SentenceOnlyChunker:
    def get_nodes_from_documents(
        self,
        documents,
        show_progress: bool = False,
        **kwargs,
    ):
        nodes = []
        for document in documents:
            text = getattr(
                document,
                "text",
                None
            ) or document.get_content()
            sentences = split_frasi(text)
            for idx, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if not sentence:
                    continue
                metadata = dict(
                    getattr(document, "metadata", {}) or {}
                )
                metadata["sentence_index"] = idx
                metadata["chunking_strategy"] = "sentence"
                nodes.append(
                    TextNode(
                        text=sentence,
                        metadata=metadata,
                    )
                )
        return nodes

# ============================================================
# Factory
# ============================================================

_EMBED_MODEL_CACHE: Any = None


def get_default_embed_model():
    """Carica (una sola volta) il modello usato solo dallo splitter semantico."""
    global _EMBED_MODEL_CACHE
    if _EMBED_MODEL_CACHE is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        _EMBED_MODEL_CACHE = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    return _EMBED_MODEL_CACHE


def crea_splitter(
    chunker_type: str,
    embed_model: Optional[Any] = None,
    **kwargs,
):
    chunk_size = kwargs.get("chunk_size", DATASET_DEFAULTS["chunk_size"])
    chunk_overlap = kwargs.get("chunk_overlap", DATASET_DEFAULTS["chunk_overlap"])
    if chunker_type == "fixed":
        return _BudgetContenutoTokenSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if chunker_type == "recursive":
        return _BudgetContenutoSentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            chunking_tokenizer_fn=split_frasi,
        )
    if chunker_type == "sentence":
        return _SentenceOnlyChunker()
    if chunker_type == "sentence_window":
        return _SentenceWindowChunker.from_defaults(
            window_size=kwargs.get("sentence_window", 1),
            sentence_splitter=split_frasi,
        )
    if chunker_type == "semantic":
        # Lo splitter semantico usa gli embedding solo per trovare i confini:
        # nessun indice vettoriale viene costruito in questo esperimento.
        return _SemanticChunker(
            buffer_size=kwargs.get(
                "semantic_buffer_size", DATASET_DEFAULTS["semantic_buffer_size"]
            ),
            breakpoint_percentile_threshold=kwargs.get(
                "semantic_threshold", DATASET_DEFAULTS["semantic_threshold"]
            ),
            embed_model=embed_model or get_default_embed_model(),
            sentence_splitter=split_frasi,
            max_chunk_size=kwargs.get("max_chunk_size"),
        )
    if chunker_type == "hierarchical":
        sizes = kwargs.get("chunk_sizes", [2048, 512, 128])
        overlap = kwargs.get("chunk_overlap")
        if overlap is None:
            # default proporzionale alla foglia: evita esplosione chunk
            overlap = max(20, min(sizes) // 4)
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=sizes,
            chunk_overlap=overlap,
        )
        return _HierarchicalLeafChunker(parser)
    raise ValueError(f"Chunker sconosciuto: {chunker_type}")
