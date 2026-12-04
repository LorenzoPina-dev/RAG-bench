import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import qdrant_client
from llama_index.core import (
    Document,
    PromptTemplate,
    QueryBundle,
    Settings,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
)
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform
from llama_index.core.node_parser import (
    SentenceSplitter,
    SentenceWindowNodeParser,
    SemanticSplitterNodeParser,
    TokenTextSplitter,
)
from llama_index.core.postprocessor import LLMRerank, SentenceTransformerRerank
from llama_index.core.prompts.default_prompts import DEFAULT_TEXT_QA_PROMPT
from llama_index.core.query_engine import RetrieverQueryEngine, SubQuestionQueryEngine
from llama_index.core.question_gen import LLMQuestionGenerator
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.vector_stores.types import VectorStoreQueryMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.qdrant import QdrantVectorStore

from config import (
    DATASET_DEFAULTS,
    EMBED_MODEL,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_THINKING,
    LLM_TIMEOUT,
    QDRANT_HOST,
    QDRANT_PORT,
)

Settings.llm = Ollama(
    model=LLM_MODEL,
    base_url=LLM_BASE_URL,
    temperature=LLM_TEMPERATURE,
    request_timeout=LLM_TIMEOUT,
    thinking=LLM_THINKING,
)
Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

FEW_SHOT_PROMPT = PromptTemplate(
    "Sei un assistente che risponde usando esclusivamente il contesto fornito.\n\n"
    "Esempio 1\n"
    "Contesto: La fotosintesi clorofilliana avviene nei cloroplasti e converte "
    "la luce solare in energia chimica.\n"
    "Domanda: Dove avviene la fotosintesi?\n"
    "Risposta: Avviene nei cloroplasti.\n\n"
    "Esempio 2\n"
    "Contesto: Il trattato di Roma fu firmato nel 1957 e istituì la CEE.\n"
    "Domanda: Quando fu firmato il trattato di Roma?\n"
    "Risposta: Nel 1957.\n\n"
    "Contesto:\n{context_str}\n\n"
    "Domanda: {query_str}\n"
    "Risposta:"
)

STRUCTURED_PROMPT = PromptTemplate(
    "Usa solo le informazioni nel contesto per rispondere.\n"
    "Restituisci la risposta nel seguente formato:\n"
    "RISPOSTA: <risposta concisa>\n"
    "EVIDENZE: <citazioni o estratti dal contesto>\n"
    "LIMITI: <cosa non è possibile dedurre dal contesto, oppure 'nessuno'>\n\n"
    "Contesto:\n{context_str}\n\n"
    "Domanda: {query_str}\n"
)

REWRITE_PROMPT = (
    "Riscrivi la seguente domanda in modo più chiaro, esplicito e autonomo, "
    "senza aggiungere informazioni nuove e senza rispondere. "
    "Restituisci solo la domanda riscritta.\n\n"
    "Domanda: {query_str}\n"
    "Domanda riscritta:"
)

EXPANSION_PROMPT = (
    "Espandi la seguente domanda aggiungendo sinonimi, termini tecnici e "
    "concetti correlati utili a una ricerca documentale. "
    "Non rispondere alla domanda. Restituisci una sola frase di ricerca.\n\n"
    "Domanda: {query_str}\n"
    "Query espansa:"
)

_FRASE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_frasi(text: str) -> List[str]:
    return [frase.strip() for frase in _FRASE_RE.split(text) if frase.strip()]


@dataclass
class IndiceRAG:
    index: VectorStoreIndex
    nodes: List[Any]
    collection_name: str
    client: qdrant_client.QdrantClient
    vector_store: QdrantVectorStore
    chunker_type: str = "recursive"
    chunker_kwargs: Dict[str, Any] | None = None

    def chiudi(self) -> None:
        try:
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)
        except Exception:
            pass


class _PromptMixinCompat:
    def _get_prompts(self) -> Dict[str, Any]:
        return {}

    def _update_prompts(self, prompts: Dict[str, Any]) -> None:
        return None


class LLMQueryRewrite(_PromptMixinCompat, BaseQueryTransform):
    def __init__(self, llm, prompt: str = REWRITE_PROMPT):
        super().__init__()
        self._llm = llm
        self._prompt = prompt

    def _run(self, query_bundle: QueryBundle, metadata: Dict) -> QueryBundle:
        prompt = self._prompt.format(query_str=query_bundle.query_str)
        rewritten = self._llm.complete(prompt).text.strip()
        rewritten = rewritten or query_bundle.query_str
        return QueryBundle(
            query_str=rewritten, custom_embedding_strs=[rewritten]
        )


class LLMQueryExpansion(_PromptMixinCompat, BaseQueryTransform):
    def __init__(self, llm, prompt: str = EXPANSION_PROMPT):
        super().__init__()
        self._llm = llm
        self._prompt = prompt

    def _run(self, query_bundle: QueryBundle, metadata: Dict) -> QueryBundle:
        prompt = self._prompt.format(query_str=query_bundle.query_str)
        expanded = self._llm.complete(prompt).text.strip()
        expanded = expanded or query_bundle.query_str
        return QueryBundle(
            query_str=expanded, custom_embedding_strs=[expanded]
        )


def _nuovo_collection_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def crea_vector_store(
    collection_name: Optional[str] = None,
    prefix: str = "ragbench",
) -> tuple[QdrantVectorStore, str, qdrant_client.QdrantClient]:
    client = qdrant_client.QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    name = collection_name or _nuovo_collection_name(prefix)
    if client.collection_exists(name):
        client.delete_collection(name)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=name,
        enable_hybrid=True,
        fastembed_sparse_model="Qdrant/bm25",
    )
    return vector_store, name, client


def _crea_splitter(chunker_type: str, **kwargs):
    chunk_size = kwargs.get("chunk_size", DATASET_DEFAULTS["chunk_size"])
    chunk_overlap = kwargs.get("chunk_overlap", DATASET_DEFAULTS["chunk_overlap"])
    if chunker_type == "fixed":
        return TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if chunker_type == "recursive":
        return SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if chunker_type == "sentence":
        return SentenceWindowNodeParser.from_defaults(
            window_size=kwargs.get("sentence_window", 1),
            sentence_splitter=_split_frasi,
        )
    if chunker_type == "semantic":
        return SemanticSplitterNodeParser(
            buffer_size=kwargs.get(
                "semantic_buffer_size", DATASET_DEFAULTS["semantic_buffer_size"]
            ),
            breakpoint_percentile_threshold=kwargs.get(
                "semantic_threshold", DATASET_DEFAULTS["semantic_threshold"]
            ),
            embed_model=Settings.embed_model,
            sentence_splitter=_split_frasi,
        )
    raise ValueError(f"Chunker sconosciuto: {chunker_type}")


def costruisci_indice(
    documents: List[Document],
    chunker_type: str = "recursive",
    collection_prefix: str = "ragbench",
    **chunker_kwargs,
) -> IndiceRAG:
    from data import assegna_chunk_ids

    splitter = _crea_splitter(chunker_type, **chunker_kwargs)
    nodes = splitter.get_nodes_from_documents(documents)
    if not nodes:
        raise ValueError("Nessun nodo prodotto dal chunker selezionato.")
    nodes = assegna_chunk_ids(list(nodes))
    vector_store, name, client = crea_vector_store(prefix=collection_prefix)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        show_progress=False,
    )
    return IndiceRAG(
        index=index,
        nodes=nodes,
        collection_name=name,
        client=client,
        vector_store=vector_store,
        chunker_type=chunker_type,
        chunker_kwargs=dict(chunker_kwargs),
    )


def costruisci_retriever(
    indice: IndiceRAG,
    strategy: str = "dense",
    top_k: int = 5,
    sparse_top_k: Optional[int] = None,
    filters=None,
):
    if strategy == "dense":
        return VectorIndexRetriever(
            index=indice.index,
            similarity_top_k=top_k,
            vector_store_query_mode=VectorStoreQueryMode.DEFAULT,
            filters=filters,
        )
    if strategy == "sparse":
        return BM25Retriever.from_defaults(
            nodes=indice.nodes,
            similarity_top_k=top_k,
            filters=filters,
        )
    if strategy == "hybrid":
        return VectorIndexRetriever(
            index=indice.index,
            similarity_top_k=top_k,
            vector_store_query_mode=VectorStoreQueryMode.HYBRID,
            sparse_top_k=sparse_top_k or top_k,
            filters=filters,
        )
    raise ValueError(f"Retriever sconosciuto: {strategy}")


def costruisci_postprocessors(
    reranker: Optional[str],
    top_n: int = 3,
) -> List[Any]:
    if reranker in (None, "none", "baseline"):
        return []
    if reranker == "cross_encoder":
        return [
            SentenceTransformerRerank(
                model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                top_n=top_n,
                device="cpu",
            )
        ]
    if reranker == "llm":
        return [LLMRerank(llm=Settings.llm, top_n=top_n)]
    raise ValueError(f"Reranker sconosciuto: {reranker}")


def costruisci_query_transform(nome: Optional[str]):
    if nome in (None, "none", "baseline"):
        return None
    if nome == "hyde":
        return HyDEQueryTransform(llm=Settings.llm, include_original=True)
    if nome == "rewriting":
        return LLMQueryRewrite(Settings.llm)
    if nome == "expansion":
        return LLMQueryExpansion(Settings.llm)
    raise ValueError(f"Query transform sconosciuto: {nome}")


def costruisci_prompt(prompting: str) -> PromptTemplate:
    if prompting == "zero_shot":
        return DEFAULT_TEXT_QA_PROMPT
    if prompting == "few_shot":
        return FEW_SHOT_PROMPT
    if prompting == "structured":
        return STRUCTURED_PROMPT
    if prompting == "decomposition":
        return DEFAULT_TEXT_QA_PROMPT
    raise ValueError(f"Prompting sconosciuto: {prompting}")


def costruisci_subquestion_engine(
    indice: IndiceRAG,
    retrieval: str,
    top_k: int,
    sparse_top_k: Optional[int],
    postprocessors: List[Any],
    question_id: Optional[int] = None,
) -> SubQuestionQueryEngine:
    filters = None
    if question_id is not None:
        from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters

        filters = MetadataFilters(
            filters=[ExactMatchFilter(key="question_id", value=question_id)]
        )
    if retrieval == "sparse" and question_id is not None:
        nodi_domanda = [
            n
            for n in indice.nodes
            if int(n.metadata.get("question_id", -1)) == question_id
        ]
        retriever = BM25Retriever.from_defaults(
            nodes=nodi_domanda,
            similarity_top_k=top_k,
        )
    else:
        retriever = costruisci_retriever(
            indice,
            strategy=retrieval,
            top_k=top_k,
            sparse_top_k=sparse_top_k,
            filters=filters,
        )
    base_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=postprocessors,
        llm=Settings.llm,
        response_mode=ResponseMode.COMPACT,
    )
    tool = QueryEngineTool(
        query_engine=base_engine,
        metadata=ToolMetadata(
            name="ragbench_docs",
            description="Corpus di documenti relativo alla domanda.",
        ),
    )
    synthesizer = get_response_synthesizer(
        llm=Settings.llm,
        response_mode=ResponseMode.COMPACT,
    )
    question_gen = LLMQuestionGenerator.from_defaults(llm=Settings.llm)
    return SubQuestionQueryEngine.from_defaults(
        query_engine_tools=[tool],
        llm=Settings.llm,
        question_gen=question_gen,
        response_synthesizer=synthesizer,
        use_async=False,
    )
