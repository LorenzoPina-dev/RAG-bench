import time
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
from llama_index.core.schema import TextNode
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.indices.query.query_transform.base import BaseQueryTransform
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

from chunking import crea_splitter
from config import (
    EMBED_MODEL,
    LLM_BASE_URL,
    LLM_CONTEXT_WINDOW,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_THINKING,
    LLM_TIMEOUT,
    QDRANT_HOST,
    QDRANT_LOCATION,
    QDRANT_PATH,
    QDRANT_PORT,
)

_LLM_CACHE: Any = None
_EMBED_CACHE: Any = None
_QDRANT_CLIENTS: Dict[tuple, qdrant_client.QdrantClient] = {}


def get_llm():
    """Crea l'LLM solo quando serve (import leggero, test senza modelli)."""
    global _LLM_CACHE
    if _LLM_CACHE is None:
        _LLM_CACHE = Ollama(
            model=LLM_MODEL,
            base_url=LLM_BASE_URL,
            temperature=LLM_TEMPERATURE,
            context_window=LLM_CONTEXT_WINDOW,
            request_timeout=LLM_TIMEOUT,
            thinking=LLM_THINKING,
        )
    return _LLM_CACHE


def get_embed_model():
    """Crea il modello di embedding solo quando serve."""
    global _EMBED_CACHE
    if _EMBED_CACHE is None:
        _EMBED_CACHE = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    return _EMBED_CACHE

FEW_SHOT_PROMPT = PromptTemplate(
    "You are an assistant that answers using only the provided context.\n\n"
    "Example 1\n"
    "Context: Photosynthesis takes place in chloroplasts and converts light "
    "energy into chemical energy.\n"
    "Question: Where does photosynthesis take place?\n"
    "Answer: In chloroplasts.\n\n"
    "Example 2\n"
    "Context: The Treaty of Rome was signed in 1957 and established the EEC.\n"
    "Question: When was the Treaty of Rome signed?\n"
    "Answer: In 1957.\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}\n"
    "Answer:"
)

STRUCTURED_PROMPT = PromptTemplate(
    "Use only the information in the context to answer.\n"
    "Return the answer in the following format:\n"
    "ANSWER: <concise answer>\n"
    "EVIDENCE: <quotes or excerpts from the context>\n"
    "LIMITATIONS: <what cannot be inferred from the context, or 'none'>\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}\n"
)

CONTEXT_FORMATTING_PROMPT = PromptTemplate(
    "Answer the question using only the numbered context passages below. "
    "Cite the passage numbers you used.\n\n"
    "Context passages:\n{context_str}\n\n"
    "Question: {query_str}\n"
    "Answer:"
)

REWRITE_PROMPT = (
    "Rewrite the following question so that it is clearer, more explicit and "
    "self-contained, without adding new information and without answering it. "
    "Return only the rewritten question.\n\n"
    "Question: {query_str}\n"
    "Rewritten question:"
)

EXPANSION_PROMPT = (
    "Expand the following question with synonyms, technical terms and related "
    "concepts useful for document retrieval. Do not answer the question. "
    "Return a single search query.\n\n"
    "Question: {query_str}\n"
    "Expanded query:"
)

DECOMPOSITION_PROMPT = (
    "Decompose the following question into concise, self-contained "
    "sub-questions, one per line, without numbering and without answering. "
    "If the question is already atomic, return it unchanged.\n\n"
    "Question: {query_str}\n"
    "Sub-questions:"
)


@dataclass
class IndiceRAG:
    index: VectorStoreIndex
    nodes: List[Any]
    collection_name: str
    client: qdrant_client.QdrantClient
    vector_store: QdrantVectorStore
    chunker_type: str = "recursive"
    chunker_kwargs: Dict[str, Any] | None = None
    persist: bool = False
    alignment_engine: Any = None
    alignments: Dict[int, Any] | None = None

    def chiudi(self, force: bool = False) -> None:
        if self.persist and not force:
            return
        if self.client is None or not self.collection_name:
            return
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


class LLMQueryDecomposition(_PromptMixinCompat, BaseQueryTransform):
    """Genera sotto-domande e le unisce in una query di ricerca tracciabile."""

    def __init__(self, llm, prompt: str = DECOMPOSITION_PROMPT):
        super().__init__()
        self._llm = llm
        self._prompt = prompt
        self.last_subquestions: List[str] = []

    def _run(self, query_bundle: QueryBundle, metadata: Dict) -> QueryBundle:
        prompt = self._prompt.format(query_str=query_bundle.query_str)
        risposta = self._llm.complete(prompt).text.strip()
        sotto = [
            riga.strip(" -•\t")
            for riga in risposta.splitlines()
            if riga.strip(" -•\t")
        ]
        if not sotto:
            sotto = [query_bundle.query_str]
        self.last_subquestions = sotto
        return QueryBundle(
            query_str=query_bundle.query_str,
            custom_embedding_strs=sotto,
        )



def _nuovo_collection_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def qdrant_point_id(chunk_id: Any) -> str:
    """UUID deterministico per Qdrant a partire dal chunk_id testuale.

    Qdrant rifiuta ID arbitrari (es. ``q0_c0``): il punto usa un UUID stabile,
    mentre il ``chunk_id`` originale resta in ``metadata`` per metriche,
    ranking e report. Lo stesso chunk ottiene sempre lo stesso punto.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragbench:{chunk_id}"))


def _nuovo_client() -> qdrant_client.QdrantClient:
    chiave = (QDRANT_LOCATION, QDRANT_PATH, QDRANT_HOST, QDRANT_PORT)
    if chiave in _QDRANT_CLIENTS:
        return _QDRANT_CLIENTS[chiave]
    if QDRANT_LOCATION:
        kwargs: Dict[str, Any] = {"location": QDRANT_LOCATION}
        if QDRANT_PATH and QDRANT_LOCATION != ":memory:":
            kwargs["path"] = QDRANT_PATH
        client = qdrant_client.QdrantClient(**kwargs)
    elif QDRANT_PATH:
        client = qdrant_client.QdrantClient(path=QDRANT_PATH)
    else:
        client = qdrant_client.QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    _QDRANT_CLIENTS[chiave] = client
    return client


def crea_vector_store(
    collection_name: Optional[str] = None,
    prefix: str = "ragbench",
    ricrea: bool = True,
    client: Optional[qdrant_client.QdrantClient] = None,
) -> tuple[QdrantVectorStore, str, qdrant_client.QdrantClient]:
    client = client or _nuovo_client()
    name = collection_name or _nuovo_collection_name(prefix)
    if ricrea and client.collection_exists(name):
        client.delete_collection(name)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=name,
        enable_hybrid=True,
        fastembed_sparse_model="Qdrant/bm25",
    )
    return vector_store, name, client


def costruisci_nodi(
    documents: List[Document],
    chunker_type: str = "recursive",
    samples: Optional[List[Any]] = None,
    **chunker_kwargs,
) -> tuple[List[Any], Any, Dict[int, Any]]:
    """Chunking + provenance + embedding, senza creare la collezione.

    I documenti con lo stesso testo vengono chunkati una sola volta: CuAD
    riusa lo stesso contratto per più domande, quindi senza questo passaggio
    lo stesso contratto verrebbe spezzato (ed embeddato) una volta per
    domanda. I chunk e gli embedding vengono salvati in una cache persistente
    (``chunk_cache``), così le fasi successive e i rilanci non ricalcolano.

    Gli embedding sono salvati sui nodi: l'indice globale e gli indici
    temporanei per domanda non ricalcolano nulla.
    """
    from data import assegna_chunk_ids
    import chunk_cache

    Settings.embed_model = get_embed_model()
    embed_model = get_embed_model()
    splitter = crea_splitter(
        chunker_type,
        embed_model=embed_model if chunker_type == "semantic" else None,
        **chunker_kwargs,
    )

    # Raggruppa i documenti per testo. L'ordine dei gruppi è la prima
    # occorrenza, quindi i chunk di ogni domanda restano nell'ordine dei suoi
    # documenti.
    chunking_started = time.perf_counter()
    gruppi: Dict[str, Dict[str, Any]] = {}
    for document in documents:
        testo_documento = document.get_content()
        gruppo = gruppi.setdefault(
            testo_documento, {"document": document, "occorrenze": []}
        )
        gruppo["occorrenze"].append(dict(document.metadata or {}))

    nodi: List[Any] = []
    testi_per_documento: Dict[str, List[str]] = {}
    metadati_per_documento: Dict[str, List[Dict[str, Any]]] = {}
    embeddings_per_testo: Dict[str, Any] = {}
    documenti_da_salvare: List[str] = []
    for testo_documento, gruppo in gruppi.items():
        voce = chunk_cache.carica(
            testo_documento, chunker_type, chunker_kwargs, EMBED_MODEL
        )
        if voce is None:
            spezzati = splitter.get_nodes_from_documents([gruppo["document"]])
            testi = [nodo.get_content() for nodo in spezzati]
            metadati = [
                {
                    **dict(nodo.metadata or {}),
                    "_source_start_char_idx": getattr(nodo, "start_char_idx", None),
                    "_source_end_char_idx": getattr(nodo, "end_char_idx", None),
                }
                for nodo in spezzati
            ]
            documenti_da_salvare.append(testo_documento)
        else:
            testi = list(voce["texts"])
            metadati = [dict(m) for m in (voce.get("metadatas") or [{}] * len(testi))]
            if not voce.get("embeddings"):
                documenti_da_salvare.append(testo_documento)

        testi_per_documento[testo_documento] = testi
        metadati_per_documento[testo_documento] = metadati
        if voce and voce.get("embeddings"):
            for testo_chunk, embedding in zip(testi, voce["embeddings"]):
                embeddings_per_testo[testo_chunk] = embedding

        for occorrenza in gruppo["occorrenze"]:
            for testo_chunk, meta_base in zip(testi, metadati):
                # I campi di provenienza vengono sempre presi dall'occorrenza
                # corrente: il documento rappresentativo in cache può
                # appartenere a un'altra domanda.
                meta_pulito = {
                    chiave: valore
                    for chiave, valore in meta_base.items()
                    if chiave
                    not in {
                        "question_id",
                        "doc_idx",
                        "sample_id",
                        "corpus_id",
                        "num_source_docs",
                        "document_id",
                        "task_id",
                        "contract_id",
                        "question_template_id",
                    }
                }
                nodo = TextNode(
                    text=testo_chunk, metadata={**meta_pulito, **occorrenza}
                )
                nodi.append(nodo)

    if not nodi:
        raise ValueError("Nessun nodo prodotto dal chunker selezionato.")
    chunking_elapsed_s = time.perf_counter() - chunking_started
    nodi = assegna_chunk_ids(nodi)
    alignment_engine, alignments = _annota_provenienza(
        nodi, chunker_type, chunker_kwargs, samples
    )

    # Calcola gli embedding solo per i testi non ancora in cache.
    da_embedare = sorted(
        {nodo.get_content() for nodo in nodi} - set(embeddings_per_testo)
    )
    embedding_started = time.perf_counter()
    if da_embedare:
        from llama_index.core.indices.utils import embed_nodes

        temporanei = [TextNode(text=testo) for testo in da_embedare]
        calcolati = embed_nodes(temporanei, embed_model, show_progress=False)
        for nodo in temporanei:
            embeddings_per_testo[nodo.get_content()] = calcolati[nodo.node_id]
    embedding_compute_s = time.perf_counter() - embedding_started
    for nodo in nodi:
        nodo.embedding = embeddings_per_testo[nodo.get_content()]

    # Qdrant accetta solo interi o UUID come point ID: il chunk_id testuale
    # resta nei metadati (metriche/ranking), l'ID interno è un UUID stabile.
    for nodo in nodi:
        chunk_id = nodo.metadata.get("chunk_id")
        if chunk_id:
            nodo.id_ = qdrant_point_id(chunk_id)
        # I metadati servono a filtri/metriche e restano nel payload, ma non
        # devono entrare nell'embedding né nel contesto dell'LLM (altrimenti
        # chunker, parametri e id falsano il confronto e consumano token).
        chiavi = list(nodo.metadata.keys())
        nodo.excluded_embed_metadata_keys = chiavi
        nodo.excluded_llm_metadata_keys = list(chiavi)

    if alignment_engine is not None:
        vectors = [
            list(nodo.embedding)
            for nodo in nodi
            if getattr(nodo, "embedding", None) is not None
        ]
        dims = sorted({len(vector) for vector in vectors if vector})
        unique_text_count = len({nodo.get_content() for nodo in nodi})
        alignment_engine.embedding_build_metrics = {
            "embedding_model": EMBED_MODEL,
            "chunking_elapsed_s": chunking_elapsed_s,
            "n_unique_source_documents_chunked": len(testi_per_documento),
            "n_unique_chunks_by_source_document": sum(
                len(texts) for texts in testi_per_documento.values()
            ),
            "chunking_throughput_unique_chunks_s": (
                sum(len(texts) for texts in testi_per_documento.values()) / chunking_elapsed_s
                if chunking_elapsed_s > 0 else None
            ),
            "embedding_dimension": dims[0] if len(dims) == 1 else None,
            "n_vectors": len(vectors),
            "n_unique_texts": unique_text_count,
            "n_vectors_computed": len(da_embedare),
            "n_vectors_reused_from_cache": max(0, unique_text_count - len(da_embedare)),
            "embedding_compute_s": embedding_compute_s,
            "average_embedding_latency_s": (
                embedding_compute_s / len(da_embedare) if da_embedare else None
            ),
            "embedding_throughput_vectors_s": (
                len(da_embedare) / embedding_compute_s if embedding_compute_s > 0 else None
            ),
            "embedding_cache_hit_rate": (
                max(0, unique_text_count - len(da_embedare)) / unique_text_count
                if unique_text_count else None
            ),
            "embedding_peak_memory_mb": None,
            "embedding_truncation_rate": None,
            "embedding_truncation_reason": "Model tokenizer/max input length not exposed consistently.",
        }

    for testo_documento in documenti_da_salvare:
        testi = testi_per_documento[testo_documento]
        if any(testo not in embeddings_per_testo for testo in testi):
            # Embedding mancante (voce parziale): non salvare uno stato incompleto.
            continue
        chunk_cache.salva(
            testo_documento,
            chunker_type,
            chunker_kwargs,
            EMBED_MODEL,
            testi,
            metadatas=metadati_per_documento[testo_documento],
            embeddings=[embeddings_per_testo[testo] for testo in testi],
        )
    return nodi, alignment_engine, alignments


def _dimensioni_storage_stimate(nodes: List[Any]) -> Dict[str, Any]:
    """Lower-bound payload estimate; excludes Qdrant/Python metadata overhead."""
    text_bytes = sum(
        len(str(node.get_content() or "").encode("utf-8"))
        for node in nodes
        if hasattr(node, "get_content")
    )
    vector_count = 0
    vector_bytes = 0
    dimensions = set()
    for node in nodes:
        embedding = getattr(node, "embedding", None)
        if embedding is None:
            continue
        try:
            dimension = len(embedding)
        except TypeError:
            continue
        vector_count += 1
        dimensions.add(dimension)
        # Qdrant persists float vectors as 32-bit values; this is a payload
        # lower-bound estimate, not the actual collection/database footprint.
        vector_bytes += dimension * 4
    return {
        "n_indexed_chunks": len(nodes),
        "n_indexed_vectors": vector_count,
        "estimated_embedding_vector_bytes_float32": vector_bytes,
        "estimated_chunk_text_bytes_utf8": text_bytes,
        "estimated_minimum_index_payload_bytes": vector_bytes + text_bytes,
        "estimated_embedding_dimensions": sorted(dimensions),
        "storage_estimate_scope": "vector_float32_plus_utf8_chunk_text_excludes_database_metadata_and_index_overhead",
    }


def costruisci_indice_da_nodi(
    nodes: List[Any],
    collection_prefix: str = "ragbench_q",
    alignment_engine: Any = None,
    alignments: Dict[int, Any] | None = None,
) -> IndiceRAG:
    """Crea una collezione Qdrant contenente solo i nodi passati.

    Usato dalla modalità ``per_question``: ogni domanda ha la propria
    collezione, cancellata subito dopo la query, quindi nessun punto di altre
    domande è visibile al retriever.
    """
    index_started = time.perf_counter()
    Settings.embed_model = get_embed_model()
    vector_store, name, client = crea_vector_store(
        prefix=collection_prefix, ricrea=True
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        list(nodes),
        storage_context=storage_context,
        show_progress=False,
    )
    index_elapsed = time.perf_counter() - index_started
    if alignment_engine is not None:
        observation = {
            **_dimensioni_storage_stimate(list(nodes)),
            "index_construction_s": index_elapsed,
            "index_cache_reused": False,
            "index_build_scope": "per_question_temporary_qdrant_collection",
        }
        observations = getattr(alignment_engine, "per_question_index_build_observations", [])
        observations.append(observation)
        alignment_engine.per_question_index_build_observations = observations
    return IndiceRAG(
        index=index,
        nodes=list(nodes),
        collection_name=name,
        client=client,
        vector_store=vector_store,
        chunker_type="per_question",
        chunker_kwargs={},
        persist=False,
        alignment_engine=alignment_engine,
        alignments=alignments,
    )


def costruisci_indice(
    documents: List[Document],
    chunker_type: str = "recursive",
    collection_prefix: str = "ragbench",
    samples: Optional[List[Any]] = None,
    use_cache: bool = True,
    dataset_id: Optional[str] = None,
    dataset_config: Optional[str] = None,
    split: Optional[str] = None,
    sample_ids: Optional[List[str]] = None,
    **chunker_kwargs,
) -> IndiceRAG:
    from cache import chiave_indice

    nodes, alignment_engine, alignments = costruisci_nodi(
        documents,
        chunker_type=chunker_type,
        samples=samples,
        **chunker_kwargs,
    )

    collection_name = None
    if use_cache:
        import config

        chiave = chiave_indice(
            documents=documents,
            chunker_type=chunker_type,
            chunker_params=chunker_kwargs,
            embed_model=config.EMBED_MODEL,
            dataset_id=dataset_id or config.RAGBENCH_DATASET_ID,
            dataset_config=dataset_config or config.RAGBENCH_CONFIG,
            split=split or config.RAGBENCH_SPLIT,
            sample_ids=sample_ids,
        )
        # v2: embedding senza metadati. Invalida le collezioni persistenti
        # create con la versione precedente (metadati inclusi nell'embedding).
        collection_name = f"{collection_prefix}_v2_{chiave}"

    client = _nuovo_client()
    riusa = bool(
        collection_name
        and client.collection_exists(collection_name)
        and _conta_punti(client, collection_name) == len(nodes)
    )
    index_started = time.perf_counter()
    vector_store, name, client = crea_vector_store(
        collection_name=collection_name,
        prefix=collection_prefix,
        ricrea=not riusa,
        client=client,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    if riusa:
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=get_embed_model(),
        )
    else:
        index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            show_progress=False,
        )
    index_elapsed = time.perf_counter() - index_started
    if alignment_engine is not None:
        build_metrics = getattr(alignment_engine, "embedding_build_metrics", {}) or {}
        build_metrics.update(_dimensioni_storage_stimate(nodes))
        build_metrics.update({
            "index_construction_s": index_elapsed,
            "index_cache_reused": bool(riusa),
            "index_build_scope": "shared_collection",
            "index_points_written": 0 if riusa else len(nodes),
            "index_build_throughput_vectors_s": (
                len(nodes) / index_elapsed if not riusa and index_elapsed > 0 else None
            ),
        })
        alignment_engine.embedding_build_metrics = build_metrics
    return IndiceRAG(
        index=index,
        nodes=nodes,
        collection_name=name,
        client=client,
        vector_store=vector_store,
        chunker_type=chunker_type,
        chunker_kwargs=dict(chunker_kwargs),
        persist=bool(use_cache and collection_name),
        alignment_engine=alignment_engine,
        alignments=alignments,
    )


def _conta_punti(client: qdrant_client.QdrantClient, collection_name: str) -> int:
    try:
        info = client.get_collection(collection_name)
        return int(getattr(info, "points_count", 0) or 0)
    except Exception:
        return -1



def _annota_provenienza(
    nodes: List[Any],
    chunker_type: str,
    chunker_kwargs: Dict[str, Any],
    samples: Optional[List[Any]],
) -> tuple[Any, Dict[int, Any]]:
    """Aggiunge ai nodi chunker, parametri e sentence_ids tramite l'engine."""
    from ground_truth import GroundTruthAlignmentEngine

    for node in nodes:
        node.metadata["chunker"] = chunker_type
        node.metadata["chunker_params"] = dict(chunker_kwargs)
        node.metadata.setdefault(
            "document_id",
            f"q{node.metadata.get('question_id', -1)}_d{node.metadata.get('doc_idx', 0)}",
        )
    if not samples:
        return None, {}
    engine = GroundTruthAlignmentEngine(samples)
    by_question: Dict[int, List[Any]] = {}
    for node in nodes:
        by_question.setdefault(int(node.metadata.get("question_id", -1)), []).append(node)
    alignments: Dict[int, Any] = {}
    for question_idx, nodi in by_question.items():
        try:
            risultato = engine.align_index(question_idx, nodi)
        except IndexError:
            continue
        alignments[question_idx] = risultato
        per_chunk = {c.chunk_id: c for c in risultato.chunks}
        sample = samples[question_idx] if 0 <= question_idx < len(samples) else None
        source_documents = (
            getattr(sample, "documents", None)
            if sample is not None
            else None
        ) or []
        for node in nodi:
            chunk = per_chunk.get(str(node.metadata.get("chunk_id")))
            if chunk is None:
                continue
            node.metadata["sentence_ids"] = list(chunk.sentence_ids)
            node.metadata["source_sentence_ids"] = list(chunk.sentence_matches.keys())
            stable_source_id = (
                node.metadata.get("contract_id")
                or node.metadata.get("task_id")
                or chunk.document_id
            )
            node.metadata["document_id"] = (
                f"{stable_source_id}_d{int(node.metadata.get('doc_idx', 0) or 0)}"
            )
            node.metadata["chunker_type"] = chunker_type
            node.metadata["chunk_size"] = chunker_kwargs.get("chunk_size")
            node.metadata["chunk_overlap"] = chunker_kwargs.get("chunk_overlap")
            doc_idx = int(node.metadata.get("doc_idx", 0) or 0)
            source_text = (
                str(source_documents[doc_idx])
                if 0 <= doc_idx < len(source_documents)
                else ""
            )
            chunk_text = node.get_content()

            # Prefer exact offsets from the splitter. Otherwise accept only a
            # unique exact substring; never guess among repeated source spans.
            start_offset = (
                getattr(node, "start_char_idx", None)
                if getattr(node, "start_char_idx", None) is not None
                else node.metadata.get("_source_start_char_idx")
            )
            end_offset = (
                getattr(node, "end_char_idx", None)
                if getattr(node, "end_char_idx", None) is not None
                else node.metadata.get("_source_end_char_idx")
            )
            exact = False
            if start_offset is not None and end_offset is not None:
                try:
                    start_offset, end_offset = int(start_offset), int(end_offset)
                    exact = (
                        0 <= start_offset < end_offset <= len(source_text)
                        and source_text[start_offset:end_offset] == chunk_text
                    )
                except (TypeError, ValueError):
                    exact = False

            if not exact and source_text and chunk_text:
                occurrences = []
                position = source_text.find(chunk_text)
                while position >= 0:
                    occurrences.append(position)
                    position = source_text.find(chunk_text, position + 1)
                if len(occurrences) == 1:
                    start_offset = occurrences[0]
                    end_offset = start_offset + len(chunk_text)
                    exact = True
                elif len(occurrences) > 1:
                    node.metadata["offset_alignment"] = "ambiguous_repeated_substring"
            if exact:
                node.metadata["start_offset"] = start_offset
                node.metadata["end_offset"] = end_offset
                node.metadata["offset_alignment"] = "exact_source_slice"
            else:
                node.metadata["start_offset"] = None
                node.metadata["end_offset"] = None
                node.metadata.setdefault(
                    "offset_alignment", "not_exact_or_not_unique_source_substring"
                )
    return engine, alignments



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
        return VectorIndexRetriever(
            index=indice.index,
            similarity_top_k=top_k,
            vector_store_query_mode=VectorStoreQueryMode.SPARSE,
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
    device: str = "cpu",
) -> List[Any]:
    if reranker in (None, "none", "baseline"):
        return []
    if reranker == "cross_encoder":
        return [
            SentenceTransformerRerank(
                model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                top_n=top_n,
                device=device,
            )
        ]
    if reranker == "flashrank":
        try:
            from llama_index.postprocessor.flashrank import FlashRankRerank
        except Exception as exc:  # pragma: no cover - dipende dall'extra
            raise ImportError(
                "FlashRank richiede 'llama-index-postprocessor-flashrank-rerank'. "
                "Installalo con: uv add llama-index-postprocessor-flashrank-rerank"
            ) from exc
        return [FlashRankRerank(top_n=top_n)]
    if reranker == "llm":
        return [LLMRerank(llm=get_llm(), top_n=top_n)]
    raise ValueError(f"Reranker sconosciuto: {reranker}")



def costruisci_query_transform(nome: Optional[str]):
    if nome in (None, "none", "baseline"):
        return None
    if nome == "hyde":
        return HyDEQueryTransform(llm=get_llm(), include_original=True)
    if nome == "rewriting":
        return LLMQueryRewrite(get_llm())
    if nome == "expansion":
        return LLMQueryExpansion(get_llm())
    if nome in ("decomposition", "subquestion", "sub_question"):
        return LLMQueryDecomposition(get_llm())
    raise ValueError(f"Query transform sconosciuto: {nome}")


def costruisci_prompt(prompting: str) -> PromptTemplate:
    if prompting == "zero_shot":
        return DEFAULT_TEXT_QA_PROMPT
    if prompting == "few_shot":
        return FEW_SHOT_PROMPT
    if prompting == "structured":
        return STRUCTURED_PROMPT
    if prompting == "context_formatting":
        return CONTEXT_FORMATTING_PROMPT
    raise ValueError(
        f"Prompting sconosciuto: {prompting}. La decomposizione è query "
        "processing, non prompting."
    )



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
        llm=get_llm(),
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
        llm=get_llm(),
        response_mode=ResponseMode.COMPACT,
    )
    question_gen = LLMQuestionGenerator.from_defaults(llm=get_llm())
    return SubQuestionQueryEngine.from_defaults(
        query_engine_tools=[tool],
        llm=get_llm(),
        question_gen=question_gen,
        response_synthesizer=synthesizer,
        use_async=False,
    )
