import hashlib
import json
import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import qdrant_client
from qdrant_client.http.models import Distance, VectorParams
from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore

from ragbench.chunking import crea_splitter
from ragbench.integrations.llamaindex.models import get_embed_model
from ragbench.config import (
    EMBED_MODEL,
    QDRANT_HOST,
    QDRANT_LOCATION,
    QDRANT_PATH,
    QDRANT_PORT,
)

_QDRANT_CLIENTS: Dict[tuple, qdrant_client.QdrantClient] = {}
_QUESTION_INDEX_COLLECTIONS: set[str] = set()
_QUESTION_INDEX_RUN_TOKEN = uuid.uuid4().hex[:10]
_LOGGER = logging.getLogger(__name__)


def begin_question_index_cache_scope() -> str:
    """Start a fresh namespace so a later run cannot reuse stale/partial indexes."""
    global _QUESTION_INDEX_RUN_TOKEN
    # Retry cleanup from a previous run before changing namespace. Failed
    # deletions remain tracked and are logged by clear_question_index_cache.
    if _QUESTION_INDEX_COLLECTIONS:
        clear_question_index_cache()
    _QUESTION_INDEX_RUN_TOKEN = uuid.uuid4().hex[:10]
    return _QUESTION_INDEX_RUN_TOKEN


def clear_question_index_cache() -> None:
    """Delete temporary task-scoped collections, retaining names whose deletion failed."""
    if not _QUESTION_INDEX_COLLECTIONS:
        return
    try:
        client = _nuovo_client()
    except Exception as exc:
        _LOGGER.warning("Cannot connect to Qdrant during temporary-index cleanup: %s", exc)
        return
    for collection_name in tuple(_QUESTION_INDEX_COLLECTIONS):
        try:
            if client.collection_exists(collection_name):
                client.delete_collection(collection_name)
            _QUESTION_INDEX_COLLECTIONS.discard(collection_name)
        except Exception as exc:
            # Do not hide the benchmark's original failure, but retain the name
            # so the next task/run can retry cleanup instead of forgetting it.
            _LOGGER.warning(
                "Could not delete temporary Qdrant collection %s: %s",
                collection_name,
                exc,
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


def _nuovo_collection_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _vector_size(nodes: List[Any]) -> Optional[int]:
    for node in nodes:
        embedding = getattr(node, "embedding", None)
        if embedding:
            return len(embedding)
    return None


def _chunking_document_metadata(
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Return dataset-provided segmentation metadata that changes chunking."""
    provided = (metadata or {}).get("source_sentences")
    if isinstance(provided, (list, tuple)):
        sentences = [str(item).strip() for item in provided if str(item).strip()]
        if sentences:
            return {"source_sentences": sentences}
    return None


def _declared_embedding_dimension(embed_model: Any) -> Optional[int]:
    dimension = getattr(embed_model, "embed_dim", None)
    if isinstance(dimension, int) and not isinstance(dimension, bool) and dimension > 0:
        return dimension
    inner = getattr(embed_model, "_model", None)
    getter = getattr(inner, "get_sentence_embedding_dimension", None)
    if callable(getter):
        try:
            dimension = getter()
        except Exception:
            return None
        if (
            isinstance(dimension, int)
            and not isinstance(dimension, bool)
            and dimension > 0
        ):
            return dimension
    return None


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
    similarity: str = "cosine",
    vector_size: Optional[int] = None,
) -> tuple[QdrantVectorStore, str, qdrant_client.QdrantClient]:
    if similarity not in {"cosine", "dot_product"}:
        raise ValueError("similarity must be 'cosine' or 'dot_product'.")
    client = client or _nuovo_client()
    name = collection_name or _nuovo_collection_name(prefix)
    if ricrea and client.collection_exists(name):
        client.delete_collection(name)
    dense_config = None
    if similarity == "dot_product":
        if not vector_size or vector_size < 1:
            raise ValueError("dot_product requires a positive vector_size.")
        dense_config = VectorParams(size=vector_size, distance=Distance.DOT)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=name,
        dense_config=dense_config,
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
    from ragbench.datasets import assegna_chunk_ids
    import ragbench.storage.chunk_cache as chunk_cache
    from ragbench.storage.chunk_cache import validate_embedding

    Settings.embed_model = get_embed_model()
    embed_model = get_embed_model()
    splitter = crea_splitter(
        chunker_type,
        embed_model=embed_model if chunker_type == "semantic" else None,
        **chunker_kwargs,
    )

    # Raggruppa i documenti per testo e metadati di segmentazione rilevanti.
    # L'ordine dei gruppi e' la prima occorrenza, quindi i chunk di ogni
    # domanda restano nell'ordine dei suoi documenti.
    chunking_started = time.perf_counter()
    gruppi: Dict[tuple[str, Optional[str]], Dict[str, Any]] = {}
    for document in documents:
        testo_documento = document.get_content()
        occorrenza = dict(document.metadata or {})
        document_metadata = _chunking_document_metadata(occorrenza)
        signature = (
            None
            if document_metadata is None
            else json.dumps(document_metadata, sort_keys=True, ensure_ascii=False)
        )
        gruppo_key = (testo_documento, signature)
        gruppo = gruppi.setdefault(
            gruppo_key,
            {
                "text": testo_documento,
                "document": document,
                "document_metadata": document_metadata,
                "occorrenze": [],
            },
        )
        gruppo["occorrenze"].append(occorrenza)

    nodi: List[Any] = []
    testi_per_documento: Dict[tuple[str, Optional[str]], List[str]] = {}
    metadati_per_documento: Dict[tuple[str, Optional[str]], List[Dict[str, Any]]] = {}
    embeddings_per_testo: Dict[str, List[float]] = {}
    document_cache_texts: set[str] = set()
    shared_hit_texts: set[str] = set()
    gruppi_da_salvare: set[tuple[str, Optional[str]]] = set()
    for gruppo_key, gruppo in gruppi.items():
        testo_documento = gruppo["text"]
        document_metadata = gruppo["document_metadata"]
        if document_metadata is None:
            voce = chunk_cache.carica(
                testo_documento, chunker_type, chunker_kwargs, EMBED_MODEL
            )
        else:
            voce = chunk_cache.carica(
                testo_documento,
                chunker_type,
                chunker_kwargs,
                EMBED_MODEL,
                document_metadata=document_metadata,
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
            gruppi_da_salvare.add(gruppo_key)
        else:
            testi = list(voce["texts"])
            metadati = [dict(m) for m in (voce.get("metadatas") or [{}] * len(testi))]
            embeddings_voce = voce.get("embeddings")
            if embeddings_voce:
                for testo_chunk, embedding in zip(testi, embeddings_voce):
                    vector = validate_embedding(embedding)
                    if vector is not None:
                        embeddings_per_testo[testo_chunk] = vector
                        document_cache_texts.add(testo_chunk)
            else:
                gruppi_da_salvare.add(gruppo_key)

        testi_per_documento[gruppo_key] = testi
        metadati_per_documento[gruppo_key] = metadati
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

    # Reuse exact text/model vectors created by other chunking strategies.
    # Embeddings encode only chunk text, never question IDs or metadata.
    unique_chunk_texts = {nodo.get_content() for nodo in nodi}
    for testo_chunk in unique_chunk_texts - set(embeddings_per_testo):
        cached_embedding = chunk_cache.carica_embedding(testo_chunk, EMBED_MODEL)
        vector = (
            validate_embedding(cached_embedding)
            if cached_embedding is not None
            else None
        )
        if vector is not None:
            embeddings_per_testo[testo_chunk] = vector
            shared_hit_texts.add(testo_chunk)

    expected_dimension = _declared_embedding_dimension(embed_model)
    if expected_dimension is not None:
        for testo_chunk in list(embeddings_per_testo):
            if len(embeddings_per_testo[testo_chunk]) != expected_dimension:
                del embeddings_per_testo[testo_chunk]
                document_cache_texts.discard(testo_chunk)
                shared_hit_texts.discard(testo_chunk)
    elif len({len(vector) for vector in embeddings_per_testo.values()}) > 1:
        # Mixed dimensions cannot all come from the configured model. Recompute
        # rather than poisoning the index with incompatible vectors.
        embeddings_per_testo.clear()
        document_cache_texts.clear()
        shared_hit_texts.clear()

    # Embed only genuinely unseen/invalid unique texts, in bounded batches.
    embedding_compute_s = 0.0
    testi_calcolati: set[str] = set()
    from llama_index.core.indices.utils import embed_nodes

    def _embed_batch(testi_da_embedare: List[str]) -> Optional[int]:
        nonlocal embedding_compute_s
        if not testi_da_embedare:
            return None
        started = time.perf_counter()
        temporanei = [TextNode(text=testo) for testo in testi_da_embedare]
        calcolati = embed_nodes(temporanei, embed_model, show_progress=False)
        embedding_compute_s += time.perf_counter() - started
        dimensioni: set[int] = set()
        for nodo in temporanei:
            vector = validate_embedding(calcolati.get(nodo.node_id))
            if vector is None:
                raise ValueError(
                    "Embedding model returned an empty, non-finite or non-numeric vector."
                )
            embeddings_per_testo[nodo.get_content()] = vector
            dimensioni.add(len(vector))
            testi_calcolati.add(nodo.get_content())
        if len(dimensioni) != 1:
            raise ValueError("Embedding model returned inconsistent vector dimensions.")
        return next(iter(dimensioni))

    da_embedare = sorted(unique_chunk_texts - set(embeddings_per_testo))
    computed_dimension = _embed_batch(da_embedare)
    if computed_dimension is not None:
        stale = sorted(
            testo_chunk
            for testo_chunk, vector in list(embeddings_per_testo.items())
            if len(vector) != computed_dimension
        )
        if stale:
            for testo_chunk in stale:
                embeddings_per_testo.pop(testo_chunk, None)
                document_cache_texts.discard(testo_chunk)
                shared_hit_texts.discard(testo_chunk)
            _embed_batch(stale)
    used_document_cache_hits = len(document_cache_texts - testi_calcolati)
    for testo_chunk, embedding in embeddings_per_testo.items():
        chunk_cache.salva_embedding(testo_chunk, EMBED_MODEL, embedding)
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
        unique_text_count = len(unique_chunk_texts)
        computed_count = len(testi_calcolati)
        shared_hits = len(shared_hit_texts - testi_calcolati)
        reused_count = max(0, unique_text_count - computed_count)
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
            "n_vectors_computed": computed_count,
            "n_vectors_reused_from_cache": reused_count,
            "n_vectors_reused_from_shared_embedding_cache": shared_hits,
            "n_vectors_reused_from_document_chunk_cache": used_document_cache_hits,
            "embedding_compute_s": embedding_compute_s,
            "average_embedding_latency_s": (
                embedding_compute_s / computed_count if computed_count else None
            ),
            "embedding_throughput_vectors_s": (
                computed_count / embedding_compute_s if embedding_compute_s > 0 else None
            ),
            "embedding_cache_hit_rate": (
                reused_count / unique_text_count
                if unique_text_count else None
            ),
            "embedding_peak_memory_mb": None,
            "embedding_truncation_rate": None,
            "embedding_truncation_reason": "Model tokenizer/max input length not exposed consistently.",
        }

    gruppi_da_salvare.update(
        gruppo_key
        for gruppo_key, testi in testi_per_documento.items()
        if any(testo in testi_calcolati for testo in testi)
    )
    for gruppo_key in gruppi_da_salvare:
        testi = testi_per_documento[gruppo_key]
        if any(testo not in embeddings_per_testo for testo in testi):
            # Embedding mancante (voce parziale): non salvare uno stato incompleto.
            continue
        gruppo = gruppi[gruppo_key]
        document_metadata = gruppo["document_metadata"]
        salva_kwargs = {"metadatas": metadati_per_documento[gruppo_key],
                        "embeddings": [embeddings_per_testo[testo] for testo in testi]}
        if document_metadata is None:
            chunk_cache.salva(
                gruppo["text"],
                chunker_type,
                chunker_kwargs,
                EMBED_MODEL,
                testi,
                **salva_kwargs,
            )
        else:
            chunk_cache.salva(
                gruppo["text"],
                chunker_type,
                chunker_kwargs,
                EMBED_MODEL,
                testi,
                document_metadata=document_metadata,
                **salva_kwargs,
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
    vector_similarity: str = "cosine",
    embedding_model: Any = None,
    cache_key: str | None = None,
) -> IndiceRAG:
    """Build an isolated question index, reusing an identical upstream index.

    The cache identity must include task ID, exact chunk content/IDs, persisted
    vectors/model revision and similarity. Thus different questions can never
    share a collection, while identical prerequisite branches for one question
    avoid deleting and re-indexing the same Qdrant points.
    """
    if vector_similarity not in {"cosine", "dot_product"}:
        raise ValueError("vector_similarity must be 'cosine' or 'dot_product'.")
    index_started = time.perf_counter()
    Settings.embed_model = embedding_model or get_embed_model()
    client = _nuovo_client()
    collection_name = (
        f"rbq_{_QUESTION_INDEX_RUN_TOKEN}_{hashlib.sha256(cache_key.encode('utf-8')).hexdigest()[:20]}"
        if cache_key else None
    )
    # Register the target before any Qdrant write. If RocksDB fails while
    # VectorStoreIndex is inserting points, the partial collection must still
    # be known to the run cleanup and must never be silently orphaned.
    if cache_key and collection_name:
        _QUESTION_INDEX_COLLECTIONS.add(collection_name)
    try:
        cache_reused = bool(
            collection_name and client.collection_exists(collection_name)
        )
        vector_store, name, client = crea_vector_store(
            collection_name=collection_name,
            prefix=collection_prefix,
            ricrea=not cache_reused,
            client=client,
            similarity=vector_similarity,
            vector_size=_vector_size(nodes) if vector_similarity == "dot_product" else None,
        )
        if cache_key:
            _QUESTION_INDEX_COLLECTIONS.add(name)
        if cache_reused:
            index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        else:
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex(
                list(nodes),
                storage_context=storage_context,
                show_progress=False,
            )
    except Exception as exc:
        if cache_key and collection_name:
            try:
                if client.collection_exists(collection_name):
                    client.delete_collection(collection_name)
                _QUESTION_INDEX_COLLECTIONS.discard(collection_name)
            except Exception as cleanup_exc:
                _LOGGER.warning(
                    "Failed to remove incomplete Qdrant collection %s after index-build error (%s): %s",
                    collection_name,
                    exc,
                    cleanup_exc,
                )
        raise
    index_elapsed = time.perf_counter() - index_started
    if alignment_engine is not None:
        observation = {
            **_dimensioni_storage_stimate(list(nodes)),
            "index_construction_s": index_elapsed,
            "index_cache_reused": cache_reused,
            "index_build_scope": "one_physical_collection_per_question_and_input_fingerprint",
        }
        observations = getattr(alignment_engine, "per_question_index_build_observations", [])
        observations.append(observation)
        alignment_engine.per_question_index_build_observations = observations
    result = IndiceRAG(
        index=index,
        nodes=list(nodes),
        collection_name=name,
        client=client,
        vector_store=vector_store,
        chunker_type="per_question",
        chunker_kwargs={},
        persist=bool(cache_key),
        alignment_engine=alignment_engine,
        alignments=alignments,
    )
    setattr(result, "_ragbench_question_cache", bool(cache_key))
    setattr(result, "_ragbench_question_cache_reused", cache_reused)
    return result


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
    vector_similarity: str = "cosine",
    **chunker_kwargs,
) -> IndiceRAG:
    from ragbench.storage.cache import chiave_indice

    if vector_similarity not in {"cosine", "dot_product"}:
        raise ValueError("vector_similarity must be 'cosine' or 'dot_product'.")
    nodes, alignment_engine, alignments = costruisci_nodi(
        documents,
        chunker_type=chunker_type,
        samples=samples,
        **chunker_kwargs,
    )

    collection_name = None
    if use_cache:
        import ragbench.config as config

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
        if vector_similarity != "cosine":
            chiave = f"{chiave}_{vector_similarity}"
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
        similarity=vector_similarity,
        vector_size=_vector_size(nodes) if vector_similarity == "dot_product" else None,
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
    from ragbench.evaluation.validation import GroundTruthAlignmentEngine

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



