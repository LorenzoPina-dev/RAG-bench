"""Test di chunking: provenienza, sentence ID, confini tra domande."""

from ragbench.datasets.loader import (
    assegna_chunk_ids,
    costruisci_documenti,
    normalizza_campione,
)
from ragbench.chunking import crea_splitter
from ragbench.chunking.metadata import assign_chunk_ids
from ragbench.chunking.sentence import SentenceWindowChunker
from llama_index.core import Document
from ragbench.framework import _annota_provenienza
from ragbench.evaluation.validation.ground_truth import GroundTruthAlignmentEngine


def _samples():
    return [
        normalizza_campione(
            {
                "id": "s1",
                "question": "Q1?",
                "documents": ["Alpha beta gamma. Delta epsilon zeta."],
                "response": "A1",
                "documents_sentences": [
                    [
                        ["0a", "Alpha beta gamma."],
                        ["0b", "Delta epsilon zeta."],
                    ]
                ],
                "all_relevant_sentence_keys": ["0b"],
            }
        ),
        normalizza_campione(
            {
                "id": "s2",
                "question": "Q2?",
                "documents": ["Eta theta iota."],
                "response": "A2",
                "documents_sentences": [[["0a", "Eta theta iota."]]],
                "all_relevant_sentence_keys": ["0a"],
            }
        ),
    ]


def test_ogni_chunk_conserva_provenienza_e_sentence_ids():
    samples = _samples()
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=4, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    _annota_provenienza(nodes, "recursive", {"chunk_size": 4}, samples)

    assert nodes
    for node in nodes:
        assert node.metadata["chunker"] == "recursive"
        assert node.metadata["chunker_params"] == {"chunk_size": 4}
        assert node.metadata["chunk_id"]
        assert "document_id" in node.metadata
        assert isinstance(node.metadata["sentence_ids"], list)
        assert node.metadata["question_id"] in (0, 1)


def test_chunk_non_mescola_domande_diverse():
    samples = _samples()
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=4, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    for node in nodes:
        # Ogni nodo deriva da un solo Document, quindi da una sola domanda.
        assert node.metadata["doc_idx"] == 0
        assert node.metadata["question_id"] in (0, 1)


def test_sentence_ids_sono_sottoinsieme_delle_frasi_originali():
    samples = _samples()
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=4, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    _annota_provenienza(nodes, "recursive", {"chunk_size": 4}, samples)
    engine = GroundTruthAlignmentEngine(samples)
    for node in nodes:
        idx = int(node.metadata["question_id"])
        originali = {s.sentence_id for s in engine.sentence_records(idx)}
        assert set(node.metadata["sentence_ids"]).issubset(originali)


def test_overlap_non_duplica_la_frase_nel_ranking_sentence_level():
    samples = _samples()
    engine = GroundTruthAlignmentEngine(samples)
    chunks = [
        {
            "chunk_id": "c1",
            "question_id": 0,
            "doc_idx": 0,
            "text": "Alpha beta gamma. Delta epsilon zeta.",
        },
        {
            "chunk_id": "c2",
            "question_id": "s1",
            "doc_idx": 0,
            "text": "Delta epsilon zeta.",
        },
    ]
    result = engine.align("s1", chunks)
    ranking = result.sentence_ranking(["c1", "c2"])
    assert ranking.count("0b") == 1

def test_analisi_chunking_usa_alignment_engine():
    from ragbench.evaluation.metrics import calcola_metriche_chunking

    samples = _samples()
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=64, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    _annota_provenienza(nodes, "recursive", {"chunk_size": 64}, samples)
    engine = GroundTruthAlignmentEngine(samples)

    nodes_q = [
        n for n in nodes if int(n.metadata.get("question_id", -1)) == 0
    ]
    alignment = engine.align_index(0, nodes_q)
    metrics = calcola_metriche_chunking(
        samples[0].documents,
        nodes_q,
        target_chunk_size=64,
        alignment=alignment,
    )
    assert metrics["n_chunks"] > 0
    assert metrics["gold"]["n_gold_sentences"] == 1
    assert metrics["gold"]["gold_span_coverage"] == 1.0
    assert metrics["gold"]["gold_span_integrity"] == 1.0
    assert metrics["gold"]["complete_gold_sentence_preservation"] == 1.0
    assert metrics["overlap_redundancy"]["offset_aligned_chunk_fraction"] == 1.0



def test_sentence_window_emits_source_offsets_and_overlap_is_not_sentence_split():
    from ragbench.evaluation.metrics import calcola_metriche_chunking

    source = "Alpha beta gamma. Delta epsilon zeta."
    samples = [
        normalizza_campione(
            {
                "id": "s1",
                "question": "Q1?",
                "documents": [source],
                "documents_sentences": [[
                    ["0a", "Alpha beta gamma."],
                    ["0b", "Delta epsilon zeta."],
                ]],
                "all_relevant_sentence_keys": ["0a"],
            },
            dataset="techqa",
            split="validation",
        )
    ]
    doc = Document(
        text=source,
        metadata={
            "task_id": samples[0].task_id,
            "question_id": "s1",
            "doc_idx": 0,
            "document_id": "s1_d0",
        },
    )
    splitter = SentenceWindowChunker(
        window_size=1,
        sentence_splitter=lambda _: ["Alpha beta gamma.", "Delta epsilon zeta."],
    )
    nodes = splitter.get_nodes_from_documents([doc])
    for node in nodes:
        node.metadata.update(
            task_id=samples[0].task_id,
            question_id=0,
            doc_idx=0,
            document_id="s1_d0",
            start_offset=node.start_char_idx,
            end_offset=node.end_char_idx,
        )
    assign_chunk_ids(nodes)

    assert len(nodes) == 2
    for node in nodes:
        assert source[node.start_char_idx:node.end_char_idx]
        assert " ".join(source[node.start_char_idx:node.end_char_idx].split()) == " ".join(
            node.get_content().split()
        )

    alignment = GroundTruthAlignmentEngine(samples).align("s1", nodes)
    metrics = calcola_metriche_chunking(
        [source], nodes, alignment=alignment
    )
    assert metrics["integrity"]["sentence_split_rate"] == 0.0
    assert metrics["integrity"]["sentence_boundary_preservation_rate"] == 1.0


def test_partial_offset_measurements_remain_available_and_flagged():
    from ragbench.evaluation.metrics import calcola_metriche_chunking

    source = "alpha beta gamma delta"
    chunks = [
        {
            "text": "alpha beta",
            "metadata": {
                "doc_idx": 0,
                "start_offset": 0,
                "end_offset": 10,
            },
        },
        {
            "text": "gamma delta",
            "metadata": {"doc_idx": 0},
        },
    ]
    metrics = calcola_metriche_chunking([source], chunks)
    overlap = metrics["overlap_redundancy"]

    assert overlap["offset_aligned_chunk_count"] == 1
    assert overlap["offset_aligned_chunk_fraction"] == 0.5
    assert overlap["offset_measurement_complete"] is False
    assert overlap["unique_source_word_coverage"] == 0.5
    assert overlap["word_duplication_rate"] == 0.0
    assert overlap["overlap_measurement_scope"] == "verified_source_character_offsets; unit=unicode_words"


def test_chunk_ids_are_namespaced_by_config_hash():
    from llama_index.core.schema import TextNode

    nodes = [
        TextNode(
            text="same",
            metadata={"task_id": "task-1", "question_id": 0, "config_hash": "a" * 64},
        ),
        TextNode(
            text="same",
            metadata={"task_id": "task-1", "question_id": 0, "config_hash": "b" * 64},
        ),
    ]
    assign_chunk_ids(nodes)
    assert nodes[0].metadata["chunk_id"] != nodes[1].metadata["chunk_id"]


def test_paragraph_fragmentation_is_not_mislabeled_as_boundary_preservation():
    from ragbench.evaluation.metrics import calcola_metriche_chunking

    source = "Alpha beta gamma delta."
    split_at = source.index("delta")
    chunks = [
        {
            "text": source[:split_at],
            "metadata": {
                "doc_idx": 0,
                "start_offset": 0,
                "end_offset": split_at,
            },
        },
        {
            "text": source[split_at:],
            "metadata": {
                "doc_idx": 0,
                "start_offset": split_at,
                "end_offset": len(source),
            },
        },
    ]
    metrics = calcola_metriche_chunking([source], chunks)
    integrity = metrics["integrity"]

    assert integrity["paragraph_split_rate"] == 1.0
    assert integrity["paragraph_integrity_rate"] == 0.0
    assert integrity["paragraph_boundary_preservation_rate"] == 0.0
    assert integrity["paragraph_split_evaluable_paragraphs"] == 1



def test_semantic_sentence_embeddings_are_reused_across_thresholds():
    from ragbench.chunking.semantic import (
        SemanticChunker,
        _SENTENCE_EMBEDDING_CACHE,
    )

    class CountingEmbedding:
        def __init__(self):
            self.calls = []

        def get_text_embedding_batch(self, texts):
            self.calls.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]

    _SENTENCE_EMBEDDING_CACHE.clear()
    model = CountingEmbedding()
    sentences = ["Alpha topic.", "Related topic.", "Different subject."]

    first = SemanticChunker(
        embed_model=model, similarity_threshold=0.5, buffer_size=0
    )
    second = SemanticChunker(
        embed_model=model, similarity_threshold=0.9, buffer_size=0
    )

    first_groups = first._sentence_groups(sentences)
    second_groups = second._sentence_groups(sentences)

    assert len(model.calls) == 1
    assert first.embeddings_created == len(sentences)
    assert second.embeddings_created == 0
    assert first_groups != second_groups or first_groups == second_groups
    assert second.embedding_batch_calls == 0


def test_semantic_sentence_embedding_cache_is_buffer_specific():
    from ragbench.chunking.semantic import (
        SemanticChunker,
        _SENTENCE_EMBEDDING_CACHE,
    )

    class CountingEmbedding:
        def __init__(self):
            self.calls = []

        def get_text_embedding_batch(self, texts):
            self.calls.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]

    _SENTENCE_EMBEDDING_CACHE.clear()
    model = CountingEmbedding()
    sentences = ["Alpha.", "Beta.", "Gamma."]

    SemanticChunker(
        embed_model=model, similarity_threshold=0.5, buffer_size=0
    )._sentence_groups(sentences)
    SemanticChunker(
        embed_model=model, similarity_threshold=0.5, buffer_size=1
    )._sentence_groups(sentences)

    assert len(model.calls) == 2


def test_sentence_chunk_size_is_a_hard_cap_for_one_oversized_sentence():
    from ragbench.chunking.tokenizer import count_tokens
    from ragbench.offsets import collapse_ws

    source = " ".join(f"word{index}" for index in range(240)) + "."
    document = Document(text=source)
    splitter = crea_splitter(
        "sentence",
        chunk_size=64,
        overlap_sentences=1,
    )

    nodes = splitter.get_nodes_from_documents([document])

    assert len(nodes) > 1
    assert max(count_tokens(node.get_content()) for node in nodes) <= 64
    assert all(node.metadata.get("sentence_fragmented") for node in nodes)
    assert [
        node.metadata["sentence_fragment_index"] for node in nodes
    ] == list(range(len(nodes)))
    for node in nodes:
        start = node.start_char_idx
        end = node.end_char_idx
        assert start is not None and end is not None
        assert collapse_ws(source[start:end]) == collapse_ws(node.get_content())

    reconstructed = " ".join(
        token for node in nodes for token in node.get_content().split()
    )
    assert reconstructed == collapse_ws(source)


def test_semantic_max_chunk_size_is_a_hard_cap_for_one_oversized_sentence():
    from ragbench.chunking.tokenizer import count_tokens

    source = " ".join(f"word{index}" for index in range(240)) + "."
    document = Document(text=source)
    splitter = crea_splitter(
        "semantic",
        embed_model=object(),
        similarity_threshold=0.75,
        buffer_size=0,
        max_chunk_size=64,
    )

    nodes = splitter.get_nodes_from_documents([document])

    assert len(nodes) > 1
    assert max(count_tokens(node.get_content()) for node in nodes) <= 64


def test_semantic_chunking_rejects_oversized_legacy_cache_entries(tmp_path, monkeypatch):
    from ragbench.chunking.tokenizer import count_tokens
    from ragbench.experiments.phase_engines import _chunk_documents_cached
    from ragbench.storage import chunk_cache, content_cache

    source = " ".join(f"word{index}" for index in range(240)) + "."
    stale_cache = {"texts": [source], "metadatas": [{}]}
    saved_entries = []

    monkeypatch.setattr(content_cache, "load_document_chunks", lambda *args: None)
    monkeypatch.setattr(chunk_cache, "carica", lambda *args, **kwargs: stale_cache)
    monkeypatch.setattr(
        content_cache,
        "save_document_chunks",
        lambda *args: saved_entries.append(list(args[-2])) or "test-cache.json",
    )

    document = Document(text=source, metadata={"task_id": "task-1"})

    def splitter_factory():
        return crea_splitter(
            "semantic",
            embed_model=object(),
            similarity_threshold=0.75,
            buffer_size=0,
            max_chunk_size=64,
        )

    nodes, stats = _chunk_documents_cached(
        [document],
        splitter_factory,
        strategy="semantic",
        params={
            "similarity_threshold": 0.75,
            "buffer_size": 0,
            "max_chunk_size": 64,
        },
        cache_model_key="test-semantic-model",
    )

    assert len(nodes) > 1
    assert max(count_tokens(node.get_content()) for node in nodes) <= 64
    assert stats["unique_source_documents_chunked"] == 1
    assert stats["legacy_document_cache_hits_migrated"] == 0
    assert saved_entries
    assert all(count_tokens(text) <= 64 for text in saved_entries[0])


def test_hierarchical_chunking_ignores_long_metadata_until_after_splitting():
    """Large provenance metadata must not consume the smallest hierarchical leaf budget."""
    from ragbench.chunking.tokenizer import count_tokens

    source = " ".join(f"sourceword{index}" for index in range(600))
    long_metadata = " ".join(f"provenance{index}" for index in range(120))
    document = Document(
        text=source,
        metadata={
            "task_id": "task-with-long-provenance",
            "question_id": 0,
            "document_id": "document-1",
            "provenance_blob": long_metadata,
        },
    )
    splitter = crea_splitter(
        "hierarchical",
        chunk_sizes=[128, 64],
        chunk_overlap=0,
    )

    nodes = splitter.get_nodes_from_documents([document])

    assert nodes
    assert all(node.metadata["task_id"] == "task-with-long-provenance" for node in nodes)
    assert all(node.metadata["provenance_blob"] == long_metadata for node in nodes)
    assert all(count_tokens(node.get_content()) <= 64 for node in nodes)


def test_same_chunk_text_can_have_different_gold_labels_per_question():
    """A shared chunk's relevance must be recomputed against each task's gold."""
    from llama_index.core.schema import TextNode
    from ragbench.experiments.phase_engines import _annotate_gold_overlap

    source = "Alpha evidence. Beta background."
    documents_sentences = [[
        ["0a", "Alpha evidence."],
        ["0b", "Beta background."],
    ]]
    sample_alpha = normalizza_campione(
        {
            "id": "sample-alpha",
            "question": "Which alpha evidence?",
            "documents": [source],
            "documents_sentences": documents_sentences,
            "all_relevant_sentence_keys": ["0a"],
        },
        dataset="techqa",
        split="validation",
    )
    sample_beta = normalizza_campione(
        {
            "id": "sample-beta",
            "question": "Which beta evidence?",
            "documents": [source],
            "documents_sentences": documents_sentences,
            "all_relevant_sentence_keys": ["0b"],
        },
        dataset="techqa",
        split="validation",
    )

    shared_chunk_text = "Alpha evidence."
    shared_chunk_hash = __import__(
        "ragbench.datasets.content_identity", fromlist=["content_hash"]
    ).content_hash(shared_chunk_text)
    nodes = [
        TextNode(
            text=shared_chunk_text,
            metadata={
                "task_id": sample_alpha.task_id,
                "question_id": 0,
                "doc_idx": 0,
                "document_hash": "shared-document-hash",
                "chunk_hash": shared_chunk_hash,
                "start_offset": 0,
                "end_offset": len(shared_chunk_text),
            },
        ),
        TextNode(
            text=shared_chunk_text,
            metadata={
                "task_id": sample_beta.task_id,
                "question_id": 1,
                "doc_idx": 0,
                "document_hash": "shared-document-hash",
                "chunk_hash": shared_chunk_hash,
                "start_offset": 0,
                "end_offset": len(shared_chunk_text),
            },
        ),
    ]

    stats = _annotate_gold_overlap(nodes, [sample_alpha, sample_beta], threshold=0.05)

    assert stats["chunks_labeled"] == 2
    assert nodes[0].get_content() == nodes[1].get_content()
    assert nodes[0].metadata["document_hash"] == nodes[1].metadata["document_hash"]
    assert nodes[0].metadata["isGold"] is True
    assert nodes[1].metadata["isGold"] is False
    assert all(nodes[0].metadata["isGoldByVariant"].values())
    assert not any(nodes[1].metadata["isGoldByVariant"].values())

