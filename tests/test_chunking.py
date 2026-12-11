"""Test di chunking: provenienza, sentence ID, confini tra domande."""

from data import (
    assegna_chunk_ids,
    costruisci_documenti,
    normalizza_campione,
)
from chunking import crea_splitter
from framework_base import _annota_provenienza
from ground_truth import GroundTruthAlignmentEngine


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
            "question_id": "s1",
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
    from old.esperimento_6_chunking_metrics import _analizza_corpus

    samples = _samples()
    documents = costruisci_documenti(samples)
    splitter = crea_splitter("recursive", chunk_size=64, chunk_overlap=0)
    nodes = assegna_chunk_ids(list(splitter.get_nodes_from_documents(documents)))
    engine = GroundTruthAlignmentEngine(samples)

    nodes_q = [
        n for n in nodes if int(n.metadata.get("question_id", -1)) == 0
    ]
    alignment = engine.align_index(0, nodes_q)
    corpus = " ".join(samples[0].documents)
    row, chunk_records, sentence_rows, molteplicita = _analizza_corpus(
        samples[0],
        0,
        nodes_q,
        corpus,
        subset="synthetic",
        method="recursive",
        alignment=alignment,
        salva_testo=False,
    )
    assert row["n_chunks"] > 0
    assert row["n_gold_sentences"] == 1
    assert row["n_gold_sentences_found"] == 1
    assert row["gold_sentence_coverage"] == 1.0
    assert row["n_gold_chunks"] >= 1
    assert any(r["is_gold"] for r in chunk_records)
    assert all("text" not in r for r in chunk_records)
    gold_rows = [r for r in sentence_rows if r["is_relevant"]]
    assert gold_rows and gold_rows[0]["is_contained"] is True
