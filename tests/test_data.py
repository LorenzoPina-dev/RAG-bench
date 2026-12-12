"""Test dello schema normalizzato e del campionamento deterministico."""

from ragbench.datasets.loadersets.loader import (
    _chiave_dedup,
    carica_campioni_normalizzati,
    estrai_frasi_originali,
    estrai_frasi_rilevanti_dettagli,
    normalizza_campione,
    seleziona_indici,
)


def _record(**overrides):
    record = {
        "id": "42",
        "question": "What is X?",
        "documents": ["Doc zero text. Second sentence.", "Doc one text."],
        "response": "X is Y.",
        "documents_sentences": [
            [["0a", "Doc zero text."], ["0b", "Second sentence."]],
            [["1a", "Doc one text."]],
        ],
        "all_relevant_sentence_keys": ["0b", "1a"],
        "all_utilized_sentence_keys": ["1a"],
        "dataset_name": "synthetic",
    }
    record.update(overrides)
    return record


def test_dedup_key_ignora_il_generatore_ma_non_il_contratto():
    base = _record()
    altro_generatore = _record(response="Risposta diversa.", id="43")
    assert _chiave_dedup(base) == _chiave_dedup(altro_generatore)

    altro_contratto = _record(documents=["Contratto diverso, clausola 1."])
    assert _chiave_dedup(base) != _chiave_dedup(altro_contratto)


def test_sampling_is_deterministic_and_seeded():
    a = seleziona_indici(100, 10, seed=7)
    b = seleziona_indici(100, 10, seed=7)
    c = seleziona_indici(100, 10, seed=8)
    assert a == b
    assert a != c
    assert len(a) == 10
    assert len(set(a)) == 10
    assert all(0 <= i < 100 for i in a)


def test_sampling_all_and_first():
    assert seleziona_indici(5, 0) == [0, 1, 2, 3, 4]
    assert seleziona_indici(5, None) == [0, 1, 2, 3, 4]
    assert seleziona_indici(5, 3, strategy="first") == [0, 1, 2]
    assert seleziona_indici(5, 3, strategy="all") == [0, 1, 2, 3, 4]


def test_normalizza_campione_multidoc_and_annotations():
    sample = normalizza_campione(_record())
    assert sample.sample_id == "42"
    assert sample.question == "What is X?"
    assert sample.documents == ["Doc zero text. Second sentence.", "Doc one text."]
    assert sample.original_generated_response == "X is Y."
    assert sample.reference_answer is None
    assert sample.relevant_sentence_ids == ["0b", "1a"]
    assert sample.utilized_sentence_ids == ["1a"]
    assert sample.metadata["n_documents"] == 2
    assert sample.metadata["n_sentences"] == 3
    assert sample.metadata["has_relevant_annotations"] is True


def test_missing_fields_and_nulls_do_not_become_gold():
    sample = normalizza_campione(
        {
            "id": "1",
            "question": "Q?",
            "documents": None,
            "response": None,
            "all_relevant_sentence_keys": None,
            "documents_sentences": None,
        }
    )
    assert sample.documents == []
    assert sample.original_generated_response == ""
    assert sample.reference_answer is None
    assert sample.relevant_sentence_ids == []
    frasi, valutabile = estrai_frasi_rilevanti_dettagli(sample)
    assert frasi == []
    assert valutabile is False
    assert sample.metadata["has_relevant_annotations"] is False


def test_sentence_ids_are_stable_and_keep_position():
    frasi = estrai_frasi_originali(_record())
    assert [f["sentence_id"] for f in frasi] == ["0a", "0b", "1a"]
    assert [f["doc_idx"] for f in frasi] == [0, 0, 1]
    assert [f["original_position"] for f in frasi] == [0, 1, 0]
    assert frasi[1]["sentence_text"] == "Second sentence."


def test_string_document_is_wrapped_in_list():
    sample = normalizza_campione(_record(documents="Only one doc."))
    assert sample.documents == ["Only one doc."]


def test_loader_without_network_uses_normalization(monkeypatch):
    """Il loader normalizza i record senza dipendere dallo schema HF."""

    class FakeDataset(list):
        pass

    def fake_load_dataset(*args, **kwargs):
        return FakeDataset([_record()])

    import ragbench.datasets.loadersets.huggingface as huggingface

    monkeypatch.setattr(huggingface, "load_dataset", fake_load_dataset)
    campioni = carica_campioni_normalizzati(num_samples=None)
    assert len(campioni) == 1
    assert campioni[0].sample_id == "42"
