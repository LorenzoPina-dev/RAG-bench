# Formato dataset

La sorgente primaria è `galileo-ai/ragbench` su Hugging Face. I subset
principali sono TechQA e CuAD; usare `load_rows()` per mantenere i record
originali e `load_samples()` per ottenere il modello normalizzato
`DatasetSample`.

I campi normalizzati includono:

- `sample_id` e `task_id` per identità stabile;
- `question` e `documents` per input e corpus della domanda;
- `relevant_sentence_ids` e `utilized_sentence_ids` per le annotazioni;
- `verified_reference_answer`, che resta distinto dalla risposta generata;
- `metadata` e `original_data` per provenance e campi sorgente.

`unique=True` canonicalizza i task per default. Per audit delle varianti
originali usare `load_rows(unique=False)`. Annotazioni assenti, in conflitto o
non allineabili sono registrate esplicitamente e non trasformate in gold
vuoto. Le conte attese e le regole per gli split sono descritte in
[Dataset analysis](DATASET_ANALYSIS.md) e [Methodology](METHODOLOGY.md).
