# Storage e resume

`ExperimentStore` salva un esperimento in
`<output_root>/<experiment_id>/`, con `metadata.json` e directory di fase
(`chunking/` ... `prompting/`). Le righe Parquet contengono
anche `record_json`, così liste e mappe annidate restano leggibili senza
appiattire la provenance.

Gli artifact sono immutabili: nome, fase, configurazione e input determinano
un hash; input cambiati richiedono un nuovo esperimento invece di sovrascrivere
i risultati. Il resume riusa l'artifact della stessa fase solo quando gli ID
di input e configurazione coincidono.

## Artefatti persistenti e riusabili tra run

Tutte le operazioni costose vengono persistite su disco per evitare ricalcoli:

| Operazione | Storage persistente | Scopo |
| --- | --- | --- |
| **Chunking + Embedding** | `results/.chunk-cache/` + Parquet `chunking/` | Riusa chunk ed embedding per testo/modello (es. contratti CuAD condivisi) |
| **Vector index (Qdrant)** | Collezione Qdrant persistente (`QDRANT_PATH` / host) | Riusa la collezione per hash deterministico del corpus (`ricrea=False`) |
| **BM25** | `results/.bm25-cache/<hash>/` | Persiste e ricarica `BM25Retriever` LlamaIndex (`persist` / `from_persist_dir`) |
| **Query processing** | `results/.artefatti/query_processing/` | Evita chiamate LLM ripetute su query già trasformate |
| **Retrieval** | `results/.artefatti/retrieval/` | Riusa candidati e score per il reranking |
| **Reranking** | `results/.artefatti/reranking/` | Riusa ranking e score per la generazione |
| **Generation** | `results/.artefatti/generazione/` | Riusa risposte generate durante la valutazione |

Per riusare i chunk esplicitamente in uno script o notebook vedere il
[tutorial di ripresa dai chunk](tutorials/resume_from_chunks.md).
