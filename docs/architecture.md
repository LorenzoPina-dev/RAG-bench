# Architettura

```text
datasets -> chunking -> embeddings/index -> query processing -> retrieval
                                                        -> reranking -> prompting
                                                        -> evaluation/storage
```

- `core/` definisce contratti, configurazione e validazione condivisi.
- `datasets/` carica e normalizza i record mantenendo identità e provenance.
- I package delle strategie contengono la logica per singola fase; non
  dipendono dalla CLI.
- `integrations/llamaindex/` adatta strategie e artifact alle API LlamaIndex.
- `pipeline/` esegue le fasi RAG per domanda e calcola diagnostiche.
- `experiments/` espande le griglie e orchestra gli esperimenti.
- `storage/` salva manifest immutabili e risultati Parquet.
- `evaluation/`, `analysis/` e `reporting/` valutano e presentano i risultati.
- `cli/` contiene il parser e handler separati per run, audit, analisi e report.

`ragbench_rag/` e `esperimenti/` sono facciate di compatibilità. Per nuovi
script usare l'API `ragbench` e i moduli specifici, non importare la CLI.
Per tracciare un difetto dal sintomo al file e al test consultare
[AI Debug Index](AI_DEBUG_INDEX.md).
