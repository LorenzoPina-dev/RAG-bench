# Storage e ripresa delle esecuzioni

## Esperimenti

`ExperimentStore` salva ogni esecuzione in:

```text
results/experiments/<experiment-id>/
```

La directory contiene `metadata.json`, una directory per ogni fase, Parquet e `summary.json`. Il manifest registra configurazioni, stato e provenienza degli artefatti.

Gli artefatti di fase sono immutabili. Il resume riutilizza un risultato solo quando configuration ID e input artifact ID corrispondono; cambiando dataset, grid o input è necessario un nuovo experiment ID.

## Cache e indici

| Risorsa | Dove vive | Riutilizzo |
| --- | --- | --- |
| Chunk e metadati | Parquet della fase Chunking | Tra fasi e resume dello stesso esperimento |
| Chunk/embedding ripetuti | `results/.chunk-cache/` e cache contenuti | Per contenuto, chunker, parametri e modello |
| Vettori del corpus | Parquet della fase Embedding e cache | Per `chunk_id` e identità del modello |
| Indice Qdrant | Servizio Qdrant | Indice fisico isolato per task e similarità, temporaneo durante il run |
| Risultati QP/retrieval/reranking/generazione | Parquet delle rispettive fasi | Sono gli input persistenti per le fasi successive |

L'indice Qdrant non sostituisce gli artefatti Parquet: viene costruito dai chunk e dai vettori persistiti, usato solo per il task corrente e rilasciato al termine del run. Non condividere una collection tra domande diverse.

## Regole operative

- Non sovrascrivere a mano file Parquet o manifest.
- Non riutilizzare un experiment ID se sono cambiate configurazioni o input.
- Non cancellare `storage/` di Qdrant per recuperare un errore RocksDB: controlla prima i log del servizio e la causa I/O.
- Per riprendere un esperimento usa lo stesso ID e gli stessi input. Per un confronto nuovo crea un ID distinto.

Per un esempio di riutilizzo esplicito dei chunk in Python, consulta [resume_from_chunks.md](tutorials/resume_from_chunks.md).
