# Indice diagnostico

Parti dal primo stadio in cui l'output non è corretto. Verifica prima gli artefatti persistiti, poi il codice e infine il test mirato.

| Sintomo | Codice da controllare | Evidenza e test |
| --- | --- | --- |
| Task duplicati, domande o documenti errati | `datasets/loader.py`, `datasets/normalization.py`, `datasets/content_identity.py`, `datasets/splitting.py` | Audit del dataset; `test_task_identity.py`, `test_dataset_audit.py`, `test_task_isolation.py` |
| Chunk mancanti o dimensioni inattese | `chunking/factory.py`, implementazioni in `chunking/fixed.py`, `recursive.py`, `sentence.py`, `semantic.py` | `chunking/chunks.parquet`, `chunking/eligibility.parquet`; `test_chunking.py`, `test_source_provenance.py` |
| Configurazione di chunking non idonea | `experiments/phase_engines.py`, `core/configuration.py`, `experiments/multiphase.py` | Minimo di chunk per ogni task; `test_experiment_runner.py`, `test_benchmark_config.py` |
| Embedding mancanti o non coerenti con i chunk | `experiments/phase_engines.py`, `storage/chunk_cache.py`, `storage/content_cache.py` | `embedding/vectors.parquet`, ID dei chunk e modello; `test_chunk_cache.py`, `test_index_cache.py` |
| Qdrant restituisce HTTP 500 / errore RocksDB | `integrations/llamaindex/indexing.py` costruisce e apre le collection; `experiments/runner.py` materializza un indice per task | Controlla `docker logs --tail 200 qdrant`, spazio e inode con `docker exec qdrant df -h /qdrant/storage` e `df -i /qdrant/storage`. Il testo finale dell'errore I/O distingue permessi, spazio esaurito, file mancanti o limiti del sistema. Non cancellare manualmente `storage/`. Test: `test_task_isolation.py`, `test_index_cache.py` |
| Retrieval vede documenti di un altro task o ranking/K inattesi | `experiments/runner.py`, `integrations/llamaindex/retrieval.py`, `retrieval/`, `pipeline/executor.py` | `retrieval/rankings.parquet`, `task_id`, requested K e conteggio recuperato; `test_task_isolation.py`, `test_retrieval.py` |
| Query rewriting, expansion o HyDE errati | `experiments/phase_engines.py`, `query_processing/factory.py`, `query_processing/` | `query_processing/transformed_queries.parquet`; `test_query_processing_phase.py`, `test_query_processing_transforms.py` |
| Retrieval usa le varianti QP come rami aggiuntivi | `experiments/multiphase.py`, `experiments/runtime.py`, `experiments/runner.py` | QP deve apparire una volta per task e non nell'insieme delle policy upstream; `test_multiphase.py`, `test_frontend_api.py` |
| Reranking modifica i candidati invece di riordinarli | `experiments/runner.py`, `pipeline/executor.py`, `integrations/llamaindex/retrieval.py` | Confronta `rankings_before.parquet` e `rankings_after.parquet`; `test_reranking.py`, `test_retrieval_interactions.py` |
| Prompt o risposta non usano le evidenze attese | `pipeline/context.py`, `pipeline/executor.py`, `prompting/` | Artefatti di prompt, contesto e risposta; `test_context_budget.py`, `test_integration.py` |
| Metriche o denominatori inattesi | `evaluation/metrics/`, `evaluation/validation/ground_truth.py`, `pipeline/evaluation/run.py` | Record in `metrics.parquet`, `summary.json` e conteggi valutabili; `test_metrics.py`, `test_ground_truth.py`, `test_evidence_diagnostics.py` |
| Artefatti non ripresi o input non corrispondenti | `storage/manager.py`, `experiments/runner.py`, `experiments/multiphase.py` | `metadata.json`, ID di input/output e configuration ID; `test_experiment_storage.py`, `test_experiment_runner.py` |
| Selezione o conferma non coerente con validation | `experiments/protocol.py`, `experiments/multiphase.py` | Snapshot, fingerprint e ID congelati; `test_experimental_protocol.py` |
| Run Live non si avvia o mostra stato errato | `frontend/server.py`, `experiments/runtime.py`, `frontend/js/pages/studio.js` | Risposta API, stato del worker e log; `test_frontend_api.py`, `test_frontend_contract.py` |

## Ordine di debug

1. **Dataset:** verifica revisione, split, identità dei task e varianti delle annotazioni.
2. **Chunking:** verifica chunk e conteggi per task, prima di guardare retrieval.
3. **Embedding/indice:** controlla copertura dei vettori, modello, dimensione e salute di Qdrant.
4. **Query Processing/retrieval:** ispeziona query trasformata, baseline usata, pool e ranking.
5. **Reranking:** confronta gli stessi candidati prima e dopo il riordino.
6. **Prompting:** controlla il contesto realmente passato al modello.
7. **Aggregazione:** verifica denominatori e task valutabili prima di interpretare le medie.

## Qdrant: errori RocksDB 500

Un errore `UnexpectedResponse: 500` con `RocksDB open error` proviene dal servizio Qdrant mentre tenta di aprire una directory di segmenti. Il client Python riceve il fallimento, ma il dettaglio decisivo è nel log del server, in particolare la causa I/O del sistema operativo riportata alla fine.

Con il container standard chiamato `qdrant`:

```bash
docker logs --tail 200 qdrant
docker exec qdrant sh -lc 'df -h /qdrant/storage; df -i /qdrant/storage; ls -ld /qdrant/storage /qdrant/storage/collections'
```

Non rimuovere l'intera directory di storage per tentare una riparazione: contiene tutte le collection persistenti. Identifica prima la causa e la collection interessata.

## Test mirati

```bash
uv run pytest -q tests/test_task_isolation.py tests/test_index_cache.py
uv run pytest -q tests/test_multiphase.py tests/test_frontend_api.py
uv run pytest -q
```
