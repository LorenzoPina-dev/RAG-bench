# Documentazione RAG-Bench

Scegli la guida in base all'attività da svolgere.

| Obiettivo | Documento |
| --- | --- |
| Installare l'ambiente | [Installazione](installation.md) |
| Eseguire il primo comando | [Avvio rapido](quickstart.md) |
| Capire i confini dei moduli | [Architettura](architecture.md) |
| Capire il flusso tra le fasi | [Architettura multi-fase](architecture/phased-benchmark.md) |
| Capire identità, cache e fingerprint | [Pipeline content-addressed](architecture/content-addressed-pipeline.md) |
| Avviare e riprendere un benchmark | [Esperimenti](EXPERIMENTS.md) |
| Capire il protocollo scientifico | [Metodologia](METHODOLOGY.md) |
| Separare validation e test | [Protocollo sperimentale](experimental_protocol.md) |
| Riprodurre una run | [Riproducibilità](REPRODUCIBILITY.md) |
| Modificare le griglie YAML | [Configurazione](configuration.md) |
| Interpretare metriche e denominatori | [Riferimento metriche](METRICS_REFERENCE.md) |
| Capire manifest, artefatti e resume | [Storage](storage.md) |
| Leggere i risultati intermedi per fase | [Risultati per fase](phase-results-dashboard.md) |
| Capire lo schema dei dati | [Formato dataset](dataset_format.md) |
| Usare l'API Python | [API reference](api_reference.md) |
| Riutilizzare chunk già calcolati | [Tutorial resume dai chunk](tutorials/resume_from_chunks.md) |
| Diagnosticare un risultato inatteso | [Indice diagnostico](AI_DEBUG_INDEX.md) |
| Usare il workspace interattivo | [Frontend README](../frontend/README.md) |

## Mappa del codice

- `src/ragbench/core/`: configurazione, griglie, contratti e validazione.
- `src/ragbench/datasets/`: loader, normalizzazione, identità dei task e split.
- `src/ragbench/chunking/`, `query_processing/`, `retrieval/`, `reranking/`, `prompting/`: logica delle strategie.
- `src/ragbench/integrations/llamaindex/`: integrazione con LlamaIndex, embedding, Qdrant e retriever.
- `src/ragbench/pipeline/`: esecuzione delle fasi, contesto, evidenze e valutazione per task.
- `src/ragbench/experiments/`: orchestrazione, branching, selezione e report.
- `src/ragbench/storage/`: manifest e artefatti persistenti.
- `src/ragbench/evaluation/`, `analysis/`, `reporting/`: metriche e analisi.
- `src/ragbench/cli/`: parser e handler dei comandi.
- `frontend/`: backend FastAPI e pagine JavaScript.
- `configs/`: impostazioni e griglie per fase.
- `tests/`: test automatici.

## Verifiche

Dopo una modifica esegui prima i test mirati e poi l'intera suite:

```bash
uv run pytest -q
```

Per l'orchestrazione staged, i test più pertinenti sono `tests/test_multiphase.py`, `tests/test_experiment_runner.py` e `tests/test_frontend_api.py`.
