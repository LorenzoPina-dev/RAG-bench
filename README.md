# RAG-Bench

Benchmark riproducibile di pipeline RAG su TechQA e CuAD. Il progetto confronta separatamente chunking, embedding, query processing, retrieval, reranking e generazione, mantenendo tracciabili configurazioni, dati e artefatti.

## Principi del benchmark

- **Un task, un corpus.** Ogni domanda può cercare solo nei documenti associati al proprio task. Per il retrieval denso/ibrido viene costruito un indice Qdrant fisico isolato per domanda.
- **Fasi separate.** Ogni fase salva metriche e artefatti propri; le fasi successive riutilizzano gli output persistiti.
- **Query Processing indipendente.** Opera sulla domanda originale, prima dei rami di chunking. Tutte le sue configurazioni vengono eseguite una volta per task: non vengono moltiplicate per le configurazioni di chunking e non vengono selezionate in base alle metriche di retrieval.
- **Confronti controllati.** Dataset, split, coorte e modelli devono rimanere coerenti. La selezione avviene su validation; il test usa uno snapshot congelato.
- **Risultati verificabili.** Manifest e artefatti Parquet registrano configurazioni, input, provenienza e stato.

## Struttura del repository

| Percorso | Responsabilità |
| --- | --- |
| `src/ragbench/core/` | Configurazione, griglie, contratti e validazione |
| `src/ragbench/datasets/` | Caricamento, normalizzazione, identità e split |
| `src/ragbench/chunking/` | Strategie fixed, recursive, sentence e semantic |
| `src/ragbench/query_processing/`, `retrieval/`, `reranking/`, `prompting/` | Componenti delle singole fasi RAG |
| `src/ragbench/integrations/llamaindex/` | Adapter per modelli, indici e retriever LlamaIndex/Qdrant |
| `src/ragbench/pipeline/` | Esecuzione per task, contesto, evidenze e valutazione |
| `src/ragbench/experiments/` | Runner, orchestrazione staged, selezione e report |
| `src/ragbench/storage/` | Manifest, cache e artefatti Parquet |
| `src/ragbench/evaluation/`, `analysis/`, `reporting/` | Metriche, analisi statistica e report |
| `frontend/` | Workspace locale FastAPI + JavaScript |
| `configs/` | Configurazione del benchmark e griglie YAML |
| `tests/` | Test unitari, regressione e integrazione sintetica |

## Requisiti

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Qdrant locale o remoto per retrieval Dense/Hybrid
- Ollama per le fasi che richiedono generazione o trasformazioni LLM

Installa dipendenze applicative, frontend e test:

```bash
uv sync --extra frontend --extra dev
```

Per un Qdrant locale:

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

Il modello LLM predefinito è dichiarato in `configs/default.yaml`. Per usarlo con Ollama:

```bash
ollama pull qwen3.5:9b
ollama serve
```

Il modello di embedding predefinito è `BAAI/bge-small-en-v1.5`. Host e porta Qdrant si configurano con `QDRANT_HOST` e `QDRANT_PORT`; le altre variabili runtime sono definite in `src/ragbench/config.py`.

## Avvio del workspace

Dalla radice del repository:

```bash
uv run python frontend/server.py --results-dir results/experiments --config-dir configs --host 127.0.0.1 --port 8070
```

Apri [http://127.0.0.1:8070](http://127.0.0.1:8070). Lo Studio avvia Run Live; il backend consente un solo benchmark attivo per processo.

La guida del frontend è in [frontend/README.md](frontend/README.md).

## Comandi utili

Verifica la configurazione senza eseguire il benchmark:

```bash
uv run ragbench study --dataset techqa --plan
```

Esegui l'audit dei dati:

```bash
uv run ragbench audit --dataset techqa --split validation
uv run ragbench audit --dataset cuad --split validation
```

Avvia un benchmark staged da CLI:

```bash
uv run ragbench run-pipeline --dataset techqa --split-role comparison --phases chunking,embedding,retrieval
```

Esegui i test:

```bash
uv run pytest -q
```

## Output e ripresa

Le esecuzioni staged sono salvate in `results/experiments/<experiment-id>/`. Ogni fase mantiene il proprio manifest, riepilogo e file Parquet. Gli artefatti sono immutabili: per input o configurazioni differenti si crea un nuovo esperimento; il resume riutilizza solo risultati con gli stessi identificativi di input e configurazione.

Gli indici Qdrant per task sono risorse runtime temporanee. Chunk ed embedding persistiti sono la base per ricostruirli; non cancellare manualmente la directory di storage Qdrant per risolvere un errore senza aver prima controllato i log del servizio.

## Documentazione

- [Indice della documentazione](docs/index.md)
- [Metodo sperimentale](docs/METHODOLOGY.md)
- [Orchestrazione ed esecuzione](docs/EXPERIMENTS.md)
- [Protocollo validation/test](docs/experimental_protocol.md)
- [Architettura delle fasi](docs/architecture/phased-benchmark.md)
- [Configurazione YAML](docs/configuration.md)
- [Storage e resume](docs/storage.md)
- [Metriche](docs/METRICS_REFERENCE.md)
- [Diagnostica per sintomo](docs/AI_DEBUG_INDEX.md)
