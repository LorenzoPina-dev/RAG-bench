# Esecuzione del benchmark staged

Il runner principale è `ragbench.experiments.multiphase.run_benchmark_candidates`. La configurazione è caricata da `configs/`; i risultati sono salvati in uno store immutabile per esperimento.

## Ordine e dipendenze

Le fasi attive sono:

1. **Query Processing**: usa solo la domanda originale. Esegue tutte le configurazioni una volta per task, prima dei rami di chunking.
2. **Chunking**: applica il grid ai documenti del task e salva chunk, provenienza, metriche ed eleggibilità.
3. **Embedding**: calcola e persiste i vettori dei chunk selezionati.
4. **Retrieval**: costruisce un indice Qdrant fisico per task e usa solo il corpus di quella domanda.
5. **Reranking**: riordina il candidate pool prodotto dal retrieval.
6. **Prompting**: costruisce il contesto e genera la risposta.

Query Processing è un livello indipendente, non una fase prerequisite da selezionare. Tutte le sue configurazioni vengono conservate e aggregate senza scegliere un vincitore in base al retrieval. Non esiste un prodotto cartesiano Query Processing × Chunking. Nel retrieval staged il trasformatore predefinito è il baseline `none`; le alternative di Query Processing vengono misurate separatamente.

Le fasi che possono creare rami di selezione upstream sono Chunking, Embedding, Retrieval, Reranking e Prompting. La selezione viene applicata solo a queste fasi.

## Esecuzione da Python

```python
from ragbench import run_benchmark

result = run_benchmark(
    subset="techqa",
    split_role="comparison",
    phases=("chunking", "retrieval"),
    num_samples=0,
)
print(result["experiment_id"], result["directory"])
```

Per espandere il grid di una fase:

```python
from ragbench import generate_phase_configs, load_benchmark_config

benchmark = load_benchmark_config()
for row in generate_phase_configs(benchmark, "retrieval"):
    if row["runnable"]:
        print(row["configuration_id"], row["strategy"], row["configuration"])
```

Il comando CLI `run-pipeline` avvia il runner staged:

```bash
uv run ragbench run-pipeline --dataset techqa --split-role comparison --phases chunking,embedding,retrieval
```

## Run Live

Avvia il workspace dalla radice del repository:

```bash
uv run python frontend/server.py --results-dir results/experiments --config-dir configs --host 127.0.0.1 --port 8070
```

Apri `http://127.0.0.1:8070`, seleziona dataset, split, fasi e configurazioni nello Studio e avvia Run Live. Il backend consente un solo benchmark attivo per processo.

## Isolamento e artefatti

Ogni task ha un proprio store di fase e un corpus isolato. I risultati intermedi vengono aggregati al termine del livello; gli artefatti delle fasi precedenti sono ereditati come riferimenti read-only dai rami downstream.

Ogni esperimento contiene `metadata.json` e directory di fase con Parquet e `summary.json`. La directory predefinita è:

```text
results/experiments/<experiment-id>/
```

Per ogni configurazione sono conservati gli ID degli input, la configurazione, lo stato e la provenienza. Se un input cambia, il risultato precedente non viene sovrascritto: crea un nuovo experiment ID.

Le configurazioni di chunking vengono verificate rispetto al minimo di chunk per task (20, salvo override in YAML). Le configurazioni non idonee e i conteggi per domanda restano visibili nel file di eleggibilità.

## Validation e confirmation

La selezione delle configurazioni si effettua sullo split di confronto/validation. La fase confirmation/test richiede uno snapshot di selezione completato e congelato; non è possibile scegliere configurazioni usando le metriche del test.

## Ripresa e diagnosi

Il resume è valido solo quando ID di configurazione e ID degli artefatti di input coincidono. Non riutilizzare una run cambiando il grid o il dataset: crea un nuovo esperimento.

Per errori di retrieval Qdrant, controlla prima il log del servizio e lo stato del suo filesystem. Un errore RocksDB `500` avviene lato server durante l'apertura dei segmenti della collection; non è una metrica negativa del retriever e non si risolve cambiando `top_k`. Vedi [AI Debug Index](AI_DEBUG_INDEX.md).
