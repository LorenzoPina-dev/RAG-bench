# Configurazione

La configurazione del benchmark è divisa in file YAML per rendere esplicite le impostazioni globali e le griglie delle singole fasi.

| File | Contenuto |
| --- | --- |
| `configs/default.yaml` | Nome esperimento, directory dei risultati, seed, modello di embedding e LLM |
| `configs/datasets/ragbench.yaml` | Dataset, revisione, subset, split e soglia minima di chunk |
| `configs/experiments/single_factor.yaml` | Modalità di esecuzione |
| `configs/experiments/full_pipeline.yaml` | Fasi predefinite e ordine logico |
| `configs/chunking/default.yaml` | Strategie e varianti di chunking |
| `configs/embedding/default.yaml` | Parametri dell'embedding (il modello è fissato nel file globale) |
| `configs/query_processing/default.yaml` | Baseline e trasformazioni della domanda |
| `configs/retrieval/default.yaml` | Dense, BM25 e Hybrid |
| `configs/reranking/default.yaml` | Baseline e strategie di riordino |
| `configs/prompting/default.yaml` | Strategie e template di generazione |
| `configs/reporting/phases.yaml` | Metriche primarie e secondarie dei report |

## Regole

- I file di fase contengono griglie indipendenti; `variants:` dichiara varianti esplicite.
- Query Processing usa solo la domanda originale. Le sue varianti sono eseguite una volta per task e non vengono incrociate con il grid di chunking.
- Il numero di configurazioni effettive va letto da `generate_phase_configs` o dal preflight: non è fissato nella documentazione.
- Il modello di embedding e il modello LLM restano fissi all'interno di un confronto, salvo modifica esplicita della configurazione.

## Ispezionare il piano

```python
from ragbench import benchmark_preflight, load_benchmark_config, generate_phase_configs

benchmark = load_benchmark_config()
print(benchmark_preflight(benchmark))

for phase in ("chunking", "query_processing", "retrieval"):
    rows = generate_phase_configs(benchmark, phase)
    print(phase, sum(bool(row["runnable"]) for row in rows))
```

## Servizi esterni

Il backend Qdrant predefinito è `localhost:6333`; configura `QDRANT_HOST` e `QDRANT_PORT` per un endpoint diverso. Ollama usa `OLLAMA_HOST` e il nome del modello in `configs/default.yaml`. Le altre impostazioni ambientali sono definite in `src/ragbench/config.py`.
