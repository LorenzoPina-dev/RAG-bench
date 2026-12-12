# Configurazione

Le griglie per fase sono file YAML separati in `configs/`:

- `default.yaml`: nome esperimento, seed, output e modelli fissati;
- `datasets/ragbench.yaml`: subset, revisione, split e soglia di eleggibilità;
- `chunking/`, `query_processing/`, `retrieval/`, `reranking/`,
  `prompting/`: parametri sperimentali;
- `experiments/`: modalità e fasi abilitate.

Carica e valida la configurazione prima di costruire gli indici:

```python
from ragbench import benchmark_preflight, load_benchmark_config

config = load_benchmark_config()
print(benchmark_preflight(config))
```

I modelli di embedding e LLM restano fissi dentro un confronto. Le variabili
runtime per Qdrant, modelli e directory dei risultati sono elencate nella
sezione [Configurazione del README](../README.md#configurazione).
