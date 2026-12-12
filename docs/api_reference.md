# API di uso comune

Importare i componenti da `ragbench`; la CLI è pensata per esperimenti
predefiniti, mentre questi metodi supportano notebook e demo.

```python
from ragbench import (
    build_documents,
    build_index,
    build_index_from_chunks,
    load_rows,
    load_samples,
    run_benchmark,
    run_benchmark_phase,
)
```

- `load_rows(subset, unique=False)` carica record sorgente e varianti.
- `load_samples(subset, ...)` restituisce `DatasetSample` normalizzati.
- `build_documents(samples)` crea documenti LlamaIndex separati per sorgente.
- `build_index(samples, ...)` costruisce un indice usando chunker e cache
  configurati.
- `build_index_from_chunks(chunks, samples, ...)` reidrata chunk salvati,
  riusa la cache embedding compatibile e costruisce l'indice senza rechunking.
- `run_benchmark(...)` carica dati ed esegue le fasi selezionate.
- `upstream_configuration_ids={fase: id}` su `run_benchmark(...)` seleziona
  l'artifact upstream da usare nelle fasi successive; i default deterministici
  sono descritti in [Experiments](EXPERIMENTS.md).
- `run_benchmark_phase(phase, samples, ...)` esegue una fase su campioni già
  normalizzati e su uno store fornito.

Configurazione, parametri e limiti di resume sono descritti in
[Experiments](EXPERIMENTS.md).
