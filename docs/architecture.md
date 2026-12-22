# Architettura

## Flusso logico

```text
Dataset / task identity
        |
        +--------------------+
        |                    |
        v                    v
    Chunking            Query Processing
        |               (domanda originale)
        v                    |
    Embedding                 |
        |                    |
        +----------+---------+
                   |
                   v
                Retrieval
                   |
                   v
                Reranking
                   |
                   v
          Prompting / generation
                   |
                   v
          Evaluation and storage
```

Nel runner staged, Query Processing viene eseguito una sola volta per task prima che chunking apra i rami di configurazione. Il suo grid è indipendente: non viene incrociato con il grid di chunking e non viene classificato in base alla qualità downstream. Retrieval usa il baseline deterministico `none` quando è disponibile; le altre trasformazioni restano risultati autonomi della fase Query Processing.

## Confini dei moduli

- `core/`: definisce configurazione, griglie e contratti.
- `datasets/`: carica e normalizza i dati, assegna identità stabili ai task.
- I package delle strategie contengono la logica specifica delle fasi.
- `integrations/llamaindex/`: confine tra il benchmark e LlamaIndex/Qdrant.
- `pipeline/`: esegue le fasi per task e calcola diagnostiche.
- `experiments/`: orchestra le fasi, crea i rami e aggrega i risultati.
- `storage/`: persiste manifest e artefatti immutabili.
- `evaluation/`, `analysis/`, `reporting/`: metriche, statistiche e report.
- `cli/`: comandi e relativi handler.
- `frontend/`: workspace interattivo e API HTTP.

Per i contratti dettagliati e gli artefatti di ogni fase, consulta [Architettura del benchmark multi-fase](architecture/phased-benchmark.md). Per trovare il modulo corretto partendo da un errore, consulta [AI Debug Index](AI_DEBUG_INDEX.md).
