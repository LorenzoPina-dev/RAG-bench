# Installazione

## Requisiti

- Python 3.11 o superiore
- [uv](https://docs.astral.sh/uv/)
- Qdrant, locale o remoto
- Ollama solo per gli esperimenti che usano il modello LLM configurato

Installa l'ambiente e le dipendenze:

```powershell
uv sync
uv sync --extra dev
```

Avvia Qdrant in locale, se non usi un endpoint gestito:

```powershell
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

Per la generazione con Ollama, avvia il servizio e scarica il modello indicato
in `configs/default.yaml`. Gli esperimenti di sola chunking o retrieval
possono essere eseguiti senza generazione usando la CLI.

Extra facoltativi: `rerank-flashrank`, `gpu-nvidia` e `plotly`. Vedi il
[README](../README.md) per i comandi e le impostazioni del progetto.
