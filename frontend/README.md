# RAGBench Frontend

Workspace web locale basato su una SPA vanilla JavaScript e un backend FastAPI.
Non richiede Dash né una seconda dashboard.

## Avvio

```powershell
uv sync --extra frontend
uv run python frontend/server.py --results-dir results/experiments --config-dir configs --host 127.0.0.1 --port 8070
```

Aprire http://127.0.0.1:8070.

## Flusso di lavoro

- **Dataset**: profilo descrittivo di TechQA/CuAD, split, campionamento, documenti,
  frasi, annotazioni gold e varianti degli annotatori.
- **Esperimenti**: scelta delle configurazioni da confrontare, parametri, subset
  e split di validazione; l'Embedding viene aggiunto automaticamente quando
  serve a Dense/Hybrid.
- **Avanzamento**: stato dei nodi/configurazioni, progressi, errori e log live
  con polling ogni due secondi.
- **Risultati**: ranking delle configurazioni, heatmap e analisi di qualità /
  latenza su dati persistiti. Il test di conferma resta distinto dalla selezione
  su Validation.

## Struttura essenziale

- `frontend/server.py`: API FastAPI e servizio dei file statici.
- `frontend/index.html`: entry point della SPA.
- `frontend/js/app.js`: navigazione e shell.
- `frontend/js/api.js`: client HTTP.
- `frontend/js/pages/`: Dataset, Studio, Avanzamento e Risultati; le pagine
  tecniche aggiuntive sono raggiungibili dai collegamenti interni.
- `src/ragbench/experiments/runtime.py`: esecuzione, progress snapshot,
  lineage, artefatti e aggregazioni di confronto condivise con il frontend.
- `src/ragbench/datasets/profile.py`: statistiche descrittive del dataset.
- `frontend/vendor/plotly.min.js`: libreria locale dei grafici.

## API principali

| Metodo | Endpoint | Scopo |
| --- | --- | --- |
| GET | `/api/context` | Contesto e run persistite |
| GET | `/api/dataset-analysis` | Profilo del subset / split |
| GET | `/api/studio` | Configurazioni candidate e impostazioni |
| POST | `/api/run` | Avvio benchmark selezionato |
| GET | `/api/runs` | Stato e progresso live |
| GET | `/api/validation` | Metriche di validazione |
| GET | `/api/test-results` | Confronto Validation → Test |
| GET | `/api/artifacts`, `/api/artifact` | Catalogo e anteprime artefatti |

I risultati vengono letti dagli store immutabili in `results/experiments`.
La pagina Dataset esegue profilazione descrittiva e non usa il Test per
selezionare le configurazioni.
