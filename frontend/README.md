# RAGBench Frontend standalone

Workspace web per RAGBench, servito da un backend FastAPI locale (`frontend/server.py`) con SPA vanilla JS in `frontend/`.

## Avvio

```powershell
uv sync --extra dev --extra frontend --extra dashboard
uv run python frontend/server.py --results-dir results/experiments --config-dir configs --port 8070
```

Aprire <http://127.0.0.1:8070>. Il server è locale, senza autenticazione.

Opzioni: `--host` (default `127.0.0.1`), `--port` (default `8070`), `--results-dir`, `--config-dir`.

## Struttura

- `frontend/index.html` — entry SPA, carica CSS, Plotly locale e script classici.
- `frontend/css/bench-theme.css` — token e componenti base condivisi con la dashboard Dash.
- `frontend/css/app.css` — layout e componenti del workspace standalone (incluso editor parametri e indicatori live).
- `frontend/vendor/plotly.min.js` — Plotly 2.35.2 vendorizzato (nessuna CDN).
- `frontend/js/dom.js` — helper DOM, formattazione italiana, icone, toast, routing hash.
- `frontend/js/api.js` — client JSON verso `/api/*` con timeout a 15 s (`AbortController`).
- `frontend/js/charts.js` — grafici Plotly (Pareto, trend per query, coordinate parallele, boxplot).
- `frontend/js/app.js` — shell (sidebar minimalizzata in **Workspace** e **Operazioni**, topbar, switcher esperimento), router hash.
- `frontend/js/pages/*.js`:
  - `overview.js` → `#/overview`
  - `studio.js` → `#/studio` (**Studio & Parametri**: selezione `techqa`/`cuad`, split, campioni, modalità `26 Configurazioni Isolate` / `Baseline Unica`, tab per fase con modifica inline dei parametri dei singoli metodi)
  - `runs.js` → `#/runs` e `#/runs/detail` (**Runs Live**: polling automatico ogni 2 s durante i run attivi, tabella **Stato e Metriche per Fase** in tempo reale, coda run, log e risorse)
  - `validation.js` → `#/validation` (ranking, heatmap, Pareto, trend, coordinate parallele, boxplot)
  - `test-results.js` → `#/test-results`
  - `explorer.js` → `#/explorer`
  - `artifacts.js` → `#/artifacts` (ricerca, catalogo, anteprima, download)
  - `settings.js` → `#/settings`
  - `lineage.js` → `#/lineage` e `comparison.js` → `#/comparison` (raggiungibili via link diretto)
- `frontend/server.py` — API FastAPI + mount statico su `/`.

## API

Tutte le risposte sono JSON; l'esperimento selezionato viene passato con `?experiment=<experiment_id>` (default: quello più recente in `results/experiments`).

| Metodo | Endpoint | Contenuto |
| --- | --- | --- |
| GET | `/api/context` | progetto, versione, lista esperimenti (lettura rapida da `metadata.json`), dataset |
| GET | `/api/overview` | banner, KPI, stato fasi, attività recente, diagnostica errori |
| GET | `/api/studio` | fasi, configurazioni candidate per fase, metriche per fase |
| GET | `/api/validation` | righe di validazione retrieval, punteggi per panel, snapshot |
| GET | `/api/test-results` | run e confronti Validation→Test (vuoti se non persistiti) |
| GET | `/api/lineage` | nodi DAG, dipendenze, artefatti di input/output |
| GET | `/api/explorer` | nodi con metriche, task Parquet del nodo selezionato |
| GET | `/api/runs` | `active`, `phase_metrics` live per fase, riepilogo run, righe di progresso, log, risorse |
| GET | `/api/artifacts` | catalogo artefatti deduplicato per `artifact_id`, filtro `q` |
| GET | `/api/artifact` | metadati, anteprima e download del singolo file |
| GET | `/api/settings` | split, gold attesi, preflight configurazioni, modelli, registro metriche |
| POST | `/api/run` | avvia un esperimento reale in background; supporta `custom_configs` per generare una config isolata per il run senza alterare `configs/` |

## Dati reali e stati vuoti

L'interfaccia non inietta valori dimostrativi: ogni valore deriva dallo snapshot selezionato in `results/experiments`. Quando la directory è vuota o una fase non è ancora completata, le viste mostrano stati vuoti espliciti.
