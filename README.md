# ragbench

Framework riproducibile per confrontare componenti di pipeline RAG sul
dataset [`galileo-ai/ragbench`](https://huggingface.co/datasets/galileo-ai/ragbench):
chunking, retrieval, reranking, query processing, prompting, valutazione RAGAS
e monitoraggio delle prestazioni.

Lo stack del progetto: Python, LlamaIndex, Hugging Face
Datasets, Qdrant, Ollama, Sentence Transformers/FlashRank, RAGAS, `ir-measures`,
Pandas e Matplotlib.

L'idea centrale è variare **una sola componente alla volta** mantenendo fissi
dataset, campioni, corpus, modello di embedding, LLM e infrastruttura.

## Architettura

| Modulo | Responsabilità |
| --- | --- |
| `src/ragbench/core/` | Configurazione, tipi condivisi e contratti della libreria |
| `src/ragbench/datasets/` | Loader Hugging Face, normalizzazione, identità, split e cache |
| `src/ragbench/chunking/` | Factory LlamaIndex e strategie fixed, recursive, sentence e semantic |
| `src/ragbench/retrieval/`, `reranking/`, `query_processing/`, `prompting/` | Schemi e logica specifica per ogni fase RAG |
| `src/ragbench/integrations/llamaindex/` | Adapter per indici, retriever, modelli, query transforms e prompt LlamaIndex |
| `src/ragbench/pipeline/` | Executor, checkpoint, metriche per task, contesto e diagnostica |
| `src/ragbench/evaluation/` | Metriche di retrieval, chunking, reranking, generazione e performance |
| `src/ragbench/experiments/` | Runner e moduli indipendenti per le fasi del benchmark |
| `src/ragbench/storage/` | Manifest versionati e risultati Parquet atomici/riprendibili |
| `src/ragbench/analysis/`, `reporting/` | Analisi statistica ed esportazione dei risultati |
| `configs/` | Configurazione base, dataset, esperimenti e griglie separate per fase |
| `esperimenti/`, `ragbench_rag/` | Facade di compatibilità per gli import e gli script esistenti |

Per diagnosticare un risultato inatteso, partire da [docs/AI_DEBUG_INDEX.md](docs/AI_DEBUG_INDEX.md):
collega il sintomo alla fase, al modulo, all'artefatto e ai test mirati.
L'indice di tutta la documentazione è [docs/index.md](docs/index.md).

## Requisiti

- Python 3.11+ e [uv](https://docs.astral.sh/uv/)
- Qdrant su `localhost:6333` (oppure `QDRANT_LOCATION`/`QDRANT_PATH`)
- Ollama su `localhost:11434` con il modello configurato (`qwen3.5:9b` di default)

```bash
uv sync
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
ollama pull qwen3.5:9b
ollama serve
```

Dipendenze opzionali:

```bash
uv sync --extra dev                 # pytest, pytest-cov
uv sync --extra rerank-flashrank    # FlashRank
uv sync --extra gpu-nvidia          # monitoraggio GPU NVIDIA
uv sync --extra plotly              # grafici interattivi
```

Su GPU AMD Ollama usa ROCm; verificare con `ollama ps`. Il modello di embedding
e il cross-encoder girano su CPU salvo diversa configurazione di PyTorch.

## Configurazione

Le impostazioni si controllano tramite variabili d'ambiente (vedi
`src/ragbench/config.py`):

| Variabile | Default | Descrizione |
| --- | --- | --- |
| `RAGBENCH_DATASET_ID` | `galileo-ai/ragbench` | Dataset Hugging Face |
| `RAGBENCH_CONFIG` | `techqa` | Sotto-dataset RAGBench (`techqa` o `cuad`) |
| `RAGBENCH_SPLIT` | `validation` | Split (`train`, `validation`, `test`) |
| `NUM_SAMPLES` | `20` | Numero di domande (`0` = tutte) |
| `RANDOM_SEED` | `42` | Seed del campionamento |
| `SAMPLING_STRATEGY` | `seeded` | `seeded`, `first` o `all` |
| `LLM_MODEL` | `qwen3.5:9b` | Modello Ollama |
| `LLM_THINKING` | `false` | Disabilita il reasoning del modello |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Modello di embedding |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Endpoint Qdrant |
| `QDRANT_LOCATION` | vuoto | Es. `:memory:` per test |
| `QDRANT_PATH` | vuoto | Storage locale persistente |
| `RETRIEVAL_MODE` | `controlled` | `controlled` (filtro `question_id`) o `global` |
| `RAGAS_ENABLED` | `true` | Abilita le metriche RAGAS |
| `RAGAS_LLM_MODEL` | `qwen3.5:4b` | Modello Ollama usato come judge RAGAS |
| `RAGAS_BATCH_SIZE` | `4` | Batch size RAGAS |
| `RAGAS_MAX_TOKENS` | `4096` | Token massimi per le chiamate RAGAS |
| `RESULTS_DIR` | `results` | Cartella dei risultati |
| `RUNS_DIR` | `results/runs` | Cartella delle run |
| `RAGBENCH_CONFIGS` | `techqa,cuad` | Lista separata da virgole; usata da `analizza_dataset.py` |
| `CHUNK_METHODS` | quattro metodi | Metodi di chunking dell'esperimento 6 |
| `CHUNK_RESULTS_DIR` | `results/chunking` | Output dell'esperimento 6 |
| `CHUNK_SAVE_TEXT` | `true` | Salva il testo dei chunk in JSONL gzip |
| `CHUNK_GRAPHS` | `true` | Genera i grafici dell'esperimento 6 |
| `RAGBENCH_OPENSSL_CONF` | vuoto | Override OpenSSL solo se richiesto |

## Dataset, campionamento e provenienza

`data.py` converte ogni record in `DatasetSample` senza perdere i dati
originali. I campi mancanti diventano stringhe o liste vuote: **non** esiste un
fallback che rende rilevanti tutti i documenti o tutte le frasi.

- Il campionamento è deterministico: `seleziona_indici(n, num_samples, seed,
  strategy)` produce sempre gli stessi indici con lo stesso seed.
- Ogni documento sorgente diventa un `Document` separato con `question_id`,
  `doc_idx` e `document_id`. Non si fondono più i documenti della stessa
  domanda con marcatori `[DOC i]`, quindi i confini dei chunk restano
  realistici.
- Le frasi originali (`documents_sentences`) mantengono un ID stabile
  (`sentence_id`, es. `0a`) e la posizione originale.
- Se un campione non espone `all_relevant_sentence_keys`, non è valutabile a
  livello di gold: viene registrato con un motivo esplicito e non produce zeri
  fittizi.
- `ragbench.load_rows()` mantiene le righe originali per l'audit; con
  `unique=True` (default) canonicalizza i task. `load_samples()` offre gli
  stessi dati nello schema normalizzato. Le metriche riportano separatamente
  varianti/righe e task canonici: non sono denominatori intercambiabili.

## GroundTruthAlignmentEngine

`ground_truth.py` è indipendente da LlamaIndex e risolve il problema della
comparabilità tra chunker diversi: gli ID dei chunk cambiano con la
segmentazione, gli ID delle frasi no.

Per ogni domanda il motore:

1. costruisce un indice delle frasi originali con provenienza;
2. allinea ogni chunk alle frasi contenute;
3. distingue match `full`, `partial` e `none`;
4. calcola la copertura delle frasi gold e segnala quelle non mappate;
5. converte un ranking di chunk in un ranking di frasi.

Regole esplicite:

- Solo i match `full` rendono un chunk gold. Un match parziale documenta una
  frase spezzata tra chunk e **non** gonfia il gold chunk-level.
- Nel ranking sentence-level una frase eredita il **miglior rank** (il più
  piccolo) tra i chunk che la contengono; i duplicati vengono rimossi.
- Se una frase gold non è mappata a nessun chunk, viene riportata in
  `unmapped_gold_sentence_ids`; non si ripiega su tutti i chunk della domanda.

## Metriche chunk-level e sentence-level

Ogni valutazione produce due blocchi separati:

- **chunk-level**: unità = chunk; un chunk è gold se contiene almeno una frase
  gold completa;
- **sentence-level**: unità = frase originale; il ranking deriva dai chunk
  recuperati tramite l'engine.

Entrambi i livelli calcolano le stesse metriche:

- Precision@K
- Recall@K
- F1@K
- MRR
- nDCG@K
- MAP@K
- Hit Rate@K

La deduplica avviene prima del calcolo: una stessa unità non viene contata due
volte. I campioni senza annotazioni valide vengono esclusi dall'aggregazione e
conteggiati per motivo (`no_relevant_annotations`, `no_gold_chunk_mapped`,
`no_gold_sentence_mapped`, ...). Le metriche non calcolabili sono `None`, non
`0`.

Metriche RAGAS (import lazy, disattivabili):

- Context Precision
- Context Recall
- Faithfulness
- Answer Relevancy
- Answer Correctness

Prestazioni: latenza totale e per fase (query processing, retrieval, rerank,
generation), CPU/RAM del processo, token recuperati. La memoria GPU è opzionale:
adapter NVIDIA (NVML) e AMD Linux (sysfs), con fallback CPU-safe e valori
`None` quando non disponibili.

## Esperimenti

L'implementazione attiva e il runner sono in `src/ragbench/experiments/`;
`esperimenti/` resta una facade per gli script storici. Le griglie sono nei
file `configs/`. Il benchmark primario usa TechQA e CuAD, confronta le
dimensioni 64/128/256 e registra solo le configurazioni di chunking che
producono almeno 20 chunk per ciascuna domanda. Ogni fase scrive risultati
Parquet e il manifest in `results/experiments/<experiment-id>/`.

Per eseguire o riprendere fasi da script/notebook:

```python
from ragbench import run_benchmark

result = run_benchmark(
    subset="techqa",
    split_role="comparison",
    phases=("chunking", "retrieval"),
    num_samples=0,
)

run_benchmark(
    subset="techqa",
    split_role="comparison",
    phases=("retrieval",),
    experiment_id=result["experiment_id"],
    resume=True,
)
```

Il riepilogo di ogni fase riporta configurazioni eseguite/escluse,
valutabili/non valutabili, K richiesti e copertura del corpus.
`mode: full_factorial` è riservato ma non ancora implementato; il runner lo
rifiuta esplicitamente invece di eseguire una strategia diversa in silenzio.
Il resume riusa gli artifact della stessa fase solo se input e configurazione
corrispondono. Le fasi successive eseguono ancora la pipeline LlamaIndex per
produrre i propri risultati, ma quando esiste un artifact di chunking usano
quella configurazione salvata per creare l'indice senza rechunking. Ranking,
prompt e altri output di fase non sono ancora input nativi delle fasi seguenti.

| Nome CLI | Modulo | Componente variata |
| --- | --- | --- |
| `baseline` | `esperimenti/chunking.py` | Recursive + hybrid + zero-shot |
| `chunking`, `chunking_grid` | `esperimenti/chunking.py` | Fixed, recursive e semantic su 64/128/256 (override con `CHUNK_GRID_SIZES` e `CHUNK_GRID_METHODS`) |
| `retrieval` | `esperimenti/retrieval.py` | Dense, sparse (BM25), hybrid × Top-K per sotto-dataset |
| `reranking` | `esperimenti/reranking.py` | Baseline, cross-encoder e LLM, **stesso candidate pool** |
| `query_processing` | `esperimenti/query_processing.py` | Rewriting, expansion, HyDE, decomposition |
| `prompting` | `esperimenti/prompting.py` | Zero-shot, few-shot, structured, context formatting |
| `composizione`, `best_generation` | `esperimenti/composizione.py` | Tecniche cumulative e configurazione finale |

Il reranking è confrontato a parità di pool: baseline e reranker ricevono gli
stessi `candidate_k` chunk; la baseline prende i primi `top_k`, il reranker
riordina lo stesso pool. La decomposizione è trattata come **query processing**,
non come prompting.

I profili di riferimento sono in `esperimenti/base.py`: TechQA usa recursive 128/26,
Top-10 e pool 20; CuAD recursive 256/51, Top-20 e pool 30. Nello studio long
context il chunker vincente viene forzato con `-Chunker fixed -ChunkSize 256
-ChunkOverlap 51`. Il sweep retrieval usa K=5/10/20 per TechQA e K=5/10/20/30
per CuAD.

Tutti i prompt e le istruzioni di query processing sono in inglese, coerenti con
RAGBench in inglese.

## CLI

```bash
# Elenco dei sotto-dataset
uv run ragbench datasets

# Un esperimento completo
uv run ragbench run --experiment chunking --dataset techqa --split validation --samples 20 --seed 42

# Una singola configurazione, senza RAGAS
uv run ragbench run --experiment reranking --dataset techqa --config cross_encoder_pool20_top10 --no-ragas

# Riprende le configurazioni già completate senza sovrascrivere
uv run ragbench run --experiment retrieval --resume

# Elenco e confronto delle run
uv run ragbench list-runs
uv run ragbench compare --runs <run_id_a> <run_id_b>

# Report di una run
uv run ragbench report --run <run_id>
```

### Studio dedicato alla qualità del chunking

`chunking-study` misura **solo** il chunking: nessun indice vettoriale, nessun
retriever, nessun LLM. Esegue ogni tecnica su più dimensioni, salva le metriche
per task e produce aggregati di dataset, coorte e (per CuAD) aggregati per
contratto e template.

```bash
# Benchmark primario: recursive, 64/128/256, almeno 20 chunk per task
uv run ragbench chunking-study --dataset both --split validation \
  --sizes 64,128,256 --methods recursive \
  --samples 0 --min-chunks 20

# Tecniche alternative, come analisi secondaria
uv run ragbench chunking-study --dataset techqa \
  --sizes 64,128,256 --methods fixed,semantic,sentence

# Prima un campione rapido
uv run ragbench chunking-study --dataset techqa --samples 3 \
  --sizes 64,128 --methods fixed,recursive

# Solo dati, senza report o senza testo dei chunk (per risparmiare spazio)
uv run ragbench chunking-study --dataset cuad --no-report
uv run ragbench chunking-study --dataset cuad --no-chunk-text
```

Output in `results/<dataset>/chunking_study/<timestamp>/`:

- `manifest.json`: griglia, seed, note metodologiche, runtime, errori;
- `task_metrics.csv` / `.jsonl` / `.json`: una riga per (configurazione, task);
- `dataset_aggregates_long.csv` / `.json`: media, mediana, dev. standard,
  P25/P75/P90/P95 e conteggi di task valutabili/non valutabili per metrica;
- `config_summary.csv` / `.json`: riepilogo per configurazione;
- `cohort.json`: soglia dei 20 chunk (ammissibilità, **non** qualità) e coorte comune;
- `chunks.jsonl.gz`: chunk con offset, provenienza e token;
- `runtime.json`: latenza, throughput e picco RAM per configurazione;
- per CuAD: `per_contract.csv` e `per_template.csv`.

Il report finisce in `<studio>/report/`: `relazione.md` (narrativa in italiano),
`rankings.csv`/`.md`, `tables/*`, `figures/*` e `summary.json`.

Per lo split di riferimento sono attese annotazioni gold a livello di frase in
272/304 righe TechQA e 418/510 righe CuAD. Sono conteggi delle annotazioni
originali, non dei task canonici; l'audit distingue inoltre righe con
riferimenti non allineati, conflitti, task canonici e coorte. Ogni confronto
primario usa solo la coorte comune con gold non conflittuale e almeno 20 chunk
in tutte le configurazioni.

Le metriche di retrieval riportano anche il K richiesto, il numero effettivo
di chunk recuperati, la copertura dei chunk e la copertura dei token del corpus.
In questo modo un risultato con pochi candidati disponibili non viene
confuso con un ranking che ha saturato il corpus.

Protocollo TechQA: le due righe per domanda (annotazioni GPT e Claude) sono
trattate come **varianti**, senza unione né voto di maggioranza. Le metriche
gold sono calcolate separatamente per variante; il valore di primo livello è la
media sulle varianti valutabili, mentre `_min`, `_max` e `_range` quantificano
la sensibilità. Gold Span Coverage misura l'unione dei chunk; Gold Span
Integrity misura la presenza integrale in un singolo chunk: sono riportate
entrambe.

Gli script storici restano in `old/` e `scripts/old/`; gli esperimenti esistenti
continuano a funzionare tramite le facade in `esperimenti/`.

## Riproducibilità e run store

Ogni esecuzione crea una directory `results/runs/<run_id>/` con:

- `manifest.json`: dataset, split, seed, campioni, versioni delle librerie,
  commit git, modelli, chunker, retriever, reranker, hash della configurazione;
- `results.json`: metriche aggregate, configurazione, metadati;
- `details.jsonl`: un record per domanda con risposta, chunk recuperati,
  ranking, gold, metriche e latenze;
- `metrics.csv`: riepilogo tabellare compatibile con Pandas/Parquet.

Le run non vengono mai sovrascritte: un `run_id` già esistente produce
`FileExistsError`. `--resume` cerca una run completata con lo stesso hash
semantico di configurazione (senza il fingerprint del codice) e la salta. Per
le run più vecchie l'hash viene ricalcolato dalla `config` nel manifest. I
vecchi JSON/CSV in `results/` vengono mantenuti come export di compatibilità.

### Artefatti intermedi per livello

Oltre alle run, ogni livello salva su disco i propri risultati per domanda in
`results/.artefatti/<livello>/<chiave>.jsonl` (override con
`RAGBENCH_ARTEFATTI_DIR`):

- `retrieval`: query trasformata e pool di candidati (`chunk_id`, punteggio);
- `reranking`: chunk selezionati dopo il reranking;
- `generazione`: risposta e contesto usato.

La chiave è un hash del contenuto degli input (dataset, revision, split,
campioni, chunker, strategia, modelli, prompt) più una versione per livello. Il
livello successivo carica l'artefatto invece di rifare il lavoro: cambiare solo
prompt o reranker riusa il pool di retrieval, mentre se un `chunk_id` non
esiste più l'artefatto viene ignorato e ricalcolato. Le righe sono in JSONL e
l'ultima riga per `sample_id` vince, così un rilancio interrotto si corregge.

I report delle run si generano con `ragbench report --run <run_id>`; i
report dello studio chunking vengono salvati nella directory dello studio.

### Cache dei chunk (CuAD)

CuAD riusa ogni contratto per cinque domande. `src/ragbench/storage/chunk_cache.py` salva su disco
i chunk e i loro embedding con chiave `(testo del documento, chunker,
parametri, modello di embedding)`, in `results/.chunk-cache/`. In
`src/ragbench/integrations/llamaindex/indexing.py` i documenti con lo stesso testo vengono
chunkati una sola volta e i nodi vengono clonati per ogni occorrenza, usando
la provenienza della domanda corrente. Il corpus caricato in Qdrant resta
comunque solo quello della domanda (modalità `per_question`).

L'allineamento frase↔chunk usa tokenizzazione memorizzata e un prefiltro a
n-grammi prima di `SequenceMatcher`: su CuAD riduce il costo di circa 7 volte
senza cambiare la semantica dei match.

### API per script e notebook

L'API pubblica evita di ricostruire a mano loader, documenti, profili e cache.
`build_index()` applica il profilo del subset e riusa automaticamente chunk ed
embedding dei contratti CuAD ripetuti. L'esempio end-to-end usa una domanda
(richiede Qdrant e Ollama attivi):

```bash
uv run python examples/quickstart.py --dataset cuad
```

Le funzioni di componente (`build_retriever`, `build_postprocessors`,
`build_query_transform`, `build_prompt`) e `run_phase()` sono esportate da
`ragbench`; `ragbench_rag` resta disponibile per gli import precedenti.

## Report

`report.py` e `ragbench report/compare` producono:

- riepilogo per run con metriche chunk e sentence separate;
- confronto paired sulle stesse query con bootstrap e intervallo di confidenza
  95%;
- grafici di latenza (istogramma con p50/p95) e metriche retrieval;
- `riepilogo.json`, `riepilogo.csv`, `config.json` e PNG per ogni run.

## Esperimento 6 (storico): metriche di chunking

Lo script è in `old/esperimento_6_chunking_metrics.py`. Esegue **solo**
caricamento, chunking, salvataggio e metriche; non costruisce indici vettoriali
e non esegue retrieval. L'unica eccezione è lo splitter `semantic`, che usa gli
embedding solo per individuare i confini tra chunk.

```bash
uv run python old/esperimento_6_chunking_metrics.py

# intero split dei due subset
NUM_SAMPLES=0 uv run python old/esperimento_6_chunking_metrics.py

# prova rapida sui due subset
RAGBENCH_CONFIGS=techqa,cuad NUM_SAMPLES=5 \
  CHUNK_METHODS=fixed_64_13,recursive_64_13 \
  uv run python old/esperimento_6_chunking_metrics.py
```

Output in `results/chunking/`:

- `chunks/<subset>__<metodo>.jsonl.gz`: un record per chunk con ID, lunghezze,
  `is_gold`, frasi gold contenute e frasi di fallback;
- `sentence_matches/<subset>__<metodo>.jsonl.gz`: per ogni frase, chunk che la
  contengono, `is_contained`/`is_partial`, `is_relevant` vs fallback e
  copertura;
- `per_corpus/<subset>__<metodo>.csv`, `per_corpus.csv`, `riepilogo.csv`,
  `subset_metrics/<subset>.json`, `manifest.json`, `errori.csv`;
- `grafici/`: chunk per corpus, token per chunk, gold vs chunk gold, copertura,
  frammentazione, parole mancanti/extra, tempi, memoria, throughput e heatmap.

Nei subset senza gold a livello di frase, le metriche `gold_*` restano vuote e
si riporta solo `fallback_sentence_coverage`: la conservazione del testo non
viene scambiata per copertura del gold.

## Test

La suite non scarica dataset né modelli e non esegue benchmark lunghi:

```bash
uv run pytest -q
```

Copre campionamento e normalizzazione, alignment engine, metriche note,
ranking sentence-level, cache e chiavi deterministiche, isolamento del
reranking, chunking e provenienza, run store, confronto paired, CLI e un test
end-to-end con chunking reale, valutazione e report su dataset sintetico.

## Limiti noti

- Il retrieval `controlled` filtra per `question_id`, come previsto dalla
  struttura di RAGBench; la modalità `global` esiste ma non è attiva di default.
- Il gold chunk-level dipende dalla presenza di almeno un match pieno di una
  frase gold; chunker molto aggressivi possono produrre `no_gold_chunk_mapped`.
  Il caso viene conteggiato, non corretto con fallback.
- RAGAS richiede Ollama attivo e un modello che rispetti l'output strutturato;
  in caso di errore il benchmark continua e registra `ragas_reason`.
- Il monitoraggio GPU è opzionale: senza `pynvml` o sysfs AMD i campi GPU sono
  `None`.
- Il package include la facciata `ragbench`, i moduli runtime e i livelli;
  la suite verifica gli import pubblici e la costruzione dell'indice in modo
  isolato dai servizi esterni.
- I risultati prodotti con versioni precedenti del codice non sono
  confrontabili con le run attuali: usare solo run con lo stesso manifest e la
  stessa versione.


## Experiment Studio and validation/test protocol

The interactive dashboard is available with the optional dashboard extra:

```bash
uv sync --extra dashboard
uv run ragbench experiment-studio --results-dir results/experiments --config-dir configs --port 8050
```

Open `http://127.0.0.1:8050`. The workspace includes Overview, Experiment
Studio, Validation Lab, Test Results, Pipeline Explorer, DAG / Lineage, Runs,
Artifacts and Settings. The visual system follows the Figma `bench` workspace;
metrics, run state and artifact details are read from persisted manifests and
Parquet outputs.

For the scientific protocol, including the fixed chunker × Dense/BM25/Hybrid
validation panel, immutable validation snapshots and confirmation/test lock,
see [docs/experimental_protocol.md](docs/experimental_protocol.md) and
[docs/multiphase_dashboard.md](docs/multiphase_dashboard.md).

**Current scope boundary:** the fixed panel is Top-10 / candidate-20 and uses
Recall@K or nDCG@K. It is not yet a fixed context-token-budget or evidence-span
benchmark. Context Assembly and End-to-End Evaluation are not yet first-class
executable phases. The dashboard currently reports 95% query-bootstrap CIs for
the fixed retrieval panel and independent validation/test delta CIs; paired
candidate-vs-candidate intervals within validation remain to be exposed.

## Audit e studio RAG-Bench

Audit e studio si eseguono separatamente per subset; i conteggi sintetici
seguenti sono attesi e vanno verificati sulla revisione fissata:

    uv run ragbench audit --dataset techqa --split validation
    uv run ragbench audit --dataset cuad --split validation
    uv run ragbench audit --dataset cuad --split validation --cross-split

    uv run ragbench study --dataset techqa --plan
    uv run ragbench study --dataset cuad --plan

    uv run ragbench study --dataset both --split validation \
      --chunk-sizes 64,128,256 --min-chunks 20 \
      --k-values 1,3,5,10,20 --context-budgets 512,1024,2048 \
      --seed 42 --samples 0

Le nuove identità SHA-256 canonicalizzano TechQA prima del campionamento e conservano le varianti GPT/Claude; le annotazioni in conflitto vengono conservate e messe fuori dalla coorte gold primaria. CuAD mantiene le coppie domanda-contratto e crea hash distinti per contenuto del contratto e domanda-template esatta. Ogni task usa il proprio corpus e la modalità global è rifiutata nello study primario.

La grid chunking primaria usa recursive 64/128/256 con overlap 20%. La coorte comune applica il limite di 20 chunk per task in tutte le dimensioni. Il livello context_budget confronta contesti a budget token fisso, conservando i chunk completi e scartando il primo chunk che supera il limite e quelli successivi.

**Stato:** implementazione incrementale sopra i livelli esistenti. Lo studio
dedicato alla sola qualità del chunking (`chunking-study` + `chunking_report`)
è implementato e copre griglia multi-tecnica, metriche per task, aggregati,
coorte, sensibilità TechQA, aggregati CuAD per contratto/template, figure e
relazione. Restano da completare/validare lo sweep multi-modello degli
embedding e l'esecuzione delle coorti secondarie del protocollo completo.
