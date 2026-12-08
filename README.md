# RAGBench-RAG

Framework riproducibile per confrontare componenti di pipeline RAG sul
dataset [`galileo-ai/ragbench`](https://huggingface.co/datasets/galileo-ai/ragbench):
chunking, retrieval, reranking, query processing, prompting, valutazione RAGAS
e monitoraggio delle prestazioni.

Lo stack resta quello del progetto originale: Python, LlamaIndex, Hugging Face
Datasets, Qdrant, Ollama, Sentence Transformers/FlashRank, RAGAS, `ir-measures`,
Pandas e Matplotlib. Non vengono introdotti LangChain, Haystack o LangGraph.

L'idea centrale è variare **una sola componente alla volta** mantenendo fissi
dataset, campioni, corpus, modello di embedding, LLM e infrastruttura.

## Architettura

| Modulo | Responsabilità |
| --- | --- |
| `config.py` | Configurazione via variabili d'ambiente, default e costanti |
| `data.py` | Loader normalizzato (`DatasetSample`), campionamento deterministico, documenti e frasi originali |
| `ground_truth.py` | `GroundTruthAlignmentEngine`: mapping stabile frase ↔ chunk, copertura e provenienza |
| `chunking.py` | Factory degli splitter e conteggio token tiktoken |
| `retrieval.py` | Schema comune `RetrievedChunk` per dense, sparse, hybrid e reranked |
| `cache.py` | Chiavi deterministiche per indici e cache BM25 |
| `framework_base.py` | Indice Qdrant, retriever, reranker, query transform, prompt, modelli lazy |
| `runner.py` | `PipelineRAG`, esecuzione per domanda e orchestrazione della valutazione |
| `metrics.py` | Metriche chunk/sentence, RAGAS lazy, profiler CPU/GPU opzionale |
| `experiments.py` | Configurazioni degli esperimenti e resume |
| `runs.py` | Run ID, manifest, persistenza senza overwrite, ricerca run completate |
| `report.py` | Riepiloghi, confronti paired con bootstrap, grafici |
| `src/ragbench_rag/cli.py` | Entry point `ragbench-rag` |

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

Le impostazioni si controllano tramite variabili d'ambiente (vedi `config.py`):

| Variabile | Default | Descrizione |
| --- | --- | --- |
| `RAGBENCH_DATASET_ID` | `galileo-ai/ragbench` | Dataset Hugging Face |
| `RAGBENCH_CONFIG` | `covidqa` | Sotto-dataset RAGBench |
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
| `RAGAS_BATCH_SIZE` | `4` | Batch size RAGAS |
| `RAGAS_MAX_TOKENS` | `4096` | Token massimi per le chiamate RAGAS |
| `RESULTS_DIR` | `results` | Cartella dei risultati |
| `RUNS_DIR` | `results/runs` | Cartella delle run |
| `RAGBENCH_CONFIGS` | tutti i subset | Lista separata da virgole per l'esperimento 6 |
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

| Nome CLI | Componente variata |
| --- | --- |
| `baseline` | Recursive 512/102, hybrid retrieval, top-5, zero-shot |
| `chunking` | Fixed, recursive, sentence window, semantic, hierarchical |
| `retrieval` | Dense, sparse (BM25), hybrid × Top-K (3, 5, 10) |
| `reranking` | Baseline, cross-encoder, FlashRank, LLM, **stesso candidate pool** |
| `query_processing` | Rewriting, expansion, HyDE, decomposition |
| `prompting` | Zero-shot, few-shot, structured, context formatting |

Il reranking è confrontato a parità di pool: baseline e reranker ricevono gli
stessi `candidate_k` chunk; la baseline prende i primi `top_k`, il reranker
riordina lo stesso pool. La decomposizione è trattata come **query processing**,
non come prompting.

Tutti i prompt e le istruzioni di query processing sono in inglese, coerenti con
RAGBench in inglese.

## CLI

```bash
# Elenco dei sotto-dataset
uv run ragbench-rag datasets

# Un esperimento completo
uv run ragbench-rag run --experiment chunking --dataset covidqa --split validation --samples 20 --seed 42

# Una singola configurazione, senza RAGAS
uv run ragbench-rag run --experiment reranking --config cross_encoder_pool10_top3 --no-ragas

# Riprende le configurazioni già completate senza sovrascrivere
uv run ragbench-rag run --experiment retrieval --resume

# Elenco e confronto delle run
uv run ragbench-rag list-runs
uv run ragbench-rag compare --runs <run_id_a> <run_id_b>

# Report di una run
uv run ragbench-rag report --run <run_id>
```

Gli script storici (`esperimento_0_baseline.py`, ...,
`esperimento_5_prompting.py`) restano disponibili come wrapper sottili di
`experiments.esegui_esperimento`.

## Riproducibilità e run store

Ogni esecuzione crea una directory `results/runs/<run_id>/` con:

- `manifest.json`: dataset, split, seed, campioni, versioni delle librerie,
  commit git, modelli, chunker, retriever, reranker, hash della configurazione;
- `results.json`: metriche aggregate, configurazione, metadati;
- `details.jsonl`: un record per domanda con risposta, chunk recuperati,
  ranking, gold, metriche e latenze;
- `metrics.csv`: riepilogo tabellare compatibile con Pandas/Parquet.

Le run non vengono mai sovrascritte: un `run_id` già esistente produce
`FileExistsError`. `--resume` cerca una run completata con lo stesso hash di
configurazione e la salta. I vecchi JSON/CSV in `results/` vengono mantenuti
come export di compatibilità.

## Report

`report.py` e `ragbench-rag report/compare` producono:

- riepilogo per run con metriche chunk e sentence separate;
- confronto paired sulle stesse query con bootstrap e intervallo di confidenza
  95%;
- grafici di latenza (istogramma con p50/p95) e metriche retrieval;
- `riepilogo.json`, `riepilogo.csv`, `config.json` e PNG per ogni run.

## Esperimento 6: metriche di chunking su tutti i subset

`esperimento_6_chunking_metrics.py` esegue **solo** caricamento, chunking,
salvataggio e metriche; non costruisce indici vettoriali e non esegue retrieval.
L'unica eccezione è lo splitter `semantic`, che usa gli embedding solo per
individuare i confini tra chunk.

Ora usa gli stessi campioni normalizzati e lo stesso
`GroundTruthAlignmentEngine` delle metriche di retrieval, quindi la definizione
di frase contenuta è una sola in tutto il progetto.

```bash
uv run esperimento_6_chunking_metrics.py

# intero split di tutti i subset
NUM_SAMPLES=0 uv run esperimento_6_chunking_metrics.py

# prova rapida su due subset
RAGBENCH_CONFIGS=delucionqa,hotpotqa NUM_SAMPLES=5 \
  CHUNK_METHODS=fixed_64_16,sentence_window_1 \
  uv run esperimento_6_chunking_metrics.py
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
- Il pacchetto installato come wheel include solo `ragbench_rag`; i moduli
  storici vivono nella root del repository. L'entry point funziona quindi in
  modalità editable/uv dal repository.
- I risultati prodotti con versioni precedenti del codice non sono
  confrontabili con le run attuali: usare solo run con lo stesso manifest e la
  stessa versione.
