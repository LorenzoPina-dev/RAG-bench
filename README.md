# RAGBench-RAG

Benchmark sperimentale per confrontare componenti e strategie di sistemi
Retrieval-Augmented Generation (RAG) sul dataset
[`rungalileo/ragbench`](https://huggingface.co/datasets/rungalileo/ragbench).

Il progetto mantiene fissi modello di embedding (`BAAI/bge-small-en-v1.5`),
modello LLM (`qwen3.5:9b` via Ollama) e infrastruttura (Qdrant + LlamaIndex),
variando una componente alla volta:

| Esperimento | Componenti confrontate |
| --- | --- |
| `esperimento_0_baseline.py` | Pipeline baseline: recursive chunking, hybrid retrieval, top-5, zero-shot |
| `esperimento_1_chunking.py` | Fixed-size, recursive, sentence-based, semantic |
| `esperimento_2_retrieval.py` | Dense, sparse (BM25), hybrid × Top-K (3, 5, 10) |
| `esperimento_3_reranking.py` | Baseline, cross-encoder, LLM-based reranking |
| `esperimento_4_query_processing.py` | Baseline, query rewriting, query expansion, HyDE |
| `esperimento_5_prompting.py` | Zero-shot, few-shot, prompt strutturato, query decomposition |

## Requisiti

- Python 3.12 e [uv](https://docs.astral.sh/uv/)
- Qdrant in esecuzione su `localhost:6333`
- Ollama in esecuzione su `localhost:11434` con il modello `qwen3.5:9b`

```bash
uv sync
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
ollama pull qwen3.5:9b
ollama serve
```

La generazione viene eseguita da Ollama sulla GPU. Su GPU AMD (es. Radeon RX
7700 XT / 7800 XT) Ollama usa ROCm; verificare con:

```bash
ollama ps
```

Se il modello è caricato in VRAM il campo `size_vram` coincide con `size`.
Il modello di embedding e il cross-encoder girano su CPU (PyTorch installato è
la build CUDA); è possibile sostituire PyTorch con la build ROCm se serve
accelerare anche l'embedding.

## Configurazione

Le impostazioni si controllano tramite variabili d'ambiente (vedi `config.py`):

| Variabile | Default | Descrizione |
| --- | --- | --- |
| `NUM_SAMPLES` | `20` | Numero di domande RAGBench da valutare |
| `RAGBENCH_CONFIG` | `covidqa` | Sotto-dataset RAGBench |
| `RAGBENCH_SPLIT` | `test` | Split del dataset |
| `LLM_MODEL` | `qwen3.5:9b` | Modello Ollama |
| `LLM_THINKING` | `false` | Disabilita il reasoning del modello |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Modello di embedding |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Endpoint Qdrant |
| `RAGAS_ENABLED` | `true` | Abilita le metriche RAGAS |
| `RAGAS_BATCH_SIZE` | `4` | Batch size della valutazione RAGAS |
| `RAGAS_MAX_TOKENS` | `4096` | Token massimi per le chiamate RAGAS |
| `RESULTS_DIR` | `results` | Cartella dei risultati |

Esempio rapido senza valutazione generativa:

```bash
NUM_SAMPLES=2 RAGAS_ENABLED=0 uv run esperimento_0_baseline.py
```

## Esecuzione

Tutti gli esperimenti in sequenza:

```bash
uv run run_all.py
```

Oppure un singolo esperimento:

```bash
uv run esperimento_2_retrieval.py
```

Generare/aggiornare tabelle e grafici dai risultati esistenti:

```bash
uv run report.py
```

## Corpus e ground truth

Per ogni domanda RAGBench i 4 documenti sorgente vengono **uniti in un unico
corpus** (`[DOC i] ...`) e poi sottoposti a chunking. Ogni chunk riceve un ID
deterministico (`q<id>_c<n>`).

I chunk gold non sono più identificati a livello di documento intero: si usano i
campi `documents_sentences` e `all_relevant_sentence_keys` del dataset. Un
chunk è considerato gold se contiene almeno una frase presente in
`all_relevant_sentence_keys`. Le metriche di retrieval sono quindi calcolate a
livello di chunk (deduplicati).

Durante la valutazione il retrieval è filtrato per `question_id`, così la query
viene eseguita sul corpus della domanda corrispondente (come previsto dalla
struttura di RAGBench).

## Metriche

Retrieval (su chunk gold, deduplicati):

- Precision@K
- Recall@K
- MRR
- NDCG@K

Qualità del contesto e generazione (RAGAS):

- Context Precision
- Context Recall
- Faithfulness
- Answer Relevancy
- Answer Correctness

Performance:

- latenza media, minima e massima
- uso CPU del processo
- memoria GPU (NVIDIA via NVML, AMD via sysfs `mem_info_vram_used`)

## Output

Per ogni configurazione vengono salvati:

- `results/<esperimento>__<config>.json`: metriche aggregate, configurazione,
  dettagli per domanda (risposta generata, documenti recuperati, rilevanti).
- `results/<esperimento>.csv`: una riga per configurazione.
- `results/riepilogo.csv`: tutte le configurazioni.
- `results/<esperimento>_retrieval.png` e `_ragas.png`: grafici a barre.

## Note

- La valutazione RAGAS usa il modello via endpoint OpenAI-compatible di Ollama
  con `reasoning_effort="none"`, per evitare che il reasoning del modello
  consumi i token e rompa il parsing delle risposte strutturate.
- Un run completo (24 configurazioni × 20 domande) è costoso: usare
  `NUM_SAMPLES` per ridurre i campioni durante lo sviluppo.
- I documenti di `covidqa` sono brevi (~100 parole): per rendere confrontabili
  le strategie di chunking, l'esperimento 1 usa chunk da 64 token con overlap 16.
- Il matching frase→chunk è testuale (con normalizzazione whitespace e fallback
  su prefisso). Se una frase gold non viene trovata in nessun chunk, la domanda
  fa fallback a tutti i chunk della domanda (caso raro, segnalabile nei risultati).
