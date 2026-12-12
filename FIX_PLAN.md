# RAG-bench refactor/fix plan (working memory)

## Regole di lavoro

> Nota: documento storico del layout precedente. Per i percorsi correnti usare
> [docs/AI_DEBUG_INDEX.md](docs/AI_DEBUG_INDEX.md).

- Branch: refactor/benchmark-v2 (no push/main)
- Non riscrivere da zero. Correggere in modo mirato.
- Dopo ogni punto: test mirati, aggiornare questo file, poi passare al successivo.
- Niente download dataset/modelli pesanti nei test. No benchmark lunghi.
- Obiettivo Linux (no ottimizzazione Windows-specifica).

## Audit (verificato)
- [x] `data.py`: usa `rungalileo/ragbench` (prompt indica galileo-ai/ragbench; entrambi esistono). Sampling prende i primi N (`select(range(...))`), no seed. Nessuna normalizzazione schema `DatasetSample`. Fallback gold: se match frase fallisce usa tutti i chunk della domanda (`estrai_gold_chunk_ids`) e se mancano relevant keys usa tutte le frasi come fallback (gonfia). `corrispondenza_frase` accetta `parziale` come gold (`contenuta or parziale`). Matching solo testuale.
- [x] `chunking.py`: splitters custom ok per budget token. Sentence window espone finestra. Manca provenance esplicita completa richiesta (sentence_ids mappati per chunk non salvati nei metadata; manca componente indipendente GroundTruthAlignmentEngine). `assegna_chunk_ids` in data.py (ok) ma non c'è mapping sentence->chunk stabile.
- [x] `metrics.py`: metriche retrieval solo precision/recall/mrr/ndcg@K su chunk IDs. Nessun MAP/HitRate, nessuna sentence-level, nessun ir-measures. `estrai_relevant_ids` delega a data (chunk-level). RAGAS ok ma dipende da stack; profiler GPU usa pynvml+sysfs linux ma pynvml è dipendenza hard e import può essere problematico; nessun adapter/gestione CPU-only pulita; metriche performance mancanti (indexing/embedding/rerank separated tokens/index size etc.). `performance` riporta delta, non separa fasi.
- [x] `framework_base.py`: dense usa Qdrant+FastEmbed BM25 hybrid interno; sparse usa BM25Retriever in-memory da nodi. No schema risultati retrieval comune. Ricrea BM25Retriever per domanda in pipeline. `costruisci_indice` cancella collection se esiste e crea nome random; no caching. cross-encoder hardcoded device cpu. Query transform/prompting mescolati (decomposition in prompting).
- [x] `runner.py`: confronto metriche solo chunk-level. Salvataggio sovrascrive/append CSV senza run_id/manifest completo. Nessun resume. RAGAS batch size da config. Estrae k_domanda=min(k,n_chunk_domanda). Nessuna registrazione campioni non valutabili.
- [x] `esperimento_3_reranking.py`: baseline top3 vs reranker top10->3 (candidate pool diverso) => confronto non isolato.
- [x] `esperimento_4_query_processing.py`: manca decomposition/step-back/sub-question come query-processing confrontabile in modo tracciato; ok per rewriting/expansion/hyde ma va reso tracciabile.
- [x] `esperimento_5_prompting.py`: include `decomposition` (SubQuestionQueryEngine modifica retrieval) => mescola prompting e query processing.
- [x] `report.py`: aggrega per media semplice, no std/mediana/percentili/coverage/non-evaluable/bootstrap/paired. Grafici basati su JSON in results root. Nessuna distinzione controlled/global.
- [x] `pyproject.toml`: entrypoint `ragbench_rag:main` punta a placeholder. Dipendenze mancanti (ir-measures, pytest, pyyaml/python-dotenv eventualmente non serve, flashrank opzionale?). `pynvml` hard dep; `qdrant-client` diretto ma anche tramite llama-index. `scikit-learn`/`sentence-transformers` presenti.
- [x] `src/ragbench_rag/__init__.py`: placeholder.
- [x] Nessun test.
- [x] README obsoleto rispetto a metriche/ground truth/reproducibility.
- [x] `esperimento_6_chunking_metrics.py`: usa vecchio matching (`corrispondenza_frase` parziale) e logica propria; va riallineato al nuovo ground truth engine.
- [x] `config.py`: OPENSSL_CONF hardcoded to /dev/null (rompe su Linux) - da rendere sicuro/non dannoso; default split test; NUM_SAMPLES 20.

## Piano punti (da fare in ordine)

### P1 - Fondazioni: config/dataset loader normalizzato + sampling deterministico + split
- [x] Aggiornare `config.py` (HF dataset id default `galileo-ai/ragbench`, seed, split default validation per tuning, parametri run/results, controlled mode flag, OPENSSL_CONF solo se necessario).
- [x] Riscrivere/estendere `data.py` con `DatasetSample` normalizzato, loader robusto, mapping documenti/sentenze con `sentence_id` stabili, sampling deterministico con seed, selezione split/config, nessun fallback che rende tutto gold.
- [x] Test mirati: normalizzazione, seed deterministico, campi mancanti, multi-doc.
Stato: FATTO

### P2 - Ground Truth Alignment Engine (priorità massima)
- [x] Nuovo modulo `ground_truth.py` (o simile) indipendente da LlamaIndex.
- [x] Costruire indice frasi per documento/domanda; mappare chunk->sentence_ids con match normalizzato robusto; segnalare unmatched; calcolare coverage.
- [x] Esporre API per chunk-level e sentence-level gold/ranking.
- [x] Aggiornare `chunking.py`/`data.py` metadata chunk (sentence_ids, positions, chunker/config) senza rompere pipeline.
- [x] Test: mapping esatto, frase spezzata, duplicati, due chunker stesso contenuto => sentence-level equivalente.
Stato: FATTO

### P3 - Metriche retrieval corrette (chunk-level + sentence-level)
- [x] Rifare `metrics.py`: ir-measures per metriche quando possibile (o implementazione corretta verificata), supporto Recall/Precision/MRR/nDCG/MAP/HitRate@K, formati qrels/run.
- [x] Separare chunk-level vs sentence-level evaluation; no mixing.
- [x] Gestire campioni non valutabili (null + reason), no 0 fittizi.
- [x] Test metriche su casi noti.
Stato: FATTO

### P4 - Retrieval/runner: schema comune, controlled retrieval esplicito, caching BM25, no rebuild inutili
- [x] Uniformare risultati retrieval (`RetrievedChunk`/dict comune).
- [x] Rendere `controlled_retrieval` esplicito; predisporre interfaccia `global_retrieval` (disabilitata se corpus non verificabile).
- [x] Caching BM25/index per domanda/config; invalidazione chiave deterministica.
- [x] Separare latenze (retrieval/rerank/generation).
- [x] Test retrieval filters/dedup/schema.
Stato: FATTO

### P5 - Correzione esperimenti (baseline/reranking/query processing/prompting/chunking)
- [x] Baseline stabile e documentata.
- [x] Exp1 chunking: parametri reali, sentence IDs nei metadata, usa nuovo alignment.
- [x] Exp2 retrieval: stessi set query, schema comune.
- [x] Exp3 reranking: stesso candidate pool (retrieve topN una volta; baseline=topM of same pool; reranker reranks same pool then topM). Registra latenze separate.
- [x] Exp4 query processing: rewriting/expansion/HyDE/decomposition/sub-question; traccia query trasformata.
- [x] Exp5 prompting: solo prompting (zero/few/structured/context formatting), stessa config retrieval; rimuovere decomposition da prompting.
- [x] Aggiornare `esperimento_6_chunking_metrics.py` al nuovo engine.
- [x] Aggiornare `run_all.py`.
Stato: FATTO

### P6 - Riproducibilità/run store/CLI
- [x] `run_id`, manifest config, git commit, versions, save JSONL/JSON/CSV compat; no overwrite; resume.
- [x] CLI reale (`ragbench-rag ...`) con list datasets/run/compare/report.
- [x] Sistemare `pyproject.toml`/entrypoint/deps (pytest, ir-measures ecc., rendere opzionali GPU-specific).
Stato: FATTO

### P7 - Report/statistica
- [x] Report con mean/std/median/percentili latenza, n valutate/non valutabili, coverage.
- [x] Grafici richiesti; confronto per subset; no aggregazione indiscriminata.
- [x] Distinguere chunk vs sentence e controlled vs global.
Stato: FATTO

### P8 - Test, verifica end-to-end, docs
- [x] pytest suite (dataset/chunking/retrieval/metrics/reranking/riproducibilità/integration mock).
- [x] Eseguire test.
- [x] Smoke benchmark ridotto end-to-end (mock/senza modelli pesanti).
- [x] Aggiornare README.
- [x] Report finale.
Stato: FATTO

## Note verifiche
- Suite pytest: 45 test verdi (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 D:\anaconda\python.exe -m pytest tests -q`).
- Integration test: dataset sintetico, chunking reale, alignment, valutazione, run store, resume lookup, report e CSV.
- `py_compile` pulito su config/data/chunking/ground_truth/metrics/retrieval/cache/runs/runner/framework_base/report/experiments/CLI/exp6.
- `uv lock` risolve 196 pacchetti (flashrank-rerank corretto, ir-measures, pytest, plotly).
- README riscritto con architettura, dataset, alignment, metriche chunk/sentence, CLI, run store, limiti.
- Nota: wheel installata fuori dal repo non include i moduli top-level; entry point valido in editable/uv dal repository.


