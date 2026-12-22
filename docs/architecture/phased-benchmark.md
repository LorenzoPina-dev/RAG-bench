# Architettura del benchmark multi-fase

## Obiettivo

RAG-Bench esegue esperimenti RAG come una pipeline di fasi indipendenti, collegate da artefatti persistiti e verificabili. Una fase non deve rifare il lavoro di quelle precedenti e non deve attribuirsi metriche che appartengono a uno strato successivo.

La pipeline canonica è:

```text
Dataset / task cohort
       |
       v
   CHUNKING -------> chunk artifacts
       |
       v
   EMBEDDING ------> corpus vectors
       |
       +-------------------------------+
       |                               |
       v                               v
 QUERY PROCESSING                original query
       |                               |
       +---------------+---------------+
                       |
                       v
                    RETRIEVAL -------> complete candidate pool + ranking
                       |
                       v
                    RERANKING -------> ranking before / after + deltas
                       |
                       v
                  PROMPTING / GENERATION
                                     |
                                     v
                          prompt + context + answer
```

Query processing non dipende dai chunk e può essere eseguito indipendentemente. Nel runner staged viene eseguito prima delle fasi che aprono i rami di configurazione: ogni trasformazione viene calcolata una sola volta per task sulla domanda originale. Non costruisce indici e non carica vettori. Le sue configurazioni non vengono moltiplicate per il grid di chunking e non producono rami upstream. Embedding e query processing condividono la coorte, ma non si chiamano a vicenda.

## Contratti delle fasi

### 1. Chunking

**Input:** task della coorte selezionata, documenti sorgente e annotazioni gold.

**Responsabilità:** applicare ogni configurazione di segmentazione, conservare la provenienza e calcolare esclusivamente metriche di chunking.

**Artefatti principali:**
- `chunking/chunks.parquet`: chunk, testo, `chunk_id`, `task_id`, `question_id`, documento sorgente, offset e parametri del chunker.
- `chunking/eligibility.parquet`: eleggibilità di ogni configurazione rispetto al minimo di chunk per task.
- `chunking/configuration_summary.parquet`: sintesi di configurazione, costi e statistiche di segmentazione.
- `chunking/metrics.parquet`: metriche a livello di task/configurazione.
- Artefatti per configurazione `chunks_<configuration_id>`, `metrics_<configuration_id>`, `eligibility_<configuration_id>` e `summary_<configuration_id>`, usati per resume senza rifare le configurazioni già completate.

**Metriche:** numero e dimensione dei chunk, copertura e integrità del gold, integrità in un singolo chunk, frammentazione, interruzione dei confini, duplicazione e ridondanza da overlap, copertura del testo sorgente. La selezione primaria usa `gold_span_integrity_single_chunk`; non usa nDCG, Recall o metriche di retrieval.

**Divieti:** niente embedding downstream, indice Qdrant, retrieval, reranking, prompting, generazione o RAGAS. L'unica inferenza di embedding ammessa è quella interna a un chunker semantico; il suo tempo e il numero di inferenze sono riportati separatamente. La cache riusa testo segmentato e offset dei documenti identici, ricostruendo la provenienza per ogni task.

### 2. Embedding

**Input:** artefatto dei chunk selezionato. Il modello è quello dichiarato nella configurazione dell'esperimento; nel benchmark corrente la fase espone intenzionalmente una sola configurazione/modello.

**Responsabilità:** materializzare un vettore per ciascun `chunk_id` persistito.

**Artefatti principali:**
- `embedding/vectors.parquet`: `chunk_id`, `task_id`, modello, vettore, dimensione e norma.
- `embedding/configuration_summary.parquet`: dimensioni, conteggi, cache hit, testi computati, throughput e latenza.
- `embedding/metrics.parquet`: diagnostica per task.

**Metriche:** vettori non validi, dimensioni, norme, tempo di inferenza, throughput e utilizzo della cache. Queste diagnostiche non sono una misura sufficiente della qualità semantica del modello. La qualità d'uso dei vettori viene misurata nella fase retrieval.

**Divieti:** niente ricerca, ranking, reranking o generazione. I vettori del corpus non vengono ricalcolati dall'indice downstream. La cache viene aggiornata a ogni batch; se l'artefatto vettoriale è già stato scritto, un resume lo riutilizza.

### 3. Query processing

**Input:** domanda originale e configurazione del trasformatore.

**Responsabilità:** rewriting, expansion, HyDE o decomposition della query. La fase restituisce la query trasformata e le eventuali sotto-domande.

**Artefatti principali:**
- `query_processing/transformed_queries.parquet`: domanda originale, query trasformata, sotto-domande, esito ed eventuale errore.
- `query_processing/configuration_summary.parquet` e `query_processing/metrics.parquet`.

**Metriche:** tasso di trasformazione riuscita, latenza e diagnostiche lessicali come il rapporto di espansione. Una trasformazione riuscita non è necessariamente una trasformazione utile. L'utilità semantica viene confrontata nella fase retrieval con la stessa coorte e lo stesso corpus per task.

**Divieti:** niente embedding dei chunk, indice, retrieval, reranking o generazione. La decomposition è una trasformazione della domanda e appartiene qui, non alle strategie di prompting.

I checkpoint di query processing sono persistiti per configurazione e aggiornati ogni 25 task; al resume vengono riprese soltanto le task mancanti.

### 4. Retrieval

**Input obbligatori:** artefatto chunk selezionato e artefatto embedding corrispondente. Query processing è opzionale per il retrieval. Nel runner staged il retrieval usa il baseline deterministico `none` quando è disponibile; le altre configurazioni QP restano risultati indipendenti e non vengono incrociate con il grid retrieval.

**Responsabilità:** eseguire le strategie di ricerca e produrre il pool completo di candidati e il ranking iniziale.

**Artefatti principali:**
- `retrieval/rankings.parquet`: candidati ordinati, punteggi e identificativi.
- `retrieval/retrieved_chunks.parquet`: risultati selezionati dal retrieval.
- `retrieval/metrics.parquet`: metriche di ranking, recall, precision, MRR, MAP, hit rate, copertura e diagnostiche del pool.

**Vincolo di isolamento:** ogni domanda cerca esclusivamente nel corpus associato al proprio task. Non è ammesso il retrieval globale sull'insieme dei documenti del benchmark. Il filtro del task è parte del contratto sperimentale, non una semplice ottimizzazione.

Il retrieval usa un candidate pool fisso di 20 chunk per task (`candidate_k=20`) per tutte le strategie; `top_k` resta la dimensione del risultato baseline valutato nella fase retrieval. `candidate_pool.parquet` e `rankings.parquet` conservano i candidati ordinati completi, mentre `retrieved_chunks.parquet` conserva il taglio baseline. Il reranking riceve sempre il candidate pool identico e varia solo algoritmo/modello e `final_k`: non può cambiare la ricerca a monte né sweepare un `candidate_k` che non controlla.

### 5. Reranking

**Input:** ranking/candidate pool persistito dalla fase retrieval e chunk corrispondenti.

**Responsabilità:** riordinare gli stessi candidati con la configurazione di reranking.

**Artefatti principali:**
- `reranking/rankings_before.parquet`
- `reranking/rankings_after.parquet`
- `reranking/metrics.parquet`, con metriche pre/post e delta.

**Divieti:** non richiama il retriever e non crea una nuova ricerca. Il candidate pool deve provenire dall'artefatto retrieval selezionato. Se l'artefatto manca o non è compatibile, la fase fallisce esplicitamente.

### 6. Prompting / generation

**Input:** risultati selezionati dal reranking, contesto e domanda originale/trasformata.

**Responsabilità:** costruire il prompt e generare la risposta; valutare la risposta rispetto al riferimento e, quando abilitato, con metriche RAGAS.

**Artefatti principali:** prompt, contesto effettivamente inviato al modello, risposta, metriche di generazione e valutazioni.

**Divieti:** non esegue nuovamente retrieval o reranking. La selezione dei chunk deve provenire da `rankings_after.parquet`.

La gestione del budget del contesto rimane una trasformazione successiva al reranking nell'esecuzione di prompting; può essere promossa a fase autonoma in un'estensione dedicata, se si decide di studiarne separatamente i parametri.

## Identità, provenienza e selezione

Ogni artefatto è registrato nello store dell'esperimento con:
- fase e nome dell'artefatto;
- identificativo della configurazione;
- identificativi degli artefatti di input;
- stato e metadati della fase;
- sintesi in `summary.json`.

Gli artefatti finali sono scritti come Parquet e indicizzati nei metadati dello store. Le fingerprint degli input identificano contenuto sorgente, dataset, revisione e modello pertinente, non soltanto i `task_id`: chunking include documenti e varianti gold, query processing include la domanda e il modello LLM. In questo modo una modifica al corpus invalida chunking e gli strati downstream, ma non invalida inutilmente la trasformazione della stessa domanda. Il downstream valida inoltre la provenienza: per esempio, il set di vettori deve corrispondere esattamente agli stessi `chunk_id` dell'artefatto chunk selezionato. Una mancata corrispondenza genera un errore, non un fallback silenzioso.

Le modalità di selezione upstream (`top`, `best_k`, `all`) si applicano solo alle fasi che creano rami: chunking, embedding, retrieval, reranking e prompting. Query Processing è escluso da questo insieme: tutte le sue configurazioni vengono eseguite e conservate senza ranking di vincitori. Il ranking delle fasi selezionabili usa il contratto metrico dichiarato e un insieme comune di task valutabili; le parità sono risolte deterministicamente tramite l'identificativo della configurazione. Il branching crea store isolati e riutilizza gli artefatti completati per contenuto/provenienza.

Metriche e obiettivi restano distinti:
- chunking: preservazione del gold e struttura dei chunk;
- embedding: integrità e costi dei vettori; un solo modello nel setup corrente;
- query processing: successo e costo operativo, riportati come livello autonomo;
- retrieval/reranking: metriche di ranking;
- generation: metriche di risposta.

## Annotazioni gold

Una task corrisponde alla domanda normalizzata e al relativo corpus. I gold GPT e Claude restano due varianti distinte:
- ciascuna variante è valutata separatamente;
- non si costruisce l'unione dei due set;
- una task è valutabile se almeno una variante contiene gold;
- una variante vuota non invalida l'altra;
- un fallimento di allineamento è registrato come diagnostica/metriche non recuperate, non come motivo per eliminare una task con gold presente.

Le metriche `by_annotator` restano disponibili per analizzare accordo e differenze fra annotatori. Le metriche aggregate usate per la selezione non modificano mai i gold originali.

## Split e confronto

La selezione delle configurazioni si esegue sullo split di confronto/esplorazione previsto dalla configurazione. Lo split di conferma deve rimanere intatto fino alla valutazione finale della pipeline scelta. Le configurazioni vanno confrontate sulla stessa coorte di task; non si devono confrontare medie calcolate su insiemi di task diversi senza dichiararlo.

## Orchestrazione

Per eseguire la pipeline a fasi con branching:

```python
from ragbench.experiments.multiphase import run_benchmark_candidates
from ragbench.experiments.upstream_selection import SelectionPolicy

result = run_benchmark_candidates(
    subset="techqa",
    split_role="comparison",
    selection={
        "chunking": SelectionPolicy(mode="best_k", k=3),
        "retrieval": SelectionPolicy(mode="top"),
        "reranking": SelectionPolicy(mode="best_k", k=2),
    },
)
```

Le fasi da eseguire sono configurate in `configs/experiments/full_pipeline.yaml`; le griglie sono nei file `configs/<phase>/default.yaml`. Il runner rifiuta input downstream mancanti o non coerenti, invece di ricostruire automaticamente una fase upstream.

Per riprendere uno stesso esperimento si usa il suo `experiment_id` con `resume=True`. Il resume richiede che gli identificativi e la provenienza degli input coincidano con quelli del run interrotto.

## Nota metodologica

Una fase isolata migliora la leggibilità del benchmark, ma non rende automaticamente ogni configurazione scientificamente confrontabile. Per ogni confronto vanno mantenuti fissi coorte, corpus per task, budget/parametri non oggetto dello sweep, modelli e candidati quando richiesto. Le metriche proxy di embedding o query processing non devono essere presentate come giudizi di qualità semantica; questa qualità va valutata nel retrieval/generation successivo.
