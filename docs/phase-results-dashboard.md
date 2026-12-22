# Risultati intermedi per fase

La pagina **Risultati per fase** legge lo snapshot dell'esperimento e gli artefatti Parquet già persistiti. Non ricalcola embedding, retrieval o metriche e non considera completata una configurazione solo perché esistono artefatti di input.

## Disponibilità e aggiornamento

- Chunking, embedding, query processing, retrieval, reranking e generazione hanno una scheda dedicata.
- Gli artefatti diventano visibili quando la relativa configurazione registra gli output metrici nello store.
- Durante un esperimento attivo la pagina rilegge lo snapshot ogni 5 secondi. È disponibile anche l'aggiornamento manuale.
- Una configurazione in esecuzione o in attesa non viene inserita nel ranking come se avesse ottenuto un punteggio.
- La tabella mostra stato, numero di task che hanno prodotto metriche, metrica primaria, tempo e motivi di skip/errore, quando registrati.

## Grafici

### Chunking
- Ranking sulla Gold Span Integrity in un singolo chunk; le configurazioni non idonee restano distinguibili e non vanno confuse con risultati validi.
- Copertura dell'unione dei chunk, integrità totale e integrità in un singolo chunk.
- Frammentazione, tagli delle frasi sui confini e duplicazione delle evidenze.
- Numero medio di chunk, lunghezza media, ridondanza e tempo di esecuzione.
- GPT e Claude restano serie distinte: non si fondono annotazioni discordanti.

### Embedding, query processing, retrieval, reranking e generazione
- Ranking della metrica primaria dichiarata per la fase.
- Confronto di una metrica diagnostica selezionabile, con media e deviazione standard sui task.
- Box plot dei valori per task, per individuare varianza e outlier.
- Tempo registrato per configurazione.

## Come leggere le metriche

- **Media e box plot** descrivono aspetti diversi: una media elevata può nascondere task che falliscono.
- **Task con metriche / task totali** segnala copertura incompleta; confrontare medie con numerosità diverse richiede cautela.
- **Retrieval e reranking** vanno confrontati a parità di coorte e K. Il reranker è limitato dal pool di candidati ricevuto.
- **Embedding** usa il tasso di vettori non validi come controllo tecnico; non è una misura autonoma della qualità semantica.
- **Query processing**: trasformazione riuscita non equivale a domanda migliore; l'effetto sul retrieval viene misurato successivamente.
- **Generazione**: Token F1 ed Exact Match confrontano la risposta con il riferimento RAGBench; le metriche RAGAS sono giudizi di un modello e vanno interpretate separatamente.
- Le distribuzioni a livello task sono limitate ai primi 2.000 valori per metrica e configurazione per mantenere leggera la risposta API.

Per Query Processing il ranking mostrato è descrittivo: tutte le configurazioni richieste vengono conservate come livello indipendente. Non viene scelto un vincitore QP in base al retrieval e non viene creato un prodotto cartesiano con Chunking. Nel runner staged il retrieval usa il baseline deterministico `none` quando disponibile.

Il dashboard è diagnostico: non modifica il protocollo sperimentale, la selezione delle configurazioni o le metriche persistite.
