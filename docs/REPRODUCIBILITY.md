# Riproducibilità

Per confrontare due esecuzioni mantieni fissi dataset, revisione, split, coorte, seed e modelli. Il manifest di ogni esperimento registra le configurazioni e gli identificativi degli artefatti usati.

## 1. Audit dei dati

```bash
uv run ragbench audit --dataset techqa --split validation
uv run ragbench audit --dataset cuad --split validation
uv run ragbench audit --dataset cuad --split validation --cross-split
```

Controlla conteggi, varianti e conflitti delle annotazioni prima di definire la coorte primaria.

## 2. Ispezione del piano

```bash
uv run ragbench study --dataset techqa --plan
uv run ragbench study --dataset cuad --plan
```

La modalità `--plan` mostra il piano senza caricare dataset, embedding o LLM. Per il numero effettivo di configurazioni usa il preflight o `generate_phase_configs`.

## 3. Esecuzione

```bash
uv run ragbench run-pipeline --dataset techqa --split-role comparison --phases chunking,embedding,retrieval
```

Usa lo stesso split e la stessa coorte per tutte le configurazioni confrontate. `--no-ragas` disabilita i giudizi RAGAS; non implica che ogni trasformazione o reranker sia privo di dipendenze LLM.

Query Processing è un livello indipendente: tutte le configurazioni richieste sono eseguite una volta per task prima dei rami di chunking. Non è incrociato con Chunking e non viene selezionato come fase upstream.

## 4. Validation e confirmation

Scegli le configurazioni sullo split di confronto/validation. La valutazione confirmation/test richiede uno snapshot di selezione congelato e usa esattamente gli ID selezionati; le metriche test non devono influenzare la selezione.

## 5. Manifest, artefatti e resume

I risultati sono salvati in `results/experiments/<experiment-id>/`. Il manifest conserva revisione, subset, split, configurazioni, stato e provenienza degli artefatti. I risultati precedenti non vengono cancellati.

Il resume riutilizza un artefatto solo quando configuration ID e input artifact ID corrispondono. Se cambiano dataset, revisione, grid o input, avvia un nuovo experiment ID.

## 6. Test

```bash
uv sync --extra dev
uv run pytest -q
```

I test automatici usano dati sintetici e non devono eseguire benchmark lunghi o scaricare modelli.
