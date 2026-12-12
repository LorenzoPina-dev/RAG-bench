# Storage e resume

`ExperimentStore` salva un esperimento in
`<output_root>/<experiment_id>/`, con `metadata.json` e directory di fase
numerate (`01_chunking/` ... `05_prompting/`). Le righe Parquet contengono
anche `record_json`, così liste e mappe annidate restano leggibili senza
appiattire la provenance.

Gli artifact sono immutabili: nome, fase, configurazione e input determinano
un hash; input cambiati richiedono un nuovo esperimento invece di sovrascrivere
i risultati. Il resume riusa l'artifact della stessa fase solo quando gli ID
di input e configurazione coincidono.

La cache persistente dei chunk è separata dai risultati dell'esperimento. La
sua chiave include testo sorgente, chunker, parametri e modello embedding; per
questo i contratti CuAD ripetuti possono riusare chunk ed embedding.

Le fasi successive consumano il chunk artifact selezionato, se è disponibile
nello stesso esperimento; rankings e prompt persistiti non sono ancora
utilizzati come input nativi delle fasi successive. Per riusare i chunk
esplicitamente in uno script o notebook vedere il
[tutorial di ripresa dai chunk](tutorials/resume_from_chunks.md).
