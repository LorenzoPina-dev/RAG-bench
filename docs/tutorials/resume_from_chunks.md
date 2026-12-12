# Riutilizzare i chunk salvati

Questo esempio riprende un esperimento completo per leggere un unico
`configuration_id`, ricaricare la stessa coorte e costruire un indice senza
eseguire di nuovo il chunker. Se non è disponibile una voce embedding
compatibile, la libreria calcola i vettori mancanti.

```python
from ragbench import (
    build_index_from_chunks,
    create_experiment_store,
    load_benchmark_config,
    load_samples,
)

experiment_id = "experiment_id_from_previous_run"
benchmark = load_benchmark_config()
store = create_experiment_store(
    benchmark.settings.output_dir,
    experiment_id,
    resume=True,
)
chunk_records = store.read_parquet("chunking", "chunks")
configuration_id = "chunking-configuration-id"
chunks = [
    row for row in chunk_records
    if row["configuration_id"] == configuration_id
]
if not chunks:
    raise ValueError(f"No chunks found for {configuration_id}")

all_samples = load_samples(
    "techqa",
    split=benchmark.settings.split_roles["comparison"],
    num_samples=0,
    seed=benchmark.settings.seed,
    dataset_id=benchmark.settings.dataset_id,
    revision=benchmark.settings.revision,
)
tasks_by_question_id = {}
for row in chunks:
    question_id = int(row["question_id"])
    task_id = str(row["task_id"])
    previous = tasks_by_question_id.setdefault(question_id, task_id)
    if previous != task_id:
        raise ValueError(f"Conflicting task IDs for question_id={question_id}")
samples_by_task_id = {
    str(sample.task_id or sample.sample_id): sample for sample in all_samples
}
samples = [
    samples_by_task_id[task_id]
    for _, task_id in sorted(tasks_by_question_id.items())
]
index = build_index_from_chunks(chunks, samples)
try:
    print(f"Loaded {len(index.nodes)} nodes")
finally:
    index.chiudi(force=True)
```

I `question_id` persistiti indicizzano la lista `samples`: campioni, ordine,
split e revisione devono corrispondere. La funzione rifiuta chunk con identità
incompatibile, ID duplicati o configurazioni miste.
