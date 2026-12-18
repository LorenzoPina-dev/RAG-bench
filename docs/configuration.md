# Configurazione

Le griglie per fase sono file YAML separati in `configs/`:

- `default.yaml`: nome esperimento, seed, output e modelli fissati (`BAAI/bge-small-en-v1.5`, `qwen3.5:9b`);
- `datasets/ragbench.yaml`: subset (`techqa`, `cuad`), revisione, `split_roles` (`train`/`validation`/`test`), `minimum_chunks_per_question: 20` e conteggi gold attesi (`cuad: 418/510`, `techqa: 272/304`);
- `chunking/`, `query_processing/`, `retrieval/`, `reranking/`, `prompting/`: **26 configurazioni isolate** complessive (supportano liste cartesiane o `variants:` esplicite):
  - **Chunking (7)**: `fixed` (`64`, `128`, `256` con 20% overlap + `128` con 0% overlap), `recursive` (`128`, 20%), `sentence` (target `128` token, `overlap_sentences: 1`), `semantic` (`max_chunk_size: 128`, soglia `0.75`, `buffer_size: 1`).
  - **Retrieval (8)**: `dense` (Top-3/5/10), `sparse` BM25 (Top-5/10), `hybrid` RRF (Top-5/10), `hybrid` weighted (`dense_weight: 0.5`, Top-5), tutti con `candidate_k: 20`.
  - **Reranking (3)**: `none` (Top-5), `cross_encoder` (`BAAI/bge-reranker-base`, `20 -> 5`), `llm` (`LOCAL_LLM`, `10 -> 5`).
  - **Query Processing (4)**: `none`, `rewriting` (1 riscrittura), `expansion` (3 espansioni), `hyde` (1 documento ipotetico).
  - **Prompting (4)**: `zero_shot`, `few_shot` (2 esempi), `structured` (`json_grounding`), `query_decomposition` (`max_subqueries: 3`).
- `experiments/`: modalità (`staged`) e fasi abilitate.

Carica e valida la configurazione prima di costruire gli indici:

```python
from ragbench import benchmark_preflight, load_benchmark_config

config = load_benchmark_config()
print(benchmark_preflight(config))
```

I modelli di embedding e LLM restano fissi dentro un confronto. Le variabili
runtime per Qdrant, modelli e directory dei risultati sono elencate nella
sezione [Configurazione del README](../README.md#configurazione).
