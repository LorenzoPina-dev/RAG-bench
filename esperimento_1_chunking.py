from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    configurazioni = [
        ConfigEsperimento(
            nome="fixed_64_16",
            chunker="fixed",
            chunker_kwargs={"chunk_size": 64, "chunk_overlap": 16},
        ),
        ConfigEsperimento(
            nome="recursive_64_16",
            chunker="recursive",
            chunker_kwargs={"chunk_size": 64, "chunk_overlap": 16},
        ),
        ConfigEsperimento(
            nome="sentence_window_1",
            chunker="sentence",
            chunker_kwargs={"sentence_window": 1},
        ),
        ConfigEsperimento(
            nome="semantic_buffer_1_p85",
            chunker="semantic",
            chunker_kwargs={"semantic_buffer_size": 1, "semantic_threshold": 85},
        ),
    ]

    for cfg in configurazioni:
        print(f"\n### Chunking: {cfg.nome}")
        indice = costruisci_indice(
            documents,
            chunker_type=cfg.chunker,
            collection_prefix="ragbench_chunking",
            **cfg.chunker_kwargs,
        )
        print(f"  nodi indicizzati: {len(indice.nodes)}")
        try:
            pipeline = PipelineRAG(indice, cfg)
            valuta_su_dataset(pipeline, samples, esperimento="esperimento_1_chunking")
        finally:
            indice.chiudi()


if __name__ == "__main__":
    main()
