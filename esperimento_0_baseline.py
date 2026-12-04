from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    cfg = ConfigEsperimento(
        nome="baseline_recursive_hybrid_top5",
        chunker="recursive",
        chunker_kwargs={"chunk_size": 512, "chunk_overlap": 102},
        retrieval="hybrid",
        top_k=5,
        sparse_top_k=5,
    )

    indice = costruisci_indice(
        documents,
        chunker_type=cfg.chunker,
        collection_prefix="ragbench_baseline",
        **cfg.chunker_kwargs,
    )
    print(f"Nodi indicizzati: {len(indice.nodes)}")
    try:
        pipeline = PipelineRAG(indice, cfg)
        valuta_su_dataset(pipeline, samples, esperimento="esperimento_0_baseline")
    finally:
        indice.chiudi()


if __name__ == "__main__":
    main()
