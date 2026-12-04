from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    indice = costruisci_indice(
        documents,
        chunker_type="recursive",
        collection_prefix="ragbench_reranking",
        chunk_size=512,
        chunk_overlap=102,
    )
    print(f"Nodi indicizzati: {len(indice.nodes)}")

    configurazioni = [
        ConfigEsperimento(
            nome="baseline_top3",
            retrieval="hybrid",
            top_k=3,
        ),
        ConfigEsperimento(
            nome="cross_encoder_top10_to_3",
            retrieval="hybrid",
            top_k=10,
            sparse_top_k=10,
            reranker="cross_encoder",
            rerank_top_n=3,
        ),
        ConfigEsperimento(
            nome="llm_rerank_top10_to_3",
            retrieval="hybrid",
            top_k=10,
            sparse_top_k=10,
            reranker="llm",
            rerank_top_n=3,
        ),
    ]

    try:
        for cfg in configurazioni:
            print(f"\n### Reranking: {cfg.nome}")
            pipeline = PipelineRAG(indice, cfg)
            valuta_su_dataset(
                pipeline, samples, esperimento="esperimento_3_reranking"
            )
    finally:
        indice.chiudi()


if __name__ == "__main__":
    main()
