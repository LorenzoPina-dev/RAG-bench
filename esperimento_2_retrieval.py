from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    indice = costruisci_indice(
        documents,
        chunker_type="recursive",
        collection_prefix="ragbench_retrieval",
        chunk_size=512,
        chunk_overlap=102,
    )
    print(f"Nodi indicizzati: {len(indice.nodes)}")

    try:
        for strategia in ["dense", "sparse", "hybrid"]:
            for top_k in [3, 5, 10]:
                cfg = ConfigEsperimento(
                    nome=f"{strategia}_top{top_k}",
                    chunker="recursive",
                    retrieval=strategia,
                    top_k=top_k,
                    sparse_top_k=top_k,
                )
                print(f"\n### Retrieval: {cfg.nome}")
                pipeline = PipelineRAG(indice, cfg)
                valuta_su_dataset(
                    pipeline, samples, esperimento="esperimento_2_retrieval"
                )
    finally:
        indice.chiudi()


if __name__ == "__main__":
    main()
