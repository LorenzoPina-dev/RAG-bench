from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    indice = costruisci_indice(
        documents,
        chunker_type="recursive",
        collection_prefix="ragbench_query",
        chunk_size=512,
        chunk_overlap=102,
    )
    print(f"Nodi indicizzati: {len(indice.nodes)}")

    configurazioni = [
        ConfigEsperimento(nome="baseline", query_transform=None),
        ConfigEsperimento(nome="query_rewriting", query_transform="rewriting"),
        ConfigEsperimento(nome="query_expansion", query_transform="expansion"),
        ConfigEsperimento(nome="hyde", query_transform="hyde"),
    ]

    try:
        for cfg in configurazioni:
            print(f"\n### Query processing: {cfg.nome}")
            pipeline = PipelineRAG(indice, cfg)
            valuta_su_dataset(
                pipeline, samples, esperimento="esperimento_4_query_processing"
            )
    finally:
        indice.chiudi()


if __name__ == "__main__":
    main()
