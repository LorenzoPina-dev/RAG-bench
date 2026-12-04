from data import carica_ragbench, costruisci_documenti
from framework_base import costruisci_indice
from runner import ConfigEsperimento, PipelineRAG, valuta_su_dataset


def main():
    samples = carica_ragbench()
    documents = costruisci_documenti(samples)

    indice = costruisci_indice(
        documents,
        chunker_type="recursive",
        collection_prefix="ragbench_prompting",
        chunk_size=512,
        chunk_overlap=102,
    )
    print(f"Nodi indicizzati: {len(indice.nodes)}")

    configurazioni = [
        ConfigEsperimento(nome="zero_shot", prompting="zero_shot"),
        ConfigEsperimento(nome="few_shot", prompting="few_shot"),
        ConfigEsperimento(nome="structured", prompting="structured"),
        ConfigEsperimento(nome="decomposition", prompting="decomposition"),
    ]

    try:
        for cfg in configurazioni:
            print(f"\n### Prompting: {cfg.nome}")
            pipeline = PipelineRAG(indice, cfg)
            valuta_su_dataset(
                pipeline, samples, esperimento="esperimento_5_prompting"
            )
    finally:
        indice.chiudi()


if __name__ == "__main__":
    main()
