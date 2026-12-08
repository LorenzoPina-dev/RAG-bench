from data import carica_campioni_normalizzati
from experiments import esegui_esperimento


def main():
    samples = carica_campioni_normalizzati()
    esegui_esperimento("reranking", samples)


if __name__ == "__main__":
    main()
