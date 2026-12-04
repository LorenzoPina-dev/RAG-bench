import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR


def _riga_da_risultato(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    cfg = data["config"]
    row = {
        "esperimento": data["esperimento"],
        "config": cfg["nome"],
        "chunker": cfg["chunker"],
        "retrieval": cfg["retrieval"],
        "top_k": cfg["top_k"],
        "reranker": cfg["reranker"],
        "query_transform": cfg["query_transform"],
        "prompting": cfg["prompting"],
        "k_effettivo": data["k_effettivo"],
        "num_campioni": data["num_campioni"],
    }
    row.update({f"retrieval_{k}": v for k, v in data["retrieval"].items()})
    row.update({f"ragas_{k}": v for k, v in data["ragas"].items()})
    row.update({f"perf_{k}": v for k, v in data["performance"].items()})
    return row


def carica_dataframe() -> pd.DataFrame:
    path_pattern = os.path.join(RESULTS_DIR, "*.json")
    rows = [_riga_da_risultato(path) for path in sorted(glob.glob(path_pattern))]
    return pd.DataFrame(rows)


def genera_grafici(df: pd.DataFrame) -> None:
    if df.empty:
        return

    metriche_retrieval = [
        colonna
        for colonna in ["retrieval_ndcg", "retrieval_mrr", "retrieval_recall", "retrieval_precision"]
        if colonna in df.columns
    ]
    metriche_ragas = [
        colonna for colonna in df.columns if colonna.startswith("ragas_")
    ]

    for esperimento, gruppo in df.groupby("esperimento"):
        if metriche_retrieval:
            ax = gruppo.set_index("config")[metriche_retrieval].plot.bar(
                figsize=(12, 5), rot=30
            )
            ax.set_title(f"Retrieval - {esperimento}")
            ax.set_ylabel("score")
            plt.tight_layout()
            plt.savefig(
                os.path.join(RESULTS_DIR, f"{esperimento}_retrieval.png"), dpi=150
            )
            plt.close()

        if metriche_ragas:
            ax = gruppo.set_index("config")[metriche_ragas].plot.bar(
                figsize=(12, 5), rot=30
            )
            ax.set_title(f"RAGAS - {esperimento}")
            ax.set_ylabel("score")
            plt.tight_layout()
            plt.savefig(
                os.path.join(RESULTS_DIR, f"{esperimento}_ragas.png"), dpi=150
            )
            plt.close()


def main():
    df = carica_dataframe()
    if df.empty:
        print(f"Nessun risultato trovato in {RESULTS_DIR}.")
        return
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = os.path.join(RESULTS_DIR, "riepilogo.csv")
    df.to_csv(csv_path, index=False)
    genera_grafici(df)
    print(f"Riepilogo salvato in {csv_path}")
    print(f"Grafici salvati in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
