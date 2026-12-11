"""CLI di RAG-bench."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

# I moduli del progetto (config.py, data.py, ...) vivono nella root del repo.
# L'entry point installato in modalità editable punta a src/ragbench_rag, quindi
# aggiungiamo sia src sia la root, senza duplicati.
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_SRC)
for _path in (_SRC, _ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _stampa_tabella(righe: List[Dict[str, Any]], colonne: List[str]) -> None:
    if not righe:
        print("Nessun risultato.")
        return
    larghezze = {
        c: max(len(c), *(len(str(r.get(c, ""))) for r in righe)) for c in colonne
    }
    header = " | ".join(c.ljust(larghezze[c]) for c in colonne)
    print(header)
    print("-+-".join("-" * larghezze[c] for c in colonne))
    for riga in righe:
        print(" | ".join(str(riga.get(c, "")).ljust(larghezze[c]) for c in colonne))


def cmd_datasets(_args) -> int:
    import config

    print("Dataset disponibili (RAGBench):")
    for nome in config.ALL_RAGBENCH_CONFIGS:
        print(f"  - {nome}")
    print("\nSplit tipici: train, validation, test")
    print(f"Dataset HF: {config.RAGBENCH_DATASET_ID}")
    return 0


def cmd_run(args) -> int:
    import config
    from data import carica_campioni_normalizzati
    from experiments import (
        RECOMMENDED_BENCHMARK_SUBSETS,
        configurazioni_esperimento,
        esegui_esperimento,
    )

    datasets_da_eseguire = (
        list(RECOMMENDED_BENCHMARK_SUBSETS)
        if args.dataset == "recommended"
        else [args.dataset]
    )

    config.RAGBENCH_SPLIT = args.split
    config.NUM_SAMPLES = args.samples
    config.RANDOM_SEED = args.seed
    config.SAMPLING_STRATEGY = args.sampling
    config.RETRIEVAL_MODE = args.retrieval_mode
    if args.no_ragas:
        config.RAGAS_ENABLED = False

    totale_config = 0
    for ds in datasets_da_eseguire:
        config.RAGBENCH_CONFIG = ds
        # Valida subito l'esperimento, prima di scaricare dati.
        disponibili = {
            c.nome for c in configurazioni_esperimento(args.experiment, dataset_config=ds)
        }
        if args.config and args.config not in disponibili:
            print(
                f"Configurazione '{args.config}' non valida per '{args.experiment}' "
                f"su '{ds}'. Disponibili: {', '.join(sorted(disponibili))}",
                file=sys.stderr,
            )
            return 2

        print(
            f"\nCarico {ds} split={args.split} samples={args.samples} "
            f"seed={args.seed} strategy={args.sampling}"
        )
        samples = carica_campioni_normalizzati(
            config=ds,
            split=args.split,
            num_samples=args.samples,
            seed=args.seed,
            strategy=args.sampling,
            dedup_questions=args.dedup_questions,
        )
        print(f"Campioni caricati: {len(samples)}")
        risultati = esegui_esperimento(
            args.experiment,
            samples,
            salva=not args.dry_run,
            esegui_ragas=not args.no_ragas,
            resume=args.resume,
            solo_config=args.config,
            dataset_config=ds,
            retrieval_only=args.no_generation,
        )
        totale_config += len(risultati)
    print(f"\nConfigurazioni eseguite: {totale_config}")
    return 0


def cmd_list_runs(_args) -> int:
    from runs import RunStore

    store = RunStore()
    righe = []
    for m in store.elenca():
        righe.append(
            {
                "run_id": m.get("run_id"),
                "experiment": m.get("experiment_name"),
                "dataset": m.get("dataset_subset"),
                "split": m.get("split"),
                "status": m.get("status"),
                "timestamp": m.get("timestamp"),
            }
        )
    _stampa_tabella(
        righe, ["run_id", "experiment", "dataset", "split", "status", "timestamp"]
    )
    return 0


def cmd_compare(args) -> int:
    from report import confronta_run

    confronta_run(args.runs)
    return 0


def cmd_report(args) -> int:
    from report import genera_report_run

    genera_report_run(args.run, outdir=args.outdir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragbench-rag",
        description="Benchmark riproducibile di pipeline RAG su RAGBench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_datasets = sub.add_parser("datasets", help="Elenca i dataset disponibili.")
    p_datasets.set_defaults(func=cmd_datasets)

    p_run = sub.add_parser("run", help="Esegue un esperimento.")
    p_run.add_argument(
        "--experiment",
        required=True,
        choices=[
            "baseline",
            "chunking",
            "chunking_grid",
            "retrieval",
            "reranking",
            "query_processing",
            "prompting",
            "best_pipeline",
            "best_generation",
        ],
    )
    p_run.add_argument("--dataset", default="techqa")
    p_run.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p_run.add_argument("--samples", type=int, default=20)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument(
        "--sampling", default="seeded", choices=["seeded", "first", "all"]
    )
    p_run.add_argument("--config", default=None, help="Nome di una singola configurazione.")
    p_run.add_argument("--no-ragas", action="store_true")
    p_run.add_argument(
        "--no-generation",
        action="store_true",
        help="Salta la generazione LLM e RAGAS (valuta solo il retrieval).",
    )
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument(
        "--dedup-questions",
        action="store_true",
        default=os.getenv("RAGBENCH_DEDUP_QUESTIONS", "").strip().lower()
        in {"1", "true", "yes", "on"},
        help=(
            "Elimina le righe con stessa (domanda, documenti). TechQA passa da "
            "304 righe a 152 task distinti; CuAD resta a 510."
        ),
    )
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_list = sub.add_parser("list-runs", help="Elenca le run salvate.")
    p_list.set_defaults(func=cmd_list_runs)

    p_compare = sub.add_parser("compare", help="Confronta due o più run.")
    p_compare.add_argument("--runs", nargs="+", required=True)
    p_compare.set_defaults(func=cmd_compare)

    p_report = sub.add_parser("report", help="Genera il report di una run.")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--outdir", default=None)
    p_report.set_defaults(func=cmd_report)
    p_run.add_argument(
        "--retrieval-mode",
        choices=["controlled", "per_question", "global"],
        default=os.getenv("RETRIEVAL_MODE", "controlled"),
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
