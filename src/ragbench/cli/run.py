"""CLI handler for running a single experiment."""

from __future__ import annotations

import sys
import time


def cmd_run(args) -> int:
    import ragbench.config as config
    from ragbench.datasets import carica_campioni_normalizzati
    from ragbench.experiments import (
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
            c.nome
            for c in configurazioni_esperimento(args.experiment, dataset_config=ds)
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
        dataset_load_started = time.perf_counter()
        samples = carica_campioni_normalizzati(
            config=ds,
            split=args.split,
            num_samples=args.samples,
            seed=args.seed,
            strategy=args.sampling,
            dedup_questions=args.dedup_questions,
        )
        dataset_load_and_normalize_s = time.perf_counter() - dataset_load_started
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
            dataset_load_and_normalize_s=dataset_load_and_normalize_s,
        )
        totale_config += len(risultati)
    print(f"\nConfigurazioni eseguite: {totale_config}")
    return 0
