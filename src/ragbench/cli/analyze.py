"""CLI handlers for benchmark studies and chunking analysis."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

STUDY_PHASES = (
    "chunking",
    "retrieval",
    "reranking",
    "query_processing",
    "prompting",
    "context_budget",
)


def _parse_int_list(value: str, *, argument: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"{argument}: usare interi separati da virgola") from exc
    if not values or any(number < 1 for number in values):
        raise ValueError(f"{argument}: lista di interi positivi richiesta")
    if len(set(values)) != len(values):
        raise ValueError(f"{argument}: valori duplicati")
    return values


def _study_plan(
    dataset: str,
    chunk_sizes: list[int],
    k_values: list[int],
    phases: list[str],
    context_budgets: list[int] | None = None,
) -> dict:
    import ragbench.config as config

    profiles = {
        "techqa": {"candidate_k": 20, "rerank_top_n": 10, "top_k": 10},
        "cuad": {"candidate_k": 30, "rerank_top_n": 20, "top_k": 20},
    }
    context_budgets = context_budgets or [512, 1024, 2048]
    profile = profiles[dataset]
    chunking_configs = [
        f"recursive_{size}_{round(size * 0.20)}" for size in chunk_sizes
    ]
    flashrank_enabled = bool(config.ENABLE_FLASHRANK)
    rerankers = ["baseline", "cross_encoder", "llm"]
    if flashrank_enabled:
        rerankers.append("flashrank")
    phase_configs = {
        "chunking": chunking_configs,
        "retrieval": [
            f"{strategy}_top{k}"
            for strategy in ("dense", "sparse", "hybrid")
            for k in k_values
        ],
        "reranking": [
            f"{strategy}_pool{profile['candidate_k']}_top{profile['rerank_top_n']}"
            for strategy in rerankers
        ],
        "query_processing": [
            "baseline",
            "query_rewriting",
            "query_expansion",
            "hyde",
            "query_decomposition",
        ],
        "prompting": ["zero_shot", "few_shot", "structured", "context_formatting"],
        "context_budget": [
            f"hybrid_top{profile['top_k']}_budget{budget}" for budget in context_budgets
        ],
    }
    selected = {phase: phase_configs[phase] for phase in phases}
    return {
        "dataset": dataset,
        "primary_chunker": "recursive (baseline)",
        "chunk_sizes": chunk_sizes,
        "overlap_ratio": 0.20,
        "min_chunks_per_task": 20,
        "k_values": k_values,
        "phases": selected,
        "planned_configurations": sum(len(values) for values in selected.values()),
        "statistical_unit": "task_id"
        if dataset == "techqa"
        else "contract-clustered task_id",
        "note": (
            "Embedding sweep non incluso: il framework usa il solo "
            "EMBED_MODEL configurato. Il conteggio non include tempi o download "
            "di modelli; la dimensione esatta "
            "della coorte viene calcolata dall'audit/chunking effettivo."
        ),
    }


def cmd_study(args) -> int:
    import ragbench.config as config

    if args.retrieval_mode == "global":
        print(
            "Errore: la modalità global è vietata nello study primario. "
            "Usare controlled o per_question.",
            file=sys.stderr,
        )
        return 2

    try:
        chunk_sizes = _parse_int_list(args.chunk_sizes, argument="--chunk-sizes")
        k_values = _parse_int_list(args.k_values, argument="--k-values")
        context_budgets = _parse_int_list(
            args.context_budgets, argument="--context-budgets"
        )
        phases = (
            list(STUDY_PHASES)
            if args.phases == "all"
            else [phase.strip() for phase in args.phases.split(",") if phase.strip()]
        )
        invalid = sorted(set(phases) - set(STUDY_PHASES))
        if invalid:
            raise ValueError(f"Fasi sconosciute: {', '.join(invalid)}")
        if args.no_generation:
            phases = [phase for phase in phases if phase != "prompting"]
        if args.samples < 0:
            raise ValueError("--samples deve essere >= 0 (0 = tutti)")
        if args.min_chunks < 1:
            raise ValueError("--min-chunks deve essere >= 1")
        if args.only_config:
            matching_phases = [
                phase
                for phase in phases
                if any(
                    args.only_config
                    in _study_plan(
                        dataset=dataset_name,
                        chunk_sizes=chunk_sizes,
                        k_values=k_values,
                        phases=[phase],
                        context_budgets=context_budgets,
                    )["phases"][phase]
                    for dataset_name in (
                        ["techqa", "cuad"] if args.dataset == "both" else [args.dataset]
                    )
                )
            ]
            if not matching_phases:
                raise ValueError(
                    "--only-config non corrisponde a nessuna configurazione: "
                    f"{args.only_config}"
                )
            phases = matching_phases
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    datasets = ["techqa", "cuad"] if args.dataset == "both" else [args.dataset]
    plans = [
        _study_plan(ds, chunk_sizes, k_values, phases, context_budgets)
        for ds in datasets
    ]
    if args.only_config:
        for plan in plans:
            plan["phases"] = {
                phase: [name for name in names if name == args.only_config]
                for phase, names in plan["phases"].items()
            }
            plan["phases"] = {
                phase: names for phase, names in plan["phases"].items() if names
            }
            plan["planned_configurations"] = sum(
                len(names) for names in plan["phases"].values()
            )
    if args.plan or args.dry_run:
        for plan in plans:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
        print(
            "\nTotale configurazioni pianificate:",
            sum(plan["planned_configurations"] for plan in plans),
        )
        print("Nessun dataset o modello è stato caricato.")
        return 0

    from ragbench.datasets.splitting import select_common_cohort, select_individual_cohorts
    from ragbench.datasets.loader import normalizza_campione, seleziona_indici
    from ragbench.datasets.validation import audit_huggingface_dataset, write_audit_report
    from ragbench.chunking import crea_splitter
    from ragbench.experiments import esegui_esperimento
    from ragbench.experiments.base import SUBSET_PROFILES
    from ragbench.reporting.generator import genera_report_fase

    config.RAGBENCH_SPLIT = args.split
    config.RANDOM_SEED = args.seed
    config.NUM_SAMPLES = args.samples
    config.RETRIEVAL_MODE = args.retrieval_mode
    config.RAGAS_ENABLED = not args.no_ragas
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")

    for dataset_name in datasets:
        config.RAGBENCH_CONFIG = dataset_name
        print(f"\n=== {dataset_name.upper()} — dataset audit ===")
        dataset_load_and_audit_started = time.perf_counter()
        audit, canonical = audit_huggingface_dataset(
            dataset_id=config.RAGBENCH_DATASET_ID,
            dataset=dataset_name,
            split=args.split,
            revision=config.RAGBENCH_REVISION,
        )
        dataset_load_and_audit_s = time.perf_counter() - dataset_load_and_audit_started
        audit["summary"]["dataset_load_and_audit_s"] = dataset_load_and_audit_s
        audit_dir = Path(config.RESULTS_DIR) / dataset_name / "dataset_audit" / stamp
        write_audit_report(audit, audit_dir)

        selected_indices = seleziona_indici(
            len(canonical), args.samples, seed=args.seed, strategy=args.sampling
        )
        selected_records = [canonical[index] for index in selected_indices]
        samples = [
            normalizza_campione(
                record,
                sample_id=str(record.get("id") or record.get("task_id") or ""),
                dataset=dataset_name,
                split=args.split,
            )
            for record in selected_records
        ]

        selected_task_ids = {str(sample.task_id) for sample in samples}
        evaluable_ids = {
            str(row["task_id"])
            for row in audit["task_records"]
            if row.get("gold_evaluable")
        } & selected_task_ids
        chunk_counts: dict[str, dict[str, int]] = {}
        for size in chunk_sizes:
            overlap = round(size * config.CHUNK_GRID_OVERLAP_RATIO)
            per_task: dict[str, int] = {}
            for sample in samples:
                # A separate Document per source document prevents chunks
                # crossing document/contract source boundaries.
                from ragbench.datasets.loader import costruisci_documenti

                docs = costruisci_documenti([sample])
                splitter = crea_splitter(
                    "recursive", chunk_size=size, chunk_overlap=overlap
                )
                nodes = splitter.get_nodes_from_documents(docs)
                per_task[str(sample.task_id)] = len(nodes)
            chunk_counts[str(size)] = per_task

        cohort = select_common_cohort(
            chunk_counts, evaluable_ids, min_chunks=args.min_chunks
        )
        individual_cohorts = select_individual_cohorts(
            chunk_counts, evaluable_ids, min_chunks=args.min_chunks
        )
        audit_rows_by_id = {str(row["task_id"]): row for row in audit["task_records"]}
        excluded_rows = [
            audit_rows_by_id[task_id]
            for task_id in cohort["excluded"]
            if task_id in audit_rows_by_id
        ]
        excluded_characteristics = {
            "n_tasks": len(excluded_rows),
            "mean_documents_per_task": (
                sum(row["n_documents"] for row in excluded_rows) / len(excluded_rows)
                if excluded_rows
                else None
            ),
            "mean_gold_sentences_per_task": (
                sum(row["n_gold_sentences"] for row in excluded_rows)
                / len(excluded_rows)
                if excluded_rows
                else None
            ),
        }
        cohort_dir = Path(config.RESULTS_DIR) / dataset_name / "cohort" / stamp
        cohort_dir.mkdir(parents=True, exist_ok=True)
        cohort_path = cohort_dir / "common_cohort.json"
        cohort_payload = {
            "dataset": dataset_name,
            "split": args.split,
            "revision": config.RAGBENCH_REVISION,
            "sampling_seed": args.seed,
            "samples_requested": args.samples,
            "raw_rows": audit["summary"]["raw_rows"],
            "canonical_tasks": audit["summary"]["unique_tasks"],
            "source_gold_evaluability": {
                "evaluable_rows": audit["summary"]["gold_evaluable_rows"],
                "non_evaluable_rows": audit["summary"]["gold_non_evaluable_rows"],
                "n_rows": audit["summary"]["raw_rows"],
                "evaluable_tasks": audit["summary"]["gold_evaluable_tasks"],
                "non_evaluable_tasks": audit["summary"]["gold_non_evaluable_tasks"],
                "n_tasks": audit["summary"]["unique_tasks"],
            },
            "selected_tasks": len(samples),
            "chunk_counts": chunk_counts,
            "individual_cohorts": individual_cohorts,
            "selected_evaluable_tasks_before_chunking": len(evaluable_ids),
            "selected_non_evaluable_tasks_before_chunking": len(samples)
            - len(evaluable_ids),
            "selected_tasks_with_gold_conflicts": sum(
                1
                for row in audit["task_records"]
                if row.get("task_id") in selected_task_ids
                and row.get("annotation_conflict")
            ),
            "excluded_task_characteristics": excluded_characteristics,
            "cohort": cohort,
        }
        with cohort_path.open("x", encoding="utf-8") as handle:
            json.dump(cohort_payload, handle, ensure_ascii=False, indent=2)

        common_ids = set(cohort["common_cohort"])
        selected_samples = [
            sample for sample in samples if sample.task_id in common_ids
        ]
        print(
            f"Task selezionati={len(samples)}, valutabili={len(evaluable_ids)}, "
            f"coorte comune={len(selected_samples)}; min_chunks={args.min_chunks}"
        )
        for size, counts in chunk_counts.items():
            under = sum(count < args.min_chunks for count in counts.values())
            print(f"  chunk={size}: sotto soglia {under}/{len(counts)}")
        print(f"Coorte salvata: {cohort_path}")

        if not selected_samples:
            print(f"Nessun task nella coorte comune per {dataset_name}; fasi saltate.")
            continue

        # Study uses the existing level modules. Chunk size is the sole
        # primary-grid variable; alternate chunkers remain a separate study.
        os.environ["CHUNK_GRID_SIZES"] = ",".join(map(str, chunk_sizes))
        os.environ["CHUNK_GRID_METHODS"] = "recursive"
        os.environ["CHUNK_GRID_TOP_K"] = str(10 if 10 in k_values else k_values[-1])
        os.environ["CONTEXT_BUDGETS"] = ",".join(map(str, context_budgets))
        SUBSET_PROFILES[dataset_name]["k_sweep"] = tuple(k_values)
        for phase in phases:
            print(f"\n=== {dataset_name.upper()} — {phase} ===")
            results = esegui_esperimento(
                phase,
                selected_samples,
                salva=True,
                esegui_ragas=not args.no_ragas,
                resume=args.resume,
                dataset_config=dataset_name,
                retrieval_only=args.no_generation or phase != "prompting",
                solo_config=args.only_config,
                dataset_load_and_normalize_s=dataset_load_and_audit_s,
            )
            print(f"{phase}: {len(results)} configurazioni elaborate.")
            if results:
                phase_report = genera_report_fase(
                    results,
                    fase=phase,
                    dataset=dataset_name,
                    split=args.split,
                )
                print(
                    "Report fase salvato: "
                    f"{phase_report['files']['configuration_comparison']}"
                )

    for dataset_name in datasets:
        try:
            from ragbench.reporting.phase_report import genera_report_finale

            final = genera_report_finale(
                dataset=dataset_name, split=args.split, output_root=config.RESULTS_DIR
            )
        except Exception as exc:  # noqa: BLE001 - il report finale non deve far fallire lo study
            print(
                f"Report finale {dataset_name} non generato: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if final:
            print(f"Report finale {dataset_name}: {final['report']}")

    print("\nStudy completato per tutte le fasi richieste.")
    return 0


def cmd_chunking_study(args) -> int:
    from ragbench.experiments.chunking_study import run_chunking_study

    datasets = ["techqa", "cuad"] if args.dataset == "both" else [args.dataset]
    sizes: List[int] = []
    for piece in str(args.sizes or "").split(","):
        piece = piece.strip()
        if piece:
            try:
                sizes.append(int(piece))
            except ValueError:
                print(f"Dimensione non valida: {piece}", file=sys.stderr)
                return 2
    methods = [
        method.strip()
        for method in str(args.methods or "").split(",")
        if method.strip()
    ] or None

    manifests = []
    for ds in datasets:
        print(
            f"\n=== Studio chunking {ds.upper()} split={args.split} "
            f"sizes={sizes or 'default'} methods={methods or 'default'} ==="
        )
        manifest = run_chunking_study(
            ds,
            split=args.split,
            methods=methods,
            sizes=sizes or None,
            samples=args.samples,
            seed=args.seed,
            min_chunks=args.min_chunks,
            outdir=args.outdir,
            overlap_ratio=args.overlap_ratio,
            dedup_questions=args.dedup_questions,
            dataset_id=args.dataset_id,
            revision=args.revision,
            include_chunk_text=not args.no_chunk_text,
            resume=args.resume,
            generate_report=not args.no_report,
            log=print,
        )
        manifests.append(manifest)
        report = manifest.get("report") or {}
        print(
            f"[{ds}] task-config={manifest.get('n_task_config_rows')} "
            f"coorte comune={manifest.get('n_common_cohort_tasks')} "
            f"studio={manifest.get('study_dir')}"
        )
        source_gold = manifest.get("source_gold_evaluability") or {}
        if source_gold:
            print(
                f"[{ds}] gold sorgente: "
                f"{source_gold.get('evaluable_rows')}/{source_gold.get('n_rows')} "
                f"record/varianti e "
                f"{source_gold.get('evaluable_tasks')}/{source_gold.get('n_tasks')} "
                "task canonici"
            )
        if report.get("report_dir"):
            print(
                f"[{ds}] report={report.get('report_dir')} "
                f"figure={report.get('n_figures')} tabelle={report.get('n_tables')}"
            )
        if manifest.get("errors"):
            print(f"[{ds}] errori: {manifest['errors']}", file=sys.stderr)

    if len(manifests) > 1:
        print("\nRiepilogo:")
        for manifest in manifests:
            print(
                f"  {manifest['dataset']}: {manifest.get('n_task_config_rows')} righe, "
                f"{manifest.get('n_common_cohort_tasks')} task nella coorte comune, "
                f"{manifest.get('study_dir')}"
            )
    return 0
