"""CLI di RAG-bench."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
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



def cmd_audit(args) -> int:
    import config
    from dataset_audit import (
        audit_cross_split_overlap,
        audit_huggingface_dataset,
        write_audit_report,
    )

    config.RAGBENCH_DATASET_ID = args.dataset_id or config.RAGBENCH_DATASET_ID
    config.RAGBENCH_REVISION = args.revision or config.RAGBENCH_REVISION
    audit, _canonical = audit_huggingface_dataset(
        dataset_id=config.RAGBENCH_DATASET_ID,
        dataset=args.dataset,
        split=args.split,
        revision=config.RAGBENCH_REVISION,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(config.RESULTS_DIR) / args.dataset / "dataset_audit" / stamp
    json_path, md_path = write_audit_report(audit, output)
    summary = audit["summary"]
    print(f"Dataset: {args.dataset} / {args.split}")
    for key in (
        "raw_rows", "unique_tasks", "unique_questions", "unique_documents",
        "unique_contracts", "unique_templates", "duplicate_rows",
        "gold_evaluable_tasks", "gold_non_evaluable_tasks",
        "gold_alignment_failures", "conflicting_annotations",
    ):
        value = summary.get(key)
        if value is not None:
            print(f"  {key}: {value}")
    for name, passed in (summary.get("count_checks") or {}).items():
        print(f"  {'OK' if passed else 'CHECK'} {name}")
    print(f"Audit salvato: {json_path}")
    print(f"Report Markdown: {md_path}")
    if args.cross_split:
        from datasets import load_dataset

        split_records = {
            split_name: load_dataset(
                config.RAGBENCH_DATASET_ID,
                args.dataset,
                split=split_name,
                revision=config.RAGBENCH_REVISION,
            )
            for split_name in ("train", "validation", "test")
        }
        overlap = audit_cross_split_overlap(split_records, dataset=args.dataset)
        overlap_path = output / f"{args.dataset}_cross_split_overlap.json"
        with overlap_path.open("x", encoding="utf-8") as handle:
            json.dump(overlap, handle, ensure_ascii=False, indent=2)
        print(f"Cross-split overlap: {overlap_path}")
    return 0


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
    import config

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
            "baseline", "query_rewriting", "query_expansion", "hyde",
            "query_decomposition",
        ],
        "prompting": ["zero_shot", "few_shot", "structured", "context_formatting"],
        "context_budget": [
            f"hybrid_top{profile['top_k']}_budget{budget}"
            for budget in context_budgets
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
        "statistical_unit": "task_id" if dataset == "techqa" else "contract-clustered task_id",
        "note": (
            "Embedding sweep non incluso: il framework usa il solo EMBED_MODEL configurato. "
            "Il conteggio non include tempi o download di modelli; la dimensione esatta "
            "della coorte viene calcolata dall'audit/chunking effettivo."
        ),
    }


def cmd_study(args) -> int:
    import config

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
                phase for phase in phases
                if any(
                    args.only_config in _study_plan(
                        dataset=dataset_name,
                        chunk_sizes=chunk_sizes,
                        k_values=k_values,
                        phases=[phase],
                        context_budgets=context_budgets,
                    )["phases"][phase]
                    for dataset_name in (["techqa", "cuad"] if args.dataset == "both" else [args.dataset])
                )
            ]
            if not matching_phases:
                raise ValueError(f"--only-config non corrisponde a nessuna configurazione: {args.only_config}")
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

    from cohort import select_common_cohort, select_individual_cohorts
    from data import normalizza_campione, seleziona_indici
    from dataset_audit import audit_huggingface_dataset, write_audit_report
    from chunking import crea_splitter
    from livelli import esegui_esperimento
    from livelli.base import SUBSET_PROFILES
    from report import genera_report_fase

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
                from data import costruisci_documenti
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
        audit_rows_by_id = {
            str(row["task_id"]): row for row in audit["task_records"]
        }
        excluded_rows = [
            audit_rows_by_id[task_id]
            for task_id in cohort["excluded"]
            if task_id in audit_rows_by_id
        ]
        excluded_characteristics = {
            "n_tasks": len(excluded_rows),
            "mean_documents_per_task": (
                sum(row["n_documents"] for row in excluded_rows) / len(excluded_rows)
                if excluded_rows else None
            ),
            "mean_gold_sentences_per_task": (
                sum(row["n_gold_sentences"] for row in excluded_rows) / len(excluded_rows)
                if excluded_rows else None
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
            "selected_tasks": len(samples),
            "chunk_counts": chunk_counts,
            "individual_cohorts": individual_cohorts,
            "selected_evaluable_tasks_before_chunking": len(evaluable_ids),
            "selected_non_evaluable_tasks_before_chunking": len(samples) - len(evaluable_ids),
            "selected_tasks_with_gold_conflicts": sum(
                1 for row in audit["task_records"]
                if row.get("task_id") in selected_task_ids and row.get("annotation_conflict")
            ),
            "excluded_task_characteristics": excluded_characteristics,
            "cohort": cohort,
        }
        with cohort_path.open("x", encoding="utf-8") as handle:
            json.dump(cohort_payload, handle, ensure_ascii=False, indent=2)

        common_ids = set(cohort["common_cohort"])
        selected_samples = [sample for sample in samples if sample.task_id in common_ids]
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
                dataset_load_and_audit_s=dataset_load_and_audit_s,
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
            from phase_report import genera_report_finale

            final = genera_report_finale(
                dataset=dataset_name, split=args.split, output_root=config.RESULTS_DIR
            )
        except Exception as exc:  # noqa: BLE001 - il report finale non deve far fallire lo study
            print(f"Report finale {dataset_name} non generato: {type(exc).__name__}: {exc}")
            continue
        if final:
            print(f"Report finale {dataset_name}: {final['report']}")

    print("\nStudy completato per tutte le fasi richieste.")
    return 0

def cmd_final_report(args) -> int:
    import config
    from phase_report import genera_report_finale

    final = genera_report_finale(
        dataset=args.dataset, split=args.split, output_root=config.RESULTS_DIR
    )
    if not final:
        print(f"Nessun report di fase trovato per {args.dataset}/{args.split}.", file=sys.stderr)
        return 1
    print(f"Report finale: {final['report']}")
    return 0


def cmd_chunking_study(args) -> int:
    from chunking_study import run_chunking_study

    datasets = (
        ["techqa", "cuad"] if args.dataset == "both" else [args.dataset]
    )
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
            f"task gold valutabili={manifest.get('n_gold_evaluable_tasks')} "
            f"studio={manifest.get('study_dir')}"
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
                f"{manifest.get('n_gold_evaluable_tasks')} task gold, "
                f"{manifest.get('study_dir')}"
            )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragbench-rag",
        description="Benchmark riproducibile di pipeline RAG su RAGBench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_datasets = sub.add_parser("datasets", help="Elenca i dataset disponibili.")
    p_datasets.set_defaults(func=cmd_datasets)

    p_audit = sub.add_parser("audit", help="Audit e normalizzazione del dataset.")
    p_audit.add_argument("--dataset", required=True, choices=["techqa", "cuad"])
    p_audit.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p_audit.add_argument("--dataset-id", default=None)
    p_audit.add_argument("--revision", default=None)
    p_audit.add_argument(
        "--cross-split",
        action="store_true",
        help="Confronta contenuti, task e contratti tra train/validation/test.",
    )
    p_audit.set_defaults(func=cmd_audit)

    p_study = sub.add_parser("study", help="Orchestra lo studio scientifico RAG-Bench V2.")
    p_study.add_argument("--dataset", default="both", choices=["techqa", "cuad", "both"])
    p_study.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p_study.add_argument("--chunk-sizes", default="64,128,256")
    p_study.add_argument("--min-chunks", type=int, default=20)
    p_study.add_argument("--k-values", default="1,3,5,10,20")
    p_study.add_argument(
        "--context-budgets",
        default="512,1024,2048",
        help="Budget token per la fase context_budget, separati da virgola.",
    )
    p_study.add_argument("--seed", type=int, default=42)
    p_study.add_argument("--samples", type=int, default=0, help="0 = tutti i task canonici.")
    p_study.add_argument("--sampling", default="seeded", choices=["seeded", "first", "all"])
    p_study.add_argument("--phases", default="all", help="Fasi separate da virgola; default all.")
    p_study.add_argument("--retrieval-mode", default="controlled", choices=["controlled", "per_question", "global"])
    p_study.add_argument("--plan", action="store_true", help="Mostra le configurazioni senza caricare dataset o modelli.")
    p_study.add_argument("--dry-run", action="store_true")
    p_study.add_argument("--resume", action="store_true")
    p_study.add_argument("--only-config", default=None, help="Esegue solo una configurazione nominata.")
    p_study.add_argument("--no-generation", action="store_true")
    p_study.add_argument("--no-ragas", action="store_true")
    p_study.set_defaults(func=cmd_study)

    p_chunking = sub.add_parser(
        "chunking-study",
        help="Studio dedicato alla qualità del chunking (senza retrieval o LLM).",
    )
    p_chunking.add_argument(
        "--dataset", default="both", choices=["techqa", "cuad", "both"]
    )
    p_chunking.add_argument(
        "--split", default="validation", choices=["train", "validation", "test"]
    )
    p_chunking.add_argument(
        "--sizes", default="64,128,256", help="Dimensioni separate da virgola."
    )
    p_chunking.add_argument(
        "--methods",
        default="fixed,recursive,semantic",
        help=(
            "Metodi separati da virgola: fixed, recursive, semantic, "
            "sentence, sentence_window, hierarchical."
        ),
    )
    p_chunking.add_argument(
        "--samples", type=int, default=0, help="0 = tutti i task."
    )
    p_chunking.add_argument("--seed", type=int, default=42)
    p_chunking.add_argument("--min-chunks", type=int, default=20)
    p_chunking.add_argument(
        "--overlap-ratio", type=float, default=0.20,
        help="Frazione di overlap per fixed/recursive (default 0.20).",
    )
    p_chunking.add_argument("--outdir", default=None)
    p_chunking.add_argument("--dataset-id", default=None)
    p_chunking.add_argument("--revision", default=None)
    p_chunking.add_argument(
        "--dedup-questions",
        action="store_true",
        help=(
            "Canonicalizza i task prima dello studio. Disattivato per default: "
            "lo studio per variante TechQA richiede le righe originali."
        ),
    )
    p_chunking.add_argument("--no-report", action="store_true")
    p_chunking.add_argument("--no-chunk-text", action="store_true")
    p_chunking.add_argument("--resume", action="store_true")
    p_chunking.set_defaults(func=cmd_chunking_study)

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
        default=os.getenv("RAGBENCH_DEDUP_QUESTIONS", "1").strip().lower()
        in {"1", "true", "yes", "on"},
        help=(
            "Canonicalizza i task TechQA/CuAD prima del campionamento; conserva "
            "le varianti di risposta e segnala i conflitti nelle annotazioni."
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

    p_final = sub.add_parser("final-report", help="Riassume i report di fase di un dataset.")
    p_final.add_argument("--dataset", required=True, choices=["techqa", "cuad"])
    p_final.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    p_final.set_defaults(func=cmd_final_report)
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
