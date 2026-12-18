"""Command-line parser and entry point for RAGBench."""

from __future__ import annotations

import argparse
import os
from typing import List, Optional

from .analyze import cmd_chunking_study, cmd_study
from .evaluate import cmd_audit, cmd_datasets
from .report import cmd_compare, cmd_final_report, cmd_list_runs, cmd_report
from .run import cmd_run
from .pipeline import cmd_dashboard, cmd_dashboard_pipeline, cmd_phase_report, cmd_run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragbench",
        description="Benchmark riproducibile di pipeline RAG su RAGBench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_datasets = sub.add_parser("datasets", help="Elenca i dataset disponibili.")
    p_datasets.set_defaults(func=cmd_datasets)

    p_audit = sub.add_parser("audit", help="Audit e normalizzazione del dataset.")
    p_audit.add_argument("--dataset", required=True, choices=["techqa", "cuad"])
    p_audit.add_argument(
        "--split", default="validation", choices=["train", "validation", "test"]
    )
    p_audit.add_argument("--dataset-id", default=None)
    p_audit.add_argument("--revision", default=None)
    p_audit.add_argument(
        "--cross-split",
        action="store_true",
        help="Confronta contenuti, task e contratti tra train/validation/test.",
    )
    p_audit.set_defaults(func=cmd_audit)

    p_study = sub.add_parser(
        "study", help="Orchestra lo studio scientifico RAG-Bench V2."
    )
    p_study.add_argument(
        "--dataset", default="both", choices=["techqa", "cuad", "both"]
    )
    p_study.add_argument(
        "--split", default="validation", choices=["train", "validation", "test"]
    )
    p_study.add_argument("--chunk-sizes", default="64,128,256")
    p_study.add_argument("--min-chunks", type=int, default=20)
    p_study.add_argument("--k-values", default="1,3,5,10,20")
    p_study.add_argument(
        "--context-budgets",
        default="512,1024,2048",
        help="Budget token per la fase context_budget, separati da virgola.",
    )
    p_study.add_argument("--seed", type=int, default=42)
    p_study.add_argument(
        "--samples", type=int, default=0, help="0 = tutti i task canonici."
    )
    p_study.add_argument(
        "--sampling", default="seeded", choices=["seeded", "first", "all"]
    )
    p_study.add_argument(
        "--phases", default="all", help="Fasi separate da virgola; default all."
    )
    p_study.add_argument(
        "--retrieval-mode",
        default="controlled",
        choices=["controlled", "per_question", "global"],
    )
    p_study.add_argument(
        "--plan",
        action="store_true",
        help="Mostra le configurazioni senza caricare dataset o modelli.",
    )
    p_study.add_argument("--dry-run", action="store_true")
    p_study.add_argument("--resume", action="store_true")
    p_study.add_argument(
        "--only-config", default=None, help="Esegue solo una configurazione nominata."
    )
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
        default="recursive",
        help=(
            "Metodi separati da virgola: fixed, recursive, semantic, "
            "sentence, sentence_window, sentence_oracle, sentence_window_oracle, hierarchical."
        ),
    )
    p_chunking.add_argument("--samples", type=int, default=0, help="0 = tutti i task.")
    p_chunking.add_argument("--seed", type=int, default=42)
    p_chunking.add_argument("--min-chunks", type=int, default=20)
    p_chunking.add_argument(
        "--overlap-ratio",
        type=float,
        default=0.20,
        help="Frazione di overlap per fixed/recursive (default 0.20).",
    )
    p_chunking.add_argument("--outdir", default=None)
    p_chunking.add_argument("--dataset-id", default=None)
    p_chunking.add_argument("--revision", default=None)
    p_chunking.add_argument(
        "--dedup-questions",
        action="store_true",
        help=(
            "Mantiene le varianti originali e raggruppa le righe per task_id stabile; "
            "non fonde le annotazioni gold né ne scarta le varianti."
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
    p_run.add_argument(
        "--split", default="validation", choices=["train", "validation", "test"]
    )
    p_run.add_argument("--samples", type=int, default=20)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument(
        "--sampling", default="seeded", choices=["seeded", "first", "all"]
    )
    p_run.add_argument(
        "--config", default=None, help="Nome di una singola configurazione."
    )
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


    p_pipeline = sub.add_parser(
        "run-pipeline",
        help="Esegue una pipeline staged ramificando le configurazioni upstream selezionate.",
    )
    p_pipeline.add_argument("--dataset", default="techqa")
    p_pipeline.add_argument("--split-role", default="comparison",
                            choices=["exploration", "comparison", "confirmation"])
    p_pipeline.add_argument("--phases", default="all",
                            help="Fasi separate da virgola; default configurate.")
    p_pipeline.add_argument("--samples", type=int, default=0,
                            help="0 = tutti i task del sotto-dataset.")
    p_pipeline.add_argument("--select", action="append", default=[],
                            metavar="FASE=top|best_k:N|per_strategy|all",
                            help="Politica per la fase upstream; ripetibile.")
    p_pipeline.add_argument("--selection-experiment-id", default=None,
                            help="Esperimento validation completato con selection congelata (run confirmation).")
    p_pipeline.add_argument("--experiment-id", default=None)
    p_pipeline.add_argument("--output-root", default=None)
    p_pipeline.add_argument("--config-dir", default=None)
    p_pipeline.add_argument("--resume", action="store_true")
    p_pipeline.add_argument("--no-ragas", action="store_true")
    p_pipeline.set_defaults(func=cmd_run_pipeline)

    p_validate_confirm = sub.add_parser(
        "run-validation-confirmation",
        help="Esegue grid search per strategia su validation, congela i vincitori e conferma su test.",
    )
    p_validate_confirm.add_argument("--dataset", default="techqa")
    p_validate_confirm.add_argument("--phases", default="all",
                                    help="Fasi separate da virgola; default configurate.")
    p_validate_confirm.add_argument("--samples", type=int, default=0,
                                    help="0 = tutti i task del sotto-dataset.")
    p_validate_confirm.add_argument("--select", action="append", default=[],
                                    metavar="FASE=top|best_k:N|per_strategy|all",
                                    help="Override della politica; default workflow per_strategy.")
    p_validate_confirm.add_argument("--experiment-id", default=None,
                                    help="ID dell'esperimento validation (comparison).")
    p_validate_confirm.add_argument("--confirmation-experiment-id", default=None)
    p_validate_confirm.add_argument("--output-root", default=None)
    p_validate_confirm.add_argument("--config-dir", default=None)
    p_validate_confirm.add_argument("--primary-metric", default=None)
    p_validate_confirm.add_argument("--resume", action="store_true")
    p_validate_confirm.add_argument("--no-ragas", action="store_true")
    from .pipeline import cmd_run_validation_confirmation
    p_validate_confirm.set_defaults(func=cmd_run_validation_confirmation)

    p_study_pipe = sub.add_parser(
        "study-pipeline",
        help="Esegue la pipeline completa a 4 fasi: baseline -> 26 esperimenti isolati -> ablation -> test finale.",
    )
    p_study_pipe.add_argument("--dataset", default="techqa", choices=["techqa", "cuad"])
    p_study_pipe.add_argument("--samples", type=int, default=0)
    p_study_pipe.add_argument("--experiment-id", default=None)
    p_study_pipe.add_argument("--output-root", default=None)
    p_study_pipe.add_argument("--config-dir", default=None)
    p_study_pipe.add_argument("--resume", action="store_true", default=True)
    p_study_pipe.add_argument("--no-ragas", action="store_true")
    p_study_pipe.add_argument("--dry-run", action="store_true")
    from .pipeline import cmd_study_pipeline
    p_study_pipe.set_defaults(func=cmd_study_pipeline)

    p_dashboard = sub.add_parser(
        "dashboard", help="Apre la dashboard interattiva di un esperimento staged."
    )
    p_dashboard.add_argument("--experiment-id", required=True)
    p_dashboard.add_argument("--results-dir", default="results/experiments")
    p_dashboard.add_argument("--port", type=int, default=8050)
    p_dashboard.set_defaults(func=cmd_dashboard)

    p_studio = sub.add_parser(
        "experiment-studio",
        help="Configura, avvia e monitora esperimenti staged in tempo reale.",
    )
    p_studio.add_argument("--results-dir", default="results/experiments")
    p_studio.add_argument("--config-dir", default=None)
    p_studio.add_argument("--port", type=int, default=8050)
    from .pipeline import cmd_experiment_studio
    p_studio.set_defaults(func=cmd_experiment_studio)

    p_dash_pipe = sub.add_parser(
        "dashboard-pipeline",
        help="Ispeziona i log JSON della pipeline (chunking/embedding/retrieval/rerank/generation).",
    )
    p_dash_pipe.add_argument("--results-dir", default="results")
    p_dash_pipe.add_argument("--port", type=int, default=8051)
    p_dash_pipe.set_defaults(func=cmd_dashboard_pipeline)

    p_phase_report = sub.add_parser(
        "phase-report", help="Genera il report scientifico di una fase staged."
    )
    p_phase_report.add_argument("--experiment-id", required=True)
    p_phase_report.add_argument("--phase", required=True,
                                choices=["chunking", "query_processing", "retrieval", "reranking", "prompting"])
    p_phase_report.add_argument("--results-dir", default="results/experiments")
    p_phase_report.add_argument("--outdir", default=None)
    p_phase_report.add_argument("--n-boot", type=int, default=None)
    p_phase_report.add_argument("--seed", type=int, default=None)
    p_phase_report.set_defaults(func=cmd_phase_report)

    p_list = sub.add_parser("list-runs", help="Elenca le run salvate.")
    p_list.set_defaults(func=cmd_list_runs)

    p_compare = sub.add_parser("compare", help="Confronta due o più run.")
    p_compare.add_argument("--runs", nargs="+", required=True)
    p_compare.set_defaults(func=cmd_compare)

    p_report = sub.add_parser("report", help="Genera il report di una run.")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--outdir", default=None)
    p_report.set_defaults(func=cmd_report)

    p_final = sub.add_parser(
        "final-report", help="Riassume i report di fase di un dataset."
    )
    p_final.add_argument("--dataset", required=True, choices=["techqa", "cuad"])
    p_final.add_argument(
        "--split", default="validation", choices=["train", "validation", "test"]
    )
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
