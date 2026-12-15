"""CLI commands for staged branching runs, dashboards and phase reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ragbench.experiments.upstream_selection import SelectionPolicy


def _parse_selection(values: list[str]) -> dict[str, SelectionPolicy]:
    policies: dict[str, SelectionPolicy] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Invalid --select value {value!r}; expected phase=mode.")
        phase, raw = value.split("=", 1)
        phase, raw = phase.strip(), raw.strip().lower()
        if not phase:
            raise ValueError("Selection phase cannot be empty.")
        if raw in {"top", "all"}:
            policy = SelectionPolicy(mode=raw)
        elif raw.startswith("best_k:"):
            policy = SelectionPolicy(mode="best_k", k=int(raw.split(":", 1)[1]))
        else:
            raise ValueError(
                f"Invalid selection {raw!r}; use top, best_k:N or all."
            )
        if phase in policies:
            raise ValueError(f"Selection for phase {phase!r} was provided more than once.")
        policies[phase] = policy
    return policies


def cmd_run_pipeline(args) -> int:
    from ragbench.experiments.multiphase import run_benchmark_candidates

    phases = None if args.phases == "all" else [
        phase.strip() for phase in args.phases.split(",") if phase.strip()
    ]
    selection = _parse_selection(args.select)
    result = run_benchmark_candidates(
        subset=args.dataset,
        split_role=args.split_role,
        phases=phases,
        num_samples=args.samples,
        selection=selection,
        config_dir=args.config_dir,
        output_root=args.output_root,
        experiment_id=args.experiment_id,
        resume=args.resume,
        esegui_ragas=not args.no_ragas,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_dashboard(args) -> int:
    from ragbench.experiments.dashboard_phases import create_app

    app = create_app(args.results_dir, args.experiment_id)
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
    return 0


def cmd_dashboard_pipeline(args) -> int:
    from ragbench.experiments.dashboard_pipeline import create_app

    app = create_app(args.results_dir)
    print(f"Dashboard pipeline: http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
    return 0


def cmd_phase_report(args) -> int:
    from ragbench.reporting.experiment_report import generate_experiment_phase_report

    experiment_dir = Path(args.results_dir) / args.experiment_id
    result = generate_experiment_phase_report(
        experiment_dir,
        args.phase,
        output_dir=args.outdir,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_experiment_studio(args) -> int:
    from ragbench.experiments.dashboard_studio import create_app

    app = create_app(args.results_dir, args.config_dir)
    print(f"RAGBench Experiment Studio: http://127.0.0.1:{args.port}")
    app.run(debug=False, port=args.port)
    return 0
