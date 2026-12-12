"""CLI handlers for run and phase reports."""

from __future__ import annotations

import sys
from typing import Any, Dict, List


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


def cmd_list_runs(_args) -> int:
    from ragbench.runs import RunStore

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
    from ragbench.report import confronta_run

    confronta_run(args.runs)
    return 0


def cmd_report(args) -> int:
    from ragbench.report import genera_report_run

    genera_report_run(args.run, outdir=args.outdir)
    return 0


def cmd_final_report(args) -> int:
    import ragbench.config as config
    from ragbench.phase_report import genera_report_finale

    final = genera_report_finale(
        dataset=args.dataset, split=args.split, output_root=config.RESULTS_DIR
    )
    if not final:
        print(
            f"Nessun report di fase trovato per {args.dataset}/{args.split}.",
            file=sys.stderr,
        )
        return 1
    print(f"Report finale: {final['report']}")
    return 0
