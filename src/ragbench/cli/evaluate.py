"""CLI handlers for dataset listing and audit."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def cmd_datasets(_args) -> int:
    import ragbench.config as config

    print("Dataset disponibili (RAGBench):")
    for nome in config.ALL_RAGBENCH_CONFIGS:
        print(f"  - {nome}")
    print("\nSplit tipici: train, validation, test")
    print(f"Dataset HF: {config.RAGBENCH_DATASET_ID}")
    return 0


def cmd_audit(args) -> int:
    import ragbench.config as config
    from ragbench.dataset_audit import (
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
        "raw_rows",
        "unique_tasks",
        "unique_questions",
        "unique_documents",
        "unique_contracts",
        "unique_templates",
        "duplicate_rows",
        "gold_evaluable_rows",
        "gold_non_evaluable_rows",
        "gold_source_aligned_rows",
        "gold_source_unaligned_rows",
        "gold_evaluable_tasks",
        "gold_non_evaluable_tasks",
        "gold_alignment_failures",
        "conflicting_annotations",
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
