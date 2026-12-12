from ragbench.reporting.generatoring.generator import _valori_per_query


def test_paired_metric_extraction_supports_strict_and_inclusive_evidence():
    run = {
        "details": [
            {
                "task_id": "task-a",
                "evidence_diagnostics": {
                    "evidence_coverage_at_k": 0.75,
                    "gold_evidence_strict": {
                        "evaluable": True,
                        "evidence_complete_recall_at_k": 0.0,
                    },
                    "gold_evidence_inclusive": {
                        "evaluable": True,
                        "evidence_complete_recall_at_k": 1.0,
                    },
                },
            },
            {
                "task_id": "task-b",
                "evidence_diagnostics": {
                    "evidence_coverage_at_k": None,
                    "gold_evidence_strict": {
                        "evaluable": False,
                        "reason": "no_gold_annotations",
                    },
                    "gold_evidence_inclusive": {
                        "evaluable": False,
                        "reason": "no_gold_annotations",
                    },
                },
            },
        ]
    }
    assert _valori_per_query(run, "evidence", "evidence_coverage_at_k") == {
        "task-a": 0.75
    }
    assert _valori_per_query(
        run, "evidence_strict", "evidence_complete_recall_at_k"
    ) == {"task-a": 0.0}
    assert _valori_per_query(
        run, "evidence_inclusive", "evidence_complete_recall_at_k"
    ) == {"task-a": 1.0}
