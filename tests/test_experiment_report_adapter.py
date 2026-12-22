from ragbench.reporting.experiment_report import flatten_result_record


def test_flatten_result_record_preserves_phase_metric_paths():
    record = {
        "example_id": "task-1",
        "configuration_id": "retrieval-abc",
        "strategy": "dense",
        "execution_time": 1.25,
        "configuration": {"top_k": 10},
        "metrics": {
            "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.75}}},
            "generation": {"token_f1": 0.6},
            "chunking": {"gold": {"gold_span_coverage": 0.95}},
            "task_metadata": {"contract_id": "c1", "question_template_id": "t2"},
        },
        "status": "completed",
    }
    flat = flatten_result_record(record)
    assert flat["task_id"] == "task-1"
    assert flat["configuration"] == "retrieval-abc"
    assert flat["configuration_label"] == "dense · top_k=10"
    assert flat["top_k"] == 10
    assert flat["retrieval.sentence_strict.metrics.ndcg"] == 0.75
    assert flat["generation_metrics.token_f1"] == 0.6
    assert flat["chunking_metrics.gold.gold_span_coverage"] == 0.95
    assert flat["contract_id"] == "c1"
    assert flat["question_template_id"] == "t2"



def test_default_report_settings_match_the_phase_report_catalog():
    from ragbench.reporting.experiment_report import _load_report_settings
    from ragbench.reporting.phase_report import PHASE_SPEC

    settings = _load_report_settings(None)
    assert settings["n_boot"] == 2000
    assert settings["seed"] == 42
    assert set(settings["phases"]) == set(PHASE_SPEC)
    for phase, declared in settings["phases"].items():
        assert declared["primary_metric"] == PHASE_SPEC[phase]["primary"]
        assert declared["secondary_metrics"] == PHASE_SPEC[phase]["secondary"]
