import pytest

from ragbench.experiments.upstream_selection import (
    SelectionPolicy,
    rank_upstream_configurations,
    select_upstream_configurations,
)


def _record(config_id, ndcg, *, task_id="task-1", status="completed"):
    return {
        "configuration_id": config_id,
        "example_id": task_id,
        "status": status,
        "metrics": {"retrieval": {"sentence_strict": {"metrics": {"ndcg": ndcg}}}},
    }


def test_upstream_ranking_uses_phase_primary_metric_and_stable_ties():
    records = [
        _record("cfg-b", 0.8),
        _record("cfg-a", 0.8),
        _record("cfg-c", 0.4),
        _record("cfg-failed", 1.0, status="failed"),
        _record("cfg-null", None),
    ]
    ranked = rank_upstream_configurations(records, "retrieval")
    assert [row["configuration_id"] for row in ranked] == ["cfg-a", "cfg-b", "cfg-c"]
    assert [row["rank"] for row in ranked] == [1, 2, 3]


def test_top_best_k_and_all_selection_modes():
    records = [_record("a", 0.9), _record("b", 0.8), _record("c", 0.7)]
    assert [x["configuration_id"] for x in select_upstream_configurations(records, "retrieval")] == ["a"]
    assert [x["configuration_id"] for x in select_upstream_configurations(
        records, "retrieval", SelectionPolicy("best_k", 2)
    )] == ["a", "b"]
    assert [x["configuration_id"] for x in select_upstream_configurations(
        records, "retrieval", {"mode": "all"}
    )] == ["a", "b", "c"]


def test_prompting_selection_uses_generation_f1():
    records = [
        {"configuration_id": "p1", "example_id": "task-1", "metrics": {"generation": {"token_f1": 0.4}}},
        {"configuration_id": "p2", "example_id": "task-1", "metrics": {"generation": {"token_f1": 0.9}}},
    ]
    assert select_upstream_configurations(records, "prompting")[0]["configuration_id"] == "p2"


def test_prompting_selection_keeps_all_families_without_verified_reference():
    records = [
        {
            "configuration_id": "p-zero",
            "example_id": "task-1",
            "status": "completed",
            "strategy": "zero_shot",
            "metrics": {"generation": {"token_f1": None}},
        },
        {
            "configuration_id": "p-few",
            "example_id": "task-1",
            "status": "completed",
            "strategy": "few_shot",
            "metrics": {"generation": {"token_f1": None}},
        },
    ]
    selected = select_upstream_configurations(
        records, "prompting", SelectionPolicy(mode="per_strategy")
    )
    assert {row["configuration_id"] for row in selected} == {"p-zero", "p-few"}
    assert all(
        row["selection_reason"]
        == "all_configurations_when_primary_metric_unavailable"
        for row in selected
    )


@pytest.mark.parametrize("mode,k", [("unknown", 1), ("best_k", 0), ("top", 0)])
def test_invalid_selection_policy_is_rejected(mode, k):
    with pytest.raises(ValueError):
        SelectionPolicy(mode=mode, k=k)



def test_ranking_uses_a_shared_evaluable_task_cohort():
    records = [
        _record("a", 0.9, task_id="t1"),
        _record("a", 0.1, task_id="t2"),
        _record("b", 0.8, task_id="t1"),
        _record("b", None, task_id="t2"),
    ]
    ranked = rank_upstream_configurations(records, "retrieval")
    assert [row["configuration_id"] for row in ranked] == ["a", "b"]
    assert all(row["n"] == 1 for row in ranked)
    assert all(row["common_task_ids"] == ["t1"] for row in ranked)



def test_chunking_selection_uses_composite_metric_and_pareto_front():
    records = [
        {
            "configuration_id": "fragmented",
            "example_id": "task-1",
            "metrics": {"chunking": {
                "gold": {"gold_span_integrity_single_chunk": 0.4, "gold_span_coverage": 0.9,
                         "gold_sentence_fragmentation_rate": 0.0},
                "integrity": {"sentence_boundary_preservation_rate": 0.9},
                "overlap_redundancy": {"word_duplication_rate": 0.0, "unique_source_word_coverage": 0.9},
            }},
        },
        {
            "configuration_id": "preserved",
            "example_id": "task-1",
            "metrics": {"chunking": {
                "gold": {"gold_span_integrity_single_chunk": 0.9, "gold_span_coverage": 0.9,
                         "gold_sentence_fragmentation_rate": 0.1},
                "integrity": {"sentence_boundary_preservation_rate": 0.9},
                "overlap_redundancy": {"word_duplication_rate": 0.1, "unique_source_word_coverage": 0.9},
            }},
        },
    ]
    ranked = rank_upstream_configurations(records, "chunking")
    assert [row["configuration_id"] for row in ranked] == ["preserved", "fragmented"]
    assert ranked[0]["composite_score"] > ranked[1]["composite_score"]
    assert ranked[0]["pareto_front"] == 1


def test_embedding_selection_minimizes_invalid_vector_rate():
    records = [
        {
            "configuration_id": "bad-vectors",
            "example_id": "task-1",
            "metrics": {"embedding": {"invalid_vector_rate": 0.2}},
        },
        {
            "configuration_id": "valid-vectors",
            "example_id": "task-1",
            "metrics": {"embedding": {"invalid_vector_rate": 0.0}},
        },
    ]
    ranked = rank_upstream_configurations(records, "embedding")
    assert [row["configuration_id"] for row in ranked] == ["valid-vectors", "bad-vectors"]


def test_query_processing_selection_keeps_all_configurations_for_downstream_evaluation():
    records = [
        {
            "configuration_id": "intermittent",
            "example_id": "task-1",
            "metrics": {"query_processing": {"transform_success": 0.5}},
        },
        {
            "configuration_id": "reliable",
            "example_id": "task-1",
            "metrics": {"query_processing": {"transform_success": 1.0}},
        },
    ]
    ranked = rank_upstream_configurations(records, "query_processing")
    assert {row["configuration_id"] for row in ranked} == {"intermittent", "reliable"}
    selected = select_upstream_configurations(records, "query_processing", SelectionPolicy("top"))
    assert {row["configuration_id"] for row in selected} == {"intermittent", "reliable"}
    assert all(row["selection_reason"] == "all_configurations_required_for_downstream_evaluation" for row in selected)


def test_query_processing_downstream_ranking_uses_retrieval_not_transform_success():
    records = [
        {
            "configuration_id": "transform-only-winner",
            "strategy": "rewriting",
            "example_id": "task-1",
            "metrics": {
                "query_processing": {"transform_success": 1.0},
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.2}}},
            },
        },
        {
            "configuration_id": "retrieval-winner",
            "strategy": "rewriting",
            "example_id": "task-1",
            "metrics": {
                "query_processing": {"transform_success": 0.5},
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.9}}},
            },
        },
    ]
    ranked = rank_upstream_configurations(records, "query_processing")
    assert [row["configuration_id"] for row in ranked] == [
        "retrieval-winner",
        "transform-only-winner",
    ]
    assert all(row["primary_metric"] == "s_ndcg" for row in ranked)
    assert all(row["strategy"] == "rewriting" for row in ranked)


def test_per_strategy_selection_picks_best_per_family():
    records = [
        {**_record("dense-a", 0.9), "strategy": "dense"},
        {**_record("dense-b", 0.8), "strategy": "dense"},
        {**_record("sparse-a", 0.7), "strategy": "sparse"},
        {**_record("hybrid-a", 0.6), "strategy": "hybrid"},
        {**_record("hybrid-b", 0.5), "strategy": "hybrid"},
    ]
    selected = select_upstream_configurations(
        records, "retrieval", SelectionPolicy(mode="per_strategy")
    )
    assert [row["configuration_id"] for row in selected] == [
        "dense-a",
        "sparse-a",
        "hybrid-a",
    ]


def test_chunking_per_strategy_uses_strategy_metadata():
    def chunk_record(config, strategy, integrity):
        return {
            "configuration_id": config,
            "strategy": strategy,
            "example_id": "task-1",
            "metrics": {"chunking": {
                "gold": {"gold_span_integrity_single_chunk": integrity},
                "overlap_redundancy": {"word_duplication_rate": 0.0},
            }},
        }

    records = [
        chunk_record("fixed-small", "fixed", 0.4),
        chunk_record("fixed-large", "fixed", 0.8),
        chunk_record("recursive", "recursive", 0.6),
    ]
    selected = select_upstream_configurations(
        records, "chunking", SelectionPolicy(mode="per_strategy", pareto=False)
    )
    assert [row["configuration_id"] for row in selected] == [
        "fixed-large",
        "recursive",
    ]


def test_chunking_selection_policy_accepts_custom_weights_and_pareto_toggle():
    policy = SelectionPolicy(
        mode="best_k",
        k=2,
        metric_weights={"gold_single_chunk_integrity": 0.7, "word_redundancy": 0.3},
        pareto=False,
    )
    assert policy.metric_weights["gold_single_chunk_integrity"] == 0.7
    assert policy.pareto is False



def test_chunking_composite_uses_one_shared_task_cohort_for_every_metric():
    def chunk_record(config, task, integrity, redundancy):
        return {
            "configuration_id": config,
            "example_id": task,
            "metrics": {"chunking": {
                "gold": {"gold_span_integrity_single_chunk": integrity},
                "overlap_redundancy": {"word_duplication_rate": redundancy},
            }},
        }

    records = [
        chunk_record("a", "task-1", 0.8, 0.1),
        chunk_record("a", "task-2", 0.4, 0.5),
        chunk_record("b", "task-1", 0.7, 0.2),
    ]
    ranked = rank_upstream_configurations(
        records,
        "chunking",
        metric_weights={
            "gold_single_chunk_integrity": 0.5,
            "word_redundancy": 0.5,
        },
        pareto=False,
    )
    assert all(row["common_task_ids"] == ["task-1"] for row in ranked)
    assert all(row["n"] == 1 for row in ranked)
    assert all(
        details["n"] == 1
        for row in ranked
        for details in row["metric_scores"].values()
    )



def test_query_processing_selection_excludes_configurations_with_any_failed_transform():
    records = [
        {
            "configuration_id": "partially-failed",
            "strategy": "rewriting",
            "example_id": "task-1",
            "status": "completed",
            "metrics": {
                "query_processing": {
                    "transform_attempted": 1.0,
                    "transform_success": 1.0,
                },
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.99}}},
            },
        },
        {
            "configuration_id": "partially-failed",
            "strategy": "rewriting",
            "example_id": "task-2",
            "status": "failed",
            "metrics": {
                "query_processing": {
                    "transform_attempted": 1.0,
                    "transform_success": 0.0,
                    "transform_status": "failed",
                    "transform_error": "LLM returned empty output",
                },
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.99}}},
            },
        },
        {
            "configuration_id": "valid-expansion",
            "strategy": "expansion",
            "example_id": "task-1",
            "status": "completed",
            "metrics": {
                "query_processing": {
                    "transform_attempted": 1.0,
                    "transform_success": 1.0,
                },
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.80}}},
            },
        },
    ]

    ranked = rank_upstream_configurations(records, "query_processing")

    assert [row["configuration_id"] for row in ranked] == ["valid-expansion"]


def test_query_processing_selection_keeps_intentional_passthrough_baseline():
    records = [
        {
            "configuration_id": "none-baseline",
            "strategy": "none",
            "example_id": "task-1",
            "status": "completed",
            "metrics": {
                "query_processing": {
                    "transform_attempted": 0.0,
                    "transform_success": None,
                    "transform_status": "passthrough",
                },
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.65}}},
            },
        },
        {
            "configuration_id": "broken-hyde",
            "strategy": "hyde",
            "example_id": "task-1",
            "status": "failed",
            "metrics": {
                "query_processing": {
                    "transform_attempted": 1.0,
                    "transform_success": 0.0,
                    "transform_status": "failed",
                },
                "retrieval": {"sentence_strict": {"metrics": {"ndcg": 0.99}}},
            },
        },
    ]

    ranked = rank_upstream_configurations(records, "query_processing")

    assert [row["configuration_id"] for row in ranked] == ["none-baseline"]
