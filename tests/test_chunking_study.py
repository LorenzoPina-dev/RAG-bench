"""Test dello studio di chunking su dati sintetici (nessun download, nessun LLM)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragbench.experiments.chunking_study import (
    _aggregate_gold,
    _aggregate_long,
    _group_aggregate,
    _gold_conflict,
    _gold_annotation_jaccard,
    _sentence_source_conflict,
    _document_dependency_clusters,
    _map_nodes_to_source,
    _normalize_with_map,
    build_chunking_configs,
)


def test_build_configs_uses_twenty_percent_overlap():
    configs = build_chunking_configs(["fixed", "recursive"], [64, 128, 256])
    assert [config.name for config in configs] == [
        "fixed_64_o13",
        "fixed_128_o26",
        "fixed_256_o51",
        "recursive_64_o13",
        "recursive_128_o26",
        "recursive_256_o51",
    ]
    by_name = {config.name: config for config in configs}
    assert by_name["fixed_64_o13"].splitter_kwargs() == {
        "chunk_size": 64,
        "chunk_overlap": 13,
    }
    assert by_name["recursive_256_o51"].chunk_overlap == 51


def test_semantic_uses_size_as_max_chunk_size_and_has_no_overlap():
    configs = build_chunking_configs(["semantic"], [128])
    config = configs[0]
    assert config.name == "semantic_128"
    assert config.chunk_overlap == 0
    assert config.size_semantics == "max_cap"
    kwargs = config.splitter_kwargs()
    assert kwargs["max_chunk_size"] == 128
    assert kwargs["overlap_support"] == "none"
    # La dimensione non è un target: non deve essere passata come chunk_size.
    assert "chunk_size" not in kwargs
    assert "chunk_overlap" not in kwargs


def test_sentence_and_window_configs_do_not_use_size():
    configs = build_chunking_configs(["sentence", "sentence_window"])
    names = [config.name for config in configs]
    assert names == ["sentence", "sentence_window_3", "sentence_window_5", "sentence_window_7"]
    assert all(config.chunk_size is None for config in configs)
    assert all(config.size_semantics == "none" for config in configs)
    windows = [dict(config.params) for config in configs[1:]]
    assert [window["total_sentences"] for window in windows] == [3, 5, 7]
    assert [window["sentence_window"] for window in windows] == [1, 2, 3]


def test_sentence_natural_and_oracle_are_separate_configurations():
    configs = build_chunking_configs(
        ["sentence", "sentence_window", "sentence_oracle", "sentence_window_oracle"]
    )
    by_name = {config.name: config for config in configs}
    assert by_name["sentence"].method == "sentence"
    assert dict(by_name["sentence"].params)["segmentation"] == "regex"
    assert by_name["sentence_oracle"].method == "sentence_oracle"
    assert dict(by_name["sentence_oracle"].params)["segmentation"] == "dataset_sentences_oracle"
    assert by_name["sentence_window_3"].method == "sentence_window"
    assert by_name["sentence_window_oracle_3"].method == "sentence_window_oracle"


def test_config_fingerprint_includes_semantic_hyperparameters():
    first = build_chunking_configs(["semantic"], [128])[0]
    second = first.__class__(
        method=first.method,
        chunk_size=first.chunk_size,
        chunk_overlap=first.chunk_overlap,
        params=tuple(dict(first.params, similarity_threshold=0.81).items()),
        name=first.name,
    )
    assert first.config_hash != second.config_hash
    assert first.to_dict()["config_hash"] == first.config_hash


def test_hierarchical_is_leaf_only_and_requires_two_sizes():
    with pytest.raises(ValueError):
        build_chunking_configs(["hierarchical"], [64])
    configs = build_chunking_configs(["hierarchical"], [64, 128, 256])
    assert len(configs) == 1
    config = configs[0]
    assert config.method == "hierarchical"
    assert config.name.startswith("hierarchical_leaf_")
    assert config.size_semantics == "leaf_target"
    assert dict(config.params)["leaf_only"] is True
    assert dict(config.params)["chunk_sizes"] == (256, 128, 64)
    assert "chunk_sizes" in config.splitter_kwargs()

    explicit = build_chunking_configs(
        ["hierarchical"], [64, 128, 256], hierarchical_sizes=[2048, 512, 128]
    )[0]
    assert explicit.name == "hierarchical_leaf_2048-512-128"
    assert dict(explicit.params)["chunk_sizes"] == (2048, 512, 128)
    assert explicit.chunk_size == 128


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        build_chunking_configs(["nope"], [64])


def test_normalize_with_map_maps_back_to_source():
    source = "alpha   beta\n\n gamma"
    normalized, mapping = _normalize_with_map(source)
    assert normalized == "alpha beta gamma"
    # Ogni carattere normalizzato punta a un carattere reale del sorgente.
    assert all(0 <= index < len(source) for index in mapping)


def _node(text: str):
    return SimpleNamespace(get_content=lambda: text)


def test_map_nodes_exact_slices():
    source = "One. Two. Three. Four."
    nodes = [_node("One. Two."), _node("Three. Four.")]
    spans = _map_nodes_to_source(source, nodes)
    assert [span["alignment"] for span in spans] == ["contiguous", "contiguous"]
    for span in spans:
        assert source[span["start"] : span["end"]] == span["text"]
        assert span["text"] == span["source_text"]


def test_map_nodes_keeps_raw_text_and_does_not_move_backwards():
    source = "One. Two. Three. Four."
    nodes = [_node("One. Two."), _node("Two. Three."), _node("Three. Four.")]
    spans = _map_nodes_to_source(source, nodes)
    # Il testo prodotto dal chunker resta quello originale, non la slice.
    assert [span["text"] for span in spans] == [
        "One. Two.",
        "Two. Three.",
        "Three. Four.",
    ]
    # Gli span sovrapposti restano comunque monotoni.
    assert [
        span["alignment"] for span in spans
    ] == ["contiguous", "contiguous", "contiguous"]
    assert spans[0]["start"] < spans[1]["start"] < spans[2]["start"]


def test_map_nodes_prefers_authoritative_non_monotonic_offsets():
    source = "One. Two. Three. Four."
    nodes = [
        SimpleNamespace(
            get_content=lambda: "One. Two. Three.",
            start_char_idx=0,
            end_char_idx=16,
        ),
        SimpleNamespace(
            get_content=lambda: "Two. Three. Four.",
            start_char_idx=5,
            end_char_idx=len(source),
        ),
    ]
    spans = _map_nodes_to_source(source, nodes)
    assert [span["alignment"] for span in spans] == ["node_offsets", "node_offsets"]
    assert spans[1]["start"] == 5
    assert spans[1]["text"] == source[5:]


def test_map_nodes_anchors_when_space_is_lost_at_junction():
    source = "Version 7.5 * Download Manager Express 8.6"
    # Il chunker ricostruisce "7.5*" perdendo lo spazio prima dell'asterisco.
    chunk = "Version 7.5* Download Manager Express"
    span = _map_nodes_to_source(source, [_node(chunk)])[0]
    assert span["alignment"] in {"anchored", "contiguous"}
    assert span["start"] is not None
    assert span["text"] == chunk
    assert "Version 7.5" in span["source_text"]


def _sample(relevant, used=None, sample_id="s", model="gpt"):
    return SimpleNamespace(
        sample_id=sample_id,
        relevant_sentence_ids=list(relevant),
        utilized_sentence_ids=list(used or []),
        metadata={"annotating_model_name": model},
    )


def test_gold_conflict_detects_disagreeing_variants():
    assert _gold_conflict([_sample(["a"]), _sample(["b"])]) is True
    assert _gold_conflict([_sample(["a"]), _sample(["a"])]) is False


def test_document_dependency_clusters_follow_transitive_shared_documents():
    grouped = {
        "task-a": [SimpleNamespace(documents=["doc-1", "doc-a"])],
        "task-b": [SimpleNamespace(documents=["doc-1", "doc-2"])],
        "task-c": [SimpleNamespace(documents=["doc-2", "doc-c"])],
        "task-d": [SimpleNamespace(documents=["independent-doc"])],
    }
    clusters = _document_dependency_clusters(grouped)
    assert clusters["task-a"] == clusters["task-b"] == clusters["task-c"]
    assert clusters["task-d"] != clusters["task-a"]


def test_single_annotation_is_not_reported_as_annotator_agreement():
    variant = _sample(["a"], sample_id="only", model="GPT")
    assert _gold_conflict([variant]) is False
    assert _gold_annotation_jaccard([variant]) is None


def test_annotation_disagreement_is_reported_not_collapsed():
    variants = [
        _sample(["a", "b"], sample_id="gpt", model="GPT"),
        _sample(["b", "c"], sample_id="claude", model="Claude"),
    ]
    assert _gold_conflict(variants) is True
    assert _gold_annotation_jaccard(variants) == pytest.approx(1 / 3)
    assert _sentence_source_conflict(variants) is False


def test_jaccard_is_not_reported_when_sentence_ids_have_different_source_maps():
    left = _sample(["0a"], sample_id="a", model="GPT")
    right = _sample(["0a"], sample_id="b", model="Claude")
    left.metadata["sentences"] = [
        {"doc_idx": 0, "sentence_id": "0a", "sentence_text": "The original source sentence."}
    ]
    right.metadata["sentences"] = [
        {"doc_idx": 0, "sentence_id": "0a", "sentence_text": "A different source sentence."}
    ]
    assert _sentence_source_conflict([left, right]) is True
    # The caller must not publish the ID-set Jaccard for incompatible source maps.
    assert _gold_annotation_jaccard([left, right]) is None


def test_jaccard_is_undefined_when_both_variants_have_no_gold():
    variants = [
        _sample([], sample_id="empty-a", model="GPT"),
        _sample([], sample_id="empty-b", model="Claude"),
    ]
    assert _gold_conflict(variants) is False
    assert _gold_annotation_jaccard(variants) is None


def test_aggregate_gold_averages_variants_and_reports_range():
    gold_results = [
        {"evaluable": True, "gold_span_coverage": 1.0, "gold_span_integrity_single_chunk": 0.8},
        {"evaluable": True, "gold_span_coverage": 0.5, "gold_span_integrity_single_chunk": 0.4},
        {"evaluable": False, "gold_span_coverage": None, "gold_span_integrity_single_chunk": None},
    ]
    fields, detail = _aggregate_gold(gold_results)
    assert fields["gold_evaluable"] is True
    assert fields["gold_evaluable_variants"] == 2
    assert fields["n_variants"] == 3
    assert fields["gold_span_coverage"] == pytest.approx(0.75)
    assert fields["gold_span_coverage_min"] == pytest.approx(0.5)
    assert fields["gold_span_coverage_max"] == pytest.approx(1.0)
    assert fields["gold_span_coverage_range"] == pytest.approx(0.5)
    assert fields["gold_span_integrity_single_chunk"] == pytest.approx(0.6)
    assert len(detail["variants"]) == 3


def test_aggregate_gold_returns_none_without_evaluable_variants():
    fields, _ = _aggregate_gold([{"evaluable": False, "gold_span_coverage": None}])
    assert fields["gold_evaluable"] is False
    assert fields["gold_span_coverage"] is None
    assert fields["gold_span_coverage_range"] is None


def test_cuad_group_aggregates_keep_structural_and_gold_offset_cohorts_separate():
    rows = [
        {
            "config": "recursive_128",
            "method": "recursive",
            "task_id": "t1",
            "contract_id": "contract-a",
            "question_template_id": "template-a",
            "gold_task_evaluable": "True",
            "offset_measurement_complete": "True",
            "n_chunks": 100,
            "gold_span_coverage": 0.9,
            "word_duplication_rate": 0.1,
        },
        {
            "config": "recursive_128",
            "method": "recursive",
            "task_id": "t2",
            "contract_id": "contract-a",
            "question_template_id": "template-b",
            "gold_task_evaluable": "False",
            "offset_measurement_complete": "False",
            "n_chunks": 200,
            "gold_span_coverage": 0.1,
            "word_duplication_rate": 0.9,
        },
    ]
    result = _group_aggregate(
        rows, "contract_id", dataset="cuad", split="validation"
    )[0]
    assert result["n_tasks"] == 2
    assert result["n_gold_evaluable_tasks"] == 1
    assert result["n_offset_complete_tasks"] == 1
    assert result["n_chunks"] == pytest.approx(150.0)
    assert result["gold_span_coverage"] == pytest.approx(0.9)
    assert result["word_duplication_rate"] == pytest.approx(0.1)


def test_aggregates_measure_only_the_common_cohort_and_keep_both_counts():
    rows = [
        {
            "config": "recursive_64_o13",
            "task_id": "eligible",
            "method": "recursive",
            "size_semantics": "target",
            "segmentation_source": "n/a",
            "n_chunks": 24,
            "gold_evaluable": True,
            "gold_evaluable_variants": 2,
            "gold_non_evaluable_variants": 0,
            "common_cohort_eligible": True,
            "offset_measurement_complete": True,
            "word_duplication_rate": 0.10,
            "gold_span_coverage": 1.0,
        },
        {
            "config": "recursive_64_o13",
            "task_id": "below-threshold",
            "method": "recursive",
            "size_semantics": "target",
            "segmentation_source": "n/a",
            "n_chunks": 12,
            "gold_evaluable": True,
            "gold_evaluable_variants": 1,
            "gold_non_evaluable_variants": 1,
            "common_cohort_eligible": False,
            "offset_measurement_complete": False,
            "word_duplication_rate": 0.30,
            "gold_span_coverage": 0.0,
        },
    ]

    aggregate = _aggregate_long(rows, dataset="techqa", split="validation")
    coverage = next(
        row for row in aggregate if row["metric"] == "gold_span_coverage"
    )
    # Gold quality uses all gold-evaluable tasks, not the retrieval cohort.
    assert coverage["mean"] == 0.5
    assert coverage["n"] == 2
    assert coverage["metric_scope"] == "gold_evaluable_tasks"
    assert coverage["n_tasks"] == 2
    assert coverage["n_common_cohort_tasks"] == 1
    assert coverage["mean_common_cohort"] == 1.0

    chunk_count = next(row for row in aggregate if row["metric"] == "n_chunks")
    assert chunk_count["mean"] == 18.0
    assert chunk_count["metric_scope"] == "all_selected_tasks"

    duplication = next(row for row in aggregate if row["metric"] == "word_duplication_rate")
    assert duplication["mean"] == pytest.approx(0.10)
    assert duplication["n"] == 1
    assert duplication["metric_scope"] == "all_tasks_with_complete_offsets"
    assert duplication["n_offset_complete_tasks"] == 1
    assert coverage["n_gold_evaluable_variants"] == 3
    assert coverage["n_gold_non_evaluable_variants"] == 1
    # La semantica della dimensione e la fonte di segmentazione non sono
    # metriche: devono sopravvivere come metadati della riga aggregata.
    assert coverage["size_semantics"] == "target"
    assert coverage["segmentation_source"] == "n/a"
