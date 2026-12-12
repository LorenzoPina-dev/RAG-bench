import math
import time

import pytest

from ragbench.evaluation.metrics import PerformanceProfiler, _converti_risultato_ragas, costruisci_campioni_ragas, percentile


def test_percentile_filters_nonfinite_and_validates_range():
    assert percentile([0, 1, 2, float("nan"), float("inf"), None], 95) == pytest.approx(1.9)
    with pytest.raises(ValueError, match="tra 0 e 100"):
        percentile([1, 2], 101)


def test_ragas_sample_builder_rejects_misaligned_inputs_before_optional_import():
    with pytest.raises(ValueError, match="liste allineate"):
        costruisci_campioni_ragas(
            domande=["q1", "q2"],
            risposte=["a1"],
            contesti=[["c1"], ["c2"]],
            riferimenti=["r1", "r2"],
        )


def test_ragas_score_conversion_ignores_nan_and_preserves_metric_union():
    class Result:
        scores = [
            {"faithfulness": 0.8, "answer_relevancy": float("nan")},
            {"faithfulness": 0.6, "context_precision": 0.5},
        ]

    means, rows = _converti_risultato_ragas(Result())
    assert means["faithfulness"] == pytest.approx(0.7)
    assert means["answer_relevancy"] is None
    assert means["context_precision"] == pytest.approx(0.5)
    assert len(rows) == 2


def test_profiler_samples_memory_during_execution_and_exposes_scope():
    class FakeGPU:
        nome = "fake"

        def __init__(self):
            self.calls = 0

        def memoria_usata_mb(self):
            self.calls += 1
            return float(self.calls)

        def memoria_totale_mb(self):
            return 128.0

    profiler = PerformanceProfiler()
    profiler._gpu = FakeGPU()
    ram_calls = {"n": 0}

    def fake_ram():
        ram_calls["n"] += 1
        return float(100 + ram_calls["n"])

    cpu_calls = {"n": 0}

    def fake_cpu():
        cpu_calls["n"] += 1
        return float(cpu_calls["n"]) / 2

    profiler.ram_mb = fake_ram
    profiler._cpu_time_s = fake_cpu
    profiler.inizia()
    time.sleep(0.15)
    profiler.termina()
    summary = profiler.riepilogo()

    assert summary["resource_sample_interval_ms"] == 100
    assert summary["ram_samples_count"] >= 3
    assert summary["gpu_samples_count"] >= 3
    assert summary["ram_max_sampled_mb"] >= summary["ram_start_mb"]
    assert summary["gpu_memoria_max_sampled_mb"] is not None
    assert summary["process_cpu_time_s"] >= 0
    assert summary["cpu_core_equivalents_mean"] is not None
