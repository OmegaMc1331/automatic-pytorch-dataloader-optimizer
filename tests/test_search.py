from __future__ import annotations

from dataclasses import replace

import pytest

from apdo.benchmark import StageResult
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.search import adaptive_worker_counts, build_search_trace
from tests.helpers import make_failed_measurement, make_measurement


def test_adaptive_worker_counts_keep_endpoints() -> None:
    assert adaptive_worker_counts((0, 1, 2, 4, 8)) == (0, 1, 2, 8)
    assert adaptive_worker_counts((0, 1, 2)) == (0, 1, 2)
    assert adaptive_worker_counts((0, 1)) == (0, 1)


def test_adaptive_worker_counts_reject_empty_input() -> None:
    with pytest.raises(ConfigurationError):
        adaptive_worker_counts(())


def test_search_trace_records_statuses_and_budget_skips() -> None:
    baseline = LoaderConfig()
    selected = LoaderConfig(num_workers=1, prefetch_factor=2)
    fastest = LoaderConfig(num_workers=2, prefetch_factor=2)
    failed = make_failed_measurement(LoaderConfig(num_workers=4))
    measurements = (
        make_measurement(baseline, (100.0, 100.0)),
        make_measurement(selected, (120.0, 121.0)),
        make_measurement(fastest, (130.0, 131.0)),
        failed,
    )
    stage = StageResult(measurements=measurements, orders=())

    trace = build_search_trace(
        strategy="adaptive",
        stages=(("screening", stage),),
        planned_rounds=2,
        selected_config=selected,
        fastest_config=fastest,
        cache_hit=True,
        cache_config=baseline,
        selection_metric="sustained",
    )

    assert trace.strategy == "adaptive"
    assert trace.candidate_count == 4
    assert trace.measured_count == 3
    assert trace.total_trials == 6
    assert trace.cache_hit
    assert trace.stages[0].name == "screening"
    assert trace.stages[0].actual_rounds == 2
    statuses = {candidate.config: candidate.status for candidate in trace.candidates}
    assert statuses[selected] == "finalist"
    assert statuses[fastest] == "finalist"
    assert statuses[failed.config] == "failed"
    assert statuses[baseline] == "not_promoted"
    assert "cached recommendation used" in trace.summary()
    assert trace.to_dict()["candidate_count"] == 4
    assert trace.to_dict()["total_trials"] == 6
    assert trace.to_dict()["selection_metric"] == "sustained"


def test_search_trace_selection_value_follows_the_selected_metric() -> None:
    config = LoaderConfig(num_workers=1, prefetch_factor=2)
    measurement = make_measurement(config, (100.0, 100.0))
    summary = measurement.summary_or_raise()
    measurement = replace(
        measurement,
        summary=replace(
            summary,
            median_sustained_throughput=100.0,
            median_amortized_throughput=20.0,
        ),
    )
    stage = StageResult(measurements=(measurement,), orders=())

    trace = build_search_trace(
        strategy="grid",
        stages=(("worker_scan", stage),),
        planned_rounds=2,
        selected_config=config,
        fastest_config=config,
        selection_metric="amortized",
    )

    candidate = trace.candidates[0]
    assert candidate.selection_metric == "amortized"
    assert candidate.selection_value == 20.0
    assert candidate.sustained_throughput == 100.0
    assert candidate.amortized_throughput == 20.0


def test_search_trace_rejects_unknown_strategy() -> None:
    with pytest.raises(ConfigurationError):
        build_search_trace(strategy="unknown", stages=(), planned_rounds=3)
