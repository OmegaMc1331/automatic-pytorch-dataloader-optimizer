from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from apdo.benchmark import ConfigMeasurement
from apdo.budget import BudgetController
from apdo.config import BenchmarkSettings, LoaderConfig
from apdo.lifecycle import (
    assess_representativeness,
    project_measurement_lifecycle,
    project_pass_lifecycle,
)
from apdo.metrics import CycleMetrics, MetricsSummary, PassMetrics
from apdo.profitability import estimate_profitability
from apdo.report import OptimizationResult
from apdo.resources import collect_environment
from apdo.validation import ValidationResult
from apdo.workload import diagnose_workload, evaluate_early_stop


def _make_cycle(
    *,
    cycle_index: int = 0,
    startup_s: float = 0.1,
    duration_s: float = 1.0,
    batches: int = 16,
    samples: int = 128,
    shutdown_s: float = 0.02,
    full_epoch: bool = True,
    latencies_s: tuple[float, ...] | None = None,
    worker_pids: tuple[int, ...] = (),
    data_wait_s: float | None = None,
    transfer_s: float | None = None,
    transfer_active: bool = False,
    step_latencies_s: tuple[float, ...] = (),
) -> CycleMetrics:
    lats = (
        latencies_s
        if latencies_s is not None
        else (duration_s / max(1, batches - 1),) * max(1, batches - 1)
    )
    return CycleMetrics(
        cycle_index=cycle_index,
        startup_s=startup_s,
        duration_s=duration_s,
        batches=batches,
        samples=samples,
        throughput=samples / max(duration_s, 1e-9),
        steady_elapsed_s=duration_s,
        steady_samples=samples,
        steady_throughput=samples / max(duration_s, 1e-9),
        latencies_s=lats,
        worker_pids=worker_pids,
        data_wait_s=data_wait_s,
        transfer_s=transfer_s,
        transfer_active=transfer_active,
        step_latencies_s=step_latencies_s,
        iterator_init_s=startup_s * 0.5,
        first_batch_s=startup_s * 0.5,
        shutdown_s=shutdown_s,
        cycle_wall_s=startup_s + duration_s + shutdown_s,
        full_epoch=full_epoch,
    )


def _make_summary(
    *,
    sustained: float = 100.0,
    amortized: float = 100.0,
    median_latency_s: float = 0.05,
    p95_latency_s: float = 0.06,
    total_elapsed_s: float = 1.2,
    full_epoch: bool = True,
) -> MetricsSummary:
    return MetricsSummary(
        median_throughput=sustained,
        mean_throughput=sustained,
        stdev_throughput=0.0,
        min_throughput=sustained,
        max_throughput=sustained,
        cv_throughput=0.0,
        ci_low_throughput=sustained,
        ci_high_throughput=sustained,
        median_latency_s=median_latency_s,
        p95_latency_s=p95_latency_s,
        mean_latency_s=median_latency_s,
        median_startup_s=0.1,
        peak_process_rss_bytes=None,
        peak_system_used_bytes=None,
        peak_gpu_memory_bytes=None,
        median_sustained_throughput=sustained,
        median_amortized_throughput=amortized,
        median_total_elapsed_s=total_elapsed_s,
        full_epoch=full_epoch,
    )


def test_unknown_epoch_length_on_capped_window_returns_none() -> None:
    cycle = _make_cycle(batches=8, samples=64, full_epoch=False)
    pass_metrics = PassMetrics(
        startup_s=0.1,
        steady_elapsed_s=1.0,
        batches=8,
        steady_samples=56,
        throughput=56.0,
        latencies_s=cycle.latencies_s,
        total_elapsed_s=1.2,
        cycles=(cycle,),
        expected_batches=None,
        full_epoch=False,
        total_samples=64,
        iterator_init_s=0.05,
        first_batch_s=0.05,
        worker_shutdown_s=0.02,
    )
    assert project_pass_lifecycle(pass_metrics, LoaderConfig(num_workers=0)) is None


def test_training_mode_lifecycle_projection_uses_full_batch_count() -> None:
    # 8 batches at 0.10 s/step -> duration_s=0.80 s, startup=0.20 s, shutdown=0.05 s
    # True 32-batch epoch = 0.20 + 32 * 0.10 + 0.05 = 3.45 s.
    cycle = _make_cycle(
        startup_s=0.2,
        duration_s=0.8,
        batches=8,
        samples=64,
        shutdown_s=0.05,
        full_epoch=False,
        data_wait_s=0.02,
        step_latencies_s=(0.1,) * 8,
    )
    pass_metrics = PassMetrics(
        startup_s=0.2,
        steady_elapsed_s=0.8,
        batches=8,
        steady_samples=64,
        throughput=80.0,
        latencies_s=cycle.latencies_s,
        total_elapsed_s=1.10,
        cycles=(cycle,),
        expected_batches=32,
        full_epoch=False,
        training=True,
        total_samples=64,
        iterator_init_s=0.1,
        first_batch_s=0.1,
        worker_shutdown_s=0.05,
    )
    proj = project_pass_lifecycle(pass_metrics, LoaderConfig(num_workers=0), expected_batches=32)
    assert proj is not None
    assert proj.steady_batch_s == pytest.approx(0.1)
    assert proj.projected_first_epoch_s == pytest.approx(3.45)
    assert proj.is_projected is True
    assert proj.coverage_ratio == pytest.approx(0.25)


def test_multi_epoch_inconsistent_cycle_and_pid_restart_detected() -> None:
    full_c0 = _make_cycle(
        cycle_index=0, batches=16, samples=128, full_epoch=True, worker_pids=(101, 102)
    )
    truncated_c1 = _make_cycle(
        cycle_index=1, batches=4, samples=32, full_epoch=True, worker_pids=(101, 102)
    )
    inconsistent_pass = PassMetrics(
        startup_s=0.1,
        steady_elapsed_s=2.0,
        batches=20,
        steady_samples=160,
        throughput=80.0,
        latencies_s=full_c0.latencies_s + truncated_c1.latencies_s,
        total_elapsed_s=2.5,
        cycles=(full_c0, truncated_c1),
        expected_batches=16,
        full_epoch=True,
        total_samples=160,
    )
    assert project_pass_lifecycle(inconsistent_pass, LoaderConfig(num_workers=2)) is None

    restarted_c1 = _make_cycle(
        cycle_index=1, batches=16, samples=128, full_epoch=True, worker_pids=(201, 202)
    )
    restarted_pass = PassMetrics(
        startup_s=0.1,
        steady_elapsed_s=2.0,
        batches=32,
        steady_samples=256,
        throughput=128.0,
        latencies_s=full_c0.latencies_s + restarted_c1.latencies_s,
        total_elapsed_s=2.5,
        cycles=(full_c0, restarted_c1),
        expected_batches=16,
        full_epoch=True,
        total_samples=256,
    )
    cfg = LoaderConfig(num_workers=2, prefetch_factor=2, persistent_workers=True)
    proj = project_pass_lifecycle(restarted_pass, cfg)
    assert proj is not None
    assert proj.worker_pids_persisted is False
    assert proj.evidence == "projected_persistent_unmeasured"


def test_representativeness_detects_ranking_inversion_drift_and_unknown_length() -> None:
    base_cycle = _make_cycle(
        batches=16,
        samples=128,
        startup_s=1.0,
        duration_s=0.5,
        full_epoch=False,
        latencies_s=(0.01,) * 8 + (0.03,) * 8,
    )
    base_pass = PassMetrics(
        startup_s=1.0,
        steady_elapsed_s=0.5,
        batches=16,
        steady_samples=120,
        throughput=240.0,
        latencies_s=base_cycle.latencies_s,
        total_elapsed_s=1.55,
        cycles=(base_cycle,),
        expected_batches=100,
        full_epoch=False,
        total_samples=128,
        iterator_init_s=0.5,
        first_batch_s=0.5,
        worker_shutdown_s=0.02,
    )
    base_meas = ConfigMeasurement(
        config=LoaderConfig(num_workers=2),
        status="ok",
        phase="worker_scan",
        passes=(base_pass,),
        summary=_make_summary(sustained=240.0, amortized=80.0, full_epoch=False),
    )
    cand_meas = ConfigMeasurement(
        config=LoaderConfig(num_workers=0),
        status="ok",
        phase="worker_scan",
        passes=(base_pass,),
        summary=_make_summary(sustained=120.0, amortized=300.0, full_epoch=False),
    )
    b_proj = project_measurement_lifecycle(base_meas, expected_batches=100)
    c_proj = project_measurement_lifecycle(cand_meas, expected_batches=100)
    rep = assess_representativeness(
        base_meas,
        cand_meas,
        expected_batches=100,
        full_epoch=False,
        planned_epochs=10,
        baseline_projection=b_proj,
        candidate_projection=c_proj,
    )
    assert rep["window_type"] == "capped_known_length"
    assert rep["low_coverage"] is True
    assert rep["startup_dominated"] is True
    assert rep["ranking_inversion"] is True
    assert rep["latency_drift_ratio"] == pytest.approx(3.0)
    assert rep["representative_for_economics"] is False
    assert "sustained_amortized_inversion" in rep["issues"]
    assert "non_stationary_latency_drift" in rep["issues"]

    rep_unknown = assess_representativeness(
        base_meas,
        cand_meas,
        expected_batches=None,
        full_epoch=False,
    )
    assert rep_unknown["window_type"] == "unknown_epoch_length"
    assert rep_unknown["coverage_ratio"] is None
    assert "unknown_epoch_length" in rep_unknown["issues"]
    assert rep_unknown["representative_for_economics"] is False


def test_workload_startup_fraction_no_double_count_and_missing_signals_not_compute_bound() -> None:
    c0 = _make_cycle(cycle_index=0, startup_s=2.0, duration_s=3.0, shutdown_s=0.0)
    c1 = _make_cycle(cycle_index=1, startup_s=2.0, duration_s=3.0, shutdown_s=0.0)
    pass_multi = PassMetrics(
        startup_s=2.0,
        steady_elapsed_s=3.0,
        batches=32,
        steady_samples=120,
        throughput=40.0,
        latencies_s=c0.latencies_s + c1.latencies_s,
        total_elapsed_s=10.0,
        cycles=(c0, c1),
        expected_batches=16,
        full_epoch=True,
        total_samples=256,
        iterator_init_s=2.0,
        first_batch_s=2.0,
        worker_startup_overhead_s=2.0,
        worker_shutdown_s=0.0,
        loader_cleanup_s=0.0,
        construction_s=0.0,
    )
    meas_multi = ConfigMeasurement(
        config=LoaderConfig(num_workers=2),
        status="ok",
        phase="worker_scan",
        passes=(pass_multi,),
        summary=_make_summary(total_elapsed_s=10.0),
    )
    diag_multi = diagnose_workload(meas_multi, mode="loader")
    assert diag_multi.startup_fraction == pytest.approx(0.4)
    assert diag_multi.classification != "startup_bound"

    # Missing startup_fraction, tail_stall_ratio, and active CUDA transfer_fraction
    c_missing = _make_cycle(
        startup_s=0.0,
        duration_s=10.0,
        shutdown_s=0.0,
        latencies_s=(),
        data_wait_s=0.1,
        transfer_s=None,
        transfer_active=True,
    )
    p_missing = PassMetrics(
        startup_s=0.0,
        steady_elapsed_s=10.0,
        batches=16,
        steady_samples=128,
        throughput=12.8,
        latencies_s=(),
        gpu_transfer_active=True,
        total_elapsed_s=None,
        cycles=(c_missing,),
        expected_batches=16,
        full_epoch=True,
        training=True,
        total_samples=128,
    )
    m_missing = ConfigMeasurement(
        config=LoaderConfig(num_workers=0),
        status="ok",
        phase="baseline_diagnostic",
        passes=(p_missing, p_missing),
        summary=_make_summary(median_latency_s=0.0, p95_latency_s=0.0, total_elapsed_s=10.0),
    )
    diag_missing = diagnose_workload(m_missing, mode="training")
    assert diag_missing.classification == "unknown"
    assert diag_missing.confidence == "low"
    assert diag_missing.max_plausible_speedup_fraction is None

    stop = evaluate_early_stop(
        diagnostic=diag_missing,
        incurred_cost_s=10.0,
        estimated_remaining_cost_s=50.0,
        min_improvement=0.05,
        planned_epochs=10,
        planned_sessions=1,
        baseline_epoch_s=10.0,
        remaining_budget_s=None,
        required_validation_s=None,
        baseline_num_workers=0,
    )
    assert stop.should_stop is False


def test_budget_zero_reservation_not_free_and_no_cleanup_double_count() -> None:
    bc = BudgetController(budget_s=60.0)
    assert bc.reserve_validation(0.0) is False
    assert bc.validation_available(0.0) is False

    bc2 = BudgetController(budget_s=300.0)
    base = LoaderConfig(num_workers=2)
    cand = LoaderConfig(num_workers=0)
    bc2.note_trial(10.0, "search", config=base, cleanup_s=2.0)
    bc2.note_trial(2.0, "search", config=cand, cleanup_s=0.5)
    est = bc2.estimate_pair_validation_cost(
        base, cand, validation_rounds=10, warmup_runs=1, overhead_factor=1.0
    )
    assert est == pytest.approx(132.0)
    assert bc2.reserve_validation(est) is True
    payload = bc2.to_dict()
    assert payload["predicted_validation_cost_s"] == pytest.approx(132.0)
    assert payload["actual_validation_cost_s"] is None
    assert payload["validation_reservation_error_s"] is None


def test_report_summary_distinguishes_rejected_counterfactual_gain() -> None:
    base_cfg = LoaderConfig(num_workers=2)
    cand_cfg = LoaderConfig(num_workers=0)
    base_meas = ConfigMeasurement(
        config=base_cfg,
        status="ok",
        phase="worker_scan",
        passes=(),
        summary=_make_summary(sustained=100.0, amortized=100.0),
    )
    cand_meas = ConfigMeasurement(
        config=cand_cfg,
        status="ok",
        phase="worker_scan",
        passes=(),
        summary=_make_summary(sustained=200.0, amortized=200.0),
    )
    val = ValidationResult(
        status="confirmed",
        baseline_config=base_cfg,
        candidate_config=cand_cfg,
        baseline_summary=base_meas.summary,
        candidate_summary=cand_meas.summary,
        improvement_percent=100.0,
        ci_low_percent=95.0,
        ci_high_percent=105.0,
        min_improvement_percent=5.0,
        observations=(),
        failures=(),
        reason="confirmed",
        enabled=True,
        policy="minimum",
        selection_metric="amortized",
        planned_pairs=10,
        statistical_p_value=0.0009765625,
        statistical_alpha=0.05,
        sign_test_successes=10,
    )
    settings = BenchmarkSettings(
        batch_size=32,
        requested_device="cpu",
        device="cpu",
        warmup_runs=1,
        repetitions=2,
        max_batches=None,
        max_workers=2,
        max_ram_gb=None,
        dataset_size=128,
        cpu_count=4,
        seed=0,
        initial_config=base_cfg,
        recommendation_policy="profitable",
    )
    env = collect_environment()
    res = OptimizationResult(
        best_config=base_cfg,
        fastest_config=cand_cfg,
        baseline_throughput=100.0,
        baseline_amortized_throughput=100.0,
        improvement_percent=0.0,
        selection_reason="retained unprofitable",
        measurements=(base_meas, cand_meas),
        validation=val,
        settings=settings,
        environment=env,
        warnings=(),
        started_at=datetime.now(timezone.utc),
        duration_s=50.0,
        recommendation_policy="profitable",
        adoption_decision="retained_unprofitable",
    )
    text = res.summary()
    assert "validated candidate gain:" in text
    assert "not adopted: retained_unprofitable" in text


def test_profitability_rejects_partial_multi_epoch_pairs() -> None:
    c0 = _make_cycle(cycle_index=0, batches=16, samples=128, full_epoch=True)
    c1_short = _make_cycle(cycle_index=1, batches=4, samples=32, full_epoch=True)
    bad_pass = PassMetrics(
        startup_s=0.1,
        steady_elapsed_s=2.0,
        batches=20,
        steady_samples=160,
        throughput=80.0,
        latencies_s=c0.latencies_s + c1_short.latencies_s,
        total_elapsed_s=2.5,
        cycles=(c0, c1_short),
        expected_batches=16,
        full_epoch=True,
        total_samples=160,
    )
    est = estimate_profitability(
        baseline_summary=_make_summary(),
        optimized_summary=_make_summary(sustained=200.0, amortized=200.0),
        optimization_cost_s=10.0,
        epochs=2,
        validation_status="confirmed",
        confirmed=True,
        candidate_is_baseline=False,
        planned_epochs=10,
        paired_observations=[(bad_pass, bad_pass)],
    )
    assert est.status == "insufficient_data"
    assert not math.isfinite(est.net_savings_s or float("nan"))
