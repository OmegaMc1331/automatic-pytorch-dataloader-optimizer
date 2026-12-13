from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import apdo
from apdo import (
    EARLY_STOP_REASONS,
    PRUNING_REASONS,
    RECOMMENDATION_POLICIES,
    SEARCH_STRATEGIES,
    WORKLOAD_CLASSES,
    BudgetController,
    ConfigurationError,
    LoaderConfig,
    optimize,
)
from apdo.benchmark import ConfigMeasurement
from apdo.cli import build_parser
from apdo.lifecycle import (
    compare_lifecycle_projections,
    project_measurement_lifecycle,
    project_pass_lifecycle,
)
from apdo.metrics import CycleMetrics, PassMetrics
from apdo.profitability import estimate_profitability
from apdo.search import make_pruned_candidate, should_prune_multiworker_family
from apdo.workload import diagnose_workload, evaluate_early_stop
from tests.helpers import make_lifecycle_pass


def _make_detailed_measurement(
    config: LoaderConfig,
    *,
    batches: int,
    expected_batches: int,
    startup_s: float,
    steady_batch_s: float,
    shutdown_s: float = 0.05,
    construction_s: float = 0.02,
    cleanup_s: float = 0.02,
    epochs: int = 1,
    subsequent_startup_s: float | None = None,
    worker_pids: tuple[int, ...] = (),
    training: bool = False,
    data_wait_s: float | None = None,
    transfer_s: float | None = None,
    transfer_active: bool = False,
    p95_multiplier: float = 1.1,
    cv_jitter: tuple[float, ...] = (1.0, 1.0, 1.0),
) -> ConfigMeasurement:
    batch_size = 32
    full_epoch = batches == expected_batches
    passes: list[PassMetrics] = []
    for factor in cv_jitter:
        cycles: list[CycleMetrics] = []
        for ep in range(epochs):
            ep_startup = (
                startup_s if ep == 0 or subsequent_startup_s is None else subsequent_startup_s
            )
            steady_dur = steady_batch_s * max(1, batches - 1) * factor
            wall = ep_startup + steady_dur + shutdown_s
            steady_samples = batch_size * max(1, batches - 1)
            total_samples = batch_size * batches
            stall_count = max(1, int(round(batches * 0.1))) if p95_multiplier > 1.5 else 1
            normal_count = max(1, batches - 1 - stall_count)
            latencies = tuple(
                [steady_batch_s * factor] * normal_count
                + [steady_batch_s * factor * p95_multiplier] * stall_count
            )
            cycles.append(
                CycleMetrics(
                    cycle_index=ep,
                    startup_s=ep_startup,
                    duration_s=steady_dur,
                    batches=batches,
                    samples=total_samples,
                    throughput=steady_samples / max(1e-9, steady_dur),
                    steady_elapsed_s=steady_dur,
                    steady_samples=steady_samples,
                    steady_throughput=steady_samples / max(1e-9, steady_dur),
                    latencies_s=latencies,
                    worker_pids=worker_pids,
                    data_wait_s=data_wait_s * factor if data_wait_s is not None else None,
                    transfer_s=transfer_s * factor if transfer_s is not None else None,
                    transfer_active=transfer_active,
                    iterator_init_s=ep_startup * 0.3,
                    first_batch_s=ep_startup * 0.7,
                    shutdown_s=shutdown_s,
                    cycle_wall_s=wall,
                    full_epoch=full_epoch,
                )
            )
        total_elapsed = construction_s + sum(c.cycle_wall_s for c in cycles) + cleanup_s
        steady_samples = sum(c.steady_samples for c in cycles)
        steady_elapsed = sum(c.duration_s for c in cycles)
        total_samples = sum(c.samples for c in cycles)
        passes.append(
            PassMetrics(
                startup_s=cycles[0].startup_s,
                steady_elapsed_s=steady_elapsed,
                batches=sum(c.batches for c in cycles),
                steady_samples=steady_samples,
                throughput=steady_samples / max(1e-9, steady_elapsed),
                latencies_s=tuple(lat for c in cycles for lat in c.latencies_s),
                gpu_transfer_active=transfer_active,
                construction_s=construction_s,
                total_elapsed_s=total_elapsed,
                sustained_throughput=steady_samples / max(1e-9, steady_elapsed),
                cycles=tuple(cycles),
                expected_batches=expected_batches,
                full_epoch=full_epoch,
                training=training,
                data_wait_s=sum(c.data_wait_s for c in cycles if c.data_wait_s is not None)
                if training and data_wait_s is not None
                else None,
                transfer_s=sum(c.transfer_s for c in cycles if c.transfer_s is not None)
                if transfer_active and transfer_s is not None
                else None,
                amortized_throughput=total_samples / total_elapsed,
                total_samples=total_samples,
                iterator_init_s=cycles[0].iterator_init_s,
                first_batch_s=cycles[0].first_batch_s,
                worker_shutdown_s=sum(c.shutdown_s for c in cycles),
                loader_cleanup_s=cleanup_s,
            )
        )

    from apdo.metrics import summarize_passes

    summary = summarize_passes(passes)
    return ConfigMeasurement(
        config=config,
        phase="worker_scan",
        status="ok",
        passes=tuple(passes),
        summary=summary,
        epochs=epochs,
        training=training,
    )


def test_constants_and_public_exports() -> None:
    assert "efficient" in SEARCH_STRATEGIES
    assert RECOMMENDATION_POLICIES == ("performance", "profitable")
    assert "compute_bound" in WORKLOAD_CLASSES
    assert "dominated_with_margin" in PRUNING_REASONS
    assert "compute_bound_diagnostic" in EARLY_STOP_REASONS
    assert hasattr(apdo, "FullEpochProjection")
    assert hasattr(apdo, "WorkloadDiagnostic")
    assert hasattr(apdo, "EarlyStopDecision")


def test_full_epoch_projection_detects_capped_window_reversal() -> None:
    nw0 = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=64,
        expected_batches=391,
        startup_s=0.05,
        steady_batch_s=0.06,
    )
    nw2 = _make_detailed_measurement(
        LoaderConfig(num_workers=2, prefetch_factor=2),
        batches=64,
        expected_batches=391,
        startup_s=15.0,
        steady_batch_s=0.002,
    )

    assert nw0.summary is not None and nw2.summary is not None
    assert nw0.summary.median_amortized_throughput > nw2.summary.median_amortized_throughput

    proj0 = project_measurement_lifecycle(nw0, expected_batches=391, planned_epochs=3)
    proj2 = project_measurement_lifecycle(nw2, expected_batches=391, planned_epochs=3)
    assert proj0 is not None and proj2 is not None
    assert proj0.is_projected is True
    assert proj2.is_projected is True
    assert proj0.coverage_ratio == pytest.approx(64 / 391)
    assert proj2.projected_first_epoch_s < proj0.projected_first_epoch_s

    comparison = compare_lifecycle_projections(proj0, proj2, planned_epochs=3)
    assert comparison["is_projected"] is True
    assert comparison["projected_first_epoch_savings_s"] > 0.0

    should_prune, _ = should_prune_multiworker_family(
        (nw0, nw2),
        selection_metric="amortized",
        expected_batches=391,
        planned_epochs=3,
    )
    assert should_prune is False


def test_persistent_workers_multi_epoch_vs_single_epoch_projection() -> None:
    cfg = LoaderConfig(num_workers=2, persistent_workers=True, prefetch_factor=2)
    single_epoch = _make_detailed_measurement(
        cfg,
        batches=20,
        expected_batches=20,
        startup_s=4.0,
        steady_batch_s=0.01,
        epochs=1,
        worker_pids=(101, 102),
    )
    multi_epoch = _make_detailed_measurement(
        cfg,
        batches=20,
        expected_batches=20,
        startup_s=4.0,
        subsequent_startup_s=0.02,
        steady_batch_s=0.01,
        epochs=2,
        worker_pids=(101, 102),
    )

    proj_single = project_pass_lifecycle(
        single_epoch.passes[0], cfg, expected_batches=20, planned_epochs=5
    )
    proj_multi = project_pass_lifecycle(
        multi_epoch.passes[0], cfg, expected_batches=20, planned_epochs=5
    )
    assert proj_single is not None and proj_multi is not None
    assert proj_single.evidence == "projected_persistent_unmeasured"
    assert proj_single.worker_pids_persisted is None
    assert proj_multi.evidence == "measured_multi_epoch"
    assert proj_multi.worker_pids_persisted is True
    assert proj_multi.projected_subsequent_epoch_s < proj_multi.projected_first_epoch_s
    assert proj_multi.session_duration(5) < proj_single.session_duration(5)


def test_conservative_pruning_prunes_clear_domination_and_protects_uncertain_cases() -> None:
    nw0_fast = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=64,
        expected_batches=64,
        startup_s=0.005,
        steady_batch_s=0.001,
    )
    nw2_slow = _make_detailed_measurement(
        LoaderConfig(num_workers=2, prefetch_factor=2),
        batches=64,
        expected_batches=64,
        startup_s=12.0,
        steady_batch_s=0.015,
    )
    pruned, reason = should_prune_multiworker_family(
        (nw0_fast, nw2_slow),
        selection_metric="amortized",
        expected_batches=64,
        planned_epochs=10,
    )
    assert pruned is True
    assert "dominated" in reason

    nw0_noisy = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=64,
        expected_batches=64,
        startup_s=0.005,
        steady_batch_s=0.001,
        cv_jitter=(0.4, 1.0, 2.2),
    )
    pruned_noisy, _ = should_prune_multiworker_family(
        (nw0_noisy, nw2_slow),
        selection_metric="amortized",
        expected_batches=64,
        planned_epochs=10,
    )
    assert pruned_noisy is False

    pruned_candidate = make_pruned_candidate(
        LoaderConfig(num_workers=2, prefetch_factor=4, persistent_workers=True),
        phase="flag_sweep",
        pruning_reason="dominated_with_margin",
        detail=reason,
    )
    assert pruned_candidate.measured_rounds == 0
    assert pruned_candidate.selection_value is None
    assert pruned_candidate.status == "eliminated"


def test_workload_diagnostics_loader_vs_training_and_negative_controls() -> None:
    loader_baseline = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=32,
        expected_batches=32,
        startup_s=0.01,
        steady_batch_s=0.005,
        training=False,
    )
    diag_loader = diagnose_workload(loader_baseline, mode="loader")
    assert diag_loader.classification != "compute_bound"
    assert diag_loader.max_plausible_speedup_fraction is None

    compute_bound = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=32,
        expected_batches=32,
        startup_s=0.01,
        steady_batch_s=0.10,
        training=True,
        data_wait_s=0.09,
        transfer_s=0.03,
        transfer_active=True,
        p95_multiplier=1.1,
    )
    diag_cb = diagnose_workload(compute_bound, mode="training")
    assert diag_cb.classification == "compute_bound"
    assert diag_cb.max_plausible_speedup_fraction is not None
    assert diag_cb.max_plausible_speedup_fraction < 0.05

    stop_cb = evaluate_early_stop(
        diagnostic=diag_cb,
        incurred_cost_s=5.0,
        estimated_remaining_cost_s=100.0,
        min_improvement=0.05,
        planned_epochs=3,
        planned_sessions=1,
        baseline_epoch_s=3.0,
        remaining_budget_s=None,
        required_validation_s=None,
        baseline_num_workers=0,
    )
    assert stop_cb.should_stop is True
    assert stop_cb.reason == "compute_bound_diagnostic"

    high_transfer = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=32,
        expected_batches=32,
        startup_s=0.01,
        steady_batch_s=0.10,
        training=True,
        data_wait_s=0.09,
        transfer_s=0.45,
        transfer_active=True,
        p95_multiplier=1.1,
    )
    diag_transfer = diagnose_workload(high_transfer, mode="training")
    assert diag_transfer.classification != "compute_bound"

    stall_heavy = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=32,
        expected_batches=32,
        startup_s=0.01,
        steady_batch_s=0.10,
        training=True,
        data_wait_s=0.09,
        p95_multiplier=5.0,
    )
    diag_stalls = diagnose_workload(stall_heavy, mode="training")
    assert diag_stalls.classification != "compute_bound"

    unknown_horizon = evaluate_early_stop(
        diagnostic=diag_transfer,
        incurred_cost_s=5.0,
        estimated_remaining_cost_s=500.0,
        min_improvement=0.05,
        planned_epochs=None,
        planned_sessions=1,
        baseline_epoch_s=3.0,
        remaining_budget_s=None,
        required_validation_s=None,
        baseline_num_workers=0,
    )
    assert unknown_horizon.should_stop is False


def test_dynamic_budget_controller_separates_worker_tiers() -> None:
    budget = BudgetController(120.0)
    nw0 = LoaderConfig(num_workers=0)
    nw2 = LoaderConfig(num_workers=2, prefetch_factor=2)
    budget.note_trial(0.1, "search", config=nw0, cleanup_s=0.01)
    budget.note_trial(0.12, "search", config=nw0, cleanup_s=0.01)
    budget.note_trial(15.0, "search", config=nw2, cleanup_s=0.2)
    budget.note_trial(17.0, "search", config=nw2, cleanup_s=0.2)

    est_nw0 = budget.estimate_trial_cost(nw0)
    est_nw2 = budget.estimate_trial_cost(nw2)
    assert est_nw0 is not None and est_nw2 is not None
    assert est_nw0 < 0.25
    assert est_nw2 > 16.0

    val_cost = budget.estimate_pair_validation_cost(nw2, nw0, validation_rounds=10, warmup_runs=1)
    assert val_cost > 180.0
    assert budget.reserve_validation(val_cost) is False


def test_paired_statistics_distinguished_in_profitability() -> None:
    pairs = [
        (
            make_lifecycle_pass((10.0, 10.0), fixed_s=0.5),
            make_lifecycle_pass((5.0, 5.0), fixed_s=0.5),
        ),
        (
            make_lifecycle_pass((12.0, 12.0), fixed_s=0.5),
            make_lifecycle_pass((6.0, 6.0), fixed_s=0.5),
        ),
        (
            make_lifecycle_pass((20.0, 20.0), fixed_s=0.5),
            make_lifecycle_pass((8.0, 8.0), fixed_s=0.5),
        ),
    ]
    est = estimate_profitability(
        baseline_summary=None,
        optimized_summary=None,
        optimization_cost_s=5.0,
        epochs=2,
        validation_status="confirmed",
        confirmed=True,
        candidate_is_baseline=False,
        planned_epochs=4,
        planned_sessions=1,
        paired_observations=pairs,
    )
    assert est.status == "profitable"
    assert est.paired_statistics is not None
    assert (
        est.paired_statistics["mean_paired_diff_s"] != est.paired_statistics["median_paired_diff_s"]
    )
    assert "diff_of_medians_s" in est.paired_statistics
    assert "median_relative_improvement_percent" in est.paired_statistics


def test_profitable_policy_retains_baseline_without_faking_statistical_regression(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = TensorDataset(torch.randn(128, 8), torch.randint(0, 2, (128,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    def _fake_optimize_run(policy: str, planned_epochs: int | None):
        return optimize(
            dataloader=loader,
            device="cpu",
            search_strategy="efficient",
            recommendation_policy=policy,
            planned_epochs=planned_epochs,
            max_workers=1,
            max_batches=4,
            rounds=2,
            validation=False,
        )

    res = _fake_optimize_run("profitable", None)
    assert res.initial_config == res.settings.initial_config
    assert res.best_config == LoaderConfig(num_workers=0)
    assert res.recommendation_policy == "profitable"
    assert res.workload_diagnostic is not None
    assert res.lifecycle_projection is not None
    payload = res.to_dict()
    assert payload["schema_version"] == 5
    assert payload["recommended"]["recommendation_policy"] == "profitable"
    assert payload["recommended"]["adoption_decision"] == res.adoption_decision


def test_efficient_search_end_to_end_and_html_report(tmp_path: Path) -> None:
    dataset = TensorDataset(torch.randn(128, 8), torch.randint(0, 2, (128,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)
    result = optimize(
        dataloader=loader,
        device="cpu",
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="performance",
        max_workers=1,
        max_batches=4,
        rounds=2,
        validation=False,
    )
    assert result.initial_config == LoaderConfig(num_workers=0)
    assert result.search_trace is not None
    assert result.search_trace.strategy == "efficient"
    assert result.workload_diagnostic is not None
    json_path = tmp_path / "efficient.json"
    html_path = tmp_path / "efficient.html"
    result.to_json(json_path)
    result.to_html(html_path)
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 5
    assert loaded["workload_diagnostic"]["scope"] == "loader"
    assert "Search strategy" in html_path.read_text(encoding="utf-8")


def test_training_compute_bound_early_stopping_end_to_end() -> None:
    dataset = TensorDataset(torch.randn(128, 8), torch.randint(0, 2, (128,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    def make_slow_compute_step():
        def step(batch):
            time.sleep(0.03)
            return batch

        return step

    result = optimize(
        dataloader=loader,
        device="cpu",
        mode="training",
        training_step_factory=make_slow_compute_step,
        search_strategy="efficient",
        early_stopping=True,
        epochs=1,
        max_workers=2,
        max_batches=4,
        rounds=2,
        training_rounds=2,
        validation=True,
        validation_rounds=8,
    )
    assert result.workload_diagnostic is not None
    assert result.workload_diagnostic["classification"] == "compute_bound"
    assert result.early_stop is not None
    assert result.early_stop["should_stop"] is True
    assert result.early_stop["reason"] == "compute_bound_diagnostic"
    assert result.best_config == result.initial_config
    assert result.adoption_decision == "retained_early_stopped"
    assert result.search_trace is not None
    assert result.search_trace.pruned_count >= 1


def test_cli_parses_v110_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "benchmark",
            "--dataset",
            "mod:fn",
            "--search-strategy",
            "efficient",
            "--recommendation-policy",
            "profitable",
            "--early-stopping",
            "--planned-epochs",
            "20",
        ]
    )
    assert args.search_strategy == "efficient"
    assert args.recommendation_policy == "profitable"
    assert args.early_stopping is True
    assert args.planned_epochs == 20


def test_profitable_policy_confirmed_candidate_adopted_or_retained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apdo import optimizer as opt_mod
    from apdo.validation import ValidationObservation, analyze_validation

    dataset = TensorDataset(torch.randn(128, 8), torch.randint(0, 2, (128,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)
    cand_cfg = LoaderConfig(num_workers=1, prefetch_factor=2)

    base_meas = _make_detailed_measurement(
        LoaderConfig(num_workers=0),
        batches=4,
        expected_batches=4,
        startup_s=0.01,
        steady_batch_s=0.10,
    )
    cand_meas = _make_detailed_measurement(
        cand_cfg,
        batches=4,
        expected_batches=4,
        startup_s=0.01,
        steady_batch_s=0.05,
    )
    val_obs = tuple(
        ValidationObservation(
            round_index=i,
            baseline=make_lifecycle_pass((0.40,), fixed_s=0.05, throughput=100.0),
            candidate=make_lifecycle_pass((0.20,), fixed_s=5.0, throughput=200.0),
        )
        for i in range(10)
    )
    fake_validation = analyze_validation(
        LoaderConfig(num_workers=0),
        cand_cfg,
        val_obs,
        enabled=True,
        min_improvement=0.05,
        seed=42,
        planned_pairs=10,
    )
    assert fake_validation.confirmed is True

    from apdo.benchmark import StageResult

    monkeypatch.setattr(
        opt_mod,
        "_run_stage",
        lambda **kwargs: StageResult(
            measurements=(base_meas, cand_meas) if kwargs["phase"] == "worker_scan" else (),
            orders=(),
            budget_exhausted=False,
        ),
    )
    monkeypatch.setattr(
        opt_mod,
        "_run_validation",
        lambda **kwargs: (fake_validation, (), False),
    )

    unprofitable = optimize(
        dataloader=loader,
        device="cpu",
        search_strategy="grid",
        recommendation_policy="profitable",
        planned_epochs=1,
        max_workers=1,
        max_batches=4,
        rounds=2,
    )
    assert unprofitable.validation.status == "confirmed"
    assert unprofitable.validated_config == cand_cfg
    assert unprofitable.best_config == LoaderConfig(num_workers=0)
    assert unprofitable.adoption_decision in {
        "retained_unprofitable",
        "retained_economic_uncertain",
    }
    assert unprofitable.profitability is not None
    assert unprofitable.profitability.adoption_benefit_s == 0.0
    assert unprofitable.candidate_profitability is not None

    profitable = optimize(
        dataloader=loader,
        device="cpu",
        search_strategy="grid",
        recommendation_policy="profitable",
        planned_epochs=500,
        max_workers=1,
        max_batches=4,
        rounds=2,
    )
    assert profitable.validation.status == "confirmed"
    assert profitable.best_config == cand_cfg
    assert profitable.adoption_decision == "adopted"
    assert profitable.economically_preferred_config == cand_cfg

    missing_horizon = optimize(
        dataloader=loader,
        device="cpu",
        search_strategy="grid",
        recommendation_policy="profitable",
        planned_epochs=None,
        max_workers=1,
        max_batches=4,
        rounds=2,
    )
    assert missing_horizon.validation.status == "confirmed"
    assert missing_horizon.best_config == LoaderConfig(num_workers=0)
    assert missing_horizon.adoption_decision == "retained_insufficient_economic_data"


def test_wait_pypi_simple_visibility_retries_mismatch_and_timeout() -> None:
    from benchmarks.wait_pypi_simple import wait_for_simple_visibility

    calls = {"n": 0}
    now = {"t": 0.0}

    def fake_clock() -> float:
        return now["t"]

    def fake_sleep(dt: float) -> None:
        now["t"] += dt

    def flaky_fetcher(url: str) -> dict[str, str | None]:
        calls["n"] += 1
        if calls["n"] < 3:
            return {"apdo-1.0.1-py3-none-any.whl": "old"}
        return {
            "apdo-1.1.0-py3-none-any.whl": "abc123",
            "apdo-1.1.0.tar.gz": "def456",
        }

    result = wait_for_simple_visibility(
        index_url="https://pypi.org",
        project="apdo",
        expected_files={
            "apdo-1.1.0-py3-none-any.whl": "abc123",
            "apdo-1.1.0.tar.gz": "def456",
        },
        timeout_s=30.0,
        interval_s=5.0,
        fetcher=flaky_fetcher,
        sleeper=fake_sleep,
        clock=fake_clock,
    )
    assert result["status"] == "visible"
    assert result["attempts"] == 4
    assert result["consecutive_hits"] == 2

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        wait_for_simple_visibility(
            index_url="https://pypi.org",
            project="apdo",
            expected_files={"apdo-1.1.0-py3-none-any.whl": "expected_hash"},
            timeout_s=30.0,
            interval_s=5.0,
            fetcher=lambda url: {"apdo-1.1.0-py3-none-any.whl": "wrong_hash"},
            sleeper=fake_sleep,
            clock=fake_clock,
        )

    now["t"] = 0.0
    with pytest.raises(TimeoutError, match="Timed out"):
        wait_for_simple_visibility(
            index_url="https://pypi.org",
            project="apdo",
            expected_files={"apdo-1.1.0-py3-none-any.whl": "abc123"},
            timeout_s=10.0,
            interval_s=5.0,
            fetcher=lambda url: {},
            sleeper=fake_sleep,
            clock=fake_clock,
        )


def test_fault_injection_invalid_policies_and_budget_exhaustion() -> None:
    dataset = TensorDataset(torch.randn(128, 8), torch.randint(0, 2, (128,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    with pytest.raises(ConfigurationError, match="recommendation_policy"):
        optimize(dataloader=loader, device="cpu", recommendation_policy="bogus")

    with pytest.raises(ConfigurationError, match="early_stopping"):
        optimize(dataloader=loader, device="cpu", early_stopping="yes")  # type: ignore[arg-type]

    tight_budget = optimize(
        dataloader=loader,
        device="cpu",
        search_strategy="efficient",
        time_budget_s=0.001,
        max_workers=1,
        max_batches=4,
        rounds=2,
        validation=True,
        validation_rounds=8,
    )
    assert tight_budget.best_config == tight_budget.initial_config
    assert tight_budget.validation.status in {"not_needed", "not_possible"}


def test_distributed_accepts_efficient_and_rejects_unknown_strategy() -> None:
    from apdo.distributed.coordinator import _validate_arguments

    dataset = TensorDataset(torch.randn(32, 4))
    loader = DataLoader(dataset, batch_size=8)
    _validate_arguments(
        dataloader=loader,
        mode="loader",
        epochs=1,
        training_step_factory=None,
        training_rounds=2,
        training_validation_rounds=8,
        max_training_candidates=3,
        validation_policy="minimum",
        timing_profile="standard",
        selection_metric="amortized",
        comparability_policy="warn",
        sample_fingerprint_fn=None,
        warmup_runs=1,
        repetitions=2,
        rounds=2,
        max_batches=4,
        max_workers=2,
        max_total_workers=None,
        seed=42,
        validation_rounds=8,
        min_improvement=0.05,
        time_budget_s=None,
        search_strategy="efficient",
        planned_epochs=None,
        planned_sessions=1,
        cache_policy="off",
        cache_key=None,
        cache_identity_context=None,
        allow_experimental_training=False,
        progress=None,
        recommendation_policy="profitable",
    )
    with pytest.raises(ConfigurationError, match="efficient"):
        _validate_arguments(
            dataloader=loader,
            mode="loader",
            epochs=1,
            training_step_factory=None,
            training_rounds=2,
            training_validation_rounds=8,
            max_training_candidates=3,
            validation_policy="minimum",
            timing_profile="standard",
            selection_metric="amortized",
            comparability_policy="warn",
            sample_fingerprint_fn=None,
            warmup_runs=1,
            repetitions=2,
            rounds=2,
            max_batches=4,
            max_workers=2,
            max_total_workers=None,
            seed=42,
            validation_rounds=8,
            min_improvement=0.05,
            time_budget_s=None,
            search_strategy="invalid_strategy",
            planned_epochs=None,
            planned_sessions=1,
            cache_policy="off",
            cache_key=None,
            cache_identity_context=None,
            allow_experimental_training=False,
            progress=None,
        )
