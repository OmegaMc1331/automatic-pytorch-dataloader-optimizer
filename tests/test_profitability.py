from __future__ import annotations

from dataclasses import replace

import pytest

from apdo.config import LoaderConfig
from apdo.profitability import estimate_profitability
from tests.helpers import make_lifecycle_pass, make_measurement


def summary(throughput: float, total_s: float, *, ci_low: float, ci_high: float):
    measurement = make_measurement(
        LoaderConfig(),
        (throughput, throughput, throughput),
        ci_low=ci_low,
        ci_high=ci_high,
    )
    assert measurement.summary is not None
    return replace(measurement.summary, median_total_elapsed_s=total_s)


def estimate(**overrides):
    values = {
        "baseline_summary": summary(100.0, 10.0, ci_low=95.0, ci_high=105.0),
        "optimized_summary": summary(200.0, 5.0, ci_low=180.0, ci_high=220.0),
        "optimization_cost_s": 2.0,
        "epochs": 1,
        "validation_status": "confirmed",
        "confirmed": True,
        "candidate_is_baseline": False,
        "planned_epochs": 1,
        "planned_sessions": 1,
        "scope": "loader",
    }
    values.update(overrides)
    return estimate_profitability(**values)


def test_confirmed_gain_can_be_profitable() -> None:
    result = estimate()

    assert result.status == "profitable"
    assert result.profitable
    assert result.saved_per_epoch_s == 5.0
    assert result.gross_future_savings_s == 5.0
    assert result.adoption_benefit_s == 5.0
    assert result.net_savings_s == 3.0
    assert result.break_even_epochs == 1.0
    assert result.break_even_sessions == pytest.approx(0.4)
    assert result.break_even_min_epochs == 1
    assert "profitable" in result.summary()


def test_unconfirmed_gain_is_not_reported_as_profitable() -> None:
    result = estimate(confirmed=False, validation_status="inconclusive")

    assert result.status == "no_confirmed_gain"
    assert not result.profitable
    assert result.gross_future_savings_s == 0.0
    assert result.net_savings_s == -2.0


def test_missing_horizon_is_not_evaluated() -> None:
    result = estimate(planned_epochs=None)

    assert result.status == "not_evaluated"
    assert result.net_savings_s is None
    assert "estimate_profitability" in result.summary()


def test_baseline_recommendation_has_negative_net_optimization_cost() -> None:
    result = estimate(
        candidate_is_baseline=True,
        optimization_cost_s=7.0,
        planned_epochs=5,
        planned_sessions=2,
    )

    assert result.status == "not_profitable"
    assert result.saved_per_epoch_s == 0.0
    assert result.gross_future_savings_s == 0.0
    assert result.adoption_benefit_s == 0.0
    assert result.net_savings_s == -7.0
    assert result.conservative_net_savings_s == -7.0
    assert result.optimistic_net_savings_s == -7.0


def test_high_optimization_cost_is_not_profitable() -> None:
    result = estimate(optimization_cost_s=100.0)

    assert result.status == "not_profitable"
    assert result.net_savings_s is not None
    assert result.net_savings_s < 0.0


def test_missing_timing_is_insufficient_data() -> None:
    result = estimate(baseline_summary=None)

    assert result.status == "insufficient_data"
    assert result.baseline_epoch_s is None


def test_lifecycle_model_charges_fixed_costs_per_session() -> None:
    baseline = make_lifecycle_pass((5.0,) * 10, fixed_s=1.0)
    candidate = make_lifecycle_pass((1.0,) * 10, fixed_s=10.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=10,
        planned_sessions=2,
        epochs=10,
    )

    assert result.status == "profitable"
    assert result.gross_future_savings_s == pytest.approx(62.0)
    assert result.net_savings_s == pytest.approx(62.0)
    assert result.saved_per_epoch_s == pytest.approx(3.1)
    assert result.lifecycle_evidence == "paired_validation"
    assert result.baseline_future_duration_s == pytest.approx(102.0)
    assert result.optimized_future_duration_s == pytest.approx(40.0)


def test_break_even_distinguishes_sessions_and_epochs() -> None:
    baseline = make_lifecycle_pass((10.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0), fixed_s=0.0)
    candidate = make_lifecycle_pass((5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0), fixed_s=0.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=20.0,
        planned_epochs=10,
        planned_sessions=2,
        epochs=10,
    )

    assert result.gross_future_savings_s == pytest.approx(28.0)
    assert result.net_savings_s == pytest.approx(8.0)
    assert result.break_even_sessions == pytest.approx(20.0 / 14.0)
    assert result.break_even_epochs == pytest.approx(6.0)
    assert result.break_even_min_epochs == 6


def test_break_even_uses_lifecycle_when_current_horizon_is_negative() -> None:
    baseline = make_lifecycle_pass((10.0,) * 5, fixed_s=0.0)
    candidate = make_lifecycle_pass((8.0,) * 5, fixed_s=30.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=60.0,
        planned_epochs=5,
        planned_sessions=1,
        epochs=5,
    )

    assert result.status == "not_profitable"
    assert result.gross_future_savings_s == pytest.approx(-20.0)
    assert result.net_savings_s == pytest.approx(-80.0)
    assert result.break_even_epochs == pytest.approx(45.0)
    assert result.break_even_min_epochs == 45
    assert result.break_even_sessions is None


def test_break_even_with_zero_recurring_savings() -> None:
    baseline = make_lifecycle_pass((10.0,) * 3, fixed_s=0.0)
    candidate = make_lifecycle_pass((10.0, 10.0, 10.0), fixed_s=1.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.5,
        planned_epochs=3,
        planned_sessions=1,
        epochs=3,
    )

    assert result.break_even_epochs is None
    assert result.break_even_min_epochs is None
    assert result.break_even_sessions is None


def test_break_even_with_negative_recurring_savings_has_limited_horizon() -> None:
    baseline = make_lifecycle_pass((10.0, 2.0, 2.0, 2.0), fixed_s=0.0)
    candidate = make_lifecycle_pass((1.0, 3.0, 3.0, 3.0), fixed_s=0.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=5.0,
        planned_epochs=10,
        planned_sessions=1,
        epochs=4,
    )

    assert result.break_even_epochs == pytest.approx(1.0)
    assert result.break_even_min_epochs == 1
    assert result.break_even_sessions is None


def test_mean_paired_savings_define_the_economic_estimate() -> None:
    pairs = (
        (
            make_lifecycle_pass((11.0, 11.0), fixed_s=0.0),
            make_lifecycle_pass((10.0, 10.0), fixed_s=0.0),
        ),
        (
            make_lifecycle_pass((12.0, 12.0), fixed_s=0.0),
            make_lifecycle_pass((10.0, 10.0), fixed_s=0.0),
        ),
        (
            make_lifecycle_pass((200.0, 200.0), fixed_s=0.0),
            make_lifecycle_pass((100.0, 100.0), fixed_s=0.0),
        ),
    )

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=pairs,
        optimization_cost_s=0.0,
        planned_epochs=2,
        planned_sessions=1,
        epochs=2,
    )

    baseline_future = (22.0 + 24.0 + 400.0) / 3.0
    optimized_future = (20.0 + 20.0 + 200.0) / 3.0
    gross = baseline_future - optimized_future
    assert result.baseline_future_duration_s == pytest.approx(baseline_future)
    assert result.optimized_future_duration_s == pytest.approx(optimized_future)
    assert result.gross_future_savings_s == pytest.approx(gross)
    assert result.net_savings_s == pytest.approx(gross)
    assert result.saved_per_epoch_s == pytest.approx(gross / 2.0)


def test_uncertainty_uses_paired_lifecycle_savings() -> None:
    pairs = tuple(
        (
            make_lifecycle_pass((10.0 + index, 10.0 + index), fixed_s=1.0),
            make_lifecycle_pass((8.0 + index * 0.5, 8.0 + index * 0.5), fixed_s=1.0),
        )
        for index in range(10)
    )

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=pairs,
        optimization_cost_s=2.0,
        planned_epochs=2,
        planned_sessions=1,
        epochs=2,
    )

    assert result.net_savings_s is not None
    assert result.conservative_net_savings_s is not None
    assert result.optimistic_net_savings_s is not None
    assert result.conservative_net_savings_s <= result.net_savings_s
    assert result.optimistic_net_savings_s >= result.net_savings_s
    assert result.conservative_net_savings_s != result.optimistic_net_savings_s


def test_single_epoch_lifecycle_is_marked_conditional() -> None:
    baseline = make_lifecycle_pass((10.0,), fixed_s=1.0)
    candidate = make_lifecycle_pass((5.0,), fixed_s=1.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=3,
        planned_sessions=1,
        epochs=1,
    )

    assert result.status == "profitable"
    assert result.lifecycle_evidence == "conditional_single_epoch"
    assert result.assumptions


def test_truncated_epoch_is_insufficient_for_economic_projection() -> None:
    baseline = make_lifecycle_pass((10.0,), fixed_s=1.0, full_epoch=False)
    candidate = make_lifecycle_pass((5.0,), fixed_s=1.0, full_epoch=False)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=2,
        planned_sessions=1,
        epochs=1,
    )

    assert result.status == "insufficient_data"
    assert result.net_savings_s is None


def test_summary_only_multi_epoch_projection_is_insufficient() -> None:
    result = estimate(epochs=1, planned_epochs=2)

    assert result.status == "insufficient_data"
    assert "lifecycle" in result.reason.lower()


def test_zero_cost_never_slower_candidate_has_no_break_even() -> None:
    baseline = make_lifecycle_pass((10.0,) * 5, fixed_s=0.0)
    candidate = make_lifecycle_pass((12.0,) * 5, fixed_s=0.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=5,
        planned_sessions=1,
        epochs=5,
    )

    assert result.status == "not_profitable"
    assert result.break_even_epochs is None
    assert result.break_even_min_epochs is None
    assert result.break_even_sessions is None


def test_zero_cost_fixed_overhead_amortizes_to_a_finite_break_even() -> None:
    baseline = make_lifecycle_pass((10.0,) * 5, fixed_s=0.0)
    candidate = make_lifecycle_pass((8.0,) * 5, fixed_s=30.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=20,
        planned_sessions=1,
        epochs=5,
    )

    assert result.break_even_epochs == pytest.approx(15.0)
    assert result.break_even_min_epochs == 15
    assert result.break_even_sessions == 0.0


def test_zero_cost_equal_first_epoch_counts_first_positive_epoch() -> None:
    baseline = make_lifecycle_pass((10.0,) * 3, fixed_s=0.0)
    candidate = make_lifecycle_pass((10.0, 8.0, 8.0), fixed_s=0.0)

    result = estimate(
        baseline_summary=None,
        optimized_summary=None,
        paired_observations=((baseline, candidate),),
        optimization_cost_s=0.0,
        planned_epochs=3,
        planned_sessions=1,
        epochs=3,
    )

    assert result.break_even_epochs == pytest.approx(2.0)
    assert result.break_even_min_epochs == 2
