from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from apdo.metrics import MetricsSummary, PassMetrics, bootstrap_mean_ci, mean

PROFITABILITY_STATUSES = (
    "profitable",
    "not_profitable",
    "uncertain",
    "no_confirmed_gain",
    "insufficient_data",
    "not_evaluated",
)


@dataclass(frozen=True, slots=True)
class LifecycleProfile:
    fixed_setup_s: float
    first_epoch_s: float
    subsequent_epoch_s: float
    measured_epochs: int
    full_epoch: bool
    evidence: str
    assumptions: tuple[str, ...] = ()

    def session_duration(self, epochs: int) -> float:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        return self.fixed_setup_s + self.first_epoch_s + (epochs - 1) * self.subsequent_epoch_s


@dataclass(frozen=True, slots=True)
class ProfitabilityEstimate:
    status: str
    scope: str
    baseline_epoch_s: float | None
    optimized_epoch_s: float | None
    saved_per_epoch_s: float | None
    optimization_cost_s: float
    planned_epochs: int | None
    planned_sessions: int
    net_savings_s: float | None
    conservative_net_savings_s: float | None
    optimistic_net_savings_s: float | None
    break_even_epochs: float | None
    validation_status: str
    reason: str
    baseline_future_duration_s: float | None = None
    optimized_future_duration_s: float | None = None
    gross_future_savings_s: float | None = None
    adoption_benefit_s: float | None = None
    break_even_min_epochs: int | None = None
    break_even_sessions: float | None = None
    lifecycle_evidence: str = "unavailable"
    assumptions: tuple[str, ...] = ()

    @property
    def profitable(self) -> bool:
        return self.status == "profitable"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "scope": self.scope,
            "baseline_epoch_s": self.baseline_epoch_s,
            "optimized_epoch_s": self.optimized_epoch_s,
            "saved_per_epoch_s": self.saved_per_epoch_s,
            "optimization_cost_s": self.optimization_cost_s,
            "planned_epochs": self.planned_epochs,
            "planned_sessions": self.planned_sessions,
            "baseline_future_duration_s": self.baseline_future_duration_s,
            "optimized_future_duration_s": self.optimized_future_duration_s,
            "gross_future_savings_s": self.gross_future_savings_s,
            "adoption_benefit_s": self.adoption_benefit_s,
            "net_savings_s": self.net_savings_s,
            "conservative_net_savings_s": self.conservative_net_savings_s,
            "optimistic_net_savings_s": self.optimistic_net_savings_s,
            "break_even_epochs": self.break_even_epochs,
            "break_even_min_epochs": self.break_even_min_epochs,
            "break_even_sessions": self.break_even_sessions,
            "lifecycle_evidence": self.lifecycle_evidence,
            "assumptions": list(self.assumptions),
            "validation_status": self.validation_status,
            "reason": self.reason,
        }

    def summary(self) -> str:
        if self.status == "not_evaluated":
            return (
                "Profitability: not evaluated; provide a planned epoch or session horizon "
                "with result.estimate_profitability(...)."
            )
        if self.status == "insufficient_data":
            return f"Profitability: insufficient data ({self.reason})."
        parts = [
            f"Profitability: {self.status}",
            f"optimization cost {self.optimization_cost_s:.2f} s",
        ]
        if self.gross_future_savings_s is not None:
            parts.append(f"gross {self.gross_future_savings_s:.2f} s")
        if self.saved_per_epoch_s is not None:
            parts.append(f"saved {self.saved_per_epoch_s:.4f} s/epoch")
        if self.net_savings_s is not None:
            parts.append(f"net {self.net_savings_s:.2f} s over the planned horizon")
        if self.break_even_epochs is not None:
            parts.append(f"break-even at {self.break_even_epochs:.1f} epochs")
        return "; ".join(parts) + "."


def estimate_profitability(
    *,
    baseline_summary: MetricsSummary | None,
    optimized_summary: MetricsSummary | None,
    optimization_cost_s: float,
    epochs: int,
    validation_status: str,
    confirmed: bool,
    candidate_is_baseline: bool,
    planned_epochs: int | None,
    planned_sessions: int = 1,
    scope: str = "loader",
    paired_observations: Sequence[Any] | None = None,
    distributed: bool = False,
) -> ProfitabilityEstimate:
    cost = max(0.0, float(optimization_cost_s))
    if planned_sessions < 1:
        raise ValueError("planned_sessions must be at least 1")
    if planned_epochs is not None and planned_epochs < 1:
        raise ValueError("planned_epochs must be at least 1")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    if distributed:
        return _estimate(
            status="insufficient_data",
            scope="distributed",
            baseline_epoch_s=None,
            optimized_epoch_s=None,
            optimization_cost_s=cost,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            validation_status=validation_status,
            reason=(
                "per-rank steady-state windows cannot be combined into a comparable "
                "global sustained metric, so distributed profitability is not estimated"
            ),
            lifecycle_evidence="unavailable",
            assumptions=(
                "Distributed throughput is measured as global samples divided by the "
                "coordinator wall clock, not as a per-rank sustained window.",
            ),
        )

    if candidate_is_baseline:
        baseline_epoch = _epoch_time(baseline_summary, epochs)
        return _estimate(
            status="not_profitable",
            scope=scope,
            baseline_epoch_s=baseline_epoch,
            optimized_epoch_s=baseline_epoch,
            optimization_cost_s=cost,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            validation_status=validation_status,
            reason="the recommendation is the initial configuration, so no gain is available",
            saved_per_epoch_s=0.0,
            gross_future_savings_s=0.0,
            adoption_benefit_s=0.0,
            net_savings_s=-cost,
            conservative_net_savings_s=-cost,
            optimistic_net_savings_s=-cost,
            lifecycle_evidence="baseline_retained",
        )

    if not confirmed:
        baseline_epoch = _epoch_time(baseline_summary, epochs)
        optimized_epoch = _epoch_time(optimized_summary, epochs)
        return _estimate(
            status="no_confirmed_gain",
            scope=scope,
            baseline_epoch_s=baseline_epoch,
            optimized_epoch_s=optimized_epoch,
            optimization_cost_s=cost,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            validation_status=validation_status,
            reason="independent validation did not confirm the recommendation",
            gross_future_savings_s=0.0,
            adoption_benefit_s=0.0,
            net_savings_s=-cost,
            conservative_net_savings_s=-cost,
            optimistic_net_savings_s=-cost,
            lifecycle_evidence="unconfirmed_candidate",
        )

    if planned_epochs is None:
        return _estimate(
            status="not_evaluated",
            scope=scope,
            baseline_epoch_s=_epoch_time(baseline_summary, epochs),
            optimized_epoch_s=_epoch_time(optimized_summary, epochs),
            optimization_cost_s=cost,
            planned_epochs=None,
            planned_sessions=planned_sessions,
            validation_status=validation_status,
            reason="a planned epoch horizon is required for a net-savings estimate",
            lifecycle_evidence="unavailable",
        )

    profiles = _lifecycle_profiles(
        paired_observations=paired_observations,
        baseline_summary=baseline_summary,
        optimized_summary=optimized_summary,
        epochs=epochs,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    if profiles is None:
        return _estimate(
            status="insufficient_data",
            scope=scope,
            baseline_epoch_s=_epoch_time(baseline_summary, epochs),
            optimized_epoch_s=_epoch_time(optimized_summary, epochs),
            optimization_cost_s=cost,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            validation_status=validation_status,
            reason=(
                "a lifecycle model with a measured fixed setup and full epoch timing is "
                "required for a multi-epoch economic projection"
            ),
            lifecycle_evidence="unavailable",
        )

    baseline_future, optimized_future, savings, evidence, assumptions, deltas = profiles
    horizon_epochs = planned_epochs * planned_sessions
    gross = baseline_future - optimized_future
    net = gross - cost
    conservative_net = None if savings is None else savings[0] - cost
    optimistic_net = None if savings is None else savings[1] - cost

    baseline_epoch = baseline_future / horizon_epochs
    optimized_epoch = optimized_future / horizon_epochs
    saved_per_epoch = gross / horizon_epochs
    break_even, break_even_min, break_even_sessions = _break_even(
        cost=cost,
        planned_sessions=planned_sessions,
        planned_epochs=planned_epochs,
        deltas=deltas,
    )

    if gross <= 0.0:
        status = "not_profitable"
        reason = "the validated recommendation did not reduce modeled lifecycle duration"
    elif net <= 0.0:
        status = "not_profitable"
        reason = "the optimization cost exceeds modeled lifecycle savings over the planned horizon"
    elif conservative_net is not None and conservative_net <= 0.0:
        status = "uncertain"
        reason = "point-estimate savings are positive but the conservative bound is not"
    else:
        status = "profitable"
        reason = "modeled lifecycle savings exceed the optimization cost over the planned horizon"

    return _estimate(
        status=status,
        scope=scope,
        baseline_epoch_s=baseline_epoch,
        optimized_epoch_s=optimized_epoch,
        optimization_cost_s=cost,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        saved_per_epoch_s=saved_per_epoch,
        baseline_future_duration_s=baseline_future,
        optimized_future_duration_s=optimized_future,
        gross_future_savings_s=gross,
        adoption_benefit_s=gross,
        net_savings_s=net,
        conservative_net_savings_s=conservative_net,
        optimistic_net_savings_s=optimistic_net,
        break_even_epochs=break_even,
        break_even_min_epochs=break_even_min,
        break_even_sessions=break_even_sessions,
        lifecycle_evidence=evidence,
        assumptions=assumptions,
        validation_status=validation_status,
        reason=reason,
    )


def _lifecycle_profiles(
    *,
    paired_observations: Sequence[Any] | None,
    baseline_summary: MetricsSummary | None,
    optimized_summary: MetricsSummary | None,
    epochs: int,
    planned_epochs: int,
    planned_sessions: int,
) -> (
    tuple[
        float,
        float,
        tuple[float, ...] | None,
        str,
        tuple[str, ...],
        tuple[float, float, float],
    ]
    | None
):
    if paired_observations:
        baseline_futures: list[float] = []
        optimized_futures: list[float] = []
        savings: list[float] = []
        baseline_profiles: list[LifecycleProfile] = []
        candidate_profiles: list[LifecycleProfile] = []
        evidence: set[str] = set()
        assumptions: list[str] = []
        for pair in paired_observations:
            baseline_pass, candidate_pass = _pair_passes(pair)
            if baseline_pass is None or candidate_pass is None:
                continue
            baseline_profile = _profile_from_pass(baseline_pass, planned_epochs)
            candidate_profile = _profile_from_pass(candidate_pass, planned_epochs)
            if baseline_profile is None or candidate_profile is None:
                continue
            baseline_duration = baseline_profile.session_duration(planned_epochs)
            candidate_duration = candidate_profile.session_duration(planned_epochs)
            if planned_sessions > 1:
                baseline_duration *= planned_sessions
                candidate_duration *= planned_sessions
            baseline_futures.append(baseline_duration)
            optimized_futures.append(candidate_duration)
            savings.append(baseline_duration - candidate_duration)
            baseline_profiles.append(baseline_profile)
            candidate_profiles.append(candidate_profile)
            evidence.add(baseline_profile.evidence)
            evidence.add(candidate_profile.evidence)
            assumptions.extend(baseline_profile.assumptions)
            assumptions.extend(candidate_profile.assumptions)
        if not savings:
            return None
        savings_ci: tuple[float, ...] | None = None
        if len(savings) >= 2:
            savings_ci = bootstrap_mean_ci(
                savings,
                confidence=0.95,
                resamples=2000,
                seed=0,
            )
        label = (
            "conditional_single_epoch"
            if "conditional_single_epoch" in evidence
            else "paired_validation"
        )
        deltas = (
            mean([item.fixed_setup_s for item in baseline_profiles])
            - mean([item.fixed_setup_s for item in candidate_profiles]),
            mean([item.first_epoch_s for item in baseline_profiles])
            - mean([item.first_epoch_s for item in candidate_profiles]),
            mean([item.subsequent_epoch_s for item in baseline_profiles])
            - mean([item.subsequent_epoch_s for item in candidate_profiles]),
        )
        return (
            mean(baseline_futures),
            mean(optimized_futures),
            savings_ci,
            label,
            tuple(dict.fromkeys(assumptions)),
            deltas,
        )

    baseline_profile = _profile_from_summary(baseline_summary, epochs, planned_epochs)
    optimized_profile = _profile_from_summary(optimized_summary, epochs, planned_epochs)
    if (
        baseline_profile is None
        or optimized_profile is None
        or planned_sessions != 1
        or planned_epochs != epochs
    ):
        return None
    baseline_future = baseline_profile.session_duration(planned_epochs)
    optimized_future = optimized_profile.session_duration(planned_epochs)
    assumptions = tuple(dict.fromkeys(baseline_profile.assumptions + optimized_profile.assumptions))
    return (
        baseline_future,
        optimized_future,
        None,
        "summary_average",
        assumptions,
        (
            baseline_profile.fixed_setup_s - optimized_profile.fixed_setup_s,
            baseline_profile.first_epoch_s - optimized_profile.first_epoch_s,
            baseline_profile.subsequent_epoch_s - optimized_profile.subsequent_epoch_s,
        ),
    )


def _pair_passes(pair: Any) -> tuple[PassMetrics | None, PassMetrics | None]:
    if isinstance(pair, tuple) and len(pair) == 2:
        baseline, candidate = pair
        if isinstance(baseline, PassMetrics) and isinstance(candidate, PassMetrics):
            return baseline, candidate
    baseline = getattr(pair, "baseline", None)
    candidate = getattr(pair, "candidate", None)
    if isinstance(baseline, PassMetrics) and isinstance(candidate, PassMetrics):
        return baseline, candidate
    return None, None


def _profile_from_pass(metrics: PassMetrics, planned_epochs: int) -> LifecycleProfile | None:
    if not metrics.full_epoch or not metrics.cycles:
        return None
    if any(not cycle.full_epoch for cycle in metrics.cycles):
        return None
    total = metrics.total_elapsed_s
    if total is None or not math.isfinite(total) or total <= 0.0:
        return None
    walls = [cycle.cycle_wall_s for cycle in metrics.cycles]
    if any(not math.isfinite(value) or value <= 0.0 for value in walls):
        return None
    fixed = max(0.0, total - sum(walls))
    first = walls[0]
    assumptions: tuple[str, ...] = ()
    evidence = "paired_validation"
    if len(walls) == 1 and planned_epochs > 1:
        subsequent = first
        evidence = "conditional_single_epoch"
        assumptions = (
            "Only one full epoch was measured; subsequent epochs are assumed to cost the "
            "same as the first, excluding fixed setup and cleanup.",
        )
    elif len(walls) == 1:
        subsequent = first
    else:
        subsequent = sum(walls[1:]) / len(walls[1:])
        if not math.isfinite(subsequent) or subsequent <= 0.0:
            return None
    return LifecycleProfile(
        fixed_setup_s=fixed,
        first_epoch_s=first,
        subsequent_epoch_s=subsequent,
        measured_epochs=len(walls),
        full_epoch=True,
        evidence=evidence,
        assumptions=assumptions,
    )


def _profile_from_summary(
    summary: MetricsSummary | None,
    epochs: int,
    planned_epochs: int,
) -> LifecycleProfile | None:
    if (
        summary is None
        or not summary.full_epoch
        or summary.median_total_elapsed_s is None
        or planned_epochs != epochs
    ):
        return None
    total = summary.median_total_elapsed_s
    if not math.isfinite(total) or total <= 0.0:
        return None
    average = total / epochs
    return LifecycleProfile(
        fixed_setup_s=0.0,
        first_epoch_s=average,
        subsequent_epoch_s=average,
        measured_epochs=epochs,
        full_epoch=True,
        evidence="summary_average",
        assumptions=(
            "Only aggregate timing was available; the average per-epoch time is applied "
            "without a separate fixed-cost or first-epoch model.",
        ),
    )


def _break_even(
    *,
    cost: float,
    planned_sessions: int,
    planned_epochs: int,
    deltas: tuple[float, float, float],
) -> tuple[float | None, int | None, float | None]:
    required = cost / planned_sessions
    delta_fixed, delta_first, delta_subsequent = deltas
    at_first_epoch = delta_fixed + delta_first
    savings_per_session = delta_fixed + delta_first + (planned_epochs - 1) * delta_subsequent
    break_even_sessions = cost / savings_per_session if savings_per_session > 0.0 else None

    if at_first_epoch <= 0.0 and delta_subsequent <= 0.0:
        return None, None, break_even_sessions
    if at_first_epoch > 0.0 and at_first_epoch >= required:
        return 1.0, 1, break_even_sessions
    if delta_subsequent <= 0.0:
        return None, None, break_even_sessions
    if at_first_epoch == 0.0 and required <= 0.0:
        return 2.0, 2, break_even_sessions
    epochs = 1.0 + (required - at_first_epoch) / delta_subsequent
    return max(1.0, epochs), max(1, math.ceil(epochs)), break_even_sessions


def _estimate(
    *,
    status: str,
    scope: str,
    baseline_epoch_s: float | None,
    optimized_epoch_s: float | None,
    optimization_cost_s: float,
    planned_epochs: int | None,
    planned_sessions: int,
    validation_status: str,
    reason: str,
    saved_per_epoch_s: float | None = None,
    baseline_future_duration_s: float | None = None,
    optimized_future_duration_s: float | None = None,
    gross_future_savings_s: float | None = None,
    adoption_benefit_s: float | None = None,
    net_savings_s: float | None = None,
    conservative_net_savings_s: float | None = None,
    optimistic_net_savings_s: float | None = None,
    break_even_epochs: float | None = None,
    break_even_min_epochs: int | None = None,
    break_even_sessions: float | None = None,
    lifecycle_evidence: str = "unavailable",
    assumptions: tuple[str, ...] = (),
) -> ProfitabilityEstimate:
    if saved_per_epoch_s is None and baseline_epoch_s is not None and optimized_epoch_s is not None:
        saved_per_epoch_s = baseline_epoch_s - optimized_epoch_s
    return ProfitabilityEstimate(
        status=status,
        scope=scope,
        baseline_epoch_s=baseline_epoch_s,
        optimized_epoch_s=optimized_epoch_s,
        saved_per_epoch_s=saved_per_epoch_s,
        optimization_cost_s=optimization_cost_s,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        net_savings_s=net_savings_s,
        conservative_net_savings_s=conservative_net_savings_s,
        optimistic_net_savings_s=optimistic_net_savings_s,
        break_even_epochs=break_even_epochs,
        validation_status=validation_status,
        reason=reason,
        baseline_future_duration_s=baseline_future_duration_s,
        optimized_future_duration_s=optimized_future_duration_s,
        gross_future_savings_s=gross_future_savings_s,
        adoption_benefit_s=adoption_benefit_s,
        break_even_min_epochs=break_even_min_epochs,
        break_even_sessions=break_even_sessions,
        lifecycle_evidence=lifecycle_evidence,
        assumptions=assumptions,
    )


def _epoch_time(summary: MetricsSummary | None, epochs: int) -> float | None:
    if summary is None or summary.median_total_elapsed_s is None:
        return None
    value = summary.median_total_elapsed_s / max(1, epochs)
    return value if math.isfinite(value) and value > 0.0 else None
