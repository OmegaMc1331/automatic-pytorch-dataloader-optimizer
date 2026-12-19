from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig
from apdo.runtime.config import RuntimeConstraints


@dataclass(frozen=True, slots=True)
class AdaptationEconomicDecision:
    approved: bool
    reason: str
    current_epoch_wall_s: float
    observed_data_wait_fraction: float
    predicted_loader_speedup: float
    amdahl_epoch_speedup: float
    expected_saved_per_epoch_s: float
    estimated_transition_cost_s: float
    estimated_remaining_epochs: int | None
    horizon_assumed: bool
    expected_gross_savings_s: float | None
    expected_net_savings_s: float | None
    projected_break_even_epochs: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reason": self.reason,
            "current_epoch_wall_s": self.current_epoch_wall_s,
            "observed_data_wait_fraction": self.observed_data_wait_fraction,
            "predicted_loader_speedup": self.predicted_loader_speedup,
            "amdahl_epoch_speedup": self.amdahl_epoch_speedup,
            "expected_saved_per_epoch_s": self.expected_saved_per_epoch_s,
            "estimated_transition_cost_s": self.estimated_transition_cost_s,
            "estimated_remaining_epochs": self.estimated_remaining_epochs,
            "horizon_assumed": self.horizon_assumed,
            "expected_gross_savings_s": self.expected_gross_savings_s,
            "expected_net_savings_s": self.expected_net_savings_s,
            "projected_break_even_epochs": self.projected_break_even_epochs,
        }


@dataclass(frozen=True, slots=True)
class RuntimeEconomicsSummary:
    monitoring_overhead_s: float
    prediction_overhead_s: float
    transition_overhead_s: float
    exploration_cost_s: float
    regression_loss_s: float
    rollback_cost_s: float
    total_runtime_overhead_s: float
    total_training_wall_s: float
    monitoring_overhead_fraction: float | None
    total_overhead_fraction: float | None
    adaptations_performed: int
    rollbacks_performed: int
    estimated_realized_gross_savings_s: float | None
    estimated_realized_net_savings_s: float | None
    projected_remaining_net_savings_s: float | None
    observational_caveat: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "monitoring_overhead_s": self.monitoring_overhead_s,
            "prediction_overhead_s": self.prediction_overhead_s,
            "transition_overhead_s": self.transition_overhead_s,
            "exploration_cost_s": self.exploration_cost_s,
            "regression_loss_s": self.regression_loss_s,
            "rollback_cost_s": self.rollback_cost_s,
            "total_runtime_overhead_s": self.total_runtime_overhead_s,
            "total_training_wall_s": self.total_training_wall_s,
            "monitoring_overhead_fraction": self.monitoring_overhead_fraction,
            "total_overhead_fraction": self.total_overhead_fraction,
            "adaptations_performed": self.adaptations_performed,
            "rollbacks_performed": self.rollbacks_performed,
            "estimated_realized_gross_savings_s": self.estimated_realized_gross_savings_s,
            "estimated_realized_net_savings_s": self.estimated_realized_net_savings_s,
            "projected_remaining_net_savings_s": self.projected_remaining_net_savings_s,
            "observational_caveat": self.observational_caveat,
        }


def estimate_transition_cost_s(
    current: LoaderConfig,
    candidate: LoaderConfig,
    *,
    observed_worker_startup_s: float | None = None,
    observed_teardown_s: float | None = None,
    predicted_startup_s: float | None = None,
    is_spawn_platform: bool = False,
) -> float:
    teardown = observed_teardown_s if observed_teardown_s is not None else 0.0
    if current.num_workers > 0 and teardown <= 0.0:
        teardown = 0.05 * current.num_workers

    if candidate.num_workers == 0:
        startup = 0.01
    elif predicted_startup_s is not None and math.isfinite(predicted_startup_s):
        startup = max(0.05, float(predicted_startup_s))
    elif observed_worker_startup_s is not None and observed_worker_startup_s > 0.0:
        scale = candidate.num_workers / max(1, current.num_workers)
        startup = max(0.05, observed_worker_startup_s * max(0.5, scale))
    else:
        per_worker = 0.85 if is_spawn_platform else 0.12
        startup = per_worker * candidate.num_workers

    return max(0.01, teardown + startup)


def evaluate_adaptation_economics(
    *,
    current_config: LoaderConfig,
    candidate_config: LoaderConfig,
    current_epoch_wall_s: float,
    data_wait_fraction: float | None,
    predicted_loader_speedup: float,
    estimated_transition_cost_s: float,
    cumulative_overhead_s: float,
    total_training_wall_s: float,
    adaptations_performed: int,
    current_epoch: int,
    constraints: RuntimeConstraints,
    memory_pressure_rescue: bool = False,
    speedup_already_end_to_end: bool = False,
) -> AdaptationEconomicDecision:
    dwf = (
        max(0.0, min(1.0, float(data_wait_fraction)))
        if data_wait_fraction is not None and math.isfinite(data_wait_fraction)
        else 1.0
    )
    speedup = max(0.05, float(predicted_loader_speedup))

    if speedup_already_end_to_end:
        amdahl_speedup = speedup
        new_epoch_fraction = 1.0 / max(amdahl_speedup, 1e-6)
    else:
        # Amdahl's Law: loader optimization only accelerates the data-wait portion
        new_epoch_fraction = (1.0 - dwf) + (dwf / speedup)
        amdahl_speedup = 1.0 / max(new_epoch_fraction, 1e-6)
    expected_saved_per_epoch = max(0.0, current_epoch_wall_s * (1.0 - new_epoch_fraction))

    if constraints.planned_epochs is not None:
        remaining = max(0, constraints.planned_epochs - (current_epoch + 1))
        horizon_assumed = False
    else:
        remaining = 5
        horizon_assumed = True

    gross = expected_saved_per_epoch * remaining if remaining > 0 else 0.0
    net = gross - estimated_transition_cost_s
    break_even = (
        estimated_transition_cost_s / expected_saved_per_epoch
        if expected_saved_per_epoch > 1e-9
        else None
    )

    if adaptations_performed >= constraints.max_adaptations:
        return AdaptationEconomicDecision(
            approved=False,
            reason=(
                f"Maximum adaptations reached ({adaptations_performed}/"
                f"{constraints.max_adaptations})."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    if (
        constraints.max_cumulative_overhead_s is not None
        and cumulative_overhead_s + estimated_transition_cost_s
        > constraints.max_cumulative_overhead_s
    ):
        return AdaptationEconomicDecision(
            approved=False,
            reason=(
                f"Estimated cumulative overhead "
                f"{cumulative_overhead_s + estimated_transition_cost_s:.2f}s "
                f"exceeds max_cumulative_overhead_s={constraints.max_cumulative_overhead_s:.2f}s."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    if total_training_wall_s > 0.0 and not memory_pressure_rescue:
        projected_denom = max(
            total_training_wall_s + current_epoch_wall_s * max(1, remaining), 1e-6
        )
        # Bound sunk runtime overhead (monitoring + prediction + rollbacks) against total training
        projected_frac = cumulative_overhead_s / projected_denom
        if projected_frac > constraints.max_cumulative_overhead_fraction:
            return AdaptationEconomicDecision(
                approved=False,
                reason=(
                    f"Cumulative runtime overhead fraction {projected_frac * 100:.1f}% exceeds "
                    f"limit {constraints.max_cumulative_overhead_fraction * 100:.1f}%."
                ),
                current_epoch_wall_s=current_epoch_wall_s,
                observed_data_wait_fraction=dwf,
                predicted_loader_speedup=speedup,
                amdahl_epoch_speedup=amdahl_speedup,
                expected_saved_per_epoch_s=expected_saved_per_epoch,
                estimated_transition_cost_s=estimated_transition_cost_s,
                estimated_remaining_epochs=remaining,
                horizon_assumed=horizon_assumed,
                expected_gross_savings_s=gross,
                expected_net_savings_s=net,
                projected_break_even_epochs=break_even,
            )

    if remaining <= 0:
        return AdaptationEconomicDecision(
            approved=False,
            reason="No remaining planned epochs to amortize a configuration transition.",
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    # Allow memory-pressure worker downscaling even if pure throughput gain is modest
    if memory_pressure_rescue and candidate_config.num_workers < current_config.num_workers:
        return AdaptationEconomicDecision(
            approved=True,
            reason=(
                "Approved worker downscaling to relieve observed memory pressure "
                f"({current_config.num_workers} -> {candidate_config.num_workers} workers)."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    if dwf < constraints.min_data_wait_fraction_for_adaptation:
        return AdaptationEconomicDecision(
            approved=False,
            reason=(
                f"Workload appears compute-bound (data_wait_fraction={dwf * 100:.1f}% < "
                f"{constraints.min_data_wait_fraction_for_adaptation * 100:.1f}%); "
                "DataLoader adaptation is unlikely to yield meaningful end-to-end speedup."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    expected_epoch_gain = amdahl_speedup - 1.0
    if expected_epoch_gain < constraints.min_expected_improvement:
        return AdaptationEconomicDecision(
            approved=False,
            reason=(
                f"Expected end-to-end epoch speedup ({expected_epoch_gain * 100:.1f}% via "
                f"Amdahl's law on {dwf * 100:.1f}% data wait) is below "
                f"min_expected_improvement ({constraints.min_expected_improvement * 100:.1f}%)."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    if net <= constraints.min_expected_net_benefit_s:
        return AdaptationEconomicDecision(
            approved=False,
            reason=(
                f"Expected net savings ({net:.2f}s over {remaining} remaining epochs) "
                f"do not exceed transition cost ({estimated_transition_cost_s:.2f}s) + "
                f"min_expected_net_benefit_s ({constraints.min_expected_net_benefit_s:.2f}s)."
            ),
            current_epoch_wall_s=current_epoch_wall_s,
            observed_data_wait_fraction=dwf,
            predicted_loader_speedup=speedup,
            amdahl_epoch_speedup=amdahl_speedup,
            expected_saved_per_epoch_s=expected_saved_per_epoch,
            estimated_transition_cost_s=estimated_transition_cost_s,
            estimated_remaining_epochs=remaining,
            horizon_assumed=horizon_assumed,
            expected_gross_savings_s=gross,
            expected_net_savings_s=net,
            projected_break_even_epochs=break_even,
        )

    return AdaptationEconomicDecision(
        approved=True,
        reason=(
            f"Approved: expected {expected_epoch_gain * 100:.1f}% epoch speedup "
            f"(~{expected_saved_per_epoch:.2f}s/epoch, net ~{net:.2f}s over {remaining} "
            f"remaining epoch(s), transition cost ~{estimated_transition_cost_s:.2f}s)."
        ),
        current_epoch_wall_s=current_epoch_wall_s,
        observed_data_wait_fraction=dwf,
        predicted_loader_speedup=speedup,
        amdahl_epoch_speedup=amdahl_speedup,
        expected_saved_per_epoch_s=expected_saved_per_epoch,
        estimated_transition_cost_s=estimated_transition_cost_s,
        estimated_remaining_epochs=remaining,
        horizon_assumed=horizon_assumed,
        expected_gross_savings_s=gross,
        expected_net_savings_s=net,
        projected_break_even_epochs=break_even,
    )
