from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from apdo.diagnostics import classify_failure
from apdo.metrics import median

if TYPE_CHECKING:
    from apdo.benchmark import ConfigMeasurement

WORKLOAD_CLASSES = (
    "data_loading_bound",
    "compute_bound",
    "startup_bound",
    "memory_constrained",
    "mixed",
    "unknown",
)

EARLY_STOP_REASONS = (
    "baseline_likely_adequate",
    "insufficient_validation_budget",
    "no_economically_promising_candidate",
    "resource_constraints",
    "low_expected_improvement",
    "compute_bound_diagnostic",
    "search_space_exhausted",
)

COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION = 0.08
COMPUTE_BOUND_MAX_TRANSFER_FRACTION = 0.05
COMPUTE_BOUND_MAX_TAIL_STALL_RATIO = 3.0
COMPUTE_BOUND_MAX_STARTUP_FRACTION = 0.15
DATA_BOUND_MIN_WAIT_FRACTION = 0.35
STARTUP_BOUND_MIN_FRACTION = 0.45


@dataclass(frozen=True, slots=True)
class WorkloadDiagnostic:
    classification: str
    confidence: str
    scope: str
    data_wait_fraction: float | None = None
    transfer_fraction: float | None = None
    startup_fraction: float | None = None
    tail_stall_ratio: float | None = None
    max_plausible_speedup_fraction: float | None = None
    signals: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    diagnostic_overhead_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "confidence": self.confidence,
            "scope": self.scope,
            "data_wait_fraction": self.data_wait_fraction,
            "transfer_fraction": self.transfer_fraction,
            "startup_fraction": self.startup_fraction,
            "tail_stall_ratio": self.tail_stall_ratio,
            "max_plausible_speedup_fraction": self.max_plausible_speedup_fraction,
            "signals": list(self.signals),
            "limitations": list(self.limitations),
            "diagnostic_overhead_s": self.diagnostic_overhead_s,
        }

    def summary(self) -> str:
        parts = [
            f"Workload diagnostic: {self.classification} "
            f"(confidence: {self.confidence}, scope: {self.scope})"
        ]
        if self.data_wait_fraction is not None:
            parts.append(f"data wait {self.data_wait_fraction * 100.0:.1f}%")
        if self.transfer_fraction is not None:
            parts.append(f"transfer {self.transfer_fraction * 100.0:.1f}%")
        if self.startup_fraction is not None:
            parts.append(f"startup {self.startup_fraction * 100.0:.1f}%")
        if self.max_plausible_speedup_fraction is not None:
            parts.append(
                f"max plausible loader speedup {self.max_plausible_speedup_fraction * 100.0:.1f}%"
            )
        return "; ".join(parts) + "."


@dataclass(frozen=True, slots=True)
class EarlyStopDecision:
    should_stop: bool
    reason: str | None
    explanation: str
    incurred_cost_s: float
    estimated_remaining_cost_s: float
    max_plausible_gross_savings_s: float | None = None
    is_heuristic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_stop": self.should_stop,
            "reason": self.reason,
            "explanation": self.explanation,
            "incurred_cost_s": self.incurred_cost_s,
            "estimated_remaining_cost_s": self.estimated_remaining_cost_s,
            "max_plausible_gross_savings_s": self.max_plausible_gross_savings_s,
            "is_heuristic": self.is_heuristic,
        }


def diagnose_workload(
    baseline: ConfigMeasurement,
    *,
    mode: str,
    all_measurements: Sequence[ConfigMeasurement] = (),
    max_ram_bytes: int | None = None,
    diagnostic_overhead_s: float = 0.0,
) -> WorkloadDiagnostic:
    scope = "end_to_end_training" if mode == "training" else "loader"
    summary = baseline.summary
    signals: list[str] = []
    limitations: list[str] = []

    resource_failures = [
        item
        for item in all_measurements
        if not item.succeeded
        and classify_failure(
            item.error_type,
            item.error_message,
            num_workers=item.config.num_workers,
        ).category
        == "resource_exhaustion"
    ]
    memory_constrained = bool(resource_failures)
    if (
        max_ram_bytes is not None
        and summary is not None
        and summary.peak_process_rss_bytes is not None
        and summary.peak_process_rss_bytes >= max_ram_bytes * 0.9
    ):
        memory_constrained = True
        signals.append("baseline peak process RSS approached max_ram_gb")
    if resource_failures:
        signals.append(f"{len(resource_failures)} candidate(s) failed with resource exhaustion")

    if summary is None or not baseline.passes:
        limitations.append("Baseline summary or pass metrics are unavailable.")
        return WorkloadDiagnostic(
            classification="memory_constrained" if memory_constrained else "unknown",
            confidence="low" if memory_constrained else "unavailable",
            scope=scope,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    startup_fraction = _startup_fraction(baseline)
    tail_stall_ratio = _tail_stall_ratio(baseline)
    if startup_fraction is not None:
        signals.append(
            f"lifecycle startup+shutdown accounts for {startup_fraction * 100.0:.1f}% of trial wall"
        )
    if tail_stall_ratio is not None:
        signals.append(f"p95/median batch latency ratio is {tail_stall_ratio:.2f}x")

    if mode != "training":
        limitations.append(
            "Loader-only mode does not execute model forward/backward compute or observe "
            "GPU compute utilization; compute-bound classification is unavailable."
        )
        if memory_constrained:
            return WorkloadDiagnostic(
                classification="memory_constrained",
                confidence="medium",
                scope=scope,
                startup_fraction=startup_fraction,
                tail_stall_ratio=tail_stall_ratio,
                max_plausible_speedup_fraction=None,
                signals=tuple(signals),
                limitations=tuple(limitations),
                diagnostic_overhead_s=diagnostic_overhead_s,
            )
        if (
            startup_fraction is not None
            and startup_fraction >= STARTUP_BOUND_MIN_FRACTION
            and baseline.config.num_workers > 0
        ):
            signals.append("multi-worker startup/teardown dominates measured loader trial duration")
            return WorkloadDiagnostic(
                classification="startup_bound",
                confidence="medium" if len(baseline.passes) >= 2 else "low",
                scope=scope,
                startup_fraction=startup_fraction,
                tail_stall_ratio=tail_stall_ratio,
                max_plausible_speedup_fraction=None,
                signals=tuple(signals),
                limitations=tuple(limitations),
                diagnostic_overhead_s=diagnostic_overhead_s,
            )
        return WorkloadDiagnostic(
            classification="unknown",
            confidence="low",
            scope=scope,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=None,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    data_wait_fraction, transfer_fraction = _training_wait_fractions(baseline)
    if data_wait_fraction is not None:
        signals.append(
            f"data-wait fraction of training step wall is {data_wait_fraction * 100.0:.1f}%"
        )
    if transfer_fraction is not None:
        signals.append(f"host-to-device transfer fraction is {transfer_fraction * 100.0:.1f}%")

    if data_wait_fraction is None:
        limitations.append(
            "Training step timing breakdown was insufficient for bottleneck classification."
        )
        return WorkloadDiagnostic(
            classification="memory_constrained" if memory_constrained else "unknown",
            confidence="low",
            scope=scope,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    gpu_transfer_expected = any(item.gpu_transfer_active for item in baseline.passes)
    missing_signals: list[str] = []
    if startup_fraction is None:
        missing_signals.append("startup_fraction")
    if tail_stall_ratio is None:
        missing_signals.append("tail_stall_ratio")
    if gpu_transfer_expected and transfer_fraction is None:
        missing_signals.append("transfer_fraction")

    if gpu_transfer_expected and transfer_fraction is None:
        max_plausible_speedup: float | None = None
    else:
        overhead_share = min(0.99, max(0.0, data_wait_fraction + (transfer_fraction or 0.0)))
        max_plausible_speedup = overhead_share / max(1e-6, 1.0 - overhead_share)

    limitations.append(
        "Workload classification is a heuristic diagnostic based on observed step timings "
        "without per-batch CUDA synchronization; it is not a formal bound or independent "
        "statistical conclusion."
    )

    if memory_constrained:
        return WorkloadDiagnostic(
            classification="memory_constrained",
            confidence="medium",
            scope=scope,
            data_wait_fraction=data_wait_fraction,
            transfer_fraction=transfer_fraction,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=max_plausible_speedup,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    transfer_low = (not gpu_transfer_expected) or (
        transfer_fraction is not None and transfer_fraction <= COMPUTE_BOUND_MAX_TRANSFER_FRACTION
    )
    stalls_low = (
        tail_stall_ratio is not None and tail_stall_ratio < COMPUTE_BOUND_MAX_TAIL_STALL_RATIO
    )
    startup_low = (
        startup_fraction is not None and startup_fraction <= COMPUTE_BOUND_MAX_STARTUP_FRACTION
    )

    if (
        not missing_signals
        and data_wait_fraction <= COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION
        and transfer_low
        and stalls_low
        and startup_low
    ):
        signals.append(
            "coherent low data wait, low transfer share, low startup share, "
            "and no severe tail stalls"
        )
        confidence = "high" if len(baseline.passes) >= 2 else "medium"
        return WorkloadDiagnostic(
            classification="compute_bound",
            confidence=confidence,
            scope=scope,
            data_wait_fraction=data_wait_fraction,
            transfer_fraction=transfer_fraction,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=max_plausible_speedup,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    if missing_signals and data_wait_fraction <= COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION:
        limitations.append(
            "Missing required diagnostic signal(s): "
            f"{', '.join(missing_signals)}; cannot classify as compute_bound."
        )
        return WorkloadDiagnostic(
            classification="unknown",
            confidence="low",
            scope=scope,
            data_wait_fraction=data_wait_fraction,
            transfer_fraction=transfer_fraction,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=max_plausible_speedup,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    if (
        startup_fraction is not None
        and startup_fraction >= STARTUP_BOUND_MIN_FRACTION
        and data_wait_fraction < 0.25
    ):
        signals.append("worker startup and shutdown overhead dominate training trial duration")
        return WorkloadDiagnostic(
            classification="startup_bound",
            confidence="medium" if len(baseline.passes) >= 2 else "low",
            scope=scope,
            data_wait_fraction=data_wait_fraction,
            transfer_fraction=transfer_fraction,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=max_plausible_speedup,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    if data_wait_fraction >= DATA_BOUND_MIN_WAIT_FRACTION or (
        transfer_fraction is not None and transfer_fraction >= 0.20
    ):
        signals.append(
            "data loading or host-to-device transfer accounts for a large share of step wall time"
        )
        return WorkloadDiagnostic(
            classification="data_loading_bound",
            confidence="high" if len(baseline.passes) >= 2 else "medium",
            scope=scope,
            data_wait_fraction=data_wait_fraction,
            transfer_fraction=transfer_fraction,
            startup_fraction=startup_fraction,
            tail_stall_ratio=tail_stall_ratio,
            max_plausible_speedup_fraction=max_plausible_speedup,
            signals=tuple(signals),
            limitations=tuple(limitations),
            diagnostic_overhead_s=diagnostic_overhead_s,
        )

    if not stalls_low:
        signals.append(
            "elevated tail latency suggests intermittent data stalls despite low median wait"
        )
    if not transfer_low:
        signals.append("host-to-device transfer share remains non-trivial")
    return WorkloadDiagnostic(
        classification="mixed",
        confidence="medium" if len(baseline.passes) >= 2 else "low",
        scope=scope,
        data_wait_fraction=data_wait_fraction,
        transfer_fraction=transfer_fraction,
        startup_fraction=startup_fraction,
        tail_stall_ratio=tail_stall_ratio,
        max_plausible_speedup_fraction=max_plausible_speedup,
        signals=tuple(signals),
        limitations=tuple(limitations),
        diagnostic_overhead_s=diagnostic_overhead_s,
    )


def evaluate_early_stop(
    *,
    diagnostic: WorkloadDiagnostic,
    incurred_cost_s: float,
    estimated_remaining_cost_s: float,
    min_improvement: float,
    planned_epochs: int | None,
    planned_sessions: int,
    baseline_epoch_s: float | None,
    remaining_budget_s: float | None,
    required_validation_s: float | None,
    baseline_num_workers: int,
    all_multiworker_failed: bool = False,
) -> EarlyStopDecision:
    if all_multiworker_failed:
        return EarlyStopDecision(
            should_stop=True,
            reason="resource_constraints",
            explanation=(
                "All tested multi-worker configurations failed; stopping further worker "
                "exploration and retaining the baseline configuration."
            ),
            incurred_cost_s=incurred_cost_s,
            estimated_remaining_cost_s=0.0,
            max_plausible_gross_savings_s=0.0,
        )

    if (
        remaining_budget_s is not None
        and required_validation_s is not None
        and required_validation_s > 0.0
        and remaining_budget_s < required_validation_s
    ):
        return EarlyStopDecision(
            should_stop=True,
            reason="insufficient_validation_budget",
            explanation=(
                f"Remaining time budget ({remaining_budget_s:.2f} s) is below the estimated "
                f"validation cost ({required_validation_s:.2f} s); stopping search early and "
                "retaining the baseline configuration."
            ),
            incurred_cost_s=incurred_cost_s,
            estimated_remaining_cost_s=estimated_remaining_cost_s,
            max_plausible_gross_savings_s=None,
        )

    if (
        diagnostic.scope == "end_to_end_training"
        and diagnostic.classification == "compute_bound"
        and diagnostic.confidence in {"high", "medium"}
        and diagnostic.max_plausible_speedup_fraction is not None
        and diagnostic.max_plausible_speedup_fraction < min_improvement
        and baseline_num_workers == 0
    ):
        max_gross: float | None = None
        if planned_epochs is not None and baseline_epoch_s is not None and baseline_epoch_s > 0.0:
            total_horizon = baseline_epoch_s * planned_epochs * max(1, planned_sessions)
            max_gross = total_horizon * (
                diagnostic.max_plausible_speedup_fraction
                / (1.0 + diagnostic.max_plausible_speedup_fraction)
            )
        return EarlyStopDecision(
            should_stop=True,
            reason="compute_bound_diagnostic",
            explanation=(
                "Training-aware baseline diagnostics indicate a compute-bound workload "
                f"(data wait {(diagnostic.data_wait_fraction or 0.0) * 100.0:.1f}%, "
                f"max plausible loader speedup "
                f"{diagnostic.max_plausible_speedup_fraction * 100.0:.1f}% < "
                f"{min_improvement * 100.0:.1f}% min_improvement); stopping further "
                "multi-worker search and retaining the baseline configuration."
            ),
            incurred_cost_s=incurred_cost_s,
            estimated_remaining_cost_s=estimated_remaining_cost_s,
            max_plausible_gross_savings_s=max_gross,
        )

    if (
        planned_epochs is not None
        and baseline_epoch_s is not None
        and baseline_epoch_s > 0.0
        and diagnostic.scope == "end_to_end_training"
        and diagnostic.max_plausible_speedup_fraction is not None
        and baseline_num_workers == 0
    ):
        total_horizon = baseline_epoch_s * planned_epochs * max(1, planned_sessions)
        reducible_share = diagnostic.max_plausible_speedup_fraction / (
            1.0 + diagnostic.max_plausible_speedup_fraction
        )
        max_gross = total_horizon * reducible_share
        if estimated_remaining_cost_s > 0.0 and max_gross < estimated_remaining_cost_s:
            return EarlyStopDecision(
                should_stop=True,
                reason="no_economically_promising_candidate",
                explanation=(
                    f"Even eliminating all observed data-wait and transfer overhead could save "
                    f"at most ~{max_gross:.2f} s over {planned_epochs} epoch(s) x "
                    f"{planned_sessions} session(s), which is less than the estimated "
                    f"remaining optimization cost ({estimated_remaining_cost_s:.2f} s); "
                    "stopping early and retaining the baseline configuration."
                ),
                incurred_cost_s=incurred_cost_s,
                estimated_remaining_cost_s=estimated_remaining_cost_s,
                max_plausible_gross_savings_s=max_gross,
            )

    return EarlyStopDecision(
        should_stop=False,
        reason=None,
        explanation="Continuing optimization.",
        incurred_cost_s=incurred_cost_s,
        estimated_remaining_cost_s=estimated_remaining_cost_s,
        max_plausible_gross_savings_s=None,
    )


def _startup_fraction(measurement: ConfigMeasurement) -> float | None:
    fractions: list[float] = []
    for item in measurement.passes:
        total = item.total_elapsed_s
        if total is None or not math.isfinite(total) or total <= 0.0:
            continue
        lifecycle_overhead = (
            max(0.0, item.construction_s or 0.0)
            + max(0.0, item.iterator_init_s)
            + max(0.0, item.first_batch_s)
            + max(0.0, item.worker_shutdown_s)
            + max(0.0, item.loader_cleanup_s or 0.0)
        )
        fractions.append(min(1.0, lifecycle_overhead / total))
    return median(fractions) if fractions else None


def _tail_stall_ratio(measurement: ConfigMeasurement) -> float | None:
    summary = measurement.summary
    if summary is None:
        return None
    if summary.median_latency_s <= 0.0 or not math.isfinite(summary.median_latency_s):
        return None
    if not math.isfinite(summary.p95_latency_s):
        return None
    return summary.p95_latency_s / summary.median_latency_s


def _training_wait_fractions(
    measurement: ConfigMeasurement,
) -> tuple[float | None, float | None]:
    wait_ratios: list[float] = []
    transfer_ratios: list[float] = []
    for item in measurement.passes:
        for cycle in item.cycles:
            if cycle.duration_s <= 0.0 or not math.isfinite(cycle.duration_s):
                continue
            if cycle.data_wait_s is not None and math.isfinite(cycle.data_wait_s):
                wait_ratios.append(max(0.0, min(1.0, cycle.data_wait_s / cycle.duration_s)))
            if (
                cycle.transfer_active
                and cycle.transfer_s is not None
                and math.isfinite(cycle.transfer_s)
            ):
                transfer_ratios.append(max(0.0, min(1.0, cycle.transfer_s / cycle.duration_s)))
    wait_frac = median(wait_ratios) if wait_ratios else None
    transfer_frac = median(transfer_ratios) if transfer_ratios else None
    return wait_frac, transfer_frac
