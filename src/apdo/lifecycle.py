from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from apdo.config import LoaderConfig
from apdo.metrics import PassMetrics, median

if TYPE_CHECKING:
    from apdo.benchmark import ConfigMeasurement

LIFECYCLE_EVIDENCE_TYPES = (
    "measured_full_epoch",
    "measured_multi_epoch",
    "projected_from_capped_window",
    "projected_persistent_unmeasured",
    "unavailable",
)


@dataclass(frozen=True, slots=True)
class FullEpochProjection:
    config: LoaderConfig
    is_projected: bool
    measured_batches: int
    expected_batches: int
    coverage_ratio: float
    measured_epochs: int
    fixed_setup_s: float
    worker_startup_s: float
    steady_batch_s: float
    shutdown_s: float
    projected_first_epoch_s: float
    projected_subsequent_epoch_s: float
    projected_full_epoch_throughput: float | None
    projected_horizon_duration_s: float | None = None
    planned_epochs: int | None = None
    planned_sessions: int = 1
    worker_pids_persisted: bool | None = None
    memory_retained_bytes: int | None = None
    evidence: str = "measured_full_epoch"
    assumptions: tuple[str, ...] = ()

    def session_duration(self, epochs: int) -> float:
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        return (
            self.fixed_setup_s
            + self.projected_first_epoch_s
            + (epochs - 1) * self.projected_subsequent_epoch_s
        )

    def horizon_duration(self, planned_epochs: int, planned_sessions: int = 1) -> float:
        if planned_sessions < 1:
            raise ValueError("planned_sessions must be at least 1")
        return self.session_duration(planned_epochs) * planned_sessions

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "is_projected": self.is_projected,
            "measured_batches": self.measured_batches,
            "expected_batches": self.expected_batches,
            "coverage_ratio": self.coverage_ratio,
            "measured_epochs": self.measured_epochs,
            "fixed_setup_s": self.fixed_setup_s,
            "worker_startup_s": self.worker_startup_s,
            "steady_batch_s": self.steady_batch_s,
            "shutdown_s": self.shutdown_s,
            "projected_first_epoch_s": self.projected_first_epoch_s,
            "projected_subsequent_epoch_s": self.projected_subsequent_epoch_s,
            "projected_full_epoch_throughput": self.projected_full_epoch_throughput,
            "projected_horizon_duration_s": self.projected_horizon_duration_s,
            "planned_epochs": self.planned_epochs,
            "planned_sessions": self.planned_sessions,
            "worker_pids_persisted": self.worker_pids_persisted,
            "memory_retained_bytes": self.memory_retained_bytes,
            "evidence": self.evidence,
            "assumptions": list(self.assumptions),
        }


def project_pass_lifecycle(
    metrics: PassMetrics,
    config: LoaderConfig,
    *,
    expected_batches: int | None = None,
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
    peak_rss_bytes: int | None = None,
) -> FullEpochProjection | None:
    if not metrics.cycles:
        return None
    total = metrics.total_elapsed_s
    if total is None or not math.isfinite(total) or total <= 0.0:
        return None

    first_cycle = metrics.cycles[0]
    measured_batches = first_cycle.batches
    if measured_batches < 2:
        return None

    cycle_walls = [cycle.cycle_wall_s for cycle in metrics.cycles]
    if any(not math.isfinite(val) or val <= 0.0 for val in cycle_walls):
        return None
    if any(cycle.batches < 2 for cycle in metrics.cycles):
        return None

    all_cycles_full = metrics.full_epoch and all(cycle.full_epoch for cycle in metrics.cycles)
    declared_expected = expected_batches or metrics.expected_batches

    if all_cycles_full:
        if len(metrics.cycles) >= 2:
            for sub in metrics.cycles[1:]:
                if sub.batches < max(2, int(measured_batches * 0.5)) or (
                    first_cycle.samples > 0 and sub.samples < max(1, int(first_cycle.samples * 0.5))
                ):
                    return None
        resolved_expected = declared_expected or measured_batches
        if resolved_expected < measured_batches:
            resolved_expected = measured_batches
        coverage = measured_batches / resolved_expected
        full_epoch = measured_batches == resolved_expected
    else:
        if declared_expected is None or declared_expected < 2:
            return None
        resolved_expected = max(declared_expected, measured_batches)
        coverage = measured_batches / resolved_expected
        full_epoch = False

    fixed_setup = max(0.0, total - sum(cycle_walls))
    shutdown_s = max(0.0, first_cycle.shutdown_s)
    steady_divisor = measured_batches if metrics.training else max(1, measured_batches - 1)
    steady_multiplier = resolved_expected if metrics.training else max(0, resolved_expected - 1)
    steady_batch_s = (
        first_cycle.duration_s / steady_divisor
        if first_cycle.duration_s > 0.0
        else max(
            0.0,
            (first_cycle.cycle_wall_s - first_cycle.startup_s - shutdown_s) / steady_divisor,
        )
    )
    if not math.isfinite(steady_batch_s) or steady_batch_s < 0.0:
        return None

    worker_startup_s = max(0.0, first_cycle.iterator_init_s + first_cycle.first_batch_s)
    assumptions: list[str] = []

    if full_epoch:
        projected_first_epoch = first_cycle.cycle_wall_s
    else:
        projected_first_epoch = worker_startup_s + steady_batch_s * steady_multiplier + shutdown_s
        assumptions.append(
            f"Projected full-epoch duration scales steady per-batch time from "
            f"{measured_batches} measured batches to {resolved_expected} epoch batches "
            f"({coverage * 100.0:.1f}% window coverage); this is a model projection, not "
            "an empirical full-epoch measurement."
        )

    worker_pids_persisted: bool | None = None
    if len(metrics.cycles) >= 2:
        subsequent_cycles = metrics.cycles[1:]
        if config.num_workers > 0 and first_cycle.worker_pids and subsequent_cycles[0].worker_pids:
            worker_pids_persisted = all(
                cycle.worker_pids == first_cycle.worker_pids for cycle in subsequent_cycles
            )
        sub_walls: list[float] = []
        for cycle in subsequent_cycles:
            if full_epoch:
                sub_walls.append(cycle.cycle_wall_s)
            else:
                sub_divisor = cycle.batches if metrics.training else max(1, cycle.batches - 1)
                sub_steady = (
                    cycle.duration_s / sub_divisor if cycle.duration_s > 0.0 else steady_batch_s
                )
                sub_startup = max(0.0, cycle.iterator_init_s + cycle.first_batch_s)
                sub_walls.append(
                    sub_startup + sub_steady * steady_multiplier + max(0.0, cycle.shutdown_s)
                )
        projected_subsequent_epoch = sum(sub_walls) / len(sub_walls)
        if config.num_workers > 0 and config.persistent_workers and worker_pids_persisted is False:
            evidence = "projected_persistent_unmeasured"
            assumptions.append(
                "persistent_workers=True experienced worker PID changes across epochs; "
                "persistent worker reuse was not verified."
            )
        else:
            evidence = "measured_multi_epoch" if full_epoch else "projected_from_capped_window"
    else:
        if config.num_workers > 0 and config.persistent_workers:
            projected_subsequent_epoch = projected_first_epoch
            evidence = (
                "projected_persistent_unmeasured" if full_epoch else "projected_from_capped_window"
            )
            assumptions.append(
                "persistent_workers=True was measured for only 1 epoch; epoch-2+ worker "
                "reuse savings were not empirically observed and are conservatively "
                "modeled equal to the first epoch."
            )
        else:
            projected_subsequent_epoch = projected_first_epoch
            evidence = "measured_full_epoch" if full_epoch else "projected_from_capped_window"
            if planned_epochs is not None and planned_epochs > 1:
                assumptions.append(
                    "Subsequent epochs are modeled equal to the first epoch excluding "
                    "fixed loader construction and cleanup."
                )

    samples_per_batch = first_cycle.samples / measured_batches if measured_batches > 0 else 0.0
    projected_epoch_samples = samples_per_batch * resolved_expected
    projected_throughput = (
        projected_epoch_samples / projected_first_epoch
        if projected_first_epoch > 0.0 and projected_epoch_samples > 0.0
        else None
    )

    projected_horizon: float | None = None
    if planned_epochs is not None:
        projected_horizon = (
            fixed_setup + projected_first_epoch + (planned_epochs - 1) * projected_subsequent_epoch
        ) * max(1, planned_sessions)

    return FullEpochProjection(
        config=config,
        is_projected=not full_epoch,
        measured_batches=measured_batches,
        expected_batches=resolved_expected,
        coverage_ratio=coverage,
        measured_epochs=len(metrics.cycles),
        fixed_setup_s=fixed_setup,
        worker_startup_s=worker_startup_s,
        steady_batch_s=steady_batch_s,
        shutdown_s=shutdown_s,
        projected_first_epoch_s=projected_first_epoch,
        projected_subsequent_epoch_s=projected_subsequent_epoch,
        projected_full_epoch_throughput=projected_throughput,
        projected_horizon_duration_s=projected_horizon,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        worker_pids_persisted=worker_pids_persisted,
        memory_retained_bytes=peak_rss_bytes,
        evidence=evidence,
        assumptions=tuple(dict.fromkeys(assumptions)),
    )


def project_measurement_lifecycle(
    measurement: ConfigMeasurement,
    *,
    expected_batches: int | None = None,
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
) -> FullEpochProjection | None:
    if not measurement.succeeded or not measurement.passes:
        return None
    peak_rss = (
        measurement.summary.peak_process_rss_bytes if measurement.summary is not None else None
    )
    projections = [
        proj
        for item in measurement.passes
        if (
            proj := project_pass_lifecycle(
                item,
                measurement.config,
                expected_batches=expected_batches,
                planned_epochs=planned_epochs,
                planned_sessions=planned_sessions,
                peak_rss_bytes=peak_rss,
            )
        )
        is not None
    ]
    if not projections:
        return None
    assumptions = tuple(dict.fromkeys(item for proj in projections for item in proj.assumptions))
    persisted_values = [
        proj.worker_pids_persisted for proj in projections if proj.worker_pids_persisted is not None
    ]
    persisted = all(persisted_values) if persisted_values else None
    throughputs = [
        proj.projected_full_epoch_throughput
        for proj in projections
        if proj.projected_full_epoch_throughput is not None
    ]
    horizons = [
        proj.projected_horizon_duration_s
        for proj in projections
        if proj.projected_horizon_duration_s is not None
    ]
    first_proj = projections[0]
    return FullEpochProjection(
        config=measurement.config,
        is_projected=any(proj.is_projected for proj in projections),
        measured_batches=first_proj.measured_batches,
        expected_batches=first_proj.expected_batches,
        coverage_ratio=first_proj.coverage_ratio,
        measured_epochs=first_proj.measured_epochs,
        fixed_setup_s=median([proj.fixed_setup_s for proj in projections]),
        worker_startup_s=median([proj.worker_startup_s for proj in projections]),
        steady_batch_s=median([proj.steady_batch_s for proj in projections]),
        shutdown_s=median([proj.shutdown_s for proj in projections]),
        projected_first_epoch_s=median([proj.projected_first_epoch_s for proj in projections]),
        projected_subsequent_epoch_s=median(
            [proj.projected_subsequent_epoch_s for proj in projections]
        ),
        projected_full_epoch_throughput=median(throughputs) if throughputs else None,
        projected_horizon_duration_s=median(horizons) if horizons else None,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        worker_pids_persisted=persisted,
        memory_retained_bytes=peak_rss,
        evidence=first_proj.evidence,
        assumptions=assumptions,
    )


def compare_lifecycle_projections(
    baseline: FullEpochProjection,
    candidate: FullEpochProjection,
    *,
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
) -> dict[str, Any]:
    horizon_epochs = (
        planned_epochs
        if planned_epochs is not None
        else max(baseline.measured_epochs, candidate.measured_epochs)
    )
    base_first = baseline.projected_first_epoch_s
    cand_first = candidate.projected_first_epoch_s
    base_horizon = baseline.horizon_duration(horizon_epochs, planned_sessions)
    cand_horizon = candidate.horizon_duration(horizon_epochs, planned_sessions)
    saved_first = base_first - cand_first
    saved_horizon = base_horizon - cand_horizon
    return {
        "is_projected": baseline.is_projected or candidate.is_projected,
        "coverage_ratio": min(baseline.coverage_ratio, candidate.coverage_ratio),
        "horizon_epochs": horizon_epochs,
        "horizon_sessions": planned_sessions,
        "horizon_user_declared": planned_epochs is not None,
        "baseline": baseline.to_dict(),
        "candidate": candidate.to_dict(),
        "projected_first_epoch_savings_s": saved_first,
        "projected_horizon_savings_s": saved_horizon,
        "projected_relative_speedup": (
            (base_horizon / cand_horizon - 1.0) if cand_horizon > 0.0 else None
        ),
    }


def _latency_drift_ratio(measurement: ConfigMeasurement | None) -> float | None:
    if measurement is None or not measurement.passes:
        return None
    ratios: list[float] = []
    for item in measurement.passes:
        lats = [v for v in item.latencies_s if math.isfinite(v) and v > 0.0]
        if len(lats) < 8:
            continue
        mid = len(lats) // 2
        first_half = median(lats[:mid])
        second_half = median(lats[mid:])
        if first_half > 0.0 and second_half > 0.0:
            ratios.append(second_half / first_half)
    return median(ratios) if ratios else None


def assess_representativeness(
    baseline: ConfigMeasurement | None,
    candidate: ConfigMeasurement | None,
    *,
    expected_batches: int | None,
    full_epoch: bool,
    planned_epochs: int | None = None,
    baseline_projection: FullEpochProjection | None = None,
    candidate_projection: FullEpochProjection | None = None,
) -> dict[str, Any]:
    issues: list[str] = []
    if full_epoch:
        window_type = "full_epoch"
        coverage_ratio: float | None = 1.0
    elif expected_batches is not None and expected_batches > 0:
        window_type = "capped_known_length"
        measured_b = None
        if baseline_projection is not None:
            measured_b = baseline_projection.measured_batches
        elif baseline is not None and baseline.passes and baseline.passes[0].cycles:
            measured_b = baseline.passes[0].cycles[0].batches
        coverage_ratio = min(1.0, measured_b / expected_batches) if measured_b is not None else None
    else:
        window_type = "unknown_epoch_length"
        coverage_ratio = None
        issues.append("unknown_epoch_length")

    low_coverage = coverage_ratio is not None and coverage_ratio < 0.5
    if low_coverage:
        issues.append("low_epoch_coverage")

    startup_dominated = False
    if window_type != "full_epoch":
        for proj in (baseline_projection, candidate_projection):
            if proj is not None and proj.projected_first_epoch_s > 0.0:
                first_wall = (
                    proj.worker_startup_s
                    + proj.steady_batch_s * max(1, proj.measured_batches - 1)
                    + proj.shutdown_s
                )
                if (
                    first_wall > 0.0
                    and (proj.worker_startup_s + proj.shutdown_s) / first_wall >= 0.45
                ):
                    startup_dominated = True
    if startup_dominated:
        issues.append("startup_dominated_window")

    ranking_inversion = False
    if (
        baseline is not None
        and candidate is not None
        and baseline.config != candidate.config
        and baseline.summary is not None
        and candidate.summary is not None
    ):
        b_sus = baseline.summary.median_sustained_throughput or baseline.summary.median_throughput
        c_sus = candidate.summary.median_sustained_throughput or candidate.summary.median_throughput
        b_amo = baseline.summary.median_amortized_throughput
        c_amo = candidate.summary.median_amortized_throughput
        if (
            b_sus is not None
            and c_sus is not None
            and b_sus > 0.0
            and c_sus > 0.0
            and b_amo is not None
            and c_amo is not None
            and b_amo > 0.0
            and c_amo > 0.0
        ):
            sus_ratio = c_sus / b_sus
            amo_ratio = c_amo / b_amo
            if (amo_ratio >= 1.05 and sus_ratio <= 0.95) or (
                sus_ratio >= 1.05 and amo_ratio <= 0.95
            ):
                ranking_inversion = True
                issues.append("sustained_amortized_inversion")

    drift_candidates = [
        val
        for val in (_latency_drift_ratio(baseline), _latency_drift_ratio(candidate))
        if val is not None
    ]
    latency_drift_ratio = (
        max(drift_candidates, key=lambda r: max(r, 1.0 / r)) if drift_candidates else None
    )
    if latency_drift_ratio is not None and (
        latency_drift_ratio >= 1.5 or latency_drift_ratio <= (1.0 / 1.5)
    ):
        issues.append("non_stationary_latency_drift")

    worker_reuse_unmeasured = False
    if planned_epochs is None or planned_epochs > 1:
        for proj in (baseline_projection, candidate_projection):
            if (
                proj is not None
                and proj.config.num_workers > 0
                and proj.config.persistent_workers
                and (proj.measured_epochs < 2 or proj.worker_pids_persisted is False)
            ):
                worker_reuse_unmeasured = True
    if worker_reuse_unmeasured:
        issues.append("unverified_persistent_workers")

    representative_for_economics = window_type == "full_epoch" and not worker_reuse_unmeasured
    return {
        "window_type": window_type,
        "coverage_ratio": coverage_ratio,
        "low_coverage": low_coverage,
        "startup_dominated": startup_dominated,
        "ranking_inversion": ranking_inversion,
        "latency_drift_ratio": latency_drift_ratio,
        "worker_reuse_unmeasured": worker_reuse_unmeasured,
        "representative_for_economics": representative_for_economics,
        "issues": issues,
    }
