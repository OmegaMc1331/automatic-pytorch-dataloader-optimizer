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

    resolved_expected = expected_batches or metrics.expected_batches or measured_batches
    if resolved_expected < measured_batches:
        resolved_expected = measured_batches
    coverage = measured_batches / resolved_expected
    full_epoch = metrics.full_epoch and measured_batches == resolved_expected

    cycle_walls = [cycle.cycle_wall_s for cycle in metrics.cycles]
    if any(not math.isfinite(val) or val <= 0.0 for val in cycle_walls):
        return None

    fixed_setup = max(0.0, total - sum(cycle_walls))
    shutdown_s = max(0.0, first_cycle.shutdown_s)
    steady_batches_first = max(1, measured_batches - 1)
    steady_batch_s = (
        first_cycle.duration_s / steady_batches_first
        if first_cycle.duration_s > 0.0
        else max(
            0.0,
            (first_cycle.cycle_wall_s - first_cycle.startup_s - shutdown_s) / steady_batches_first,
        )
    )
    if not math.isfinite(steady_batch_s) or steady_batch_s < 0.0:
        return None

    worker_startup_s = max(0.0, first_cycle.iterator_init_s + first_cycle.first_batch_s)
    assumptions: list[str] = []

    if full_epoch:
        projected_first_epoch = first_cycle.cycle_wall_s
    else:
        projected_first_epoch = (
            worker_startup_s + steady_batch_s * (resolved_expected - 1) + shutdown_s
        )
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
                sub_steady = (
                    cycle.duration_s / max(1, cycle.batches - 1)
                    if cycle.duration_s > 0.0
                    else steady_batch_s
                )
                sub_startup = max(0.0, cycle.iterator_init_s + cycle.first_batch_s)
                sub_walls.append(
                    sub_startup + sub_steady * (resolved_expected - 1) + max(0.0, cycle.shutdown_s)
                )
        projected_subsequent_epoch = sum(sub_walls) / len(sub_walls)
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
