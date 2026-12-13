from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from apdo.benchmark import (
    BatchPlan,
    ConfigMeasurement,
    RoundMeasurement,
    _execute_trial,
)
from apdo.comparability import ComparabilityResult, compare_measurements
from apdo.config import LoaderConfig
from apdo.errors import DistributedTrainingError, DistributedTrialSpecError
from apdo.metrics import CycleMetrics, PassMetrics, summarize_passes
from apdo.resources import MemorySnapshot, cuda_memory_snapshot, process_pss_bytes

from .context import DistributedContext
from .protocol import DISTRIBUTED_PROTOCOL_VERSION, TrialSpec
from .sampler import DistributedLoaderTemplate


@dataclass(frozen=True, slots=True)
class LocalTrialResult:
    rank: int
    ok: bool
    error_type: str | None
    error_message: str | None
    pass_metrics: PassMetrics | None
    memory: MemorySnapshot
    cold_start_s: float | None
    gpu_peak_bytes: int | None
    gpu_transfer_active: bool
    duration_s: float
    sample_accounting: dict[str, Any]
    trial_id: str = ""
    phase: str = ""
    round_index: int = 0
    position: int = 0
    expected_batches: int = 0
    config: str = ""
    failure_class: str | None = None
    protocol_version: str = ""
    pair_id: str = ""
    expected_total_batches: int = 0
    actual_batches: int = 0
    actual_samples: int = 0
    completed_epochs: int = 0
    expected_samples: int | None = None
    expected_total_samples: int | None = None
    process_pss_bytes: int | None = None
    gpu_memory: dict[str, Any] | None = None
    device_identity: str | None = None
    worker_pids_by_cycle: tuple[tuple[int, ...], ...] = ()
    worker_pids_persisted: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "ok": self.ok,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "failure_class": self.failure_class,
            "pass": self.pass_metrics.to_dict() if self.pass_metrics is not None else None,
            "memory": self.memory.to_dict(),
            "process_pss_bytes": self.process_pss_bytes,
            "cold_start_s": self.cold_start_s,
            "gpu_peak_bytes": self.gpu_peak_bytes,
            "gpu_memory": dict(self.gpu_memory) if self.gpu_memory is not None else None,
            "gpu_transfer_active": self.gpu_transfer_active,
            "device_identity": self.device_identity,
            "duration_s": self.duration_s,
            "sample_accounting": dict(self.sample_accounting),
            "trial_id": self.trial_id,
            "phase": self.phase,
            "round_index": self.round_index,
            "position": self.position,
            "expected_batches": self.expected_batches,
            "config": self.config,
            "protocol_version": self.protocol_version,
            "pair_id": self.pair_id,
            "expected_total_batches": self.expected_total_batches,
            "actual_batches": self.actual_batches,
            "actual_samples": self.actual_samples,
            "completed_epochs": self.completed_epochs,
            "expected_samples": self.expected_samples,
            "expected_total_samples": self.expected_total_samples,
            "worker_pids_by_cycle": [list(pids) for pids in self.worker_pids_by_cycle],
            "worker_pids_persisted": self.worker_pids_persisted,
        }


@dataclass(frozen=True, slots=True)
class GlobalTrial:
    measurement: ConfigMeasurement
    rank_diagnostics: tuple[dict[str, Any], ...]
    local_results: tuple[LocalTrialResult, ...] = ()
    global_timing: dict[str, Any] = field(default_factory=dict)
    resource_summary: dict[str, Any] = field(default_factory=dict)


def run_local_trial(
    template: DistributedLoaderTemplate,
    config: LoaderConfig,
    *,
    plan: BatchPlan,
    device: torch.device,
    epochs: int,
    epoch_base: int,
    seed: int,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    timing_profile: str,
    mode: str,
    fingerprint_fn: Any = None,
    collect_comparability: bool = False,
    spec: TrialSpec | None = None,
) -> LocalTrialResult:
    started = time.perf_counter()
    try:
        _validate_local_spec(
            template,
            config,
            plan=plan,
            epochs=epochs,
            epoch_base=epoch_base,
            training_step_factory=training_step_factory,
            mode=mode,
            spec=spec,
        )
        source = template.source(epoch=epoch_base, mode=mode)
        execution = _execute_trial(
            source,
            config,
            device=device,
            plan=plan,
            max_ram_bytes=max_ram_bytes,
            epochs=epochs,
            training_step_factory=training_step_factory,
            seed=seed,
            timing_profile=timing_profile,
            fingerprint_fn=fingerprint_fn,
            collect_comparability=collect_comparability,
        )
        error_type, error_message = execution.error or (None, None)
        if error_message is not None:
            error_message = error_message[:4096]
        worker_pids_by_cycle = (
            tuple(tuple(cycle.worker_pids) for cycle in execution.pass_metrics.cycles)
            if execution.pass_metrics is not None
            else ()
        )
        pids_persisted = _check_worker_pids_persisted(config, worker_pids_by_cycle)
        gpu_snapshot = cuda_memory_snapshot(device)
        if gpu_snapshot is not None and execution.gpu_peak_bytes is not None:
            gpu_snapshot["peak_allocated_bytes"] = max(
                int(gpu_snapshot.get("peak_allocated_bytes") or 0),
                int(execution.gpu_peak_bytes),
            )
        return LocalTrialResult(
            rank=template.context.rank,
            ok=error_type is None and execution.pass_metrics is not None,
            error_type=error_type,
            error_message=error_message,
            pass_metrics=execution.pass_metrics,
            memory=execution.memory,
            cold_start_s=execution.cold_start_s,
            gpu_peak_bytes=execution.gpu_peak_bytes,
            gpu_transfer_active=execution.gpu_transfer_active,
            duration_s=execution.duration_s,
            sample_accounting=template.sample_accounting(),
            trial_id=spec.trial_id if spec is not None else "",
            phase=spec.phase if spec is not None else "",
            round_index=spec.round_index if spec is not None else 0,
            position=spec.position if spec is not None else 0,
            expected_batches=spec.expected_batches if spec is not None else 0,
            config=spec.config.describe() if spec is not None else config.describe(),
            failure_class=(
                "training_fatal"
                if error_type is not None and mode == "training"
                else ("recoverable" if error_type is not None else None)
            ),
            protocol_version=spec.protocol_version if spec is not None else "",
            pair_id=spec.pair_id if spec is not None else "",
            expected_total_batches=spec.expected_total_batches if spec is not None else 0,
            actual_batches=execution.pass_metrics.batches if execution.pass_metrics else 0,
            actual_samples=execution.pass_metrics.total_samples if execution.pass_metrics else 0,
            completed_epochs=(len(execution.pass_metrics.cycles) if execution.pass_metrics else 0),
            expected_samples=spec.expected_samples_per_rank if spec is not None else None,
            expected_total_samples=spec.expected_total_samples if spec is not None else None,
            process_pss_bytes=process_pss_bytes(),
            gpu_memory=gpu_snapshot,
            device_identity=template.context.device_identity,
            worker_pids_by_cycle=worker_pids_by_cycle,
            worker_pids_persisted=pids_persisted,
        )
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        return LocalTrialResult(
            rank=template.context.rank,
            ok=False,
            error_type=type(exc).__name__,
            error_message=str(exc)[:4096],
            pass_metrics=None,
            memory=_empty_memory(),
            cold_start_s=None,
            gpu_peak_bytes=None,
            gpu_transfer_active=False,
            duration_s=max(0.0, time.perf_counter() - started),
            sample_accounting=template.sample_accounting(),
            trial_id=spec.trial_id if spec is not None else "",
            phase=spec.phase if spec is not None else "",
            round_index=spec.round_index if spec is not None else 0,
            position=spec.position if spec is not None else 0,
            expected_batches=spec.expected_batches if spec is not None else 0,
            config=spec.config.describe() if spec is not None else config.describe(),
            failure_class="training_fatal" if mode == "training" else "recoverable",
            protocol_version=spec.protocol_version if spec is not None else "",
            pair_id=spec.pair_id if spec is not None else "",
            expected_total_batches=spec.expected_total_batches if spec is not None else 0,
            expected_samples=spec.expected_samples_per_rank if spec is not None else None,
            expected_total_samples=spec.expected_total_samples if spec is not None else None,
        )


def _validate_local_spec(
    template: DistributedLoaderTemplate,
    config: LoaderConfig,
    *,
    plan: BatchPlan,
    epochs: int,
    epoch_base: int,
    training_step_factory: Any,
    mode: str,
    spec: TrialSpec | None,
) -> None:
    if spec is None:
        return
    if spec.protocol_version != DISTRIBUTED_PROTOCOL_VERSION:
        raise DistributedTrialSpecError(
            "unsupported trial protocol "
            f"{spec.protocol_version!r}; expected {DISTRIBUTED_PROTOCOL_VERSION!r}"
        )
    if spec.mode != mode or spec.training != (mode == "training"):
        raise DistributedTrialSpecError(f"trial mode mismatch: spec={spec.mode!r}, local={mode!r}")
    if spec.training != (training_step_factory is not None):
        raise DistributedTrialSpecError(
            "trial training callback presence differs from the coordinator specification"
        )
    if spec.config != config:
        raise DistributedTrialSpecError(
            f"trial configuration mismatch: spec={spec.config.describe()}, "
            f"local={config.describe()}"
        )
    if spec.expected_batches != plan.batches:
        raise DistributedTrialSpecError(
            f"trial expected_batches mismatch: spec={spec.expected_batches}, local={plan.batches}"
        )
    if spec.epochs != epochs:
        raise DistributedTrialSpecError(
            f"trial epochs mismatch: spec={spec.epochs}, local={epochs}"
        )
    if spec.epoch_base != epoch_base:
        raise DistributedTrialSpecError(
            f"trial sampler epoch mismatch: spec={spec.epoch_base}, local={epoch_base}"
        )
    if spec.expected_total_batches != plan.batches * epochs:
        raise DistributedTrialSpecError(
            "trial expected_total_batches does not match the planned work: "
            f"{spec.expected_total_batches} != {plan.batches * epochs}"
        )
    if spec.expected_samples_per_rank is not None:
        local_expected = template.expected_samples(plan.batches)
        if local_expected is not None and spec.expected_samples_per_rank != local_expected:
            raise DistributedTrialSpecError(
                "trial expected_samples_per_rank does not match the local loader: "
                f"{spec.expected_samples_per_rank} != {local_expected}"
            )
    if spec.expected_total_samples is not None and (
        spec.expected_samples_per_rank is None
        or spec.expected_total_samples != spec.expected_samples_per_rank * epochs
    ):
        raise DistributedTrialSpecError(
            "trial expected_total_samples does not match expected_samples_per_rank * epochs"
        )
    if (
        spec.expected_contributions is not None
        and spec.expected_contributions != template.context.world_size
    ):
        raise DistributedTrialSpecError(
            "trial expected_contributions mismatch: "
            f"{spec.expected_contributions} != {template.context.world_size}"
        )


def aggregate_trial(
    context: DistributedContext,
    results: tuple[LocalTrialResult, ...],
    config: LoaderConfig,
    *,
    phase: str,
    round_index: int,
    position: int,
    epochs: int,
    training: bool,
    timing_profile: str,
    budget_limited: bool = False,
    spec: TrialSpec | None = None,
    global_elapsed_s: float | None = None,
) -> GlobalTrial:
    ordered = sorted(results, key=lambda item: item.rank)
    diagnostics = tuple(item.to_dict() for item in ordered)
    identity_error = _result_identity_error(ordered, context, config, spec)
    if identity_error is not None:
        return _failed_trial(
            config,
            phase,
            "DistributedTrialIdentityMismatch",
            identity_error,
            epochs,
            training,
            budget_limited,
            diagnostics,
            ordered,
        )
    if len(ordered) != context.world_size:
        return _failed_trial(
            config,
            phase,
            "DistributedTopologyMismatch",
            f"received {len(ordered)} rank results for world_size={context.world_size}",
            epochs,
            training,
            budget_limited,
            diagnostics,
            ordered,
        )
    fatal_training = [
        item for item in ordered if not item.ok and item.failure_class == "training_fatal"
    ]
    if fatal_training:
        message = "; ".join(
            f"rank {item.rank}: {item.error_type}: {item.error_message}" for item in fatal_training
        )
        raise DistributedTrainingError(
            "a distributed training trial failed on a potentially unrecoverable path; "
            "the process group and callback started by the caller cannot be assumed usable: "
            + message
        )
    failures = [item for item in ordered if not item.ok or item.pass_metrics is None]
    if failures:
        first = failures[0]
        message = (
            f"rank {first.rank} failed: {first.error_type}: {first.error_message}"
            if first.error_type
            else f"rank {first.rank} returned no measurement"
        )
        return _failed_trial(
            config,
            phase,
            "DistributedRankFailure",
            message,
            epochs,
            training,
            budget_limited,
            diagnostics,
            ordered,
        )

    work_error = _result_work_error(ordered, spec)
    if work_error is not None:
        return _failed_trial(
            config,
            phase,
            "DistributedWorkAccountingMismatch",
            work_error,
            epochs,
            training,
            budget_limited,
            diagnostics,
            ordered,
        )

    passes = [item.pass_metrics for item in ordered]
    assert all(item is not None for item in passes)
    global_pass = _global_pass(
        passes,
        epochs=epochs,
        training=training,
        timing_profile=timing_profile,
        global_elapsed_s=global_elapsed_s,
        sustained_available=False,
    )
    memory = _merge_memories([item.memory for item in ordered], context)
    gpu_peak = _max_optional([item.gpu_peak_bytes for item in ordered])
    cold_start = _max_optional([item.cold_start_s for item in ordered])
    round_measurement = RoundMeasurement(
        round_index=round_index,
        position=position,
        pass_metrics=global_pass,
        cold_start_s=cold_start,
        memory=memory,
        gpu_peak_bytes=gpu_peak,
        gpu_transfer_active=any(item.gpu_transfer_active for item in ordered),
    )
    summary = summarize_passes(
        (global_pass,),
        peak_process_rss_bytes=memory.peak_process_rss_bytes,
        peak_system_used_bytes=memory.peak_system_used_bytes,
        peak_gpu_memory_bytes=gpu_peak,
    )
    global_timing = _compute_global_timing(
        ordered,
        passes,
        config=config,
        epochs=epochs,
        global_elapsed_s=float(global_pass.total_elapsed_s or 0.0),
    )
    resource_summary = _compute_resource_summary(
        ordered,
        config=config,
        context=context,
        merged_memory=memory,
    )
    return GlobalTrial(
        measurement=ConfigMeasurement(
            config=config,
            phase=phase,
            status="ok",
            passes=(global_pass,),
            rounds=(round_measurement,),
            summary=summary,
            cold_start_s=cold_start,
            gpu_transfer_active=round_measurement.gpu_transfer_active,
            memory=memory,
            epochs=epochs,
            training=training,
            budget_limited=budget_limited,
        ),
        rank_diagnostics=diagnostics,
        local_results=tuple(ordered),
        global_timing=global_timing,
        resource_summary=resource_summary,
    )


def compare_rank_trials(
    baseline: Mapping[int, GlobalTrial],
    candidate: Mapping[int, GlobalTrial],
    *,
    world_size: int,
    fingerprint_fn_present: bool,
) -> ComparabilityResult:
    shared = sorted(set(baseline) & set(candidate))
    if not shared:
        return ComparabilityResult(
            status="not_compared",
            structural_verified=False,
            sample_identity_verified=False,
            rounds_compared=0,
            rounds_with_fingerprints=0,
            structural_mismatch_rounds=0,
            different_sample_rounds=0,
            notes=("No matching measured round indexes were available.",),
        )
    results: list[ComparabilityResult] = []
    for rank in range(world_size):
        left = _rank_measurement(baseline, rank, shared, "baseline")
        right = _rank_measurement(candidate, rank, shared, "candidate")
        results.append(compare_measurements(left, right))
    statuses = {item.status for item in results if item.rounds_compared > 0}
    if any(
        item.different_sample_rounds > 0 or item.status == "different_samples" for item in results
    ):
        status = "different_samples"
    elif statuses == {"same_order"}:
        status = "same_order"
    elif statuses and statuses <= {"same_order", "same_sample_set"}:
        status = "same_sample_set"
    elif statuses == {"not_compared"} or not statuses:
        status = "not_compared"
    else:
        status = "unknown"
    structurally_verified = all(item.structural_verified for item in results)
    identity_verified = all(item.sample_identity_verified for item in results)
    notes: list[str] = []
    for rank, item in enumerate(results):
        if item.structural_mismatch_rounds or item.different_sample_rounds:
            notes.append(f"rank {rank}: {item.summary}")
        elif fingerprint_fn_present and not item.sample_identity_verified:
            notes.append(f"rank {rank}: sample identity was not verified for every round.")
    if not fingerprint_fn_present:
        notes.append(
            "No sample fingerprint function was supplied; only batch structure and counts "
            "were compared across ranks."
        )
    return ComparabilityResult(
        status=status,
        structural_verified=structurally_verified,
        sample_identity_verified=identity_verified,
        rounds_compared=min((item.rounds_compared for item in results), default=0),
        rounds_with_fingerprints=min(
            (item.rounds_with_fingerprints for item in results), default=0
        ),
        structural_mismatch_rounds=sum(item.structural_mismatch_rounds for item in results),
        different_sample_rounds=sum(item.different_sample_rounds for item in results),
        notes=tuple(dict.fromkeys(notes)),
    )


def combine_rounds(
    config: LoaderConfig,
    phase: str,
    trials: list[GlobalTrial],
    *,
    epochs: int,
    training: bool,
    budget_limited: bool = False,
) -> ConfigMeasurement:
    if not trials:
        return _failed_trial(
            config,
            phase,
            "BenchmarkError",
            "no global measurement completed",
            epochs,
            training,
            budget_limited,
            (),
            (),
        ).measurement
    passes = tuple(item.measurement.passes[0] for item in trials)
    rounds = tuple(item.measurement.rounds[0] for item in trials)
    memories = [item.measurement.memory for item in trials if item.measurement.memory is not None]
    memory = _merge_memories(memories, None)
    gpu_peak = _max_optional([item.measurement.rounds[0].gpu_peak_bytes for item in trials])
    summary = summarize_passes(
        passes,
        peak_process_rss_bytes=memory.peak_process_rss_bytes if memory else None,
        peak_system_used_bytes=memory.peak_system_used_bytes if memory else None,
        peak_gpu_memory_bytes=gpu_peak,
    )
    return ConfigMeasurement(
        config=config,
        phase=phase,
        status="ok",
        passes=passes,
        rounds=rounds,
        summary=summary,
        cold_start_s=_max_optional([item.measurement.cold_start_s for item in trials]),
        gpu_transfer_active=any(item.measurement.gpu_transfer_active for item in trials),
        memory=memory,
        epochs=epochs,
        training=training,
        budget_limited=budget_limited,
    )


def _result_identity_error(
    ordered: tuple[LocalTrialResult, ...],
    context: DistributedContext,
    config: LoaderConfig,
    spec: TrialSpec | None,
) -> str | None:
    ranks = [item.rank for item in ordered]
    if ranks != list(range(context.world_size)):
        return f"expected ranks {list(range(context.world_size))}, got {ranks}"
    if spec is None:
        return None
    expected = (
        spec.protocol_version,
        spec.trial_id,
        spec.pair_id,
        spec.phase,
        spec.round_index,
        spec.position,
        spec.config.describe(),
        spec.expected_batches,
        spec.expected_total_batches,
        spec.expected_samples_per_rank,
        spec.expected_total_samples,
    )
    for item in ordered:
        actual = (
            item.protocol_version,
            item.trial_id,
            item.pair_id,
            item.phase,
            item.round_index,
            item.position,
            item.config,
            item.expected_batches,
            item.expected_total_batches,
            item.expected_samples,
            item.expected_total_samples,
        )
        if actual != expected:
            return (
                f"rank {item.rank} returned metadata for a different trial: "
                f"expected {expected!r}, got {actual!r} for {config.describe()}"
            )
    return None


def _result_work_error(
    ordered: tuple[LocalTrialResult, ...],
    spec: TrialSpec | None,
) -> str | None:
    if spec is None:
        return None
    for item in ordered:
        if item.pass_metrics is None:
            continue
        metrics = item.pass_metrics
        if item.expected_total_batches != spec.expected_total_batches:
            return (
                f"rank {item.rank} expected_total_batches={item.expected_total_batches}, "
                f"spec={spec.expected_total_batches}"
            )
        if item.actual_batches != spec.expected_total_batches or metrics.batches != (
            spec.expected_total_batches
        ):
            return (
                f"rank {item.rank} completed {item.actual_batches} batches, expected "
                f"{spec.expected_total_batches}"
            )
        if item.completed_epochs != spec.epochs or len(metrics.cycles) != spec.epochs:
            return (
                f"rank {item.rank} completed {item.completed_epochs} epochs, expected {spec.epochs}"
            )
        if item.actual_samples <= 0 or metrics.total_samples <= 0:
            return f"rank {item.rank} reported no processed samples"
        if item.actual_samples != metrics.total_samples:
            return (
                f"rank {item.rank} local sample count {item.actual_samples} differs from "
                f"the measured pass total {metrics.total_samples}"
            )
        cycle_samples = sum(cycle.samples for cycle in metrics.cycles)
        if cycle_samples != metrics.total_samples:
            return (
                f"rank {item.rank} cycle samples {cycle_samples} do not sum to the pass "
                f"total {metrics.total_samples}"
            )
        if item.expected_total_samples is not None and (
            item.actual_samples != item.expected_total_samples
            or metrics.total_samples != item.expected_total_samples
        ):
            return (
                f"rank {item.rank} processed {item.actual_samples} samples, expected "
                f"{item.expected_total_samples}"
            )
        if not math.isfinite(item.duration_s) or item.duration_s <= 0.0:
            return f"rank {item.rank} reported a non-positive or non-finite local duration"
        if (
            metrics.total_elapsed_s is None
            or not math.isfinite(metrics.total_elapsed_s)
            or metrics.total_elapsed_s <= 0.0
        ):
            return f"rank {item.rank} reported a non-positive or non-finite total duration"
        if not math.isfinite(metrics.throughput) or metrics.throughput <= 0.0:
            return f"rank {item.rank} reported a non-positive or non-finite throughput"
        if any(
            not math.isfinite(cycle.duration_s) or cycle.duration_s <= 0.0
            for cycle in metrics.cycles
        ):
            return f"rank {item.rank} reported a non-positive or non-finite epoch duration"
    return None


def _rank_measurement(
    trials: Mapping[int, GlobalTrial],
    rank: int,
    shared: list[int],
    phase: str,
) -> ConfigMeasurement:
    rounds: list[RoundMeasurement] = []
    passes: list[PassMetrics] = []
    config: LoaderConfig | None = None
    for round_index in shared:
        trial = trials[round_index]
        local = next((item for item in trial.local_results if item.rank == rank), None)
        if local is None or not local.ok or local.pass_metrics is None:
            continue
        config = config or trial.measurement.config
        passes.append(local.pass_metrics)
        rounds.append(
            RoundMeasurement(
                round_index=round_index,
                position=local.position,
                pass_metrics=local.pass_metrics,
                cold_start_s=local.cold_start_s,
                memory=local.memory,
                gpu_peak_bytes=local.gpu_peak_bytes,
                gpu_transfer_active=local.gpu_transfer_active,
            )
        )
    return ConfigMeasurement(
        config=config or LoaderConfig(),
        phase=phase,
        status="ok" if rounds else "failed",
        passes=tuple(passes),
        rounds=tuple(rounds),
        error_type=None if rounds else "MissingRankMeasurement",
        error_message=None if rounds else f"rank {rank} has no local measurement",
    )


def _failed_trial(
    config: LoaderConfig,
    phase: str,
    error_type: str,
    error_message: str,
    epochs: int,
    training: bool,
    budget_limited: bool,
    diagnostics: tuple[dict[str, Any], ...],
    local_results: tuple[LocalTrialResult, ...],
) -> GlobalTrial:
    return GlobalTrial(
        measurement=ConfigMeasurement(
            config=config,
            phase=phase,
            status="failed",
            error_type=error_type,
            error_message=error_message,
            epochs=epochs,
            training=training,
            budget_limited=budget_limited,
        ),
        rank_diagnostics=diagnostics,
        local_results=local_results,
    )


def _global_pass(
    passes: list[PassMetrics],
    *,
    epochs: int,
    training: bool,
    timing_profile: str,
    global_elapsed_s: float | None = None,
    sustained_available: bool = True,
) -> PassMetrics:
    global_samples = sum(item.total_samples for item in passes)
    local_elapsed = max(
        (item.total_elapsed_s or item.steady_elapsed_s for item in passes), default=0.0
    )
    global_elapsed = (
        float(global_elapsed_s)
        if global_elapsed_s is not None and global_elapsed_s > 0.0
        else local_elapsed
    )
    global_steady_samples = (
        sum(item.steady_samples for item in passes) if sustained_available else 0
    )
    global_steady_elapsed = (
        max((item.steady_elapsed_s for item in passes), default=0.0) if sustained_available else 0.0
    )
    throughput = global_samples / global_elapsed if global_elapsed > 0 else 0.0
    sustained = (
        global_steady_samples / global_steady_elapsed
        if sustained_available and global_steady_elapsed > 0
        else None
    )
    cycle_counts = {len(item.cycles) for item in passes}
    cycles = (
        tuple(
            _global_cycle([item.cycles[index] for item in passes], index)
            for index in range(next(iter(cycle_counts)))
        )
        if len(cycle_counts) == 1
        else ()
    )
    return PassMetrics(
        startup_s=max(item.startup_s for item in passes),
        steady_elapsed_s=global_steady_elapsed,
        batches=sum(item.batches for item in passes),
        steady_samples=global_steady_samples,
        throughput=throughput,
        latencies_s=tuple(cycle.duration_s for cycle in cycles) or (global_elapsed,),
        gpu_transfer_active=any(item.gpu_transfer_active for item in passes),
        construction_s=_max_optional([item.construction_s for item in passes]),
        training_setup_s=_max_optional([item.training_setup_s for item in passes]),
        total_elapsed_s=global_elapsed,
        sustained_throughput=sustained,
        sustained_available=sustained_available,
        cycles=cycles,
        expected_batches=sum(item.expected_batches or item.batches for item in passes),
        full_epoch=all(item.full_epoch for item in passes),
        training=training,
        data_wait_s=_max_optional([item.data_wait_s for item in passes]),
        transfer_s=_max_optional([item.transfer_s for item in passes]),
        transfer_bytes=sum(item.transfer_bytes or 0 for item in passes)
        if any(item.transfer_bytes is not None for item in passes)
        else None,
        worker_startup_overhead_s=_max_optional(
            [item.worker_startup_overhead_s for item in passes]
        ),
        average_epoch_transition_s=_max_optional(
            [item.average_epoch_transition_s for item in passes]
        ),
        amortized_throughput=throughput,
        total_samples=global_samples,
        iterator_init_s=max(item.iterator_init_s for item in passes),
        first_batch_s=max(item.first_batch_s for item in passes),
        worker_shutdown_s=max(item.worker_shutdown_s for item in passes),
        loader_cleanup_s=_max_optional([item.loader_cleanup_s for item in passes]),
        cuda_execution_s=_max_optional([item.cuda_execution_s for item in passes]),
        transfer_device_s=_max_optional([item.transfer_device_s for item in passes]),
        step_device_latencies_s=tuple(
            value for item in passes for value in item.step_device_latencies_s
        ),
        timing_profile=timing_profile,
    )


def _global_cycle(cycles: list[CycleMetrics], index: int) -> CycleMetrics:
    samples = sum(item.samples for item in cycles)
    duration = max(item.duration_s for item in cycles)
    steady_samples = sum(item.steady_samples for item in cycles)
    steady_elapsed = max(item.steady_elapsed_s for item in cycles)
    return CycleMetrics(
        cycle_index=index,
        startup_s=max(item.startup_s for item in cycles),
        duration_s=duration,
        batches=sum(item.batches for item in cycles),
        samples=samples,
        throughput=samples / duration if duration > 0 else 0.0,
        steady_elapsed_s=steady_elapsed,
        steady_samples=steady_samples,
        steady_throughput=(steady_samples / steady_elapsed if steady_elapsed > 0 else 0.0),
        latencies_s=tuple(item.duration_s for item in cycles),
        worker_pids=tuple(pid for item in cycles for pid in item.worker_pids),
        rss_bytes=_max_optional([item.rss_bytes for item in cycles]),
        data_wait_s=_max_optional([item.data_wait_s for item in cycles]),
        transfer_s=_max_optional([item.transfer_s for item in cycles]),
        transfer_bytes=sum(item.transfer_bytes or 0 for item in cycles)
        if any(item.transfer_bytes is not None for item in cycles)
        else None,
        transfer_active=any(item.transfer_active for item in cycles),
        step_latencies_s=tuple(value for item in cycles for value in item.step_latencies_s),
        first_batch_samples=sum(item.first_batch_samples for item in cycles),
        iterator_init_s=max(item.iterator_init_s for item in cycles),
        first_batch_s=max(item.first_batch_s for item in cycles),
        shutdown_s=max(item.shutdown_s for item in cycles),
        cycle_wall_s=max(item.cycle_wall_s for item in cycles),
        full_epoch=all(item.full_epoch for item in cycles),
        timing_profile=cycles[0].timing_profile,
        cuda_execution_s=_max_optional([item.cuda_execution_s for item in cycles]),
        transfer_device_s=_max_optional([item.transfer_device_s for item in cycles]),
        step_device_latencies_s=tuple(
            value for item in cycles for value in item.step_device_latencies_s
        ),
    )


def _merge_memories(
    memories: list[MemorySnapshot],
    context: DistributedContext | None,
) -> MemorySnapshot | None:
    present = [item for item in memories if item is not None]
    if not present:
        return None
    return MemorySnapshot(
        baseline_available_bytes=min(
            (
                item.baseline_available_bytes
                for item in present
                if item.baseline_available_bytes is not None
            ),
            default=None,
        ),
        peak_process_rss_bytes=_max_optional([item.peak_process_rss_bytes for item in present]),
        peak_system_used_bytes=_max_optional([item.peak_system_used_bytes for item in present]),
        limit_bytes=_min_optional([item.limit_bytes for item in present]),
        limit_exceeded=any(item.limit_exceeded for item in present),
    )


def _empty_memory() -> MemorySnapshot:
    return MemorySnapshot(
        baseline_available_bytes=None,
        peak_process_rss_bytes=None,
        peak_system_used_bytes=None,
        limit_bytes=None,
        limit_exceeded=False,
    )


def _max_optional(values: list[Any]) -> Any:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _min_optional(values: list[Any]) -> Any:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _check_worker_pids_persisted(
    config: LoaderConfig,
    pids_by_cycle: tuple[tuple[int, ...], ...],
) -> bool | None:
    if not config.persistent_workers or config.num_workers <= 0 or len(pids_by_cycle) < 2:
        return None
    non_empty = [set(pids) for pids in pids_by_cycle if pids]
    if len(non_empty) < 2:
        return None
    first = non_empty[0]
    return all(current == first for current in non_empty[1:])


def _compute_global_timing(
    ordered: list[LocalTrialResult],
    passes: list[PassMetrics],
    *,
    config: LoaderConfig,
    epochs: int,
    global_elapsed_s: float,
) -> dict[str, Any]:
    rank_durations = [
        float(item.total_elapsed_s if item.total_elapsed_s is not None else item.steady_elapsed_s)
        for item in passes
    ]
    fastest = min(rank_durations) if rank_durations else 0.0
    slowest = max(rank_durations) if rank_durations else 0.0
    mean_rank = sum(rank_durations) / len(rank_durations) if rank_durations else 0.0
    variance = (
        sum((d - mean_rank) ** 2 for d in rank_durations) / len(rank_durations)
        if rank_durations
        else 0.0
    )
    imbalance_ratio = (slowest / fastest) if fastest > 0.0 else None
    coordination_overhead = max(0.0, global_elapsed_s - slowest)
    per_rank_throughput = [
        {
            "rank": local.rank,
            "local_elapsed_s": dur,
            "samples": local.actual_samples,
            "throughput_samples_s": (local.actual_samples / dur if dur > 0.0 else 0.0),
            "data_wait_s": p.data_wait_s,
            "startup_s": p.startup_s,
            "worker_shutdown_s": p.worker_shutdown_s,
            "worker_pids_persisted": local.worker_pids_persisted,
        }
        for local, p, dur in zip(ordered, passes, rank_durations, strict=True)
    ]
    persisted_flags = [local.worker_pids_persisted for local in ordered]
    persistent_verified: bool | None = None
    if config.persistent_workers and config.num_workers > 0 and epochs >= 2:
        if all(flag is True for flag in persisted_flags):
            persistent_verified = True
        elif any(flag is False for flag in persisted_flags):
            persistent_verified = False
    return {
        "global_elapsed_s": global_elapsed_s,
        "fastest_rank_s": fastest,
        "slowest_rank_s": slowest,
        "mean_rank_s": mean_rank,
        "rank_duration_variance_s2": variance,
        "rank_imbalance_ratio": imbalance_ratio,
        "coordination_overhead_s": coordination_overhead,
        "exposed_data_wait_s": _max_optional([p.data_wait_s for p in passes]),
        "persistent_workers_verified": persistent_verified,
        "per_rank": per_rank_throughput,
    }


def _compute_resource_summary(
    ordered: list[LocalTrialResult],
    *,
    config: LoaderConfig,
    context: DistributedContext,
    merged_memory: MemorySnapshot | None,
) -> dict[str, Any]:
    total_workers = int(config.num_workers) * int(context.world_size)
    rss_by_rank = {str(local.rank): local.memory.peak_process_rss_bytes for local in ordered}
    rss_values = [v for v in rss_by_rank.values() if v is not None]
    pss_by_rank = {str(local.rank): local.process_pss_bytes for local in ordered}
    pss_values = [v for v in pss_by_rank.values() if v is not None]
    gpu_by_rank: dict[str, dict[str, Any]] = {}
    for local in ordered:
        if local.gpu_memory is not None:
            entry = dict(local.gpu_memory)
            entry["device_identity"] = local.device_identity
            gpu_by_rank[str(local.rank)] = entry
    gpu_summary: dict[str, Any] | None = None
    if gpu_by_rank:
        peak_allocs = [
            int(v["peak_allocated_bytes"])
            for v in gpu_by_rank.values()
            if v.get("peak_allocated_bytes") is not None
        ]
        peak_res = [
            int(v["peak_reserved_bytes"])
            for v in gpu_by_rank.values()
            if v.get("peak_reserved_bytes") is not None
        ]
        gpu_summary = {
            "per_rank": gpu_by_rank,
            "max_peak_allocated_bytes": max(peak_allocs) if peak_allocs else None,
            "aggregate_peak_allocated_bytes": sum(peak_allocs) if peak_allocs else None,
            "max_peak_reserved_bytes": max(peak_res) if peak_res else None,
            "aggregate_peak_reserved_bytes": sum(peak_res) if peak_res else None,
            "limitation": (
                "PyTorch CUDA allocator metrics reflect tensor memory managed by the "
                "caching allocator per device; max across ranks is reported so an average "
                "cannot mask a rank near OOM."
            ),
        }
    worker_pids_by_rank = {
        str(local.rank): [list(pids) for pids in local.worker_pids_by_cycle] for local in ordered
    }
    return {
        "workers_per_rank": int(config.num_workers),
        "world_size": int(context.world_size),
        "total_dataloader_workers": total_workers,
        "cpu_memory": {
            "per_rank_peak_rss_bytes": rss_by_rank,
            "max_rank_peak_rss_bytes": max(rss_values) if rss_values else None,
            "aggregate_rank_rss_upper_bound_bytes": (
                sum(rss_values) if len(rss_values) == len(ordered) else None
            ),
            "per_rank_pss_bytes": pss_by_rank if pss_values else None,
            "aggregate_rank_pss_bytes": (
                sum(pss_values) if len(pss_values) == len(ordered) else None
            ),
            "pss_method": "/proc/self/smaps_rollup" if pss_values else None,
            "peak_host_system_used_bytes": (
                merged_memory.peak_system_used_bytes if merged_memory is not None else None
            ),
            "baseline_available_bytes": (
                merged_memory.baseline_available_bytes if merged_memory is not None else None
            ),
            "limit_bytes": merged_memory.limit_bytes if merged_memory is not None else None,
            "limit_exceeded": (
                merged_memory.limit_exceeded if merged_memory is not None else False
            ),
            "rss_caveat": (
                "Summing per-rank RSS is an upper bound because copy-on-write and shared "
                "pages may be counted multiple times across processes."
            ),
        },
        "gpu_memory": gpu_summary,
        "worker_pids_by_rank": worker_pids_by_rank,
    }
