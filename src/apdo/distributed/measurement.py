from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from apdo.benchmark import (
    BatchPlan,
    ConfigMeasurement,
    RoundMeasurement,
    _execute_trial,
)
from apdo.config import LoaderConfig
from apdo.metrics import CycleMetrics, PassMetrics, summarize_passes
from apdo.resources import MemorySnapshot

from .context import DistributedContext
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "ok": self.ok,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "pass": self.pass_metrics.to_dict() if self.pass_metrics is not None else None,
            "memory": self.memory.to_dict(),
            "cold_start_s": self.cold_start_s,
            "gpu_peak_bytes": self.gpu_peak_bytes,
            "gpu_transfer_active": self.gpu_transfer_active,
            "duration_s": self.duration_s,
            "sample_accounting": dict(self.sample_accounting),
        }


@dataclass(frozen=True, slots=True)
class GlobalTrial:
    measurement: ConfigMeasurement
    rank_diagnostics: tuple[dict[str, Any], ...]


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
) -> LocalTrialResult:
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
        fingerprint_fn=None,
        collect_comparability=False,
    )
    error_type, error_message = execution.error or (None, None)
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
) -> GlobalTrial:
    ordered = sorted(results, key=lambda item: item.rank)
    diagnostics = tuple(item.to_dict() for item in ordered)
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
        )

    passes = [item.pass_metrics for item in ordered]
    assert all(item is not None for item in passes)
    global_pass = _global_pass(
        passes, epochs=epochs, training=training, timing_profile=timing_profile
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


def _failed_trial(
    config: LoaderConfig,
    phase: str,
    error_type: str,
    error_message: str,
    epochs: int,
    training: bool,
    budget_limited: bool,
    diagnostics: tuple[dict[str, Any], ...],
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
    )


def _global_pass(
    passes: list[PassMetrics],
    *,
    epochs: int,
    training: bool,
    timing_profile: str,
) -> PassMetrics:
    global_samples = sum(item.total_samples for item in passes)
    global_elapsed = max(
        (item.total_elapsed_s or item.steady_elapsed_s for item in passes), default=0.0
    )
    global_steady_samples = sum(item.steady_samples for item in passes)
    global_steady_elapsed = max((item.steady_elapsed_s for item in passes), default=0.0)
    throughput = global_samples / global_elapsed if global_elapsed > 0 else 0.0
    sustained = global_steady_samples / global_steady_elapsed if global_steady_elapsed > 0 else 0.0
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


def _max_optional(values: list[Any]) -> Any:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def _min_optional(values: list[Any]) -> Any:
    present = [value for value in values if value is not None]
    return min(present) if present else None
