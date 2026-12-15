from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from apdo.benchmark import (
    BatchPlan,
    _describe_exception,
    _move_to_device,
    _shutdown_iterator,
    _shutdown_loader,
    _tensor_bytes,
    _worker_pids,
    plan_from_template,
)
from apdo.config import BENCHMARK_MODES, MAX_BENCHMARK_EPOCHS, TIMING_PROFILES, LoaderConfig
from apdo.diagnostics import classify_failure
from apdo.errors import BenchmarkError, ConfigurationError, DatasetError
from apdo.isolation import isolated_rng
from apdo.lifecycle import assess_representativeness, project_pass_lifecycle
from apdo.loader import (
    LoaderFactory,
    LoaderSource,
    LoaderTemplate,
    initial_loader_config,
)
from apdo.metrics import CycleMetrics, PassMetrics
from apdo.profiler.diagnostics import analyze_bottlenecks, generate_recommendations
from apdo.profiler.instrumentation import (
    InstrumentingCollate,
    InstrumentingDataset,
    StageAccumulator,
    clear_stage_timings,
    drain_stage_timings,
    unwrap_telemetry,
)
from apdo.profiler.report import (
    EpochProfile,
    LifecycleBreakdown,
    LifecycleSpan,
    PipelineTimeline,
    ProfileMetrics,
    ProfileResult,
    TimelineEvent,
)
from apdo.profiler.resources import ProfilerResourceMonitor
from apdo.profiler.stats import DEFAULT_MAX_LATENCY_SAMPLES, BoundedLatencyCollector
from apdo.resources import collect_environment
from apdo.training import TrainingStep, TrainingStepFactory, create_training_step

_clock = time.perf_counter

PROFILE_MODES = BENCHMARK_MODES
DEFAULT_MAX_TIMELINE_BATCHES = 2000


def profile(
    dataset: Dataset | DataLoader | None = None,
    batch_size: int | None = None,
    device: str | torch.device = "auto",
    *,
    dataloader: DataLoader | None = None,
    dataloader_factory: LoaderFactory | None = None,
    mode: str = "loader",
    epochs: int = 1,
    training_step_factory: TrainingStepFactory | None = None,
    max_batches: int | None = 100,
    timing_profile: str = "standard",
    sync_per_batch: bool = False,
    instrument_stages: bool = False,
    max_timeline_batches: int = DEFAULT_MAX_TIMELINE_BATCHES,
    max_latency_samples: int = DEFAULT_MAX_LATENCY_SAMPLES,
    max_ram_gb: float | None = None,
    seed: int = 42,
    sample_count_fn: Callable[[Any], int] | None = None,
    planned_epochs: int | None = None,
    torch_profiler: bool = False,
    expected_batches_override: int | None = None,
    config_override: LoaderConfig | None = None,
    integration: dict[str, Any] | None = None,
) -> ProfileResult:
    started_at = datetime.now(timezone.utc)
    profile_wall_start = _clock()

    if mode not in PROFILE_MODES:
        raise ConfigurationError(f"mode must be one of {PROFILE_MODES}")
    if mode == "training" and training_step_factory is None:
        raise ConfigurationError(
            "training mode requires training_step_factory; APDO never runs "
            "model training implicitly"
        )
    if (
        isinstance(epochs, bool)
        or not isinstance(epochs, int)
        or epochs < 1
        or epochs > MAX_BENCHMARK_EPOCHS
    ):
        raise ConfigurationError(f"epochs must be an integer between 1 and {MAX_BENCHMARK_EPOCHS}")
    if timing_profile not in TIMING_PROFILES:
        raise ConfigurationError(f"timing_profile must be one of {TIMING_PROFILES}")
    if not isinstance(sync_per_batch, bool):
        raise ConfigurationError("sync_per_batch must be a boolean")
    if not isinstance(instrument_stages, bool):
        raise ConfigurationError("instrument_stages must be a boolean")
    if not isinstance(torch_profiler, bool):
        raise ConfigurationError("torch_profiler must be a boolean")
    if (
        isinstance(max_timeline_batches, bool)
        or not isinstance(max_timeline_batches, int)
        or max_timeline_batches < 1
    ):
        raise ConfigurationError("max_timeline_batches must be a positive integer")
    if (
        isinstance(max_latency_samples, bool)
        or not isinstance(max_latency_samples, int)
        or max_latency_samples < 1
    ):
        raise ConfigurationError("max_latency_samples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ConfigurationError("seed must be a non-negative integer")
    if max_batches is not None and (
        isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 2
    ):
        raise ConfigurationError("max_batches must be at least 2 or None")
    if planned_epochs is not None and (
        isinstance(planned_epochs, bool)
        or not isinstance(planned_epochs, int)
        or planned_epochs < 1
    ):
        raise ConfigurationError("planned_epochs must be a positive integer or None")
    if expected_batches_override is not None and (
        isinstance(expected_batches_override, bool)
        or not isinstance(expected_batches_override, int)
        or expected_batches_override < 0
    ):
        raise ConfigurationError("expected_batches_override must be a non-negative integer or None")

    max_ram_bytes: int | None = None
    if max_ram_gb is not None:
        if (
            isinstance(max_ram_gb, bool)
            or not isinstance(max_ram_gb, (int, float))
            or not math.isfinite(max_ram_gb)
            or max_ram_gb <= 0.0
        ):
            raise ConfigurationError("max_ram_gb must be a positive finite number or None")
        max_ram_bytes = int(max_ram_gb * 1_000_000_000)

    resolved_device = _resolve_device(device)
    source, active_config, input_warnings = _resolve_profile_source(
        dataset=dataset,
        batch_size=batch_size,
        dataloader=dataloader,
        dataloader_factory=dataloader_factory,
        sample_count_fn=sample_count_fn,
        config_override=config_override,
    )

    warnings: list[str] = list(input_warnings)
    if sync_per_batch and resolved_device.type == "cuda":
        warnings.append(
            "sync_per_batch=True inserts torch.cuda.synchronize() on every batch; this destroys "
            "CPU/GPU overlap and adds synchronization overhead."
        )
    if sync_per_batch and resolved_device.type != "cuda":
        warnings.append("sync_per_batch=True has no effect on CPU devices.")

    if instrument_stages and source.factory is not None:
        warnings.append(
            "instrument_stages=True cannot automatically wrap an opaque dataloader_factory; "
            "wrap dataset/transforms/collate explicitly inside the factory with "
            "apdo.instrument_dataset(), apdo.instrument_transform(), and apdo.instrument_collate()."
        )

    effective_source = _maybe_wrap_source_for_stages(source, instrument_stages=instrument_stages)
    plan = _build_plan(
        effective_source,
        max_batches=max_batches,
        expected_batches_override=expected_batches_override,
    )
    environment = collect_environment()

    monitor = ProfilerResourceMonitor(
        device=resolved_device,
        config=active_config,
        limit_bytes=max_ram_bytes,
    )
    stage_acc = StageAccumulator(max_samples=min(max_latency_samples, 20_000), seed=seed)
    all_batch_collector = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed)
    all_fetch_collector = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed + 1)
    all_transfer_collector = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed + 2)
    all_step_collector = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed + 3)
    all_step_dev_collector = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed + 4)

    lifecycle_spans: list[LifecycleSpan] = []
    timeline_events: list[TimelineEvent] = []
    total_batches_observed = 0
    timeline_truncated = False

    loader: DataLoader | None = None
    construction_s: float | None = None
    training_setup_s: float | None = None
    loader_cleanup_s: float | None = None
    epoch_profiles: list[EpochProfile] = []
    pass_cycles: list[CycleMetrics] = []
    first_epoch_pids: tuple[int, ...] = ()
    torch_prof_summary: dict[str, Any] | None = None

    trial_start = _clock()
    clear_stage_timings()

    try:
        with isolated_rng(seed, resolved_device):
            monitor.start()

            c_start = _clock()
            loader = effective_source.build(active_config, isolate=True)
            construction_s = max(0.0, _clock() - c_start)
            lifecycle_spans.append(
                LifecycleSpan(
                    name="loader_construction",
                    epoch_index=None,
                    start_offset_s=c_start - trial_start,
                    duration_s=construction_s,
                    category="lifecycle",
                )
            )
            monitor.raise_if_exceeded()

            training_step: TrainingStep | None = None
            if training_step_factory is not None:
                ts_start = _clock()
                training_step = create_training_step(training_step_factory)
                training_setup_s = max(0.0, _clock() - ts_start)
                lifecycle_spans.append(
                    LifecycleSpan(
                        name="training_setup",
                        epoch_index=None,
                        start_offset_s=ts_start - trial_start,
                        duration_s=training_setup_s,
                        category="lifecycle",
                    )
                )
                monitor.raise_if_exceeded()

            prof_ctx: Any = contextlib.nullcontext()
            torch_prof_obj: Any = None
            if torch_profiler:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if resolved_device.type == "cuda":
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                torch_prof_obj = torch.profiler.profile(
                    activities=activities,
                    record_shapes=False,
                    with_stack=False,
                )
                prof_ctx = torch_prof_obj

            with prof_ctx:
                for epoch_index in range(epochs):
                    ep_res, cycle_metrics, ep_spans, ep_events, ep_observed, ep_trunc = (
                        _profile_epoch(
                            source=effective_source,
                            loader=loader,
                            plan=plan,
                            device=resolved_device,
                            epoch_index=epoch_index,
                            training_step=training_step,
                            timing_profile=timing_profile,
                            sync_per_batch=sync_per_batch,
                            trial_start=trial_start,
                            first_epoch_pids=first_epoch_pids,
                            monitor=monitor,
                            stage_acc=stage_acc,
                            all_batch_collector=all_batch_collector,
                            all_fetch_collector=all_fetch_collector,
                            all_transfer_collector=all_transfer_collector,
                            all_step_collector=all_step_collector,
                            all_step_dev_collector=all_step_dev_collector,
                            max_latency_samples=max_latency_samples,
                            remaining_timeline_budget=max(
                                0, max_timeline_batches - len(timeline_events)
                            ),
                            seed=seed + epoch_index * 17,
                        )
                    )
                    if epoch_index == 0:
                        first_epoch_pids = ep_res.worker_pids
                    epoch_profiles.append(ep_res)
                    pass_cycles.append(cycle_metrics)
                    lifecycle_spans.extend(ep_spans)
                    timeline_events.extend(ep_events)
                    total_batches_observed += ep_observed
                    timeline_truncated = timeline_truncated or ep_trunc
                    monitor.raise_if_exceeded()

            if torch_prof_obj is not None:
                torch_prof_summary = _extract_torch_profiler_summary(torch_prof_obj)
    except KeyboardInterrupt:
        raise
    except (ConfigurationError, DatasetError, BenchmarkError):
        raise
    except Exception as exc:
        diag = classify_failure(
            type(exc).__name__,
            _describe_exception(exc),
            num_workers=active_config.num_workers,
        )
        hint_suffix = f" Hint: {diag.hint}" if diag.hint else ""
        raise BenchmarkError(
            f"Profiling failed ({diag.category}): {type(exc).__name__}: "
            f"{_describe_exception(exc)}.{hint_suffix}"
        ) from exc
    finally:
        clear_stage_timings()
        if loader is not None:
            cl_start = _clock()
            cleanup_err = _shutdown_loader(loader)
            loader_cleanup_s = max(0.0, _clock() - cl_start)
            lifecycle_spans.append(
                LifecycleSpan(
                    name="loader_cleanup",
                    epoch_index=None,
                    start_offset_s=cl_start - trial_start,
                    duration_s=loader_cleanup_s,
                    category="lifecycle",
                )
            )
            if cleanup_err is not None:
                warnings.append(f"Worker cleanup issue: {cleanup_err[0]}: {cleanup_err[1]}")
        monitor.clear_active_workers()
        resource_usage = monitor.stop()
        trial_end = _clock()

    trial_elapsed_s = max(1e-9, trial_end - trial_start)
    total_samples = sum(ep.samples for ep in epoch_profiles)
    total_batches = sum(ep.batches for ep in epoch_profiles)
    training_mode = mode == "training"

    settled_epochs = epoch_profiles[:1] if epochs == 1 else epoch_profiles[1:]
    steady_samples = sum(ep.steady_samples for ep in settled_epochs)
    steady_elapsed = sum(ep.steady_elapsed_s for ep in settled_epochs)
    sustained_tp = (
        steady_samples / steady_elapsed if steady_elapsed > 0.0 and steady_samples > 0 else None
    )
    amortized_tp = total_samples / trial_elapsed_s if total_samples > 0 else None

    batch_stats = all_batch_collector.summarize(
        samples_processed=steady_samples if not training_mode else total_samples,
        elapsed_s=steady_elapsed,
    )
    fetch_stats = all_fetch_collector.summarize(samples_processed=total_samples)
    transfer_stats = (
        all_transfer_collector.summarize(samples_processed=total_samples)
        if all_transfer_collector.count > 0
        else None
    )
    step_stats = (
        all_step_collector.summarize(samples_processed=total_samples)
        if all_step_collector.count > 0
        else None
    )
    step_dev_stats = (
        all_step_dev_collector.summarize(samples_processed=total_samples)
        if all_step_dev_collector.count > 0
        else None
    )

    # Mark slow timeline events against global slow threshold
    slow_thresh = batch_stats.slow_batch_threshold_s
    if slow_thresh is not None:
        timeline_events = [replace(ev, slow=ev.total_s > slow_thresh) for ev in timeline_events]

    # Lifecycle breakdown (strictly non-overlapping phases)
    first_ep = epoch_profiles[0]
    sub_eps = epoch_profiles[1:]
    sub_wall_mean = sum(ep.cycle_wall_s for ep in sub_eps) / len(sub_eps) if sub_eps else None
    sub_trans_mean = (
        sum(ep.iterator_init_s + ep.first_batch_s for ep in sub_eps) / len(sub_eps)
        if sub_eps
        else None
    )
    first_vs_sub = first_ep.cycle_wall_s - sub_wall_mean if sub_wall_mean is not None else None
    total_iter_init = sum(ep.iterator_init_s for ep in epoch_profiles)
    total_first_batch = sum(ep.first_batch_s for ep in epoch_profiles)
    total_shutdown = sum(ep.shutdown_s for ep in epoch_profiles)
    total_steady = sum(ep.steady_elapsed_s for ep in epoch_profiles)
    lifecycle_overhead_s = (
        (construction_s or 0.0)
        + total_iter_init
        + total_first_batch
        + total_shutdown
        + (loader_cleanup_s or 0.0)
    )
    startup_fraction = (
        min(1.0, lifecycle_overhead_s / trial_elapsed_s) if trial_elapsed_s > 0.0 else None
    )

    persisted_flags = [
        ep.worker_pids_persisted for ep in sub_eps if ep.worker_pids_persisted is not None
    ]
    worker_pids_persisted = all(persisted_flags) if persisted_flags else None

    lifecycle_breakdown = LifecycleBreakdown(
        construction_s=construction_s,
        training_setup_s=training_setup_s,
        first_epoch_iterator_init_s=first_ep.iterator_init_s,
        first_epoch_first_batch_s=first_ep.first_batch_s,
        first_epoch_startup_s=first_ep.startup_s,
        first_epoch_wall_s=first_ep.cycle_wall_s,
        subsequent_epoch_mean_wall_s=sub_wall_mean,
        subsequent_epoch_transition_mean_s=sub_trans_mean,
        first_vs_subsequent_delta_s=first_vs_sub,
        total_iterator_init_s=total_iter_init,
        total_first_batch_s=total_first_batch,
        total_steady_elapsed_s=total_steady,
        total_worker_shutdown_s=total_shutdown,
        loader_cleanup_s=loader_cleanup_s,
        total_trial_wall_s=trial_elapsed_s,
        startup_and_teardown_fraction=startup_fraction,
        worker_pids_persisted=worker_pids_persisted,
        persistent_workers_configured=active_config.persistent_workers,
    )

    # Reuse v1.1.1 lifecycle projection & representativeness cleanly
    expected_batches_known = plan.expected_batches if plan.expected_batches > 0 else None
    all_full_epoch = plan.full_epoch and all(ep.full_epoch for ep in epoch_profiles)
    coverage_ratio = (
        min(1.0, first_ep.batches / expected_batches_known)
        if expected_batches_known is not None and expected_batches_known > 0
        else None
    )

    pass_metrics_obj = PassMetrics(
        startup_s=first_ep.startup_s,
        steady_elapsed_s=steady_elapsed,
        batches=total_batches,
        steady_samples=steady_samples,
        throughput=sustained_tp or 0.0,
        latencies_s=all_batch_collector.stored_samples,
        gpu_transfer_active=any(
            ep.transfer_s is not None and ep.transfer_s > 0 for ep in epoch_profiles
        ),
        construction_s=construction_s,
        training_setup_s=training_setup_s,
        total_elapsed_s=trial_elapsed_s,
        sustained_throughput=sustained_tp,
        cycles=tuple(pass_cycles),
        expected_batches=expected_batches_known,
        full_epoch=all_full_epoch,
        training=training_mode,
        data_wait_s=sum(ep.data_wait_s for ep in epoch_profiles) if training_mode else None,
        transfer_s=(
            sum(ep.transfer_s for ep in epoch_profiles if ep.transfer_s is not None)
            if any(ep.transfer_s is not None for ep in epoch_profiles)
            else None
        ),
        transfer_bytes=(
            sum(ep.transfer_bytes for ep in epoch_profiles if ep.transfer_bytes is not None)
            if any(ep.transfer_bytes is not None for ep in epoch_profiles)
            else None
        ),
        worker_startup_overhead_s=0.0
        if active_config.persistent_workers
        else sum(ep.iterator_init_s + ep.first_batch_s for ep in sub_eps),
        average_epoch_transition_s=sub_trans_mean or 0.0,
        amortized_throughput=amortized_tp,
        total_samples=total_samples,
        iterator_init_s=total_iter_init,
        first_batch_s=total_first_batch,
        worker_shutdown_s=total_shutdown,
        loader_cleanup_s=loader_cleanup_s,
        cuda_execution_s=(
            sum(ep.cuda_execution_s for ep in epoch_profiles if ep.cuda_execution_s is not None)
            if any(ep.cuda_execution_s is not None for ep in epoch_profiles)
            else None
        ),
        transfer_device_s=(
            sum(ep.transfer_device_s for ep in epoch_profiles if ep.transfer_device_s is not None)
            if any(ep.transfer_device_s is not None for ep in epoch_profiles)
            else None
        ),
        step_device_latencies_s=all_step_dev_collector.stored_samples,
        timing_profile=timing_profile,
    )
    lifecycle_projection = project_pass_lifecycle(
        pass_metrics_obj,
        active_config,
        expected_batches=expected_batches_known,
        planned_epochs=planned_epochs,
        peak_rss_bytes=resource_usage.parent_peak_rss_bytes,
    )
    representativeness = assess_representativeness(
        None,
        None,
        expected_batches=expected_batches_known,
        full_epoch=all_full_epoch,
        planned_epochs=planned_epochs,
        baseline_projection=lifecycle_projection,
        candidate_projection=None,
    )
    if expected_batches_known is None:
        warnings.append(
            "Full-epoch length is unknown; capped-window measurements are not "
            "projected to a full epoch."
        )

    # Aggregate wait / transfer / step fractions
    data_wait_total = sum(ep.data_wait_s for ep in epoch_profiles)
    step_wall_total = (
        sum(ep.step_wall_s for ep in epoch_profiles if ep.step_wall_s is not None)
        if training_mode
        else None
    )
    transfer_total = pass_metrics_obj.transfer_s
    transfer_dev_total = pass_metrics_obj.transfer_device_s
    transfer_active = pass_metrics_obj.gpu_transfer_active

    total_active_duration = sum(ep.steady_elapsed_s for ep in epoch_profiles)
    data_wait_fraction = (
        min(1.0, data_wait_total / total_active_duration)
        if training_mode and total_active_duration > 0.0
        else None
    )
    effective_transfer_s = (
        transfer_dev_total
        if (timing_profile == "detailed" and transfer_dev_total is not None)
        else transfer_total
    )
    transfer_fraction = (
        min(1.0, effective_transfer_s / total_active_duration)
        if transfer_active and effective_transfer_s is not None and total_active_duration > 0.0
        else None
    )

    stages_breakdown = stage_acc.summarize()
    bottlenecks = analyze_bottlenecks(
        mode=mode,
        config=active_config,
        device_type=resolved_device.type,
        batch_stats=batch_stats,
        fetch_stats=fetch_stats,
        startup_fraction=startup_fraction,
        data_wait_fraction=data_wait_fraction,
        transfer_fraction=transfer_fraction,
        transfer_active=transfer_active,
        measured_epochs=epochs,
        full_epoch=all_full_epoch,
        coverage_ratio=coverage_ratio,
        stages=stages_breakdown,
        resources=resource_usage,
        worker_pids_persisted=worker_pids_persisted,
        cuda_sync_per_batch=sync_per_batch,
    )
    recommendations = generate_recommendations(
        bottlenecks=bottlenecks,
        config=active_config,
        mode=mode,
        device_type=resolved_device.type,
        measured_epochs=epochs,
        full_epoch=all_full_epoch,
        resources=resource_usage,
        stages=stages_breakdown,
    )

    timeline = PipelineTimeline(
        clock_domain="time.perf_counter_relative_s",
        clock_units="seconds",
        total_batches_observed=total_batches_observed,
        stored_batches=len(timeline_events),
        truncated=timeline_truncated,
        max_timeline_batches=max_timeline_batches,
        lifecycle_spans=tuple(lifecycle_spans),
        batch_events=tuple(timeline_events),
        note=(
            f"Timeline stored {len(timeline_events)} of {total_batches_observed} observed "
            f"batch(es) (truncated={timeline_truncated}). Host timestamps use "
            "time.perf_counter() relative to trial start; CUDA device event durations are "
            "recorded separately and never merged onto host clocks."
        ),
    )

    profiling_duration_s = max(0.0, _clock() - profile_wall_start)

    metrics = ProfileMetrics(
        total_batches=total_batches,
        total_samples=total_samples,
        steady_samples=steady_samples,
        measured_epochs=epochs,
        expected_batches=expected_batches_known,
        full_epoch=all_full_epoch,
        coverage_ratio=coverage_ratio,
        sustained_throughput_samples_per_s=sustained_tp,
        amortized_throughput_samples_per_s=amortized_tp,
        batch_latency=batch_stats,
        fetch_latency=fetch_stats,
        transfer_latency=transfer_stats,
        step_latency=step_stats,
        step_device_latency=step_dev_stats,
        data_wait_s=data_wait_total if training_mode else None,
        data_wait_fraction=data_wait_fraction,
        transfer_s=transfer_total,
        transfer_fraction=transfer_fraction,
        transfer_device_s=transfer_dev_total,
        transfer_bytes=pass_metrics_obj.transfer_bytes,
        transfer_active=transfer_active,
        cuda_execution_s=pass_metrics_obj.cuda_execution_s,
        step_wall_s=step_wall_total,
        trial_elapsed_s=trial_elapsed_s,
        profiling_duration_s=profiling_duration_s,
        epochs=tuple(epoch_profiles),
        lifecycle=lifecycle_breakdown,
        lifecycle_projection=lifecycle_projection,
        representativeness=representativeness,
        torch_profiler_summary=torch_prof_summary,
    )

    limitations = list(bottlenecks.limitations)
    limitations.append(
        "Profiling iterates the dataset and can advance mutable dataset/sampler state or OS "
        "caches; it is a single-configuration observation, not an independent statistical "
        "comparison."
    )
    if resolved_device.type == "cuda":
        limitations.append(
            "CUDA event timings cover the active PyTorch CUDA stream only and do not capture "
            "unrelated background streams or full-device hardware counters."
        )

    return ProfileResult(
        config=active_config,
        mode=mode,
        scope="end_to_end_training" if training_mode else "loader",
        device=str(resolved_device),
        timing_profile=timing_profile,
        batch_size=source.batch_size,
        dataset_size=source.dataset_size,
        metrics=metrics,
        bottlenecks=bottlenecks,
        recommendations=recommendations,
        resource_usage=resource_usage,
        timeline=timeline,
        stages=stages_breakdown,
        environment=environment,
        warnings=tuple(dict.fromkeys(warnings)),
        limitations=tuple(dict.fromkeys(limitations)),
        started_at=started_at,
        duration_s=profiling_duration_s,
        integration=integration,
    )


def _profile_epoch(
    *,
    source: LoaderSource,
    loader: DataLoader,
    plan: BatchPlan,
    device: torch.device,
    epoch_index: int,
    training_step: TrainingStep | None,
    timing_profile: str,
    sync_per_batch: bool,
    trial_start: float,
    first_epoch_pids: tuple[int, ...],
    monitor: ProfilerResourceMonitor,
    stage_acc: StageAccumulator,
    all_batch_collector: BoundedLatencyCollector,
    all_fetch_collector: BoundedLatencyCollector,
    all_transfer_collector: BoundedLatencyCollector,
    all_step_collector: BoundedLatencyCollector,
    all_step_dev_collector: BoundedLatencyCollector,
    max_latency_samples: int,
    remaining_timeline_budget: int,
    seed: int,
) -> tuple[EpochProfile, CycleMetrics, list[LifecycleSpan], list[TimelineEvent], int, bool]:
    transfer = device.type == "cuda"
    detailed = timing_profile == "detailed"
    training = training_step is not None
    if transfer:
        torch.cuda.synchronize(device)

    ep_spans: list[LifecycleSpan] = []
    ep_events: list[TimelineEvent] = []
    ep_batch_col = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed)
    ep_fetch_col = BoundedLatencyCollector(max_samples=max_latency_samples, seed=seed + 1)

    cycle_wall_start = _clock()
    iter_init_start = _clock()
    iterator = iter(loader)
    iterator_init_s = max(0.0, _clock() - iter_init_start)
    ep_spans.append(
        LifecycleSpan(
            name=f"epoch_{epoch_index}_iterator_init",
            epoch_index=epoch_index,
            start_offset_s=iter_init_start - trial_start,
            duration_s=iterator_init_s,
            category="lifecycle",
        )
    )

    first_batch_start = _clock()
    try:
        raw_first = next(iterator)
    except StopIteration as exc:
        _shutdown_iterator(iterator)
        raise DatasetError("the DataLoader produced no batches") from exc
    first_batch_s = max(0.0, _clock() - first_batch_start)
    ep_spans.append(
        LifecycleSpan(
            name=f"epoch_{epoch_index}_first_batch",
            epoch_index=epoch_index,
            start_offset_s=first_batch_start - trial_start,
            duration_s=first_batch_s,
            category="lifecycle",
        )
    )
    startup_s = iterator_init_s + first_batch_s
    worker_pids = _worker_pids(iterator)
    pids_persisted: bool | None = None
    restarted = False
    if epoch_index > 0 and loader.num_workers > 0 and first_epoch_pids and worker_pids:
        pids_persisted = worker_pids == first_epoch_pids
        if loader.persistent_workers and not pids_persisted:
            restarted = True
    if worker_pids:
        monitor.register_workers(worker_pids, restarted=restarted)

    first_batch, first_tel = _extract_batch_telemetry(raw_first, stage_acc)
    first_samples = source.count_samples(first_batch)

    cycle_start = _clock()
    cuda_stream = torch.cuda.current_stream(device) if transfer else None
    cycle_events: tuple[Any, Any] | None = None
    if transfer:
        cycle_events = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        cycle_events[0].record(cuda_stream)

    transfer_events: list[tuple[int, Any, Any]] = []
    step_events: list[tuple[int, Any, Any]] = []

    def start_pair() -> tuple[Any, Any] | None:
        if not (transfer and detailed):
            return None
        pair = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        pair[0].record(cuda_stream)
        return pair

    def end_pair(
        pair: tuple[Any, Any] | None,
        ev_idx: int,
        sink: list[tuple[int, Any, Any]],
    ) -> None:
        if pair is not None:
            pair[1].record(cuda_stream)
            sink.append((ev_idx, pair[0], pair[1]))

    data_wait_s = 0.0
    transfer_s = 0.0
    transfer_bytes = 0
    transfer_active = False
    step_wall_s = 0.0
    step_latencies: list[float] = []
    latencies: list[float] = []
    shutdown_s = 0.0
    failed = False
    observed_batches = 0
    truncated = False

    # Process first batch (transfer + training step if active)
    b0_transfer_s: float | None = None
    b0_step_s: float | None = None
    batch = first_batch
    if transfer:
        size = _tensor_bytes(batch)
        pair = start_pair()
        t0 = _clock()
        batch, moved = _move_to_device(batch, device)
        if sync_per_batch:
            torch.cuda.synchronize(device)
        b0_transfer_s = max(0.0, _clock() - t0)
        end_pair(pair, 0, transfer_events)
        transfer_s += b0_transfer_s
        transfer_bytes += size
        transfer_active = transfer_active or moved
        if moved:
            all_transfer_collector.add(b0_transfer_s)
    if training_step is not None:
        pair = start_pair()
        s0 = _clock()
        training_step(batch)
        if sync_per_batch:
            torch.cuda.synchronize(device)
        b0_step_s = max(0.0, _clock() - s0)
        end_pair(pair, 0, step_events)
        step_wall_s += b0_step_s
        step_latencies.append(b0_step_s)
        all_step_collector.add(b0_step_s)

    batches = 1
    samples = first_samples
    observed_batches = 1

    if remaining_timeline_budget > 0:
        ep_events.append(
            TimelineEvent(
                epoch_index=epoch_index,
                batch_index=0,
                samples=first_samples,
                start_offset_s=first_batch_start - trial_start,
                fetch_s=first_batch_s,
                transfer_s=b0_transfer_s,
                step_s=b0_step_s,
                total_s=first_batch_s + (b0_transfer_s or 0.0) + (b0_step_s or 0.0),
                worker_id=first_tel.get("worker_id") if first_tel else None,
                worker_pid=first_tel.get("worker_pid") if first_tel else None,
                stages=_summarize_event_stages(first_tel),
            )
        )
    else:
        truncated = True

    try:
        for batch_index in range(1, plan.batches):
            batch_start = _clock()
            try:
                raw_batch = next(iterator)
            except StopIteration as exc:
                raise DatasetError(
                    f"the DataLoader produced fewer than the planned {plan.batches} batches"
                ) from exc
            fetch_s = max(0.0, _clock() - batch_start)
            data_wait_s += fetch_s
            ep_fetch_col.add(fetch_s)
            all_fetch_collector.add(fetch_s)

            batch, tel = _extract_batch_telemetry(raw_batch, stage_acc)
            samples_this = source.count_samples(batch)

            ev_slot = len(ep_events) if len(ep_events) < remaining_timeline_budget else -1

            b_transfer_s: float | None = None
            if transfer:
                size = _tensor_bytes(batch)
                pair = start_pair()
                t0 = _clock()
                batch, moved = _move_to_device(batch, device)
                if sync_per_batch:
                    torch.cuda.synchronize(device)
                b_transfer_s = max(0.0, _clock() - t0)
                end_pair(pair, ev_slot, transfer_events)
                transfer_s += b_transfer_s
                transfer_bytes += size
                transfer_active = transfer_active or moved
                if moved:
                    all_transfer_collector.add(b_transfer_s)

            b_step_s: float | None = None
            if training_step is not None:
                pair = start_pair()
                s0 = _clock()
                training_step(batch)
                if sync_per_batch:
                    torch.cuda.synchronize(device)
                b_step_s = max(0.0, _clock() - s0)
                end_pair(pair, ev_slot, step_events)
                step_wall_s += b_step_s
                step_latencies.append(b_step_s)
                all_step_collector.add(b_step_s)

            total_b_s = max(0.0, _clock() - batch_start)
            latencies.append(total_b_s)
            ep_batch_col.add(total_b_s)
            all_batch_collector.add(total_b_s)
            batches += 1
            samples += samples_this
            observed_batches += 1

            if ev_slot >= 0:
                ep_events.append(
                    TimelineEvent(
                        epoch_index=epoch_index,
                        batch_index=batch_index,
                        samples=samples_this,
                        start_offset_s=batch_start - trial_start,
                        fetch_s=fetch_s,
                        transfer_s=b_transfer_s,
                        step_s=b_step_s,
                        total_s=total_b_s,
                        worker_id=tel.get("worker_id") if tel else None,
                        worker_pid=tel.get("worker_pid") if tel else None,
                        stages=_summarize_event_stages(tel),
                    )
                )
            else:
                truncated = True

        cuda_execution_s: float | None = None
        transfer_device_s: float | None = None
        step_device_latencies: list[float] = []
        if transfer:
            assert cycle_events is not None
            cycle_events[1].record(cuda_stream)
            torch.cuda.synchronize(device)
            cuda_execution_s = cycle_events[0].elapsed_time(cycle_events[1]) / 1000.0
            if detailed:
                t_dev_sum = 0.0
                for ev_slot, start_ev, end_ev in transfer_events:
                    dt = start_ev.elapsed_time(end_ev) / 1000.0
                    t_dev_sum += dt
                    if 0 <= ev_slot < len(ep_events):
                        ep_events[ev_slot] = replace(ep_events[ev_slot], transfer_device_s=dt)
                transfer_device_s = t_dev_sum
                for ev_slot, start_ev, end_ev in step_events:
                    dt = start_ev.elapsed_time(end_ev) / 1000.0
                    step_device_latencies.append(dt)
                    all_step_dev_collector.add(dt)
                    if 0 <= ev_slot < len(ep_events):
                        ep_events[ev_slot] = replace(ep_events[ev_slot], step_device_s=dt)
        duration_s = max(_clock() - cycle_start, 1e-9)
    except BaseException:
        failed = True
        raise
    finally:
        if failed or not loader.persistent_workers:
            sh_start = _clock()
            _shutdown_iterator(iterator)
            shutdown_s = max(0.0, _clock() - sh_start)
            ep_spans.append(
                LifecycleSpan(
                    name=f"epoch_{epoch_index}_shutdown",
                    epoch_index=epoch_index,
                    start_offset_s=sh_start - trial_start,
                    duration_s=shutdown_s,
                    category="lifecycle",
                )
            )
            monitor.clear_active_workers()

    end_rss = monitor.note_epoch_end()
    cycle_wall_s = max(_clock() - cycle_wall_start, 1e-9)
    steady_samples = samples if training else max(samples - first_samples, 0)
    sustained_tp = steady_samples / duration_s if duration_s > 0.0 and steady_samples > 0 else None
    amortized_tp = samples / cycle_wall_s if cycle_wall_s > 0.0 and samples > 0 else None
    ep_full = plan.full_epoch and batches >= (plan.expected_batches or plan.batches)

    ep_profile = EpochProfile(
        epoch_index=epoch_index,
        iterator_init_s=iterator_init_s,
        first_batch_s=first_batch_s,
        startup_s=startup_s,
        steady_elapsed_s=duration_s,
        cycle_wall_s=cycle_wall_s,
        shutdown_s=shutdown_s,
        batches=batches,
        samples=samples,
        steady_samples=steady_samples,
        sustained_throughput_samples_per_s=sustained_tp,
        amortized_throughput_samples_per_s=amortized_tp,
        full_epoch=ep_full,
        worker_pids=worker_pids,
        worker_pids_persisted=pids_persisted,
        data_wait_s=data_wait_s,
        transfer_s=transfer_s if transfer else None,
        transfer_device_s=transfer_device_s,
        transfer_bytes=transfer_bytes if transfer else None,
        cuda_execution_s=cuda_execution_s,
        step_wall_s=step_wall_s if training else None,
        end_rss_bytes=end_rss,
        batch_latency=ep_batch_col.summarize(
            samples_processed=steady_samples, elapsed_s=duration_s
        ),
        fetch_latency=ep_fetch_col.summarize(samples_processed=steady_samples),
    )

    cycle_metrics = CycleMetrics(
        cycle_index=epoch_index,
        startup_s=startup_s,
        duration_s=duration_s,
        batches=batches,
        samples=samples,
        throughput=sustained_tp or 0.0,
        steady_elapsed_s=duration_s,
        steady_samples=steady_samples,
        steady_throughput=sustained_tp or 0.0,
        latencies_s=tuple(latencies[:1000]),
        worker_pids=worker_pids,
        rss_bytes=end_rss,
        data_wait_s=data_wait_s if training else None,
        transfer_s=transfer_s if transfer else None,
        transfer_bytes=transfer_bytes if transfer else None,
        transfer_active=transfer_active,
        step_latencies_s=tuple(step_latencies[:1000]),
        first_batch_samples=first_samples,
        iterator_init_s=iterator_init_s,
        first_batch_s=first_batch_s,
        shutdown_s=shutdown_s,
        cycle_wall_s=cycle_wall_s,
        full_epoch=ep_full,
        timing_profile=timing_profile,
        cuda_execution_s=cuda_execution_s,
        transfer_device_s=transfer_device_s,
        step_device_latencies_s=tuple(step_device_latencies[:1000]),
    )
    return ep_profile, cycle_metrics, ep_spans, ep_events, observed_batches, truncated


def _extract_batch_telemetry(
    raw_batch: Any,
    stage_acc: StageAccumulator,
) -> tuple[Any, dict[str, Any] | None]:
    batch, tel = unwrap_telemetry(raw_batch)
    if tel is not None:
        stages = tel.get("stages")
        if isinstance(stages, dict) and stages:
            stage_acc.record(
                stages,
                worker_id=tel.get("worker_id"),
                worker_pid=tel.get("worker_pid"),
            )
    main_stages = drain_stage_timings()
    if main_stages:
        stage_acc.record(main_stages, worker_id=None, worker_pid=None)
        if tel is None:
            tel = {"worker_id": None, "worker_pid": None, "stages": main_stages}
        else:
            merged = dict(tel.get("stages") or {})
            merged.update(main_stages)
            tel = {**tel, "stages": merged}
    return batch, tel


def _summarize_event_stages(tel: dict[str, Any] | None) -> dict[str, float] | None:
    if not tel:
        return None
    stages = tel.get("stages")
    if not isinstance(stages, dict) or not stages:
        return None
    return {name: round(float(entry.get("sum_s", 0.0)), 6) for name, entry in stages.items()}


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        text = device.strip().lower()
        if text == "auto":
            resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            try:
                resolved = torch.device(text)
            except (TypeError, RuntimeError, ValueError) as exc:
                raise ConfigurationError(f"unsupported device {device!r}: {exc}") from exc
    else:
        raise ConfigurationError("device must be 'auto', 'cpu', 'cuda', 'cuda:N', or torch.device")

    if resolved.type not in {"cpu", "cuda"}:
        raise ConfigurationError(f"unsupported device type {resolved.type!r}; use 'cpu' or 'cuda'")
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError(
                "CUDA device requested, but torch.cuda.is_available() is False"
            )
        index = 0 if resolved.index is None else resolved.index
        if index < 0 or index >= torch.cuda.device_count():
            raise ConfigurationError(
                f"CUDA device index {index} is out of range "
                f"(device_count={torch.cuda.device_count()})"
            )
        resolved = torch.device("cuda", index)
    return resolved


def _resolve_profile_source(
    *,
    dataset: Dataset | DataLoader | None,
    batch_size: int | None,
    dataloader: DataLoader | None,
    dataloader_factory: LoaderFactory | None,
    sample_count_fn: Callable[[Any], int] | None,
    config_override: LoaderConfig | None,
) -> tuple[LoaderSource, LoaderConfig, list[str]]:
    warnings: list[str] = []
    if sample_count_fn is not None and not callable(sample_count_fn):
        raise ConfigurationError("sample_count_fn must be callable or None")

    provided = sum(item is not None for item in (dataset, dataloader, dataloader_factory))
    if provided == 0:
        raise ConfigurationError("provide one of dataset, dataloader, or dataloader_factory")
    if provided > 1:
        raise ConfigurationError("provide only one of dataset, dataloader, or dataloader_factory")

    if dataloader_factory is not None:
        if batch_size is not None:
            raise ConfigurationError("batch_size cannot be used with dataloader_factory")
        source = LoaderSource.from_factory(dataloader_factory, sample_count_fn=sample_count_fn)
        config = config_override if config_override is not None else LoaderConfig()
        return source, config, warnings

    if dataloader is not None or isinstance(dataset, DataLoader):
        loader = dataloader if dataloader is not None else dataset
        assert isinstance(loader, DataLoader)
        if batch_size is not None:
            raise ConfigurationError(
                "batch_size cannot be overridden when profiling an existing DataLoader"
            )
        template = LoaderTemplate.from_dataloader(loader, sample_count_fn=sample_count_fn)
        source = LoaderSource.from_template(template, "dataloader")
        config = config_override if config_override is not None else initial_loader_config(loader)
        if source.isolation.status != "verified":
            warnings.append(source.isolation.reason)
        return source, config, warnings

    assert dataset is not None
    effective_batch = 32 if batch_size is None else batch_size
    if (
        isinstance(effective_batch, bool)
        or not isinstance(effective_batch, int)
        or effective_batch < 1
    ):
        raise ConfigurationError("batch_size must be a positive integer")
    template = LoaderTemplate.from_dataset(
        dataset,
        effective_batch,
        sample_count_fn=sample_count_fn,
    )
    source = LoaderSource.from_template(template, "dataset")
    config = config_override if config_override is not None else LoaderConfig()
    return source, config, warnings


def _maybe_wrap_source_for_stages(
    source: LoaderSource,
    *,
    instrument_stages: bool,
) -> LoaderSource:
    if not instrument_stages or source.template is None or source.factory is not None:
        return source
    tmpl = source.template
    wrapped_dataset = (
        tmpl.dataset
        if isinstance(tmpl.dataset, InstrumentingDataset)
        else InstrumentingDataset(tmpl.dataset, stage="dataset_getitem")
    )
    wrapped_collate = (
        tmpl.collate_fn
        if isinstance(tmpl.collate_fn, InstrumentingCollate)
        else InstrumentingCollate(tmpl.collate_fn, emit_envelope=True)
    )
    new_template = replace(
        tmpl,
        dataset=wrapped_dataset,
        collate_fn=wrapped_collate,
    )
    return replace(source, template=new_template)


def _build_plan(
    source: LoaderSource,
    *,
    max_batches: int | None,
    expected_batches_override: int | None,
) -> BatchPlan:
    if expected_batches_override == 0:
        actual = max_batches if max_batches is not None else min(100, source.expected_batches)
        if actual < 2:
            raise DatasetError("at least two batches are required for profiling")
        return BatchPlan(
            batches=min(actual, source.expected_batches),
            steady_samples=0,
            expected_batches=0,
            full_epoch=False,
        )
    if source.template is not None:
        plan = plan_from_template(source.template, max_batches)
    else:
        total = source.expected_batches
        if total < 2:
            raise DatasetError("the loader produces fewer than 2 batches")
        batches = total if max_batches is None else min(total, max_batches)
        plan = BatchPlan(
            batches=batches,
            steady_samples=0,
            expected_batches=total,
            full_epoch=batches == total,
        )
    if expected_batches_override is not None and expected_batches_override > 0:
        return BatchPlan(
            batches=plan.batches,
            steady_samples=plan.steady_samples,
            expected_batches=expected_batches_override,
            full_epoch=plan.batches >= expected_batches_override,
        )
    return plan


def _extract_torch_profiler_summary(prof: Any) -> dict[str, Any]:
    try:
        averages = prof.key_averages()
        rows: list[dict[str, Any]] = []
        ordered = sorted(
            averages,
            key=lambda item: float(getattr(item, "self_cpu_time_total", 0.0)),
            reverse=True,
        )[:10]
        for item in ordered:
            rows.append(
                {
                    "key": str(getattr(item, "key", "")),
                    "count": int(getattr(item, "count", 0)),
                    "self_cpu_time_ms": round(
                        float(getattr(item, "self_cpu_time_total", 0.0)) / 1000.0, 4
                    ),
                    "cpu_time_ms": round(float(getattr(item, "cpu_time_total", 0.0)) / 1000.0, 4),
                    "self_device_time_ms": round(
                        float(
                            getattr(
                                item,
                                "self_device_time_total",
                                getattr(item, "self_cuda_time_total", 0.0),
                            )
                        )
                        / 1000.0,
                        4,
                    ),
                }
            )
        return {
            "available": True,
            "top_cpu_ops": rows,
            "note": (
                "Optional PyTorch Profiler operator summary captured during profiling; "
                "PyTorch Profiler adds additional instrumentation overhead."
            ),
        }
    except Exception as exc:
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
