from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

from apdo.benchmark import ConfigMeasurement
from apdo.config import BenchmarkSettings, LoaderConfig
from apdo.metrics import CycleMetrics, PassMetrics, summarize_passes
from apdo.report import OptimizationResult
from apdo.resources import EnvironmentInfo, MemorySnapshot
from apdo.validation import ValidationObservation, ValidationResult, analyze_validation


def make_pass_metrics(throughput: float, *, batches: int = 3) -> PassMetrics:
    return PassMetrics(
        startup_s=0.02,
        steady_elapsed_s=1.0,
        batches=batches,
        steady_samples=throughput,
        throughput=throughput,
        latencies_s=(0.01, 0.02),
        gpu_transfer_active=False,
    )


def make_lifecycle_pass(
    epoch_costs: tuple[float, ...],
    *,
    fixed_s: float = 1.0,
    throughput: float = 100.0,
    full_epoch: bool = True,
    samples_per_epoch: int = 100,
) -> PassMetrics:
    cycles = tuple(
        CycleMetrics(
            cycle_index=index,
            startup_s=0.1,
            duration_s=max(cost - 0.2, 1e-9),
            batches=3,
            samples=samples_per_epoch,
            throughput=throughput,
            steady_elapsed_s=max(cost - 0.2, 1e-9),
            steady_samples=samples_per_epoch,
            steady_throughput=throughput,
            latencies_s=(0.01, 0.02),
            iterator_init_s=0.05,
            first_batch_s=0.05,
            shutdown_s=0.1,
            cycle_wall_s=cost,
            full_epoch=full_epoch,
        )
        for index, cost in enumerate(epoch_costs)
    )
    total_elapsed = fixed_s + sum(epoch_costs)
    return PassMetrics(
        startup_s=0.1,
        steady_elapsed_s=sum(max(cost - 0.2, 1e-9) for cost in epoch_costs),
        batches=3 * len(cycles),
        steady_samples=samples_per_epoch * len(cycles),
        throughput=throughput,
        latencies_s=(0.01, 0.02),
        construction_s=0.4,
        training_setup_s=0.3,
        total_elapsed_s=total_elapsed,
        sustained_throughput=throughput,
        cycles=cycles,
        expected_batches=3,
        full_epoch=full_epoch,
        total_samples=samples_per_epoch * len(cycles),
        iterator_init_s=0.05 * len(cycles),
        first_batch_s=0.05 * len(cycles),
        worker_shutdown_s=0.1 * len(cycles),
        loader_cleanup_s=0.3,
        amortized_throughput=(samples_per_epoch * len(cycles)) / total_elapsed,
    )


def make_measurement(
    config: LoaderConfig,
    throughputs: tuple[float, ...],
    *,
    ci_low: float | None = None,
    ci_high: float | None = None,
    phase: str = "test",
) -> ConfigMeasurement:
    passes = tuple(
        PassMetrics(
            startup_s=0.02 + index * 0.001,
            steady_elapsed_s=1.0,
            batches=3,
            steady_samples=throughput,
            throughput=throughput,
            latencies_s=(0.01, 0.02),
            gpu_transfer_active=False,
        )
        for index, throughput in enumerate(throughputs)
    )
    summary = summarize_passes(
        passes,
        peak_process_rss_bytes=64 * 1024**2,
        peak_system_used_bytes=32 * 1024**2,
        peak_gpu_memory_bytes=None,
    )
    if ci_low is not None:
        summary = replace(summary, ci_low_throughput=ci_low)
    if ci_high is not None:
        summary = replace(summary, ci_high_throughput=ci_high)
    return ConfigMeasurement(
        config=config,
        phase=phase,
        status="ok",
        passes=passes,
        summary=summary,
        cold_start_s=0.1,
        memory=MemorySnapshot(
            baseline_available_bytes=8 * 1024**3,
            peak_process_rss_bytes=64 * 1024**2,
            peak_system_used_bytes=32 * 1024**2,
            limit_bytes=2_000_000_000,
            limit_exceeded=False,
        ),
    )


def make_failed_measurement(
    config: LoaderConfig,
    message: str = "worker failed",
) -> ConfigMeasurement:
    return ConfigMeasurement(
        config=config,
        phase="test",
        status="failed",
        error_type="RuntimeError",
        error_message=message,
    )


def make_environment() -> EnvironmentInfo:
    return EnvironmentInfo(
        python_version="3.12.0",
        python_implementation="CPython",
        platform="TestOS-1.0",
        machine="x86_64",
        processor="Test CPU",
        cpu_count=8,
        cpu_affinity_count=8,
        torch_version="2.10.0",
        cuda_available=False,
        cuda_version=None,
        cuda_devices=(),
        total_memory_bytes=16 * 1024**3,
        available_memory_bytes=8 * 1024**3,
        torch_num_threads=8,
        effective_cpu_count=8,
        multiprocessing_start_method="spawn",
        cgroup_memory_limit_bytes=None,
        cgroup_cpu_limit=None,
    )


def make_settings(
    *,
    initial_config: LoaderConfig | None = None,
) -> BenchmarkSettings:
    return BenchmarkSettings(
        batch_size=8,
        requested_device="cpu",
        device="cpu",
        warmup_runs=1,
        repetitions=3,
        rounds=3,
        max_batches=10,
        max_workers=4,
        max_ram_gb=2.0,
        dataset_size=64,
        cpu_count=8,
        seed=42,
        validation_rounds=10,
        min_improvement=0.05,
        validation_enabled=True,
        time_budget_s=None,
        initial_config=initial_config or LoaderConfig(),
        input_kind="dataset",
        protocol_version="6.0",
        expected_batches=8,
    )


def make_validation(
    baseline: LoaderConfig | None = None,
    candidate: LoaderConfig | None = None,
    gains: tuple[float, ...] = (0.25,) * 10,
    *,
    enabled: bool = True,
    min_improvement: float = 0.05,
) -> ValidationResult:
    baseline = baseline or LoaderConfig()
    candidate = candidate or LoaderConfig(num_workers=1, prefetch_factor=2)
    observations = tuple(
        ValidationObservation(
            round_index=index,
            baseline=make_pass_metrics(100.0),
            candidate=make_pass_metrics(100.0 * (1.0 + gain)),
        )
        for index, gain in enumerate(gains)
    )
    return analyze_validation(
        baseline,
        candidate,
        observations,
        enabled=enabled,
        min_improvement=min_improvement,
        seed=13,
        planned_pairs=len(gains),
    )


def make_result(
    measurements: tuple[ConfigMeasurement, ...],
    best_config: LoaderConfig,
    fastest_config: LoaderConfig,
    *,
    warnings: tuple[str, ...] = (),
    validation: ValidationResult | None = None,
    settings: BenchmarkSettings | None = None,
) -> OptimizationResult:
    validation = validation or make_validation(candidate=best_config)
    return OptimizationResult(
        best_config=best_config,
        fastest_config=fastest_config,
        measurements=measurements,
        environment=make_environment(),
        settings=settings or make_settings(initial_config=validation.baseline_config),
        warnings=warnings,
        selection_reason="Test selection reason.",
        baseline_throughput=80.0,
        baseline_amortized_throughput=18.0,
        improvement_percent=(validation.improvement_percent if validation.confirmed else 0.0),
        started_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        duration_s=1.25,
        validation=validation,
        search_selected_config=validation.candidate_config,
        search_improvement_percent=validation.improvement_percent,
        search_selection_reason="Test search selection reason.",
    )
