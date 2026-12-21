from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from apdo._version import __version__
from apdo.config import BENCHMARK_PROTOCOL_VERSION, BenchmarkSettings, LoaderConfig
from apdo.metrics import median
from apdo.resources import EnvironmentInfo

if TYPE_CHECKING:
    from apdo.benchmark import ConfigMeasurement
    from apdo.loader import LoaderSource
    from apdo.profiler.report import ProfileResult
    from apdo.workload import WorkloadDiagnostic

FINGERPRINT_SCHEMA_VERSION = "1.0"

FINGERPRINT_FEATURE_FIELDS = (
    "cpu_architecture",
    "cpu_count",
    "effective_cpu_count",
    "total_memory_bytes",
    "available_memory_bytes",
    "cuda_available",
    "gpu_name",
    "gpu_total_memory_bytes",
    "device_type",
    "os_name",
    "multiprocessing_start_method",
    "python_version_minor",
    "torch_version_minor",
    "apdo_version",
    "benchmark_protocol_version",
    "input_kind",
    "dataset_size",
    "batch_size",
    "expected_batches",
    "measured_batches",
    "full_epoch",
    "coverage_ratio",
    "sampler_type",
    "drop_last",
    "has_custom_collate",
    "observed_batch_bytes",
    "benchmark_mode",
    "epochs",
    "planned_epochs",
    "planned_sessions",
    "baseline_sustained_throughput",
    "baseline_amortized_throughput",
    "baseline_median_batch_latency_s",
    "baseline_p95_batch_latency_s",
    "baseline_p99_batch_latency_s",
    "baseline_latency_cv",
    "baseline_tail_p95_p50_ratio",
    "worker_startup_s",
    "worker_shutdown_s",
    "startup_and_teardown_fraction",
    "first_epoch_wall_s",
    "subsequent_epoch_wall_s",
    "worker_pids_persisted",
    "persistent_workers_observed",
    "stages_instrumented",
    "storage_share",
    "decode_share",
    "transform_share",
    "collate_share",
    "cpu_preprocessing_ms_per_batch",
    "data_wait_fraction",
    "transfer_fraction",
    "step_wall_ms",
    "cuda_execution_ms",
    "sampled_gpu_utilization_percent",
    "bottleneck_classification",
    "bottleneck_confidence",
    "memory_pressure_fraction",
)


@dataclass(frozen=True, slots=True)
class WorkloadFingerprint:
    schema_version: str
    environment_signature: str
    workload_signature: str
    cpu_architecture: str | None
    cpu_count: int | None
    effective_cpu_count: int | None
    total_memory_bytes: int | None
    available_memory_bytes: int | None
    cuda_available: bool | None
    gpu_name: str | None
    gpu_total_memory_bytes: int | None
    device_type: str | None
    os_name: str | None
    multiprocessing_start_method: str | None
    python_version_minor: str | None
    torch_version_minor: str | None
    apdo_version: str
    benchmark_protocol_version: str
    input_kind: str | None
    dataset_size: int | None
    batch_size: int | None
    expected_batches: int | None
    measured_batches: int | None
    full_epoch: bool | None
    coverage_ratio: float | None
    sampler_type: str | None
    drop_last: bool | None
    has_custom_collate: bool | None
    observed_batch_bytes: int | None
    baseline_config: LoaderConfig
    benchmark_mode: str
    epochs: int | None
    planned_epochs: int | None
    planned_sessions: int | None
    baseline_sustained_throughput: float | None
    baseline_amortized_throughput: float | None
    baseline_median_batch_latency_s: float | None
    baseline_p95_batch_latency_s: float | None
    baseline_p99_batch_latency_s: float | None
    baseline_latency_cv: float | None
    baseline_tail_p95_p50_ratio: float | None
    worker_startup_s: float | None
    worker_shutdown_s: float | None
    startup_and_teardown_fraction: float | None
    first_epoch_wall_s: float | None
    subsequent_epoch_wall_s: float | None
    worker_pids_persisted: bool | None
    persistent_workers_observed: bool | None
    stages_instrumented: bool
    storage_share: float | None
    decode_share: float | None
    transform_share: float | None
    collate_share: float | None
    cpu_preprocessing_ms_per_batch: float | None
    data_wait_fraction: float | None
    transfer_fraction: float | None
    step_wall_ms: float | None
    cuda_execution_ms: float | None
    sampled_gpu_utilization_percent: float | None
    bottleneck_classification: str | None
    bottleneck_confidence: str | None
    memory_pressure_fraction: float | None
    missing_features: tuple[str, ...]
    observed_feature_count: int
    equivalence_disclaimer: str = (
        "Matching workload fingerprints group structurally similar measurements; they do not "
        "guarantee equivalent runtime performance or bypass independent statistical validation."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment_signature": self.environment_signature,
            "workload_signature": self.workload_signature,
            "cpu_architecture": self.cpu_architecture,
            "cpu_count": self.cpu_count,
            "effective_cpu_count": self.effective_cpu_count,
            "total_memory_bytes": self.total_memory_bytes,
            "available_memory_bytes": self.available_memory_bytes,
            "cuda_available": self.cuda_available,
            "gpu_name": self.gpu_name,
            "gpu_total_memory_bytes": self.gpu_total_memory_bytes,
            "device_type": self.device_type,
            "os_name": self.os_name,
            "multiprocessing_start_method": self.multiprocessing_start_method,
            "python_version_minor": self.python_version_minor,
            "torch_version_minor": self.torch_version_minor,
            "apdo_version": self.apdo_version,
            "benchmark_protocol_version": self.benchmark_protocol_version,
            "input_kind": self.input_kind,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "expected_batches": self.expected_batches,
            "measured_batches": self.measured_batches,
            "full_epoch": self.full_epoch,
            "coverage_ratio": self.coverage_ratio,
            "sampler_type": self.sampler_type,
            "drop_last": self.drop_last,
            "has_custom_collate": self.has_custom_collate,
            "observed_batch_bytes": self.observed_batch_bytes,
            "baseline_config": self.baseline_config.to_dict(),
            "benchmark_mode": self.benchmark_mode,
            "epochs": self.epochs,
            "planned_epochs": self.planned_epochs,
            "planned_sessions": self.planned_sessions,
            "baseline_sustained_throughput": self.baseline_sustained_throughput,
            "baseline_amortized_throughput": self.baseline_amortized_throughput,
            "baseline_median_batch_latency_s": self.baseline_median_batch_latency_s,
            "baseline_p95_batch_latency_s": self.baseline_p95_batch_latency_s,
            "baseline_p99_batch_latency_s": self.baseline_p99_batch_latency_s,
            "baseline_latency_cv": self.baseline_latency_cv,
            "baseline_tail_p95_p50_ratio": self.baseline_tail_p95_p50_ratio,
            "worker_startup_s": self.worker_startup_s,
            "worker_shutdown_s": self.worker_shutdown_s,
            "startup_and_teardown_fraction": self.startup_and_teardown_fraction,
            "first_epoch_wall_s": self.first_epoch_wall_s,
            "subsequent_epoch_wall_s": self.subsequent_epoch_wall_s,
            "worker_pids_persisted": self.worker_pids_persisted,
            "persistent_workers_observed": self.persistent_workers_observed,
            "stages_instrumented": self.stages_instrumented,
            "storage_share": self.storage_share,
            "decode_share": self.decode_share,
            "transform_share": self.transform_share,
            "collate_share": self.collate_share,
            "cpu_preprocessing_ms_per_batch": self.cpu_preprocessing_ms_per_batch,
            "data_wait_fraction": self.data_wait_fraction,
            "transfer_fraction": self.transfer_fraction,
            "step_wall_ms": self.step_wall_ms,
            "cuda_execution_ms": self.cuda_execution_ms,
            "sampled_gpu_utilization_percent": self.sampled_gpu_utilization_percent,
            "bottleneck_classification": self.bottleneck_classification,
            "bottleneck_confidence": self.bottleneck_confidence,
            "memory_pressure_fraction": self.memory_pressure_fraction,
            "missing_features": list(self.missing_features),
            "observed_feature_count": self.observed_feature_count,
            "equivalence_disclaimer": self.equivalence_disclaimer,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WorkloadFingerprint:
        if not isinstance(payload, Mapping):
            raise ValueError("fingerprint payload must be a JSON object")
        schema = payload.get("schema_version")
        if schema != FINGERPRINT_SCHEMA_VERSION:
            raise ValueError(f"unsupported fingerprint schema version: {schema!r}")
        cfg_raw = payload.get("baseline_config")
        if not isinstance(cfg_raw, Mapping):
            raise ValueError("fingerprint baseline_config must be a JSON object")
        baseline_cfg = LoaderConfig(
            num_workers=_req_int(cfg_raw.get("num_workers", 0), "num_workers"),
            pin_memory=_req_bool(cfg_raw.get("pin_memory", False), "pin_memory"),
            prefetch_factor=(
                None
                if cfg_raw.get("prefetch_factor") is None
                else _req_int(cfg_raw["prefetch_factor"], "prefetch_factor")
            ),
            persistent_workers=_req_bool(
                cfg_raw.get("persistent_workers", False), "persistent_workers"
            ),
        )
        mode = _req_str(payload.get("benchmark_mode"), "benchmark_mode")
        if mode not in {"loader", "training"}:
            raise ValueError(f"invalid benchmark_mode: {mode!r}")

        values: dict[str, Any] = {
            "cpu_architecture": _opt_str(payload.get("cpu_architecture")),
            "cpu_count": _opt_int(payload.get("cpu_count"), minimum=1),
            "effective_cpu_count": _opt_int(payload.get("effective_cpu_count"), minimum=1),
            "total_memory_bytes": _opt_int(payload.get("total_memory_bytes"), minimum=1),
            "available_memory_bytes": _opt_int(payload.get("available_memory_bytes"), minimum=0),
            "cuda_available": _opt_bool(payload.get("cuda_available")),
            "gpu_name": _opt_str(payload.get("gpu_name")),
            "gpu_total_memory_bytes": _opt_int(payload.get("gpu_total_memory_bytes"), minimum=1),
            "device_type": _opt_str(payload.get("device_type")),
            "os_name": _opt_str(payload.get("os_name")),
            "multiprocessing_start_method": _opt_str(payload.get("multiprocessing_start_method")),
            "python_version_minor": _opt_str(payload.get("python_version_minor")),
            "torch_version_minor": _opt_str(payload.get("torch_version_minor")),
            "apdo_version": _opt_str(payload.get("apdo_version")) or __version__,
            "benchmark_protocol_version": (
                _opt_str(payload.get("benchmark_protocol_version")) or BENCHMARK_PROTOCOL_VERSION
            ),
            "input_kind": _opt_str(payload.get("input_kind")),
            "dataset_size": _opt_int(payload.get("dataset_size"), minimum=0),
            "batch_size": _opt_int(payload.get("batch_size"), minimum=1),
            "expected_batches": _opt_int(payload.get("expected_batches"), minimum=0),
            "measured_batches": _opt_int(payload.get("measured_batches"), minimum=0),
            "full_epoch": _opt_bool(payload.get("full_epoch")),
            "coverage_ratio": _opt_float(payload.get("coverage_ratio"), minimum=0.0, maximum=1.0),
            "sampler_type": _opt_str(payload.get("sampler_type")),
            "drop_last": _opt_bool(payload.get("drop_last")),
            "has_custom_collate": _opt_bool(payload.get("has_custom_collate")),
            "observed_batch_bytes": _opt_int(payload.get("observed_batch_bytes"), minimum=0),
            "benchmark_mode": mode,
            "epochs": _opt_int(payload.get("epochs"), minimum=1),
            "planned_epochs": _opt_int(payload.get("planned_epochs"), minimum=1),
            "planned_sessions": _opt_int(payload.get("planned_sessions"), minimum=1),
            "baseline_sustained_throughput": _opt_float(
                payload.get("baseline_sustained_throughput"), minimum=0.0
            ),
            "baseline_amortized_throughput": _opt_float(
                payload.get("baseline_amortized_throughput"), minimum=0.0
            ),
            "baseline_median_batch_latency_s": _opt_float(
                payload.get("baseline_median_batch_latency_s"), minimum=0.0
            ),
            "baseline_p95_batch_latency_s": _opt_float(
                payload.get("baseline_p95_batch_latency_s"), minimum=0.0
            ),
            "baseline_p99_batch_latency_s": _opt_float(
                payload.get("baseline_p99_batch_latency_s"), minimum=0.0
            ),
            "baseline_latency_cv": _opt_float(payload.get("baseline_latency_cv"), minimum=0.0),
            "baseline_tail_p95_p50_ratio": _opt_float(
                payload.get("baseline_tail_p95_p50_ratio"), minimum=0.0
            ),
            "worker_startup_s": _opt_float(payload.get("worker_startup_s"), minimum=0.0),
            "worker_shutdown_s": _opt_float(payload.get("worker_shutdown_s"), minimum=0.0),
            "startup_and_teardown_fraction": _opt_float(
                payload.get("startup_and_teardown_fraction"), minimum=0.0, maximum=1.0
            ),
            "first_epoch_wall_s": _opt_float(payload.get("first_epoch_wall_s"), minimum=0.0),
            "subsequent_epoch_wall_s": _opt_float(
                payload.get("subsequent_epoch_wall_s"), minimum=0.0
            ),
            "worker_pids_persisted": _opt_bool(payload.get("worker_pids_persisted")),
            "persistent_workers_observed": _opt_bool(payload.get("persistent_workers_observed")),
            "stages_instrumented": _req_bool(
                payload.get("stages_instrumented", False), "stages_instrumented"
            ),
            "storage_share": _opt_float(payload.get("storage_share"), minimum=0.0, maximum=1.0),
            "decode_share": _opt_float(payload.get("decode_share"), minimum=0.0, maximum=1.0),
            "transform_share": _opt_float(payload.get("transform_share"), minimum=0.0, maximum=1.0),
            "collate_share": _opt_float(payload.get("collate_share"), minimum=0.0, maximum=1.0),
            "cpu_preprocessing_ms_per_batch": _opt_float(
                payload.get("cpu_preprocessing_ms_per_batch"), minimum=0.0
            ),
            "data_wait_fraction": _opt_float(
                payload.get("data_wait_fraction"), minimum=0.0, maximum=1.0
            ),
            "transfer_fraction": _opt_float(
                payload.get("transfer_fraction"), minimum=0.0, maximum=1.0
            ),
            "step_wall_ms": _opt_float(payload.get("step_wall_ms"), minimum=0.0),
            "cuda_execution_ms": _opt_float(payload.get("cuda_execution_ms"), minimum=0.0),
            "sampled_gpu_utilization_percent": _opt_float(
                payload.get("sampled_gpu_utilization_percent"), minimum=0.0, maximum=100.0
            ),
            "bottleneck_classification": _opt_str(payload.get("bottleneck_classification")),
            "bottleneck_confidence": _opt_str(payload.get("bottleneck_confidence")),
            "memory_pressure_fraction": _opt_float(
                payload.get("memory_pressure_fraction"), minimum=0.0, maximum=1.0
            ),
        }
        return _assemble_fingerprint(
            values=values,
            baseline_config=baseline_cfg,
            env_sig=_opt_str(payload.get("environment_signature")),
            workload_sig=_opt_str(payload.get("workload_signature")),
        )


def extract_fingerprint_from_profile(
    profile_result: ProfileResult,
    *,
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
    sampler_type: str | None = None,
    drop_last: bool | None = None,
    has_custom_collate: bool | None = None,
) -> WorkloadFingerprint:
    env = profile_result.environment
    metrics = profile_result.metrics
    lifecycle = metrics.lifecycle
    res = profile_result.resource_usage
    stages = profile_result.stages
    bottlenecks = profile_result.bottlenecks

    device_str = str(profile_result.device)
    device_type = "cuda" if device_str.startswith("cuda") else "cpu"
    gpu_name, gpu_mem = _gpu_identity(env, device_str)

    batch_stats = metrics.batch_latency
    fetch_stats = metrics.fetch_latency
    observed_batch_bytes: int | None = None
    if metrics.transfer_bytes is not None and metrics.total_batches > 0:
        observed_batch_bytes = int(metrics.transfer_bytes / metrics.total_batches)

    storage_share = _stage_share(stages, "storage")
    decode_share = _stage_share(stages, "decode")
    transform_share = _combined_transform_share(stages)
    collate_share = _stage_share(stages, "collate")

    cpu_prep_ms: float | None = None
    if fetch_stats.median_s is not None and math.isfinite(fetch_stats.median_s):
        cpu_prep_ms = fetch_stats.median_s * 1000.0

    step_wall_ms: float | None = None
    if (
        metrics.step_latency is not None
        and metrics.step_latency.median_s is not None
        and math.isfinite(metrics.step_latency.median_s)
    ):
        step_wall_ms = metrics.step_latency.median_s * 1000.0
    elif metrics.step_wall_s is not None and metrics.total_batches > 0:
        step_wall_ms = (metrics.step_wall_s / metrics.total_batches) * 1000.0

    cuda_exec_ms: float | None = None
    if metrics.cuda_execution_s is not None and metrics.total_batches > 0:
        cuda_exec_ms = (metrics.cuda_execution_s / metrics.total_batches) * 1000.0

    resolved_planned = (
        planned_epochs
        if planned_epochs is not None
        else (
            metrics.lifecycle_projection.planned_epochs
            if metrics.lifecycle_projection is not None
            else None
        )
    )
    first_ep_batches = metrics.epochs[0].batches if metrics.epochs else metrics.total_batches
    values: dict[str, Any] = {
        "cpu_architecture": _clean_str(env.machine),
        "cpu_count": env.cpu_count,
        "effective_cpu_count": env.effective_cpu_count,
        "total_memory_bytes": env.total_memory_bytes,
        "available_memory_bytes": env.available_memory_bytes,
        "cuda_available": env.cuda_available,
        "gpu_name": gpu_name,
        "gpu_total_memory_bytes": gpu_mem,
        "device_type": device_type,
        "os_name": _normalize_os(env.platform),
        "multiprocessing_start_method": _clean_str(env.multiprocessing_start_method),
        "python_version_minor": _minor_version(env.python_version),
        "torch_version_minor": _minor_version(env.torch_version),
        "apdo_version": profile_result.version,
        "benchmark_protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "input_kind": None,
        "dataset_size": profile_result.dataset_size,
        "batch_size": profile_result.batch_size,
        "expected_batches": metrics.expected_batches,
        "measured_batches": first_ep_batches,
        "full_epoch": metrics.full_epoch,
        "coverage_ratio": metrics.coverage_ratio,
        "sampler_type": sampler_type,
        "drop_last": drop_last,
        "has_custom_collate": has_custom_collate,
        "observed_batch_bytes": observed_batch_bytes,
        "benchmark_mode": profile_result.mode,
        "epochs": metrics.measured_epochs,
        "planned_epochs": resolved_planned,
        "planned_sessions": max(1, planned_sessions),
        "baseline_sustained_throughput": metrics.sustained_throughput_samples_per_s,
        "baseline_amortized_throughput": metrics.amortized_throughput_samples_per_s,
        "baseline_median_batch_latency_s": batch_stats.median_s,
        "baseline_p95_batch_latency_s": batch_stats.p95_s,
        "baseline_p99_batch_latency_s": batch_stats.p99_s,
        "baseline_latency_cv": batch_stats.cv,
        "baseline_tail_p95_p50_ratio": batch_stats.tail_ratio_p95_p50,
        "worker_startup_s": lifecycle.first_epoch_startup_s,
        "worker_shutdown_s": lifecycle.total_worker_shutdown_s / max(1, metrics.measured_epochs),
        "startup_and_teardown_fraction": lifecycle.startup_and_teardown_fraction,
        "first_epoch_wall_s": lifecycle.first_epoch_wall_s,
        "subsequent_epoch_wall_s": lifecycle.subsequent_epoch_mean_wall_s,
        "worker_pids_persisted": lifecycle.worker_pids_persisted,
        "persistent_workers_observed": (
            lifecycle.worker_pids_persisted if lifecycle.persistent_workers_configured else None
        ),
        "stages_instrumented": stages.instrumented,
        "storage_share": storage_share,
        "decode_share": decode_share,
        "transform_share": transform_share,
        "collate_share": collate_share,
        "cpu_preprocessing_ms_per_batch": cpu_prep_ms,
        "data_wait_fraction": metrics.data_wait_fraction,
        "transfer_fraction": metrics.transfer_fraction,
        "step_wall_ms": step_wall_ms,
        "cuda_execution_ms": cuda_exec_ms,
        "sampled_gpu_utilization_percent": res.sampled_gpu_utilization_percent,
        "bottleneck_classification": bottlenecks.classification,
        "bottleneck_confidence": bottlenecks.confidence,
        "memory_pressure_fraction": res.system_memory_pressure_fraction,
    }
    return _assemble_fingerprint(values=values, baseline_config=profile_result.config)


def extract_fingerprint_from_measurement(
    baseline: ConfigMeasurement,
    *,
    environment: EnvironmentInfo,
    settings: BenchmarkSettings,
    source: LoaderSource | None = None,
    diagnostic: WorkloadDiagnostic | None = None,
    full_epoch: bool | None = None,
) -> WorkloadFingerprint:
    device_str = str(settings.device)
    device_type = "cuda" if device_str.startswith("cuda") else "cpu"
    gpu_name, gpu_mem = _gpu_identity(environment, device_str)
    summary = baseline.summary

    sampler_type: str | None = None
    drop_last: bool | None = None
    has_custom_collate: bool | None = None
    if source is not None and source.template is not None:
        tpl = source.template
        if tpl.sampler is not None:
            sampler_type = type(tpl.sampler).__name__
        elif tpl.batch_sampler is not None:
            sampler_type = type(tpl.batch_sampler).__name__
        else:
            sampler_type = "RandomSampler" if tpl.shuffle else "SequentialSampler"
        drop_last = bool(tpl.drop_last)
        has_custom_collate = tpl.collate_fn is not None

    measured_batches: int | None = None
    observed_batch_bytes: int | None = None
    first_epoch_wall: float | None = None
    sub_epoch_wall: float | None = None
    worker_pids_persisted: bool | None = None
    all_latencies: list[float] = []
    batch_byte_estimates: list[float] = []
    first_walls: list[float] = []
    sub_walls: list[float] = []
    persisted_checks: list[bool] = []
    cuda_exec_per_batch_ms: list[float] = []

    for item in baseline.passes:
        if item.cycles:
            first_c = item.cycles[0]
            if measured_batches is None:
                measured_batches = first_c.batches
            if first_c.cycle_wall_s > 0.0:
                first_walls.append(first_c.cycle_wall_s)
            if len(item.cycles) >= 2:
                s_vals = [c.cycle_wall_s for c in item.cycles[1:] if c.cycle_wall_s > 0.0]
                if s_vals:
                    sub_walls.append(sum(s_vals) / len(s_vals))
                if baseline.config.num_workers > 0 and first_c.worker_pids:
                    sub_pids = [c.worker_pids for c in item.cycles[1:] if c.worker_pids]
                    if sub_pids:
                        persisted_checks.append(all(p == first_c.worker_pids for p in sub_pids))
            for cycle in item.cycles:
                if cycle.transfer_bytes and cycle.batches > 0:
                    batch_byte_estimates.append(cycle.transfer_bytes / cycle.batches)
                if cycle.cuda_execution_s and cycle.batches > 0:
                    cuda_exec_per_batch_ms.append((cycle.cuda_execution_s / cycle.batches) * 1000.0)
        for lat in item.latencies_s:
            if math.isfinite(lat) and lat >= 0.0:
                all_latencies.append(lat)

    if batch_byte_estimates:
        observed_batch_bytes = int(median(batch_byte_estimates))
    if first_walls:
        first_epoch_wall = median(first_walls)
    if sub_walls:
        sub_epoch_wall = median(sub_walls)
    if persisted_checks:
        worker_pids_persisted = all(persisted_checks)

    lat_cv: float | None = None
    p99_lat: float | None = None
    if len(all_latencies) >= 2:
        mean_lat = sum(all_latencies) / len(all_latencies)
        if mean_lat > 0.0:
            var = sum((x - mean_lat) ** 2 for x in all_latencies) / (len(all_latencies) - 1)
            lat_cv = math.sqrt(max(0.0, var)) / mean_lat
        ordered = sorted(all_latencies)
        idx = min(len(ordered) - 1, max(0, int(math.ceil(0.99 * len(ordered))) - 1))
        p99_lat = ordered[idx]

    med_lat = summary.median_latency_s if summary is not None else None
    p95_lat = summary.p95_latency_s if summary is not None else None
    tail_ratio = (
        (p95_lat / med_lat)
        if med_lat is not None and p95_lat is not None and med_lat > 0.0
        else None
    )

    resolved_full = (
        full_epoch
        if full_epoch is not None
        else (summary.full_epoch if summary is not None else None)
    )
    expected_batches = settings.expected_batches
    coverage: float | None = None
    if resolved_full is True:
        coverage = 1.0
    elif measured_batches is not None and expected_batches is not None and expected_batches > 0:
        coverage = min(1.0, measured_batches / expected_batches)

    startup_s = summary.median_startup_s if summary is not None else None
    shutdown_s = summary.median_worker_shutdown_s if summary is not None else None
    startup_frac = diagnostic.startup_fraction if diagnostic is not None else None
    if (
        startup_frac is None
        and summary is not None
        and summary.median_total_elapsed_s
        and summary.median_total_elapsed_s > 0.0
    ):
        overhead = (
            max(0.0, summary.median_startup_s or 0.0)
            + max(0.0, summary.median_worker_shutdown_s or 0.0)
            + max(0.0, summary.median_loader_cleanup_s or 0.0)
        )
        startup_frac = min(1.0, overhead / summary.median_total_elapsed_s)

    mem_pressure: float | None = None
    if (
        environment.total_memory_bytes
        and environment.available_memory_bytes is not None
        and environment.total_memory_bytes > 0
    ):
        mem_pressure = max(
            0.0,
            min(1.0, 1.0 - environment.available_memory_bytes / environment.total_memory_bytes),
        )

    step_wall_ms = (
        summary.median_step_latency_s * 1000.0
        if summary is not None and summary.median_step_latency_s is not None
        else None
    )
    cpu_prep_ms = (
        summary.median_data_wait_s * 1000.0
        if summary is not None and summary.median_data_wait_s is not None
        else (
            med_lat * 1000.0
            if med_lat is not None and settings.benchmark_mode == "loader"
            else None
        )
    )

    values: dict[str, Any] = {
        "cpu_architecture": _clean_str(environment.machine),
        "cpu_count": environment.cpu_count,
        "effective_cpu_count": environment.effective_cpu_count,
        "total_memory_bytes": environment.total_memory_bytes,
        "available_memory_bytes": environment.available_memory_bytes,
        "cuda_available": environment.cuda_available,
        "gpu_name": gpu_name,
        "gpu_total_memory_bytes": gpu_mem,
        "device_type": device_type,
        "os_name": _normalize_os(environment.platform),
        "multiprocessing_start_method": _clean_str(environment.multiprocessing_start_method),
        "python_version_minor": _minor_version(environment.python_version),
        "torch_version_minor": _minor_version(environment.torch_version),
        "apdo_version": __version__,
        "benchmark_protocol_version": settings.protocol_version,
        "input_kind": settings.input_kind,
        "dataset_size": settings.dataset_size,
        "batch_size": settings.batch_size,
        "expected_batches": expected_batches,
        "measured_batches": measured_batches,
        "full_epoch": resolved_full,
        "coverage_ratio": coverage,
        "sampler_type": sampler_type,
        "drop_last": drop_last,
        "has_custom_collate": has_custom_collate,
        "observed_batch_bytes": observed_batch_bytes,
        "benchmark_mode": settings.benchmark_mode,
        "epochs": settings.epochs,
        "planned_epochs": settings.planned_epochs,
        "planned_sessions": settings.planned_sessions,
        "baseline_sustained_throughput": (
            summary.median_sustained_throughput or summary.median_throughput
            if summary is not None
            else None
        ),
        "baseline_amortized_throughput": (
            summary.median_amortized_throughput if summary is not None else None
        ),
        "baseline_median_batch_latency_s": med_lat,
        "baseline_p95_batch_latency_s": p95_lat,
        "baseline_p99_batch_latency_s": p99_lat,
        "baseline_latency_cv": lat_cv,
        "baseline_tail_p95_p50_ratio": tail_ratio,
        "worker_startup_s": startup_s,
        "worker_shutdown_s": shutdown_s,
        "startup_and_teardown_fraction": startup_frac,
        "first_epoch_wall_s": first_epoch_wall,
        "subsequent_epoch_wall_s": sub_epoch_wall,
        "worker_pids_persisted": worker_pids_persisted,
        "persistent_workers_observed": (
            worker_pids_persisted if baseline.config.persistent_workers else None
        ),
        "stages_instrumented": False,
        "storage_share": None,
        "decode_share": None,
        "transform_share": None,
        "collate_share": None,
        "cpu_preprocessing_ms_per_batch": cpu_prep_ms,
        "data_wait_fraction": diagnostic.data_wait_fraction if diagnostic is not None else None,
        "transfer_fraction": diagnostic.transfer_fraction if diagnostic is not None else None,
        "step_wall_ms": step_wall_ms,
        "cuda_execution_ms": median(cuda_exec_per_batch_ms) if cuda_exec_per_batch_ms else None,
        "sampled_gpu_utilization_percent": None,
        "bottleneck_classification": (
            diagnostic.classification if diagnostic is not None else None
        ),
        "bottleneck_confidence": diagnostic.confidence if diagnostic is not None else None,
        "memory_pressure_fraction": mem_pressure,
    }
    pipeline_sig = (
        getattr(source.template.dataset, "apdo_pipeline_signature", None)
        if source is not None and source.template is not None
        else None
    )
    return _assemble_fingerprint(
        values=values,
        baseline_config=baseline.config,
        pipeline_signature=pipeline_sig if isinstance(pipeline_sig, str) and pipeline_sig else None,
    )


def _assemble_fingerprint(
    *,
    values: dict[str, Any],
    baseline_config: LoaderConfig,
    env_sig: str | None = None,
    workload_sig: str | None = None,
    pipeline_signature: str | None = None,
) -> WorkloadFingerprint:
    missing = tuple(name for name in FINGERPRINT_FEATURE_FIELDS if values.get(name) is None)
    observed_count = len(FINGERPRINT_FEATURE_FIELDS) - len(missing)

    computed_env_sig = env_sig or _hash_dict(
        {
            "cpu_architecture": values.get("cpu_architecture"),
            "effective_cpu_count": values.get("effective_cpu_count"),
            "device_type": values.get("device_type"),
            "gpu_name": values.get("gpu_name"),
            "os_name": values.get("os_name"),
            "multiprocessing_start_method": values.get("multiprocessing_start_method"),
            "python_version_minor": values.get("python_version_minor"),
            "torch_version_minor": values.get("torch_version_minor"),
            "benchmark_protocol_version": values.get("benchmark_protocol_version"),
        }
    )
    workload_sig_payload: dict[str, Any] = {
        "environment_signature": computed_env_sig,
        "benchmark_mode": values.get("benchmark_mode"),
        "dataset_size_bucket": _log_bucket(values.get("dataset_size")),
        "batch_size": values.get("batch_size"),
        "expected_batches_bucket": _log_bucket(values.get("expected_batches")),
        "full_epoch": values.get("full_epoch"),
        "sampler_type": values.get("sampler_type"),
        "baseline_config": baseline_config.to_dict(),
        "latency_ms_bucket": _log_bucket(
            (values.get("baseline_median_batch_latency_s") or 0.0) * 1000.0
        ),
        "bottleneck_classification": values.get("bottleneck_classification"),
    }
    if pipeline_signature is not None:
        workload_sig_payload["pipeline_signature"] = pipeline_signature
    computed_workload_sig = workload_sig or _hash_dict(workload_sig_payload)
    return WorkloadFingerprint(
        schema_version=FINGERPRINT_SCHEMA_VERSION,
        environment_signature=computed_env_sig,
        workload_signature=computed_workload_sig,
        baseline_config=baseline_config,
        missing_features=missing,
        observed_feature_count=observed_count,
        **values,
    )


def _hash_dict(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _log_bucket(value: int | float | None) -> int | None:
    if value is None or not math.isfinite(float(value)) or float(value) <= 0.0:
        return None
    return int(round(math.log2(float(value)) * 2.0))


def _gpu_identity(env: EnvironmentInfo, device_str: str) -> tuple[str | None, int | None]:
    if not device_str.startswith("cuda") or not env.cuda_devices:
        return None, None
    index = 0
    if ":" in device_str:
        try:
            index = int(device_str.split(":", 1)[1])
        except ValueError:
            index = 0
    for gpu in env.cuda_devices:
        if gpu.index == index:
            return gpu.name, gpu.total_memory_bytes
    first = env.cuda_devices[0]
    return first.name, first.total_memory_bytes


def _normalize_os(platform_str: str | None) -> str:
    if not platform_str:
        return sys.platform
    low = platform_str.lower()
    if "windows" in low or low.startswith("win"):
        return "windows"
    if "linux" in low:
        return "linux"
    if "darwin" in low or "macos" in low:
        return "darwin"
    return low.split("-", 1)[0][:32]


def _minor_version(version_str: str | None) -> str | None:
    if not version_str:
        return None
    parts = version_str.split("+", 1)[0].split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return parts[0][:16]


def _stage_share(stages: Any, key: str) -> float | None:
    if not getattr(stages, "instrumented", False):
        return None
    entry = getattr(stages, "stages", {}).get(key)
    if entry is None:
        return None
    val = getattr(entry, "share_of_instrumented_time", None)
    return float(val) if val is not None and math.isfinite(val) else None


def _combined_transform_share(stages: Any) -> float | None:
    if not getattr(stages, "instrumented", False):
        return None
    total = 0.0
    found = False
    for key in ("transform", "augment", "tokenize"):
        share = _stage_share(stages, key)
        if share is not None:
            total += share
            found = True
    return min(1.0, total) if found else None


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped[:128] if stripped else None


def _req_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError(f"{name} must be a non-empty bounded string")
    return value.strip()


def _opt_str(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("expected string or null")
    stripped = value.strip()
    if len(stripped) > 256:
        raise ValueError("string value exceeds 256 character limit")
    return stripped or None


def _req_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _opt_int(value: Any, *, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected integer or null")
    if minimum is not None and value < minimum:
        raise ValueError(f"integer value {value} below minimum {minimum}")
    return value


def _req_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError("expected boolean or null")
    return value


def _opt_float(
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected finite float or null")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError("float value must be finite")
    if minimum is not None and fval < minimum:
        raise ValueError(f"float value {fval} below minimum {minimum}")
    if maximum is not None and fval > maximum:
        raise ValueError(f"float value {fval} above maximum {maximum}")
    return fval
