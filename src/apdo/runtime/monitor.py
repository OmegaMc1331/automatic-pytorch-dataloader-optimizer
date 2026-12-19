from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
import platform
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

from apdo._version import __version__
from apdo.config import BENCHMARK_PROTOCOL_VERSION, LoaderConfig
from apdo.loader import count_batch_samples
from apdo.predictive.fingerprint import FINGERPRINT_SCHEMA_VERSION, WorkloadFingerprint
from apdo.profiler.stats import BatchLatencyStats, BoundedLatencyCollector
from apdo.resources import (
    EnvironmentInfo,
    available_cpu_count,
    cuda_memory_snapshot,
    process_rss_bytes,
    process_rss_bytes_for_pid,
    sample_gpu_utilization,
    system_memory_bytes,
)

_clock = time.perf_counter


def extract_worker_pids(iterator: Any) -> tuple[int, ...]:
    workers = getattr(iterator, "_workers", None)
    if not workers:
        return ()
    pids: list[int] = []
    for worker in workers:
        pid = getattr(worker, "pid", None)
        if isinstance(pid, int) and pid > 0:
            pids.append(pid)
    return tuple(sorted(set(pids)))


def _fast_batch_samples(
    batch: Any,
    *,
    unbatched: bool,
    sample_count_fn: Callable[[Any], int] | None,
) -> int:
    if unbatched:
        return 1
    if sample_count_fn is not None:
        return count_batch_samples(batch, unbatched=False, fn=sample_count_fn)
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0]) if batch.ndim > 0 else 1
    if isinstance(batch, (tuple, list)) and batch and isinstance(batch[0], torch.Tensor):
        first = batch[0]
        return int(first.shape[0]) if first.ndim > 0 else 1
    return count_batch_samples(batch, unbatched=False, fn=None)


def _estimate_batch_bytes(batch: Any, depth: int = 0) -> int | None:
    if depth > 4:
        return None
    if isinstance(batch, torch.Tensor):
        return int(batch.element_size() * batch.nelement())
    if isinstance(batch, (tuple, list)):
        total = 0
        found = False
        for item in batch[:8]:
            size = _estimate_batch_bytes(item, depth + 1)
            if size is not None:
                total += size
                found = True
        return total if found else None
    if isinstance(batch, dict):
        total = 0
        found = False
        for item in list(batch.values())[:8]:
            size = _estimate_batch_bytes(item, depth + 1)
            if size is not None:
                total += size
                found = True
        return total if found else None
    return None


@dataclass(frozen=True, slots=True)
class EpochMetrics:
    epoch: int
    config: LoaderConfig
    batches_processed: int
    samples_processed: int
    optimizer_steps_recorded: int
    explicit_step_timing: bool
    epoch_wall_s: float
    iterator_init_s: float
    first_batch_s: float | None
    worker_startup_estimate_s: float | None
    teardown_s: float
    total_data_wait_s: float
    total_step_time_s: float
    data_wait_fraction: float | None
    sample_throughput: float | None
    loader_throughput: float | None
    batch_latency: BatchLatencyStats
    step_latency_mean_s: float | None
    monitoring_overhead_s: float
    observed_batch_bytes: int | None
    host_memory_pressure_fraction: float | None
    parent_peak_rss_bytes: int | None
    worker_peak_rss_sum_bytes: int | None
    owned_worker_pids: tuple[int, ...]
    process_cpu_utilization_ratio: float | None
    cuda_allocated_bytes: int | None
    cuda_reserved_bytes: int | None
    gpu_utilization_percent: float | None
    measurement_provenance: dict[str, str]
    completed_cleanly: bool
    interrupted_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "config": self.config.to_dict(),
            "batches_processed": self.batches_processed,
            "samples_processed": self.samples_processed,
            "optimizer_steps_recorded": self.optimizer_steps_recorded,
            "explicit_step_timing": self.explicit_step_timing,
            "epoch_wall_s": self.epoch_wall_s,
            "iterator_init_s": self.iterator_init_s,
            "first_batch_s": self.first_batch_s,
            "worker_startup_estimate_s": self.worker_startup_estimate_s,
            "teardown_s": self.teardown_s,
            "total_data_wait_s": self.total_data_wait_s,
            "total_step_time_s": self.total_step_time_s,
            "data_wait_fraction": self.data_wait_fraction,
            "sample_throughput": self.sample_throughput,
            "loader_throughput": self.loader_throughput,
            "batch_latency": self.batch_latency.to_dict(),
            "step_latency_mean_s": self.step_latency_mean_s,
            "monitoring_overhead_s": self.monitoring_overhead_s,
            "observed_batch_bytes": self.observed_batch_bytes,
            "host_memory_pressure_fraction": self.host_memory_pressure_fraction,
            "parent_peak_rss_bytes": self.parent_peak_rss_bytes,
            "worker_peak_rss_sum_bytes": self.worker_peak_rss_sum_bytes,
            "owned_worker_pids": list(self.owned_worker_pids),
            "process_cpu_utilization_ratio": self.process_cpu_utilization_ratio,
            "cuda_allocated_bytes": self.cuda_allocated_bytes,
            "cuda_reserved_bytes": self.cuda_reserved_bytes,
            "gpu_utilization_percent": self.gpu_utilization_percent,
            "measurement_provenance": dict(self.measurement_provenance),
            "completed_cleanly": self.completed_cleanly,
            "interrupted_reason": self.interrupted_reason,
        }


class _LightweightResourceSampler:
    def __init__(
        self,
        *,
        device: torch.device,
        interval_s: float = 0.25,
        enabled: bool = True,
        enable_gpu_util: bool = False,
    ) -> None:
        self._device = device
        self._interval_s = max(0.05, interval_s)
        self._enabled = enabled
        self._enable_gpu_util = enable_gpu_util and device.type == "cuda"
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._wall_start = 0.0
        self._cpu_start = 0.0
        self._peak_parent_rss: int | None = None
        self._worker_pids: set[int] = set()
        self._worker_peak_rss: dict[int, int] = {}
        self._max_mem_pressure: float | None = None
        self._gpu_utils: list[float] = []
        self._cuda_alloc: int | None = None
        self._cuda_reserved: int | None = None

    def register_worker_pids(self, pids: tuple[int, ...]) -> None:
        if not pids:
            return
        with self._lock:
            self._worker_pids.update(pids)

    def _sample_once(self) -> None:
        rss = process_rss_bytes()
        total_sys, avail_sys = system_memory_bytes()
        pressure = (
            max(0.0, min(1.0, 1.0 - (avail_sys / total_sys)))
            if total_sys and avail_sys is not None and total_sys > 0
            else None
        )
        with self._lock:
            if rss is not None and (self._peak_parent_rss is None or rss > self._peak_parent_rss):
                self._peak_parent_rss = rss
            if pressure is not None and (
                self._max_mem_pressure is None or pressure > self._max_mem_pressure
            ):
                self._max_mem_pressure = pressure
            pids = list(self._worker_pids)

        for pid in pids:
            w_rss = process_rss_bytes_for_pid(pid)
            if w_rss is not None:
                with self._lock:
                    prev = self._worker_peak_rss.get(pid)
                    if prev is None or w_rss > prev:
                        self._worker_peak_rss[pid] = w_rss

        if self._enable_gpu_util:
            util = sample_gpu_utilization(self._device)
            if util is not None:
                with self._lock:
                    self._gpu_utils.append(float(util))

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self._sample_once()
            except Exception:
                break

    def start(self) -> None:
        self._wall_start = _clock()
        self._cpu_start = time.process_time()
        if not self._enabled:
            return
        with contextlib.suppress(Exception):
            self._sample_once()
        self._thread = threading.Thread(
            target=self._loop, name="apdo-runtime-resource", daemon=True
        )
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._enabled:
            with contextlib.suppress(Exception):
                self._sample_once()
        wall_elapsed = max(_clock() - self._wall_start, 1e-9)
        cpu_elapsed = max(0.0, time.process_time() - self._cpu_start)
        cpu_count = max(1, available_cpu_count())
        cpu_ratio = min(1.0, cpu_elapsed / (wall_elapsed * cpu_count))

        if self._device.type == "cuda" and torch.cuda.is_available():
            snap = cuda_memory_snapshot(self._device)
            self._cuda_alloc = snap.get("allocated_bytes")
            self._cuda_reserved = snap.get("reserved_bytes")

        with self._lock:
            worker_pids = tuple(sorted(self._worker_pids))
            worker_peak_sum = sum(self._worker_peak_rss.values()) if self._worker_peak_rss else None
            gpu_util = sum(self._gpu_utils) / len(self._gpu_utils) if self._gpu_utils else None
            return {
                "host_memory_pressure_fraction": self._max_mem_pressure,
                "parent_peak_rss_bytes": self._peak_parent_rss,
                "worker_peak_rss_sum_bytes": worker_peak_sum,
                "owned_worker_pids": worker_pids,
                "process_cpu_utilization_ratio": cpu_ratio if self._enabled else None,
                "cuda_allocated_bytes": self._cuda_alloc,
                "cuda_reserved_bytes": self._cuda_reserved,
                "gpu_utilization_percent": gpu_util,
            }


class MonitoredEpochLoader:
    """Thin iterator wrapper observing actual training DataLoader batches with minimal overhead."""

    def __init__(
        self,
        *,
        loader: DataLoader,
        epoch: int,
        config: LoaderConfig,
        device: torch.device,
        unbatched: bool,
        sample_count_fn: Callable[[Any], int] | None,
        max_latency_samples: int,
        resource_interval_s: float,
        enable_resource_monitor: bool,
        enable_gpu_utilization: bool,
        seed: int,
    ) -> None:
        self._loader = loader
        self._epoch = epoch
        self._config = config
        self._device = device
        self._unbatched = unbatched
        self._sample_count_fn = sample_count_fn
        self._collector = BoundedLatencyCollector(
            max_samples=max_latency_samples,
            seed=seed + epoch,
        )
        self._sampler = _LightweightResourceSampler(
            device=device,
            interval_s=resource_interval_s,
            enabled=enable_resource_monitor,
            enable_gpu_util=enable_gpu_utilization,
        )
        self._epoch_start = _clock()
        self._iterator_init_s = 0.0
        self._first_batch_s: float | None = None
        self._total_data_wait_s = 0.0
        self._inferred_step_time_s = 0.0
        self._explicit_step_time_s = 0.0
        self._explicit_step_count = 0
        self._monitoring_overhead_s = 0.0
        self._batches = 0
        self._samples = 0
        self._observed_batch_bytes: int | None = None
        self._exhausted = False
        self._iterated = False
        self._active_iterator: Any = None
        self._sampler.start()

    @property
    def dataloader(self) -> DataLoader:
        return self._loader

    @property
    def config(self) -> LoaderConfig:
        return self._config

    @property
    def epoch(self) -> int:
        return self._epoch

    def __len__(self) -> int:
        return len(self._loader)

    def record_step(self, duration_s: float | None = None, *, steps: int = 1) -> None:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self._explicit_step_count += int(steps)
        if duration_s is not None and math.isfinite(duration_s) and duration_s >= 0.0:
            self._explicit_step_time_s += float(duration_s)

    def __iter__(self) -> Iterator[Any]:
        self._iterated = True
        t_init0 = _clock()
        raw_iter = iter(self._loader)
        t_init1 = _clock()
        self._iterator_init_s += max(0.0, t_init1 - t_init0)
        self._active_iterator = raw_iter
        pids = extract_worker_pids(raw_iter)
        if pids:
            self._sampler.register_worker_pids(pids)

        unbatched = self._unbatched
        sample_fn = self._sample_count_fn
        collector = self._collector
        last_yield_end: float | None = None
        first_batch_done = False

        try:
            while True:
                t_fetch0 = _clock()
                if last_yield_end is not None:
                    self._inferred_step_time_s += max(0.0, t_fetch0 - last_yield_end)
                try:
                    batch = next(raw_iter)
                except StopIteration:
                    self._exhausted = True
                    break
                t_fetch1 = _clock()
                fetch_s = max(0.0, t_fetch1 - t_fetch0)

                t_mon0 = _clock()
                if not first_batch_done:
                    first_batch_done = True
                    self._first_batch_s = fetch_s
                    if not pids:
                        pids = extract_worker_pids(raw_iter)
                        if pids:
                            self._sampler.register_worker_pids(pids)
                    self._observed_batch_bytes = _estimate_batch_bytes(batch)
                else:
                    collector.add(fetch_s)
                self._total_data_wait_s += fetch_s
                self._batches += 1
                self._samples += _fast_batch_samples(
                    batch, unbatched=unbatched, sample_count_fn=sample_fn
                )
                t_mon1 = _clock()
                self._monitoring_overhead_s += max(0.0, t_mon1 - t_mon0)
                last_yield_end = t_mon1
                yield batch
        finally:
            if not self._config.persistent_workers and self._active_iterator is not None:
                shutdown = getattr(self._active_iterator, "_shutdown_workers", None)
                if callable(shutdown):
                    with contextlib.suppress(Exception):
                        shutdown()
            self._active_iterator = None

    def finalize(self, *, interrupted_reason: str | None = None) -> EpochMetrics:
        t_td0 = _clock()
        if not self._config.persistent_workers and self._active_iterator is not None:
            shutdown = getattr(self._active_iterator, "_shutdown_workers", None)
            if callable(shutdown):
                with contextlib.suppress(Exception):
                    shutdown()
            self._active_iterator = None
        teardown_s = max(0.0, _clock() - t_td0)

        t_mon0 = _clock()
        res = self._sampler.stop()
        epoch_wall_s = max(_clock() - self._epoch_start, 1e-9)

        # If only 1 batch was seen, add first_batch_s to collector so stats aren't empty
        if self._batches == 1 and self._first_batch_s is not None and self._collector.count == 0:
            self._collector.add(self._first_batch_s)

        stats = self._collector.summarize(
            samples_processed=self._samples,
            elapsed_s=max(self._total_data_wait_s, 1e-9) if self._batches > 0 else None,
        )

        explicit_step = self._explicit_step_count > 0
        total_step_s = (
            self._explicit_step_time_s
            if explicit_step and self._explicit_step_time_s > 0.0
            else self._inferred_step_time_s
        )
        steps_recorded = self._explicit_step_count if explicit_step else self._batches
        step_mean = (total_step_s / steps_recorded) if steps_recorded > 0 else None

        total_loader_wait_s = self._iterator_init_s + self._total_data_wait_s
        active_loop_s = total_loader_wait_s + total_step_s
        data_wait_fraction = (
            min(1.0, max(0.0, total_loader_wait_s / active_loop_s))
            if active_loop_s > 1e-9 and self._batches > 0
            else None
        )
        sample_throughput = (
            self._samples / epoch_wall_s if self._samples > 0 and epoch_wall_s > 0.0 else None
        )
        loader_throughput = (
            self._samples / self._total_data_wait_s
            if self._samples > 0 and self._total_data_wait_s > 1e-9
            else None
        )

        worker_startup_est: float | None = None
        if self._first_batch_s is not None:
            steady = stats.median_s if stats.median_s is not None else 0.0
            worker_startup_est = max(
                0.0, self._iterator_init_s + max(0.0, self._first_batch_s - steady)
            )

        completed_cleanly = interrupted_reason is None and self._iterated and self._exhausted
        if interrupted_reason is None and self._iterated and not self._exhausted:
            interrupted_reason = "early_exit"

        provenance = {
            "epoch_wall_s": "directly_observed",
            "batch_latency": "directly_observed" if self._batches > 0 else "unavailable",
            "sample_throughput": "directly_observed"
            if sample_throughput is not None
            else "unavailable",
            "worker_startup_estimate_s": (
                "estimated" if worker_startup_est is not None else "unavailable"
            ),
            "total_step_time_s": (
                "directly_observed"
                if explicit_step and self._explicit_step_time_s > 0.0
                else ("estimated" if self._batches > 1 else "unavailable")
            ),
            "optimizer_steps_recorded": "directly_observed" if explicit_step else "estimated",
            "data_wait_fraction": (
                "directly_observed"
                if explicit_step and data_wait_fraction is not None
                else ("estimated" if data_wait_fraction is not None else "unavailable")
            ),
            "host_memory_pressure_fraction": (
                "directly_observed"
                if res["host_memory_pressure_fraction"] is not None
                else "unavailable"
            ),
            "worker_peak_rss_sum_bytes": (
                "directly_observed"
                if res["worker_peak_rss_sum_bytes"] is not None
                else "unavailable"
            ),
            "process_cpu_utilization_ratio": (
                "directly_observed"
                if res["process_cpu_utilization_ratio"] is not None
                else "unavailable"
            ),
            "cuda_memory": (
                "directly_observed" if res["cuda_allocated_bytes"] is not None else "unavailable"
            ),
            "gpu_utilization_percent": (
                "directly_observed" if res["gpu_utilization_percent"] is not None else "unavailable"
            ),
        }
        self._monitoring_overhead_s += max(0.0, _clock() - t_mon0)

        return EpochMetrics(
            epoch=self._epoch,
            config=self._config,
            batches_processed=self._batches,
            samples_processed=self._samples,
            optimizer_steps_recorded=steps_recorded,
            explicit_step_timing=explicit_step,
            epoch_wall_s=epoch_wall_s,
            iterator_init_s=self._iterator_init_s,
            first_batch_s=self._first_batch_s,
            worker_startup_estimate_s=worker_startup_est,
            teardown_s=teardown_s,
            total_data_wait_s=self._total_data_wait_s,
            total_step_time_s=total_step_s,
            data_wait_fraction=data_wait_fraction,
            sample_throughput=sample_throughput,
            loader_throughput=loader_throughput,
            batch_latency=stats,
            step_latency_mean_s=step_mean,
            monitoring_overhead_s=self._monitoring_overhead_s,
            observed_batch_bytes=self._observed_batch_bytes,
            host_memory_pressure_fraction=res["host_memory_pressure_fraction"],
            parent_peak_rss_bytes=res["parent_peak_rss_bytes"],
            worker_peak_rss_sum_bytes=res["worker_peak_rss_sum_bytes"],
            owned_worker_pids=res["owned_worker_pids"],
            process_cpu_utilization_ratio=res["process_cpu_utilization_ratio"],
            cuda_allocated_bytes=res["cuda_allocated_bytes"],
            cuda_reserved_bytes=res["cuda_reserved_bytes"],
            gpu_utilization_percent=res["gpu_utilization_percent"],
            measurement_provenance=provenance,
            completed_cleanly=completed_cleanly,
            interrupted_reason=interrupted_reason,
        )


def _minor_version(raw: str) -> str:
    parts = raw.split("+")[0].split(".")
    if len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return raw


def extract_fingerprint_from_runtime(
    *,
    epoch_metrics: EpochMetrics,
    environment: EnvironmentInfo,
    device: torch.device,
    input_kind: str,
    dataset_size: int | None,
    batch_size: int | None,
    expected_batches: int | None,
    sampler_type: str | None,
    drop_last: bool | None,
    has_custom_collate: bool | None,
    planned_epochs: int | None,
) -> WorkloadFingerprint:
    gpu_name: str | None = None
    gpu_total_mem: int | None = None
    if device.type == "cuda" and environment.cuda_devices:
        idx = device.index if device.index is not None else 0
        chosen = next(
            (g for g in environment.cuda_devices if g.index == idx),
            environment.cuda_devices[0],
        )
        gpu_name = chosen.name
        gpu_total_mem = chosen.total_memory_bytes

    total_sys, avail_sys = system_memory_bytes()
    mp_method = mp.get_start_method(allow_none=True) or (
        "spawn" if sys.platform == "win32" else "fork"
    )

    stats = epoch_metrics.batch_latency
    dwf = epoch_metrics.data_wait_fraction
    bottleneck_class = "unknown"
    if dwf is not None:
        if dwf < 0.12:
            bottleneck_class = "compute_bound"
        elif (
            epoch_metrics.worker_startup_estimate_s is not None
            and epoch_metrics.epoch_wall_s > 0.0
            and (epoch_metrics.worker_startup_estimate_s / epoch_metrics.epoch_wall_s) >= 0.35
        ):
            bottleneck_class = "worker_startup_bound"
        elif dwf >= 0.45:
            bottleneck_class = "data_loading_bound"
        else:
            bottleneck_class = "mixed"

    startup_frac: float | None = None
    if epoch_metrics.worker_startup_estimate_s is not None and epoch_metrics.epoch_wall_s > 0.0:
        startup_frac = min(
            1.0,
            max(
                0.0,
                (epoch_metrics.worker_startup_estimate_s + epoch_metrics.teardown_s)
                / epoch_metrics.epoch_wall_s,
            ),
        )

    coverage = (
        min(1.0, epoch_metrics.batches_processed / expected_batches)
        if expected_batches and expected_batches > 0
        else None
    )
    payload: dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA_VERSION,
        "cpu_architecture": platform.machine() or environment.machine,
        "cpu_count": environment.cpu_count,
        "effective_cpu_count": available_cpu_count(),
        "total_memory_bytes": total_sys,
        "available_memory_bytes": avail_sys,
        "cuda_available": environment.cuda_available,
        "gpu_name": gpu_name,
        "gpu_total_memory_bytes": gpu_total_mem,
        "device_type": device.type,
        "os_name": platform.system(),
        "multiprocessing_start_method": mp_method,
        "python_version_minor": _minor_version(platform.python_version()),
        "torch_version_minor": _minor_version(torch.__version__),
        "apdo_version": __version__,
        "benchmark_protocol_version": BENCHMARK_PROTOCOL_VERSION,
        "input_kind": input_kind,
        "dataset_size": dataset_size,
        "batch_size": batch_size,
        "expected_batches": expected_batches,
        "measured_batches": epoch_metrics.batches_processed,
        "full_epoch": epoch_metrics.completed_cleanly,
        "coverage_ratio": coverage,
        "sampler_type": sampler_type,
        "drop_last": drop_last,
        "has_custom_collate": has_custom_collate,
        "observed_batch_bytes": epoch_metrics.observed_batch_bytes,
        "baseline_config": epoch_metrics.config.to_dict(),
        "benchmark_mode": "training" if epoch_metrics.total_step_time_s > 0.0 else "loader",
        "epochs": 1,
        "planned_epochs": planned_epochs,
        "planned_sessions": 1,
        "baseline_sustained_throughput": (
            stats.throughput_samples_per_s or epoch_metrics.loader_throughput
        ),
        "baseline_amortized_throughput": epoch_metrics.sample_throughput,
        "baseline_median_batch_latency_s": stats.median_s,
        "baseline_p95_batch_latency_s": stats.p95_s,
        "baseline_p99_batch_latency_s": stats.p99_s,
        "baseline_latency_cv": stats.cv,
        "baseline_tail_p95_p50_ratio": stats.tail_ratio_p95_p50,
        "worker_startup_s": epoch_metrics.worker_startup_estimate_s,
        "worker_shutdown_s": epoch_metrics.teardown_s,
        "startup_and_teardown_fraction": startup_frac,
        "first_epoch_wall_s": epoch_metrics.epoch_wall_s,
        "subsequent_epoch_wall_s": None,
        "worker_pids_persisted": None,
        "persistent_workers_observed": epoch_metrics.config.persistent_workers,
        "stages_instrumented": False,
        "storage_share": None,
        "decode_share": None,
        "transform_share": None,
        "collate_share": None,
        "cpu_preprocessing_ms_per_batch": (
            stats.median_s * 1000.0 if stats.median_s is not None else None
        ),
        "data_wait_fraction": dwf,
        "transfer_fraction": None,
        "step_wall_ms": (
            epoch_metrics.step_latency_mean_s * 1000.0
            if epoch_metrics.step_latency_mean_s is not None
            else None
        ),
        "cuda_execution_ms": None,
        "sampled_gpu_utilization_percent": epoch_metrics.gpu_utilization_percent,
        "bottleneck_classification": bottleneck_class,
        "bottleneck_confidence": "low",
        "memory_pressure_fraction": epoch_metrics.host_memory_pressure_fraction,
    }
    return WorkloadFingerprint.from_dict(payload)
