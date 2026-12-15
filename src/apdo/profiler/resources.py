from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch

from apdo.config import LoaderConfig
from apdo.errors import MemoryLimitExceeded
from apdo.resources import (
    available_cpu_count,
    cuda_memory_snapshot,
    process_pss_bytes,
    process_rss_bytes,
    process_rss_bytes_for_pid,
    sample_gpu_utilization,
    system_memory_bytes,
)

_clock = time.perf_counter


@dataclass(frozen=True, slots=True)
class CudaMemorySummary:
    available: bool
    device_name: str | None
    device_total_bytes: int | None
    start_allocated_bytes: int | None
    end_allocated_bytes: int | None
    peak_allocated_observed_bytes: int | None
    start_reserved_bytes: int | None
    end_reserved_bytes: int | None
    peak_reserved_observed_bytes: int | None
    delta_allocated_bytes: int | None
    global_max_allocated_bytes: int | None
    global_max_reserved_bytes: int | None
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device_name": self.device_name,
            "device_total_bytes": self.device_total_bytes,
            "start_allocated_bytes": self.start_allocated_bytes,
            "end_allocated_bytes": self.end_allocated_bytes,
            "peak_allocated_observed_bytes": self.peak_allocated_observed_bytes,
            "start_reserved_bytes": self.start_reserved_bytes,
            "end_reserved_bytes": self.end_reserved_bytes,
            "peak_reserved_observed_bytes": self.peak_reserved_observed_bytes,
            "delta_allocated_bytes": self.delta_allocated_bytes,
            "global_max_allocated_bytes": self.global_max_allocated_bytes,
            "global_max_reserved_bytes": self.global_max_reserved_bytes,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class ResourceSummary:
    parent_pid: int
    parent_start_rss_bytes: int | None
    parent_end_rss_bytes: int | None
    parent_peak_rss_bytes: int | None
    parent_pss_bytes: int | None
    owned_worker_pids: tuple[int, ...]
    worker_count_configured: int
    worker_count_observed: int
    worker_rss_by_pid: dict[str, int | None]
    worker_pss_by_pid: dict[str, int | None]
    worker_peak_rss_sum_bytes: int | None
    aggregate_rss_upper_bound_bytes: int | None
    aggregate_pss_bytes: int | None
    rss_shared_pages_caveat: str
    epoch_end_rss_bytes: tuple[int | None, ...]
    memory_retained_between_epochs_bytes: int | None
    system_total_bytes: int | None
    system_start_available_bytes: int | None
    system_min_available_bytes: int | None
    peak_system_used_delta_bytes: int | None
    system_memory_pressure_fraction: float | None
    process_cpu_time_s: float | None
    process_cpu_utilization_ratio: float | None
    effective_cpu_count: int
    cuda_memory: CudaMemorySummary | None
    sampled_gpu_utilization_percent: float | None
    gpu_utilization_sample_count: int
    gpu_utilization_note: str
    pressure_signals: tuple[str, ...]
    limit_bytes: int | None
    limit_exceeded: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_pid": self.parent_pid,
            "parent_start_rss_bytes": self.parent_start_rss_bytes,
            "parent_end_rss_bytes": self.parent_end_rss_bytes,
            "parent_peak_rss_bytes": self.parent_peak_rss_bytes,
            "parent_pss_bytes": self.parent_pss_bytes,
            "owned_worker_pids": list(self.owned_worker_pids),
            "worker_count_configured": self.worker_count_configured,
            "worker_count_observed": self.worker_count_observed,
            "worker_rss_by_pid": dict(self.worker_rss_by_pid),
            "worker_pss_by_pid": dict(self.worker_pss_by_pid),
            "worker_peak_rss_sum_bytes": self.worker_peak_rss_sum_bytes,
            "aggregate_rss_upper_bound_bytes": self.aggregate_rss_upper_bound_bytes,
            "aggregate_pss_bytes": self.aggregate_pss_bytes,
            "rss_shared_pages_caveat": self.rss_shared_pages_caveat,
            "epoch_end_rss_bytes": list(self.epoch_end_rss_bytes),
            "memory_retained_between_epochs_bytes": self.memory_retained_between_epochs_bytes,
            "system_total_bytes": self.system_total_bytes,
            "system_start_available_bytes": self.system_start_available_bytes,
            "system_min_available_bytes": self.system_min_available_bytes,
            "peak_system_used_delta_bytes": self.peak_system_used_delta_bytes,
            "system_memory_pressure_fraction": self.system_memory_pressure_fraction,
            "process_cpu_time_s": self.process_cpu_time_s,
            "process_cpu_utilization_ratio": self.process_cpu_utilization_ratio,
            "effective_cpu_count": self.effective_cpu_count,
            "cuda_memory": self.cuda_memory.to_dict() if self.cuda_memory is not None else None,
            "sampled_gpu_utilization_percent": self.sampled_gpu_utilization_percent,
            "gpu_utilization_sample_count": self.gpu_utilization_sample_count,
            "gpu_utilization_note": self.gpu_utilization_note,
            "pressure_signals": list(self.pressure_signals),
            "limit_bytes": self.limit_bytes,
            "limit_exceeded": self.limit_exceeded,
        }


class ProfilerResourceMonitor:
    def __init__(
        self,
        *,
        device: torch.device,
        config: LoaderConfig,
        limit_bytes: int | None = None,
        interval_s: float = 0.05,
    ) -> None:
        self._device = device
        self._config = config
        self._limit_bytes = limit_bytes
        self._interval_s = interval_s
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._started = False
        self._wall_start = _clock()
        self._cpu_start = time.process_time()
        self._total_sys, self._start_avail = system_memory_bytes()
        self._min_avail = self._start_avail
        self._peak_sys_used = 0
        self._start_rss = process_rss_bytes()
        self._peak_parent_rss = self._start_rss
        self._parent_pss = process_pss_bytes()
        self._active_worker_pids: set[int] = set()
        self._all_worker_pids: set[int] = set()
        self._worker_peak_rss: dict[int, int] = {}
        self._worker_peak_pss: dict[int, int] = {}
        self._epoch_end_rss: list[int | None] = []
        self._limit_exceeded = False
        self._worker_restart_observed = False

        self._cuda_start = cuda_memory_snapshot(device)
        self._cuda_peak_alloc = (
            self._cuda_start["allocated_bytes"] if self._cuda_start is not None else None
        )
        self._cuda_peak_res = (
            self._cuda_start["reserved_bytes"] if self._cuda_start is not None else None
        )
        self._gpu_util_samples: list[float] = []

        self._thread = threading.Thread(
            target=self._sample_loop,
            name="apdo-profiler-resource-monitor",
            daemon=True,
        )

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._wall_start = _clock()
        self._cpu_start = time.process_time()
        self._sample_once()
        self._thread.start()

    def register_workers(self, pids: tuple[int, ...], *, restarted: bool = False) -> None:
        with self._lock:
            self._active_worker_pids = {pid for pid in pids if pid > 0}
            self._all_worker_pids.update(self._active_worker_pids)
            if restarted:
                self._worker_restart_observed = True
        self._sample_once()

    def clear_active_workers(self) -> None:
        with self._lock:
            self._active_worker_pids.clear()

    def note_epoch_end(self) -> int | None:
        self._sample_once()
        rss = process_rss_bytes()
        with self._lock:
            self._epoch_end_rss.append(rss)
        return rss

    def raise_if_exceeded(self) -> None:
        with self._lock:
            exceeded = self._limit_exceeded
            observed = self._peak_sys_used
        if exceeded:
            limit_gb = (self._limit_bytes or 0) / 1_000_000_000
            observed_gb = observed / 1_000_000_000
            raise MemoryLimitExceeded(
                f"observed memory increase of {observed_gb:.2f} GB exceeds "
                f"max_ram_gb={limit_gb:.2f}"
            )

    def _sample_once(self) -> None:
        parent_rss = process_rss_bytes()
        parent_pss = process_pss_bytes()
        _, avail = system_memory_bytes()
        cuda_snap = cuda_memory_snapshot(self._device)
        gpu_util = sample_gpu_utilization(self._device)

        with self._lock:
            worker_pids = tuple(self._active_worker_pids)

        worker_rss_now: dict[int, int] = {}
        worker_pss_now: dict[int, int] = {}
        for pid in worker_pids:
            rss = process_rss_bytes_for_pid(pid)
            if rss is not None:
                worker_rss_now[pid] = rss
            pss = process_pss_bytes(pid)
            if pss is not None:
                worker_pss_now[pid] = pss

        with self._lock:
            if parent_rss is not None:
                self._peak_parent_rss = max(self._peak_parent_rss or 0, parent_rss)
            if parent_pss is not None:
                self._parent_pss = max(self._parent_pss or 0, parent_pss)
            for pid, rss in worker_rss_now.items():
                self._worker_peak_rss[pid] = max(self._worker_peak_rss.get(pid, 0), rss)
            for pid, pss in worker_pss_now.items():
                self._worker_peak_pss[pid] = max(self._worker_peak_pss.get(pid, 0), pss)
            if avail is not None:
                if self._min_avail is None or avail < self._min_avail:
                    self._min_avail = avail
                if self._start_avail is not None:
                    used = max(0, self._start_avail - avail)
                    self._peak_sys_used = max(self._peak_sys_used, used)
                    if self._limit_bytes is not None and used > self._limit_bytes:
                        self._limit_exceeded = True
            if cuda_snap is not None:
                alloc = cuda_snap["allocated_bytes"]
                res = cuda_snap["reserved_bytes"]
                if alloc is not None:
                    self._cuda_peak_alloc = max(self._cuda_peak_alloc or 0, alloc)
                if res is not None:
                    self._cuda_peak_res = max(self._cuda_peak_res or 0, res)
            if gpu_util is not None and len(self._gpu_util_samples) < 2000:
                self._gpu_util_samples.append(gpu_util)

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            self._sample_once()

    def stop(self) -> ResourceSummary:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._sample_once()

        wall_s = max(1e-9, _clock() - self._wall_start)
        cpu_time_s = max(0.0, time.process_time() - self._cpu_start)
        end_rss = process_rss_bytes()
        cuda_end = cuda_memory_snapshot(self._device)
        effective_cpus = available_cpu_count()

        with self._lock:
            owned_pids = tuple(sorted(self._all_worker_pids))
            worker_rss_map = {str(pid): self._worker_peak_rss.get(pid) for pid in owned_pids}
            worker_pss_map = {str(pid): self._worker_peak_pss.get(pid) for pid in owned_pids}
            worker_rss_values = [v for v in self._worker_peak_rss.values() if v is not None]
            worker_pss_values = [v for v in self._worker_peak_pss.values() if v is not None]
            worker_rss_sum = sum(worker_rss_values) if worker_rss_values else None
            aggregate_rss = (
                (self._peak_parent_rss or 0) + (worker_rss_sum or 0)
                if self._peak_parent_rss is not None
                else worker_rss_sum
            )
            aggregate_pss = (
                (self._parent_pss or 0) + sum(worker_pss_values)
                if self._parent_pss is not None and (not owned_pids or worker_pss_values)
                else None
            )
            epoch_rss = tuple(self._epoch_end_rss)
            retained = None
            valid_epoch_rss = [val for val in epoch_rss if val is not None]
            if len(valid_epoch_rss) >= 2:
                retained = valid_epoch_rss[-1] - valid_epoch_rss[0]

            sys_pressure: float | None = None
            if self._total_sys and self._min_avail is not None and self._total_sys > 0:
                sys_pressure = max(0.0, min(1.0, 1.0 - (self._min_avail / self._total_sys)))

            cuda_summary: CudaMemorySummary | None = None
            if self._device.type == "cuda":
                if cuda_end is not None or self._cuda_start is not None:
                    dev_name = None
                    try:
                        dev_name = torch.cuda.get_device_name(self._device)
                    except Exception:
                        dev_name = str(self._device)
                    start_alloc = (
                        self._cuda_start["allocated_bytes"]
                        if self._cuda_start is not None
                        else None
                    )
                    end_alloc = cuda_end["allocated_bytes"] if cuda_end is not None else None
                    delta_alloc = (
                        end_alloc - start_alloc
                        if start_alloc is not None and end_alloc is not None
                        else None
                    )
                    cuda_summary = CudaMemorySummary(
                        available=True,
                        device_name=dev_name,
                        device_total_bytes=(
                            cuda_end["device_total_bytes"]
                            if cuda_end is not None
                            else (
                                self._cuda_start["device_total_bytes"]
                                if self._cuda_start is not None
                                else None
                            )
                        ),
                        start_allocated_bytes=start_alloc,
                        end_allocated_bytes=end_alloc,
                        peak_allocated_observed_bytes=self._cuda_peak_alloc,
                        start_reserved_bytes=(
                            self._cuda_start["reserved_bytes"]
                            if self._cuda_start is not None
                            else None
                        ),
                        end_reserved_bytes=(
                            cuda_end["reserved_bytes"] if cuda_end is not None else None
                        ),
                        peak_reserved_observed_bytes=self._cuda_peak_res,
                        delta_allocated_bytes=delta_alloc,
                        global_max_allocated_bytes=(
                            cuda_end["max_allocated_bytes"] if cuda_end is not None else None
                        ),
                        global_max_reserved_bytes=(
                            cuda_end["max_reserved_bytes"] if cuda_end is not None else None
                        ),
                        note=(
                            "CUDA memory was sampled without resetting global PyTorch peak "
                            "memory counters; peak_allocated_observed_bytes reflects sampled "
                            "allocations during profiling."
                        ),
                    )
                else:
                    cuda_summary = CudaMemorySummary(
                        available=False,
                        device_name=None,
                        device_total_bytes=None,
                        start_allocated_bytes=None,
                        end_allocated_bytes=None,
                        peak_allocated_observed_bytes=None,
                        start_reserved_bytes=None,
                        end_reserved_bytes=None,
                        peak_reserved_observed_bytes=None,
                        delta_allocated_bytes=None,
                        global_max_allocated_bytes=None,
                        global_max_reserved_bytes=None,
                        note="CUDA memory statistics were unavailable.",
                    )

            gpu_util_avg = (
                sum(self._gpu_util_samples) / len(self._gpu_util_samples)
                if self._gpu_util_samples
                else None
            )
            gpu_util_note = (
                "Sampled GPU utilization from torch.cuda.utilization (distinct from CUDA "
                "event execution time, GPU memory, and data starvation)."
                if self._gpu_util_samples
                else (
                    "Sampled GPU utilization was unavailable on this environment "
                    "(not reported as zero)."
                )
            )

            pressure_signals = _detect_pressure_signals(
                config=self._config,
                effective_cpus=effective_cpus,
                system_total=self._total_sys,
                system_pressure=sys_pressure,
                peak_sys_used_delta=self._peak_sys_used if self._start_avail is not None else None,
                aggregate_rss=aggregate_rss,
                limit_bytes=self._limit_bytes,
                limit_exceeded=self._limit_exceeded,
                worker_restart=self._worker_restart_observed,
                cuda_summary=cuda_summary,
                cpu_util_ratio=cpu_time_s / wall_s,
            )

            return ResourceSummary(
                parent_pid=os.getpid(),
                parent_start_rss_bytes=self._start_rss,
                parent_end_rss_bytes=end_rss,
                parent_peak_rss_bytes=self._peak_parent_rss,
                parent_pss_bytes=self._parent_pss,
                owned_worker_pids=owned_pids,
                worker_count_configured=self._config.num_workers,
                worker_count_observed=len(owned_pids),
                worker_rss_by_pid=worker_rss_map,
                worker_pss_by_pid=worker_pss_map,
                worker_peak_rss_sum_bytes=worker_rss_sum,
                aggregate_rss_upper_bound_bytes=aggregate_rss,
                aggregate_pss_bytes=aggregate_pss,
                rss_shared_pages_caveat=(
                    "Summed parent + worker RSS is an upper bound because copy-on-write and "
                    "shared library pages can be counted across multiple processes. Linux PSS "
                    "(when available) apportions shared pages."
                ),
                epoch_end_rss_bytes=epoch_rss,
                memory_retained_between_epochs_bytes=retained,
                system_total_bytes=self._total_sys,
                system_start_available_bytes=self._start_avail,
                system_min_available_bytes=self._min_avail,
                peak_system_used_delta_bytes=(
                    self._peak_sys_used if self._start_avail is not None else None
                ),
                system_memory_pressure_fraction=sys_pressure,
                process_cpu_time_s=cpu_time_s,
                process_cpu_utilization_ratio=cpu_time_s / wall_s,
                effective_cpu_count=effective_cpus,
                cuda_memory=cuda_summary,
                sampled_gpu_utilization_percent=gpu_util_avg,
                gpu_utilization_sample_count=len(self._gpu_util_samples),
                gpu_utilization_note=gpu_util_note,
                pressure_signals=pressure_signals,
                limit_bytes=self._limit_bytes,
                limit_exceeded=self._limit_exceeded,
            )


def _detect_pressure_signals(
    *,
    config: LoaderConfig,
    effective_cpus: int,
    system_total: int | None,
    system_pressure: float | None,
    peak_sys_used_delta: int | None,
    aggregate_rss: int | None,
    limit_bytes: int | None,
    limit_exceeded: bool,
    worker_restart: bool,
    cuda_summary: CudaMemorySummary | None,
    cpu_util_ratio: float,
) -> tuple[str, ...]:
    signals: list[str] = []
    if config.num_workers > effective_cpus:
        signals.append("excessive_worker_count")
        signals.append("cpu_oversubscription")
    if (
        config.num_workers > 0
        and config.prefetch_factor is not None
        and config.prefetch_factor * config.num_workers >= 32
    ):
        signals.append("excessive_prefetching")
    if limit_exceeded or (
        limit_bytes is not None
        and aggregate_rss is not None
        and aggregate_rss >= limit_bytes * 0.90
    ):
        signals.append("memory_pressure")
    if system_pressure is not None and system_pressure >= 0.85:
        own_share = (
            aggregate_rss / system_total
            if aggregate_rss is not None and system_total is not None and system_total > 0
            else 0.0
        )
        critically_low_host = system_pressure >= 0.93 and (
            own_share >= 0.25
            or (peak_sys_used_delta is not None and peak_sys_used_delta >= 1024 * 1024 * 1024)
        )
        if own_share >= 0.40 or critically_low_host:
            signals.append("memory_pressure")
        else:
            signals.append("host_memory_pressure_external")
    if worker_restart:
        signals.append("worker_restart")
    if (
        cuda_summary is not None
        and cuda_summary.available
        and cuda_summary.device_total_bytes
        and cuda_summary.peak_reserved_observed_bytes is not None
        and cuda_summary.peak_reserved_observed_bytes >= cuda_summary.device_total_bytes * 0.90
    ):
        signals.append("cuda_memory_pressure")
    if cpu_util_ratio > effective_cpus * 0.95 and config.num_workers > 0:
        signals.append("cpu_oversubscription")
    return tuple(dict.fromkeys(signals))
