from __future__ import annotations

import contextlib
import gc
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil
import torch


class ResourceMonitor:
    def __init__(self, *, sample_interval_s: float = 1.0, monitor_gpu: bool = True) -> None:
        self.sample_interval_s = sample_interval_s
        self.monitor_gpu = monitor_gpu and torch.cuda.is_available()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.cpu_rss_mb_samples: list[float] = []
        self.gpu_util_samples: list[float] = []
        self._proc = psutil.Process()

    def _sample_once(self) -> None:
        try:
            rss = self._proc.memory_info().rss
            for child in self._proc.children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    rss += child.memory_info().rss
            self.cpu_rss_mb_samples.append(rss / (1024 * 1024))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

        if self.monitor_gpu:
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                    close_fds=True,
                    creationflags=creationflags,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    val = float(proc.stdout.strip().splitlines()[0].strip())
                    self.gpu_util_samples.append(val)
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.sample_interval_s)

    def start(self) -> None:
        self.cpu_rss_mb_samples.clear()
        self.gpu_util_samples.clear()
        if self.monitor_gpu:
            torch.cuda.reset_peak_memory_stats()
        self._stop.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._sample_once()
        gpu_alloc_mb: float | None = None
        gpu_reserved_mb: float | None = None
        if self.monitor_gpu:
            gpu_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            gpu_reserved_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
        return {
            "peak_cpu_rss_mb": round(max(self.cpu_rss_mb_samples), 2)
            if self.cpu_rss_mb_samples
            else None,
            "mean_cpu_rss_mb": round(statistics.mean(self.cpu_rss_mb_samples), 2)
            if self.cpu_rss_mb_samples
            else None,
            "peak_gpu_allocated_mb": gpu_alloc_mb,
            "peak_gpu_reserved_mb": gpu_reserved_mb,
            "gpu_utilization_pct_mean": round(statistics.mean(self.gpu_util_samples), 2)
            if self.gpu_util_samples
            else None,
            "gpu_utilization_pct_median": round(statistics.median(self.gpu_util_samples), 2)
            if self.gpu_util_samples
            else None,
            "gpu_utilization_samples": len(self.gpu_util_samples),
        }


@dataclass
class EpochTiming:
    epoch: int
    epoch_duration_s: float
    worker_startup_s: float
    worker_shutdown_s: float
    data_wait_total_s: float
    batch_fetch_mean_ms: float
    batch_fetch_median_ms: float
    batch_fetch_p95_ms: float
    samples: int
    optimizer_steps: int
    dataloader_throughput_samples_s: float
    training_throughput_samples_s: float
    padded_tokens: int | None = None
    unpadded_tokens: int | None = None


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def run_timed_epochs(
    *,
    loader: torch.utils.data.DataLoader,
    epochs: int,
    step_fn: Any,
    device: torch.device,
    sample_count_fn: Any,
    token_count_fn: Any | None = None,
) -> dict[str, Any]:
    monitor = ResourceMonitor(monitor_gpu=(device.type == "cuda"))
    monitor.start()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_run_start = time.perf_counter()

    epoch_records: list[EpochTiming] = []
    total_samples = 0
    total_steps = 0
    total_padded_tokens = 0
    total_unpadded_tokens = 0
    last_loss: float | None = None

    for epoch_idx in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_epoch_start = time.perf_counter()

        t_iter_start = time.perf_counter()
        iterator = iter(loader)
        batch_fetch_s: list[float] = []
        epoch_samples = 0
        epoch_steps = 0
        epoch_padded = 0
        epoch_unpadded = 0
        first_batch_done = False
        worker_startup_s = 0.0

        while True:
            t_b0 = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                break
            t_b1 = time.perf_counter()
            if not first_batch_done:
                worker_startup_s = t_b1 - t_iter_start
                first_batch_done = True
            else:
                batch_fetch_s.append(t_b1 - t_b0)

            n_samples = int(sample_count_fn(batch))
            epoch_samples += n_samples
            if token_count_fn is not None:
                padded, unpadded = token_count_fn(batch)
                epoch_padded += int(padded)
                epoch_unpadded += int(unpadded)

            loss_val = step_fn(batch)
            if loss_val is not None:
                last_loss = float(loss_val)
            epoch_steps += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_shutdown_start = time.perf_counter()
        del iterator
        gc.collect()
        t_epoch_end = time.perf_counter()
        worker_shutdown_s = t_epoch_end - t_shutdown_start
        epoch_duration_s = t_epoch_end - t_epoch_start

        data_wait_total_s = worker_startup_s + sum(batch_fetch_s)
        fetch_ms = [v * 1000.0 for v in batch_fetch_s]
        dl_throughput = epoch_samples / data_wait_total_s if data_wait_total_s > 0 else 0.0
        train_throughput = epoch_samples / epoch_duration_s if epoch_duration_s > 0 else 0.0

        epoch_records.append(
            EpochTiming(
                epoch=epoch_idx,
                epoch_duration_s=round(epoch_duration_s, 4),
                worker_startup_s=round(worker_startup_s, 4),
                worker_shutdown_s=round(worker_shutdown_s, 4),
                data_wait_total_s=round(data_wait_total_s, 4),
                batch_fetch_mean_ms=round(statistics.mean(fetch_ms), 3) if fetch_ms else 0.0,
                batch_fetch_median_ms=round(statistics.median(fetch_ms), 3) if fetch_ms else 0.0,
                batch_fetch_p95_ms=round(percentile(fetch_ms, 95.0), 3) if fetch_ms else 0.0,
                samples=epoch_samples,
                optimizer_steps=epoch_steps,
                dataloader_throughput_samples_s=round(dl_throughput, 2),
                training_throughput_samples_s=round(train_throughput, 2),
                padded_tokens=epoch_padded if token_count_fn is not None else None,
                unpadded_tokens=epoch_unpadded if token_count_fn is not None else None,
            )
        )
        total_samples += epoch_samples
        total_steps += epoch_steps
        total_padded_tokens += epoch_padded
        total_unpadded_tokens += epoch_unpadded

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_cleanup_start = time.perf_counter()
    del loader
    gc.collect()
    t_run_end = time.perf_counter()

    resources = monitor.stop()
    full_duration_s = t_run_end - t_run_start
    total_data_wait_s = sum(e.data_wait_total_s for e in epoch_records)
    return {
        "full_training_duration_s": round(full_duration_s, 4),
        "loader_final_cleanup_s": round(t_run_end - t_cleanup_start, 4),
        "mean_epoch_duration_s": round(
            statistics.mean(e.epoch_duration_s for e in epoch_records), 4
        )
        if epoch_records
        else 0.0,
        "total_samples": total_samples,
        "total_optimizer_steps": total_steps,
        "overall_training_throughput_samples_s": round(total_samples / full_duration_s, 2)
        if full_duration_s > 0
        else 0.0,
        "overall_dataloader_throughput_samples_s": round(total_samples / total_data_wait_s, 2)
        if total_data_wait_s > 0
        else 0.0,
        "mean_worker_startup_s": round(
            statistics.mean(e.worker_startup_s for e in epoch_records), 4
        )
        if epoch_records
        else 0.0,
        "mean_worker_shutdown_s": round(
            statistics.mean(e.worker_shutdown_s for e in epoch_records), 4
        )
        if epoch_records
        else 0.0,
        "mean_batch_fetch_ms": round(
            statistics.mean(e.batch_fetch_mean_ms for e in epoch_records), 3
        )
        if epoch_records
        else 0.0,
        "total_padded_tokens": total_padded_tokens if token_count_fn is not None else None,
        "total_unpadded_tokens": total_unpadded_tokens if token_count_fn is not None else None,
        "final_loss": round(last_loss, 6) if last_loss is not None else None,
        "resources": resources,
        "epochs": [asdict(e) for e in epoch_records],
    }


def compute_economics(
    *,
    baseline_durations_s: list[float],
    recommended_durations_s: list[float],
    optimization_cost_s: float,
    retained_initial_config: bool,
    validation_status: str,
    epochs_per_run: int,
) -> dict[str, Any]:
    mean_base = statistics.mean(baseline_durations_s)
    mean_rec = statistics.mean(recommended_durations_s)
    median_base = statistics.median(baseline_durations_s)
    median_rec = statistics.median(recommended_durations_s)

    if retained_initial_config:
        gross_mean = 0.0
        gross_median = 0.0
        net_mean = -optimization_cost_s
        net_median = -optimization_cost_s
        savings_per_epoch = 0.0
        break_even_epochs: float | None = None
        if validation_status in ("not_needed", "inconclusive", "not_possible", "regression"):
            classification = (
                "NO_CONFIRMED_IMPROVEMENT"
                if validation_status != "inconclusive"
                else "INCONCLUSIVE"
            )
        else:
            classification = "NO_CONFIRMED_IMPROVEMENT"
    else:
        gross_mean = mean_base - mean_rec
        gross_median = median_base - median_rec
        net_mean = gross_mean - optimization_cost_s
        net_median = gross_median - optimization_cost_s
        savings_per_epoch = gross_mean / max(1, epochs_per_run)
        break_even_epochs = (
            round(optimization_cost_s / savings_per_epoch, 2) if savings_per_epoch > 0 else None
        )
        if gross_mean <= 0:
            classification = "REGRESSION"
        elif net_mean > 0:
            classification = "NET_POSITIVE"
        else:
            classification = "GROSS_POSITIVE_NET_NEGATIVE"

    return {
        "retained_initial_config": retained_initial_config,
        "validation_status": validation_status,
        "epochs_per_run": epochs_per_run,
        "optimization_cost_s": round(optimization_cost_s, 4),
        "baseline_mean_duration_s": round(mean_base, 4),
        "baseline_median_duration_s": round(median_base, 4),
        "recommended_mean_duration_s": round(mean_rec, 4),
        "recommended_median_duration_s": round(median_rec, 4),
        "gross_observed_savings_mean_s": round(gross_mean, 4),
        "gross_observed_savings_median_s": round(gross_median, 4),
        "net_observed_savings_mean_s": round(net_mean, 4),
        "net_observed_savings_median_s": round(net_median, 4),
        "gross_savings_per_epoch_s": round(savings_per_epoch, 4),
        "projected_break_even_epochs": break_even_epochs,
        "relative_training_change_pct": round(((mean_base - mean_rec) / mean_base) * 100.0, 2)
        if mean_base > 0 and not retained_initial_config
        else 0.0,
        "economic_classification": classification,
    }
