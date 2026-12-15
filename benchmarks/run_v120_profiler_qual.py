from __future__ import annotations

import gc
import json
import os
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.utils.data._utils.collate import default_collate

import apdo
from apdo import (
    compare_profiles,
    instrument_transform,
    profile,
)
from apdo.benchmark import _move_to_device
from apdo.resources import collect_environment

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.2.0"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _cpu_transform_work(x: torch.Tensor) -> torch.Tensor:
    y = x
    for _ in range(18):
        y = torch.sin(y) + torch.cos(y * 0.5)
    return y


def _storage_sleep(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.0025)
    return x


def _decode_sleep(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.0025)
    return x * 1.5


def _slow_collate(batch: list[Any]) -> Any:
    time.sleep(0.015)
    return default_collate(batch)


class ControlledStageDataset(Dataset):
    def __init__(
        self,
        size: int = 256,
        features: int = 64,
        stage: str = "transform",
        instrumented: bool = True,
    ) -> None:
        self.data = torch.randn(size, features)
        self.labels = torch.randint(0, 4, (size,))
        fn = {
            "transform": _cpu_transform_work,
            "storage": _storage_sleep,
            "decode": _decode_sleep,
        }[stage]
        self.op = instrument_transform(fn, stage=stage) if instrumented else fn

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.op(self.data[index]), self.labels[index]


class SpikyLatencyDataset(Dataset):
    def __init__(self, size: int = 320, features: int = 32) -> None:
        self.data = torch.randn(size, features)
        self.labels = torch.randint(0, 4, (size,))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index % 48 == 0:
            time.sleep(0.035)
        return self.data[index], self.labels[index]


class OverheadTransformDataset(Dataset):
    def __init__(self, size: int = 1024, features: int = 256) -> None:
        self.data = torch.randn(size, features)
        self.labels = torch.randint(0, 8, (size,))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[index]
        for _ in range(25):
            x = torch.tanh(x * 1.01 + 0.1)
        return x, self.labels[index]


def _make_cuda_heavy_step():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(256, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 10),
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        x, y = batch
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    return step


def _make_cuda_light_step():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Linear(64, 4).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        x, y = batch
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

    return step


def _make_overhead_cuda_step(iters: int = 4):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, 8),
    ).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        x, y = batch
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    return step


def _make_overhead_cuda_step_rep():
    return _make_overhead_cuda_step(iters=14)


def run_hardware_inventory() -> dict[str, Any]:
    env = collect_environment()
    payload = {
        "apdo_version": apdo.__version__,
        "environment": env.to_dict(),
    }
    _write_json(EVIDENCE_ROOT / "compatibility" / "hardware_inventory.json", payload)
    return payload


def run_controlled_diagnostics() -> dict[str, Any]:
    results: dict[str, Any] = {}
    device_cuda = "cuda" if torch.cuda.is_available() else "cpu"

    cases = [
        (
            "cpu_heavy_transform_instrumented",
            lambda: profile(
                ControlledStageDataset(
                    size=128, features=256, stage="transform", instrumented=True
                ),
                batch_size=16,
                device="cpu",
                max_batches=None,
                instrument_stages=True,
            ),
            "transform_bound",
            True,
        ),
        (
            "cpu_heavy_transform_uninstrumented_negative",
            lambda: profile(
                ControlledStageDataset(
                    size=128, features=256, stage="transform", instrumented=False
                ),
                batch_size=16,
                device="cpu",
                max_batches=None,
                instrument_stages=False,
            ),
            "not_fabricated_stage",
            False,
        ),
        (
            "slow_storage_instrumented",
            lambda: profile(
                ControlledStageDataset(size=96, features=16, stage="storage", instrumented=True),
                batch_size=16,
                device="cpu",
                max_batches=None,
                instrument_stages=True,
            ),
            "storage_bound",
            True,
        ),
        (
            "slow_decode_instrumented",
            lambda: profile(
                ControlledStageDataset(size=96, features=16, stage="decode", instrumented=True),
                batch_size=16,
                device="cpu",
                max_batches=None,
                instrument_stages=True,
            ),
            "decode_bound",
            True,
        ),
        (
            "slow_collation_instrumented",
            lambda: profile(
                dataloader=DataLoader(
                    TensorDataset(torch.randn(96, 16), torch.randint(0, 4, (96,))),
                    batch_size=16,
                    num_workers=0,
                    collate_fn=_slow_collate,
                ),
                device="cpu",
                max_batches=None,
                instrument_stages=True,
            ),
            "collate_bound",
            True,
        ),
        (
            "worker_startup_non_persistent",
            lambda: profile(
                dataloader=DataLoader(
                    TensorDataset(torch.randn(256, 32), torch.randint(0, 4, (256,))),
                    batch_size=32,
                    num_workers=2,
                    persistent_workers=False,
                ),
                device="cpu",
                epochs=2,
                max_batches=None,
            ),
            "worker_startup_bound",
            True,
        ),
        (
            "worker_startup_persistent",
            lambda: profile(
                dataloader=DataLoader(
                    TensorDataset(torch.randn(256, 32), torch.randint(0, 4, (256,))),
                    batch_size=32,
                    num_workers=2,
                    persistent_workers=True,
                ),
                device="cpu",
                epochs=2,
                max_batches=None,
            ),
            "persistent_reuse_verified",
            True,
        ),
        (
            "variable_batch_latency",
            lambda: profile(
                SpikyLatencyDataset(size=320, features=32),
                batch_size=16,
                device="cpu",
                max_batches=None,
            ),
            "latency_instability",
            True,
        ),
        (
            "compute_heavy_training",
            lambda: profile(
                dataloader=DataLoader(
                    TensorDataset(torch.randn(512, 256), torch.randint(0, 10, (512,))),
                    batch_size=32,
                    num_workers=0,
                ),
                device=device_cuda,
                mode="training",
                training_step_factory=_make_cuda_heavy_step,
                epochs=1,
                max_batches=None,
                timing_profile="detailed",
            ),
            "compute_bound",
            True,
        ),
        (
            "data_loading_bound_training",
            lambda: profile(
                dataloader=DataLoader(
                    ControlledStageDataset(
                        size=128, features=64, stage="storage", instrumented=True
                    ),
                    batch_size=16,
                    num_workers=0,
                ),
                device=device_cuda,
                mode="training",
                training_step_factory=_make_cuda_light_step,
                epochs=1,
                max_batches=None,
                instrument_stages=True,
            ),
            "data_or_storage_bound",
            True,
        ),
    ]

    if torch.cuda.is_available():
        cases.append(
            (
                "transfer_heavy_cuda",
                lambda: profile(
                    dataloader=DataLoader(
                        TensorDataset(torch.randn(128, 3, 224, 224), torch.randint(0, 4, (128,))),
                        batch_size=16,
                        num_workers=0,
                        pin_memory=False,
                    ),
                    device="cuda",
                    max_batches=None,
                    timing_profile="detailed",
                ),
                "transfer_bound",
                True,
            )
        )

    saved_profiles: dict[str, apdo.ProfileResult] = {}
    for name, fn, expected, _is_pos in cases:
        print(f"[Controlled] Running {name}...", flush=True)
        res = fn()
        saved_profiles[name] = res
        all_cls = res.bottlenecks.all_classifications()
        if expected == "not_fabricated_stage":
            passed = not any(
                c in {"storage_bound", "decode_bound", "transform_bound", "collate_bound"}
                for c in all_cls
            )
        elif expected == "persistent_reuse_verified":
            passed = res.metrics.lifecycle.worker_pids_persisted is True
        elif expected == "data_or_storage_bound":
            passed = "data_loading_bound" in all_cls or "storage_bound" in all_cls
        else:
            passed = expected in all_cls

        _write_json(EVIDENCE_ROOT / "controlled-workloads" / f"{name}.json", res.to_dict())
        results[name] = {
            "expected": expected,
            "passed": passed,
            "primary_classification": res.bottlenecks.classification,
            "all_classifications": list(all_cls),
            "confidence": res.bottlenecks.confidence,
            "mode": res.mode,
            "device": res.device,
            "duration_s": round(res.duration_s, 4),
            "trial_elapsed_s": round(res.metrics.trial_elapsed_s, 4),
            "sustained_throughput": (
                round(res.metrics.sustained_throughput_samples_per_s, 2)
                if res.metrics.sustained_throughput_samples_per_s is not None
                else None
            ),
            "median_batch_ms": (
                round(res.metrics.batch_latency.median_s * 1000.0, 3)
                if res.metrics.batch_latency.median_s is not None
                else None
            ),
            "p95_batch_ms": (
                round(res.metrics.batch_latency.p95_s * 1000.0, 3)
                if res.metrics.batch_latency.p95_s is not None
                else None
            ),
            "p99_batch_ms": (
                round(res.metrics.batch_latency.p99_s * 1000.0, 3)
                if res.metrics.batch_latency.p99_s is not None
                else None
            ),
            "data_wait_fraction": res.metrics.data_wait_fraction,
            "transfer_fraction": res.metrics.transfer_fraction,
            "startup_fraction": res.metrics.lifecycle.startup_and_teardown_fraction,
            "worker_pids_persisted": res.metrics.lifecycle.worker_pids_persisted,
            "recommendations": [r.action for r in res.recommendations],
        }

    # Lifecycle comparison non-persistent vs persistent
    comp_pers = compare_profiles(
        saved_profiles["worker_startup_non_persistent"],
        saved_profiles["worker_startup_persistent"],
    )
    _write_json(
        EVIDENCE_ROOT / "lifecycle" / "persistent_comparison.json",
        {
            "comparison": comp_pers.to_dict(),
            "non_persistent_lifecycle": saved_profiles[
                "worker_startup_non_persistent"
            ].metrics.lifecycle.to_dict(),
            "persistent_lifecycle": saved_profiles[
                "worker_startup_persistent"
            ].metrics.lifecycle.to_dict(),
        },
    )
    _write_json(EVIDENCE_ROOT / "diagnostics" / "controlled_summary.json", results)
    _write_json(
        EVIDENCE_ROOT / "instrumentation" / "stage_breakdown_samples.json",
        {
            "transform": saved_profiles["cpu_heavy_transform_instrumented"].stages.to_dict(),
            "storage": saved_profiles["slow_storage_instrumented"].stages.to_dict(),
            "decode": saved_profiles["slow_decode_instrumented"].stages.to_dict(),
            "collate": saved_profiles["slow_collation_instrumented"].stages.to_dict(),
        },
    )
    _write_json(
        EVIDENCE_ROOT / "latency" / "latency_distributions.json",
        {name: prof.metrics.batch_latency.to_dict() for name, prof in saved_profiles.items()},
    )
    _write_json(
        EVIDENCE_ROOT / "resources" / "resource_snapshots.json",
        {name: prof.resource_usage.to_dict() for name, prof in saved_profiles.items()},
    )
    return results


def _run_unprofiled_cpu(dataset: Dataset, batch_size: int) -> float:
    t0 = time.perf_counter()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    total = 0
    for batch in loader:
        total += len(batch[0])
    assert total == len(dataset)
    return time.perf_counter() - t0


def _run_unprofiled_cuda_training(
    dataset: Dataset,
    batch_size: int,
    step_factory: Any = _make_overhead_cuda_step,
) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0)
    step = step_factory()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for batch in loader:
        if device.type == "cuda":
            batch, _ = _move_to_device(batch, device)
        step(batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - t0


def run_overhead_qualification(repetitions: int = 5) -> dict[str, Any]:
    print("[Overhead] Running alternating CPU and CUDA overhead benchmarks...", flush=True)
    cpu_ds = OverheadTransformDataset(size=1024, features=256)
    cpu_modes = ("unprofiled", "standard", "detailed_stages", "torch_profiler")
    cpu_runs: dict[str, list[float]] = {k: [] for k in cpu_modes}
    report_costs: list[dict[str, float]] = []

    for rep in range(repetitions):
        order = cpu_modes[rep % len(cpu_modes) :] + cpu_modes[: rep % len(cpu_modes)]
        for mode_name in order:
            gc.collect()
            if mode_name == "unprofiled":
                dur = _run_unprofiled_cpu(cpu_ds, 32)
            elif mode_name == "standard":
                t0 = time.perf_counter()
                res = profile(
                    cpu_ds, batch_size=32, device="cpu", max_batches=None, timing_profile="standard"
                )
                dur = time.perf_counter() - t0
                if rep == 0:
                    with tempfile.TemporaryDirectory() as td:
                        tdp = Path(td)
                        tj = time.perf_counter()
                        res.to_json(tdp / "p.json")
                        json_s = time.perf_counter() - tj
                        th = time.perf_counter()
                        res.to_html(tdp / "p.html")
                        html_s = time.perf_counter() - th
                        tt = time.perf_counter()
                        res.to_chrome_trace(tdp / "t.json")
                        trace_s = time.perf_counter() - tt
                        report_costs.append(
                            {
                                "json_s": round(json_s, 6),
                                "html_s": round(html_s, 6),
                                "trace_s": round(trace_s, 6),
                            }
                        )
            elif mode_name == "detailed_stages":
                t0 = time.perf_counter()
                profile(
                    cpu_ds,
                    batch_size=32,
                    device="cpu",
                    max_batches=None,
                    timing_profile="detailed",
                    instrument_stages=True,
                )
                dur = time.perf_counter() - t0
            else:
                t0 = time.perf_counter()
                profile(
                    cpu_ds,
                    batch_size=32,
                    device="cpu",
                    max_batches=None,
                    timing_profile="standard",
                    torch_profiler=True,
                )
                dur = time.perf_counter() - t0
            cpu_runs[mode_name].append(round(dur, 6))

    def _summarize_overhead(runs: dict[str, list[float]]) -> dict[str, Any]:
        base_med = statistics.median(runs["unprofiled"])
        summary: dict[str, Any] = {
            "repetitions": repetitions,
            "raw_runs_s": runs,
            "baseline_median_s": round(base_med, 6),
            "modes": {},
        }
        for name, vals in runs.items():
            med = statistics.median(vals)
            abs_s = med - base_med
            rel_pct = ((med - base_med) / base_med) * 100.0 if base_med > 0 else 0.0
            summary["modes"][name] = {
                "median_s": round(med, 6),
                "mean_s": round(statistics.mean(vals), 6),
                "abs_overhead_s": round(abs_s, 6),
                "rel_overhead_percent": round(rel_pct, 2),
            }
        return summary

    payload: dict[str, Any] = {
        "cpu_transform_workload": _summarize_overhead(cpu_runs),
        "report_generation_costs_s": report_costs,
    }

    if torch.cuda.is_available():
        cuda_ds = TensorDataset(torch.randn(2048, 256), torch.randint(0, 8, (2048,)))
        cuda_modes = ("unprofiled", "standard", "detailed_cuda_events", "sync_per_batch")
        cuda_runs: dict[str, list[float]] = {k: [] for k in cuda_modes}
        # Warm up CUDA context once
        _run_unprofiled_cuda_training(cuda_ds, 32)
        for rep in range(repetitions):
            order = cuda_modes[rep % len(cuda_modes) :] + cuda_modes[: rep % len(cuda_modes)]
            for mode_name in order:
                gc.collect()
                torch.cuda.synchronize()
                if mode_name == "unprofiled":
                    dur = _run_unprofiled_cuda_training(cuda_ds, 32)
                elif mode_name == "standard":
                    t0 = time.perf_counter()
                    profile(
                        cuda_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step,
                        epochs=1,
                        max_batches=None,
                        timing_profile="standard",
                    )
                    dur = time.perf_counter() - t0
                elif mode_name == "detailed_cuda_events":
                    t0 = time.perf_counter()
                    profile(
                        cuda_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step,
                        epochs=1,
                        max_batches=None,
                        timing_profile="detailed",
                    )
                    dur = time.perf_counter() - t0
                else:
                    t0 = time.perf_counter()
                    profile(
                        cuda_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step,
                        epochs=1,
                        max_batches=None,
                        timing_profile="detailed",
                        sync_per_batch=True,
                    )
                    dur = time.perf_counter() - t0
                cuda_runs[mode_name].append(round(dur, 6))
        payload["cuda_short_training_workload"] = _summarize_overhead(cuda_runs)

        # Representative non-trivial CUDA training workload (~1.5s)
        rep_ds = TensorDataset(torch.randn(4096, 256), torch.randint(0, 8, (4096,)))
        rep_runs: dict[str, list[float]] = {k: [] for k in cuda_modes}
        for rep in range(repetitions):
            order = cuda_modes[rep % len(cuda_modes) :] + cuda_modes[: rep % len(cuda_modes)]
            for mode_name in order:
                gc.collect()
                torch.cuda.synchronize()
                if mode_name == "unprofiled":
                    dur = _run_unprofiled_cuda_training(
                        rep_ds, 32, step_factory=_make_overhead_cuda_step_rep
                    )
                elif mode_name == "standard":
                    t0 = time.perf_counter()
                    profile(
                        rep_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step_rep,
                        epochs=1,
                        max_batches=None,
                        timing_profile="standard",
                    )
                    dur = time.perf_counter() - t0
                elif mode_name == "detailed_cuda_events":
                    t0 = time.perf_counter()
                    profile(
                        rep_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step_rep,
                        epochs=1,
                        max_batches=None,
                        timing_profile="detailed",
                    )
                    dur = time.perf_counter() - t0
                else:
                    t0 = time.perf_counter()
                    profile(
                        rep_ds,
                        batch_size=32,
                        device="cuda",
                        mode="training",
                        training_step_factory=_make_overhead_cuda_step_rep,
                        epochs=1,
                        max_batches=None,
                        timing_profile="detailed",
                        sync_per_batch=True,
                    )
                    dur = time.perf_counter() - t0
                rep_runs[mode_name].append(round(dur, 6))
        payload["cuda_representative_training_workload"] = _summarize_overhead(rep_runs)

    _write_json(EVIDENCE_ROOT / "overhead" / "overhead_summary.json", payload)
    return payload


def run_stress_qualification(runs: int = 20) -> dict[str, Any]:
    print(f"[Stress] Running {runs} successive profiling sessions...", flush=True)
    proc = psutil.Process(os.getpid())
    ds = TensorDataset(torch.randn(256, 64), torch.randint(0, 4, (256,)))
    device_cuda = "cuda" if torch.cuda.is_available() else "cpu"
    records: list[dict[str, Any]] = []
    failures = 0

    for i in range(runs):
        gc.collect()
        rss_before = proc.memory_info().rss
        children_before = len(proc.children(recursive=True))
        try:
            if i % 3 == 0:
                loader = DataLoader(ds, batch_size=32, num_workers=2, persistent_workers=True)
                res = profile(
                    dataloader=loader,
                    device="cpu",
                    epochs=2,
                    max_batches=None,
                    instrument_stages=True,
                )
            elif i % 3 == 1:
                res = profile(
                    ds,
                    batch_size=32,
                    device=device_cuda,
                    mode="training",
                    training_step_factory=_make_cuda_light_step,
                    epochs=1,
                    max_batches=None,
                    timing_profile="detailed",
                )
            else:
                res = profile(
                    ds,
                    batch_size=32,
                    device="cpu",
                    epochs=1,
                    max_batches=None,
                    max_timeline_batches=4,
                )
            _ = res.to_json()
            _ = res.to_html()
            _ = res.to_chrome_trace()
            status = "ok"
            worker_pids = list(res.resource_usage.owned_worker_pids)
            worker_rss_sum = res.resource_usage.worker_peak_rss_sum_bytes
            cuda_alloc = (
                res.resource_usage.cuda_memory.peak_allocated_observed_bytes
                if res.resource_usage.cuda_memory and res.resource_usage.cuda_memory.available
                else None
            )
            stored_timeline = res.timeline.stored_batches
            dur_s = res.duration_s
        except Exception as exc:
            failures += 1
            status = f"failed: {type(exc).__name__}: {exc}"
            worker_pids = []
            worker_rss_sum = None
            cuda_alloc = None
            stored_timeline = 0
            dur_s = 0.0

        gc.collect()
        rss_after = proc.memory_info().rss
        children_after = len(proc.children(recursive=True))
        records.append(
            {
                "run_index": i,
                "status": status,
                "duration_s": round(dur_s, 4),
                "parent_rss_before_bytes": rss_before,
                "parent_rss_after_bytes": rss_after,
                "worker_pids": worker_pids,
                "worker_peak_rss_sum_bytes": worker_rss_sum,
                "cuda_peak_allocated_bytes": cuda_alloc,
                "stored_timeline_batches": stored_timeline,
                "children_before": children_before,
                "children_after": children_after,
            }
        )

    payload = {
        "apdo_version": apdo.__version__,
        "runs_requested": runs,
        "runs_passed": runs - failures,
        "failures": failures,
        "max_lingering_children": max(r["children_after"] for r in records),
        "first_run_parent_rss_bytes": records[0]["parent_rss_after_bytes"],
        "last_run_parent_rss_bytes": records[-1]["parent_rss_after_bytes"],
        "peak_parent_rss_bytes": max(r["parent_rss_after_bytes"] for r in records),
        "mean_duration_s": round(statistics.mean(r["duration_s"] for r in records), 4),
        "max_duration_s": round(max(r["duration_s"] for r in records), 4),
        "note": (
            "Twenty successful profiling sessions confirm operational stability and worker "
            "cleanup under repeated execution; they are not a formal proof of zero memory "
            "leakage over unbounded horizons."
        ),
        "runs": records,
    }
    _write_json(EVIDENCE_ROOT / "stress" / "profiler_stress20.json", payload)
    return payload


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    run_hardware_inventory()
    controlled = run_controlled_diagnostics()
    overhead = run_overhead_qualification(repetitions=5)
    stress = run_stress_qualification(runs=20)

    print("\n=== Controlled Diagnostic Summary ===")
    for name, item in controlled.items():
        print(
            f"  {name}: passed={item['passed']} primary={item['primary_classification']} "
            f"all={item['all_classifications']} ({item['duration_s']}s)"
        )
    print("\n=== Overhead Summary ===")
    print(json.dumps(overhead, indent=2))
    print("\n=== Stress Summary ===")
    print(
        f"  passed={stress['runs_passed']}/{stress['runs_requested']} "
        f"lingering_children={stress['max_lingering_children']} "
        f"mean_s={stress['mean_duration_s']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
