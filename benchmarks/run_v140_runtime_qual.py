from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, SequentialSampler

import apdo
from apdo.config import LoaderConfig
from apdo.metrics import bootstrap_mean_ci, mean, median
from apdo.resources import collect_environment
from apdo.runtime import (
    DRIFT_DETECTORS,
    DriftObservation,
    RuntimeConstraints,
    RuntimeOptimizer,
    WorkloadDriftDetector,
)

EVIDENCE_DIR = Path("benchmarks/evidence-v1.4.0")


class _ConfigurableWorkDataset(Dataset):
    """Module-level spawn-safe dataset supporting controlled CPU/disk/jitter work."""

    def __init__(
        self,
        *,
        size: int = 256,
        feature_dim: int = 64,
        cpu_iters: int = 0,
        jitter_fraction: float = 0.0,
        disk_dir: str | None = None,
        disk_reads_per_item: int = 0,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.feature_dim = feature_dim
        self.cpu_iters = cpu_iters
        self.jitter_fraction = jitter_fraction
        self.disk_dir = disk_dir
        self.disk_reads_per_item = disk_reads_per_item
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        g = torch.Generator().manual_seed(self.seed + index)
        x = torch.randn(self.feature_dim, generator=g)
        iters = self.cpu_iters
        if self.jitter_fraction > 0.0 and iters > 0:
            rng = random.Random(self.seed * 131 + index)
            mult = 1.0 + rng.uniform(-self.jitter_fraction, self.jitter_fraction)
            iters = max(1, int(round(iters * mult)))
        if iters > 0:
            acc = x
            for _ in range(iters):
                acc = torch.sin(acc * 1.01 + 0.1) + torch.cos(acc * 0.97)
            x = acc
        if self.disk_dir is not None and self.disk_reads_per_item > 0:
            p = Path(self.disk_dir) / f"item_{index % 32}.bin"
            for _ in range(self.disk_reads_per_item):
                raw = p.read_bytes()
            x = x + float(raw[0]) * 1e-4
        return x, index % 4


class _SimpleTrainModel(nn.Module):
    def __init__(self, in_dim: int = 64, hidden: int = 128, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(max(0, depth - 1)):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _train_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
    extra_compute_repeats: int = 1,
) -> float:
    x, y = batch
    x = x.to(device, non_blocking=(device.type == "cuda"))
    y = y.to(device, non_blocking=(device.type == "cuda"))
    loss_val = 0.0
    for _ in range(max(1, extra_compute_repeats)):
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()
        opt.step()
        loss_val = float(loss.detach())
    return loss_val


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _count_live_children() -> int:
    try:
        return len(psutil.Process().children(recursive=True))
    except Exception:
        return 0


def run_drift_comparison() -> dict[str, Any]:
    out_dir = EVIDENCE_DIR / "drift"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 6 synthetic streams to measure detection latency, false positives, and missed detections
    rng = random.Random(2026)
    streams: dict[str, dict[str, Any]] = {
        "stable_noisy_5pct": {
            "change_epoch": None,
            "epochs": 15,
            "fn": lambda ep: (
                0.010 * (1.0 + rng.uniform(-0.045, 0.045)),
                1000.0,
                0.45,
                0.12,
                0.40,
                0.30,
            ),
        },
        "isolated_single_spike": {
            "change_epoch": None,
            "epochs": 14,
            "fn": lambda ep: (
                0.022 if ep == 6 else 0.010,
                500.0 if ep == 6 else 1000.0,
                0.45,
                0.12,
                0.40,
                0.30,
            ),
        },
        "sudden_latency_2_5x": {
            "change_epoch": 5,
            "epochs": 14,
            "fn": lambda ep: (
                0.025 if ep >= 5 else 0.010,
                400.0 if ep >= 5 else 1000.0,
                0.75 if ep >= 5 else 0.45,
                0.12,
                0.40,
                0.30,
            ),
        },
        "gradual_latency_ramp": {
            "change_epoch": 5,
            "epochs": 15,
            "fn": lambda ep: (
                0.010 * (1.0 + max(0, ep - 4) * 0.25),
                1000.0 / (1.0 + max(0, ep - 4) * 0.25),
                min(0.90, 0.40 + max(0, ep - 4) * 0.08),
                0.12,
                0.40,
                0.30,
            ),
        },
        "memory_pressure_surge": {
            "change_epoch": 4,
            "epochs": 12,
            "fn": lambda ep: (
                0.010,
                1000.0,
                0.45,
                0.12,
                0.90 if ep >= 4 else 0.45,
                0.30,
            ),
        },
        "data_bound_shift": {
            "change_epoch": 5,
            "epochs": 14,
            "fn": lambda ep: (
                0.030 if ep >= 5 else 0.005,
                350.0 if ep >= 5 else 1000.0,
                0.80 if ep >= 5 else 0.10,
                0.12,
                0.40,
                0.30,
            ),
        },
    }

    results: dict[str, Any] = {}
    for method in DRIFT_DETECTORS:
        per_stream: dict[str, Any] = {}
        fp_streams = 0
        neg_streams = 0
        pos_streams = 0
        missed = 0
        latencies: list[int] = []

        for s_name, spec in streams.items():
            det = WorkloadDriftDetector(
                method=method,
                window=3,
                hysteresis=2,
                cooldown_epochs=2,
                sensitivity=0.15,
                memory_pressure_threshold=0.85,
            )
            events = []
            for ep in range(spec["epochs"]):
                lat, tp, dwf, cv, mem, cpu = spec["fn"](ep)
                events.extend(
                    det.update(
                        DriftObservation(
                            epoch=ep,
                            median_batch_latency_s=lat,
                            sample_throughput=tp,
                            data_wait_fraction=dwf,
                            batch_cv=cv,
                            host_memory_pressure_fraction=mem,
                            cpu_utilization_ratio=cpu,
                            epoch_wall_s=lat * 50.0,
                        )
                    )
                )
            change_ep = spec["change_epoch"]
            first_ep = min((ev.epoch for ev in events), default=None)
            if change_ep is None:
                neg_streams += 1
                if events:
                    fp_streams += 1
                per_stream[s_name] = {
                    "expected_change_epoch": None,
                    "triggered": bool(events),
                    "first_trigger_epoch": first_ep,
                    "event_count": len(events),
                }
            else:
                pos_streams += 1
                valid_eps = [ev.epoch for ev in events if ev.epoch >= change_ep]
                early_fp = any(ev.epoch < change_ep for ev in events)
                if not valid_eps:
                    missed += 1
                    det_lat = None
                else:
                    det_lat = min(valid_eps) - change_ep
                    latencies.append(det_lat)
                per_stream[s_name] = {
                    "expected_change_epoch": change_ep,
                    "triggered": bool(valid_eps),
                    "early_false_positive": early_fp,
                    "first_valid_trigger_epoch": min(valid_eps) if valid_eps else None,
                    "detection_latency_epochs": det_lat,
                    "event_count": len(events),
                }
        results[method] = {
            "false_positive_rate": fp_streams / max(1, neg_streams),
            "missed_detections": missed,
            "detection_rate": (pos_streams - missed) / max(1, pos_streams),
            "median_detection_latency_epochs": median(latencies) if latencies else None,
            "mean_detection_latency_epochs": mean(latencies) if latencies else None,
            "streams": per_stream,
        }

    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detectors": results,
    }
    (out_dir / "drift_comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print("Drift comparison completed.")
    return payload


def run_monitoring_overhead() -> dict[str, Any]:
    out_dir = EVIDENCE_DIR / "overhead"
    out_dir.mkdir(parents=True, exist_ok=True)
    has_cuda = torch.cuda.is_available()
    workloads = [
        ("cpu_representative", torch.device("cpu"), 512, 32, 60, 1, 4),
    ]
    if has_cuda:
        workloads.append(("cuda_representative", torch.device("cuda:0"), 1024, 64, 40, 2, 4))

    summary: dict[str, Any] = {}
    for w_name, device, size, bs, cpu_iters, repeats, epochs in workloads:
        pairs: list[dict[str, Any]] = []
        raw_times: list[float] = []
        obs_times: list[float] = []
        rel_overheads: list[float] = []

        for pair_idx in range(5):
            order = ("raw", "observe") if pair_idx % 2 == 0 else ("observe", "raw")
            res_pair: dict[str, float] = {}
            for kind in order:
                torch.manual_seed(100 + pair_idx)
                ds = _ConfigurableWorkDataset(size=size, feature_dim=64, cpu_iters=cpu_iters)
                model = _SimpleTrainModel(64, 128, 2).to(device)
                opt = torch.optim.SGD(model.parameters(), lr=1e-2)
                _sync_if_cuda(device)
                t0 = time.perf_counter()
                if kind == "raw":
                    loader = DataLoader(ds, batch_size=bs, sampler=SequentialSampler(ds))
                    for _ in range(epochs):
                        for batch in loader:
                            _train_step(model, opt, batch, device, repeats)
                else:
                    loader = DataLoader(ds, batch_size=bs, sampler=SequentialSampler(ds))
                    with RuntimeOptimizer(
                        dataloader=loader,
                        mode="observe",
                        device=device,
                        planned_epochs=epochs,
                    ) as ctrl:
                        for ep in range(epochs):
                            with ctrl.epoch(ep) as ep_loader:
                                for batch in ep_loader:
                                    with ctrl.step():
                                        _train_step(model, opt, batch, device, repeats)
                _sync_if_cuda(device)
                res_pair[kind] = time.perf_counter() - t0
                del model, opt
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            ov_pct = ((res_pair["observe"] - res_pair["raw"]) / max(res_pair["raw"], 1e-9)) * 100.0
            raw_times.append(res_pair["raw"])
            obs_times.append(res_pair["observe"])
            rel_overheads.append(ov_pct)
            pairs.append(
                {
                    "pair": pair_idx + 1,
                    "order": list(order),
                    "raw_s": res_pair["raw"],
                    "observe_s": res_pair["observe"],
                    "overhead_percent": ov_pct,
                }
            )

        ci_lo, ci_hi = bootstrap_mean_ci(rel_overheads, seed=42)
        summary[w_name] = {
            "device": str(device),
            "epochs": epochs,
            "pairs": pairs,
            "median_raw_s": median(raw_times),
            "median_observe_s": median(obs_times),
            "median_overhead_percent": median(rel_overheads),
            "mean_overhead_percent": mean(rel_overheads),
            "ci95_low_percent": ci_lo,
            "ci95_high_percent": ci_hi,
            "meets_3pct_target": (median(rel_overheads) or 999.0) <= 3.0,
            "meets_5pct_upper_target": (median(rel_overheads) or 999.0) <= 5.0,
        }

    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workloads": summary,
    }
    (out_dir / "monitoring_overhead.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "Monitoring overhead completed:",
        json.dumps({k: v["median_overhead_percent"] for k, v in summary.items()}),
    )
    return payload


def _run_training_arm(
    *,
    arm: str,
    scenario: str,
    device: torch.device,
    epochs: int,
    base_cfg: LoaderConfig,
    best_static_cfg: LoaderConfig,
    epoch_dataset_fn: Any,
    compute_repeats: int,
    max_workers: int = 4,
    constraints_override: RuntimeConstraints | None = None,
    fail_on_nw: int | None = None,
    report_prefix: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(42)
    model = _SimpleTrainModel(64, 128, 3 if compute_repeats > 1 else 2).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    samples_total = 0
    steps_total = 0
    opt_overhead_s = 0.0

    # Shared mutable epoch state captured by factory (always evaluated at epoch boundary!)
    state = {"epoch": 0}

    def _factory(cfg: LoaderConfig) -> DataLoader:
        if fail_on_nw is not None and cfg.num_workers >= fail_on_nw:
            raise RuntimeError(f"simulated worker failure for num_workers={cfg.num_workers}")
        ds, bs = epoch_dataset_fn(state["epoch"])
        return DataLoader(
            ds,
            batch_size=bs,
            sampler=SequentialSampler(ds),
            **cfg.to_dataloader_kwargs(),
        )

    _sync_if_cuda(device)
    t_total0 = time.perf_counter()
    report_dict: dict[str, Any] | None = None

    if arm in {"fixed_baseline", "best_static", "v130_predictive"}:
        active_cfg = base_cfg if arm == "fixed_baseline" else best_static_cfg
        if arm == "v130_predictive":
            t_opt0 = time.perf_counter()
            state["epoch"] = 0
            ds0, bs0 = epoch_dataset_fn(0)
            opt_res = apdo.optimize(
                ds0,
                batch_size=bs0,
                device=device,
                max_batches=8,
                rounds=2,
                validation_rounds=8,
                warmup_runs=1,
                max_workers=max_workers,
                seed=42,
                search_strategy="predictive",
                selection_metric="amortized",
                planned_epochs=epochs,
                time_budget_s=40.0,
                cache_policy="off",
                knowledge_policy="off",
            )
            active_cfg = opt_res.best_config
            opt_overhead_s = time.perf_counter() - t_opt0

        cached_loader: DataLoader | None = None
        for ep in range(epochs):
            state["epoch"] = ep
            # Rebuild when dataset spec changes across epochs unless persistent and static
            ds_cur, _ = epoch_dataset_fn(ep)
            ds_prev, _ = epoch_dataset_fn(max(0, ep - 1))
            dataset_changed = ep > 0 and (
                ds_cur.cpu_iters != ds_prev.cpu_iters
                or ds_cur.disk_reads_per_item != ds_prev.disk_reads_per_item
                or ds_cur.jitter_fraction != ds_prev.jitter_fraction
            )
            if cached_loader is None or dataset_changed or not active_cfg.persistent_workers:
                if cached_loader is not None:
                    from apdo.runtime.transitions import shutdown_loader_workers

                    shutdown_loader_workers(cached_loader)
                cached_loader = _factory(active_cfg)
            for batch in cached_loader:
                samples_total += int(batch[0].shape[0])
                steps_total += 1
                _train_step(model, opt, batch, device, compute_repeats)
        if cached_loader is not None:
            from apdo.runtime.transitions import shutdown_loader_workers

            shutdown_loader_workers(cached_loader)
        final_cfg = active_cfg
    else:
        mode = "observe" if arm == "v140_observe" else "adaptive"
        constraints = constraints_override or RuntimeConstraints(
            max_workers=max_workers,
            max_adaptations=3,
            min_stable_epochs=2,
            cooldown_epochs=1,
            stabilization_epochs=1,
            min_expected_improvement=0.06,
            planned_epochs=epochs,
            drift_detector="hybrid",
            drift_window=2,
            drift_hysteresis=1,
            drift_sensitivity=0.15,
            knowledge_policy="off",
        )
        with RuntimeOptimizer(
            loader_factory=_factory,
            initial_config=base_cfg,
            mode=mode,
            device=device,
            constraints=constraints,
        ) as ctrl:
            for ep in range(epochs):
                state["epoch"] = ep
                # Force fresh loader if dataset complexity changes in a dynamic scenario
                if ep > 0:
                    ds_cur, _ = epoch_dataset_fn(ep)
                    ds_prev, _ = epoch_dataset_fn(ep - 1)
                    if (
                        ds_cur.cpu_iters != ds_prev.cpu_iters
                        or ds_cur.disk_reads_per_item != ds_prev.disk_reads_per_item
                    ) and ctrl._manager._active_loader is not None:
                        ctrl._manager.close()
                with ctrl.epoch(ep) as ep_loader:
                    for batch in ep_loader:
                        samples_total += int(batch[0].shape[0])
                        steps_total += 1
                        with ctrl.step():
                            _train_step(model, opt, batch, device, compute_repeats)
            rep = ctrl.report()
            report_dict = rep.to_dict()
            final_cfg = rep.final_config
            if report_prefix is not None:
                rep.to_json(report_prefix.with_suffix(".json"))
                if arm == "v140_adaptive":
                    rep.to_html(report_prefix.with_suffix(".html"))

    _sync_if_cuda(device)
    total_wall_s = time.perf_counter() - t_total0
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "scenario": scenario,
        "total_wall_s": total_wall_s,
        "upfront_opt_s": opt_overhead_s,
        "samples_total": samples_total,
        "steps_total": steps_total,
        "final_config": final_cfg.to_dict(),
        "adaptations": (
            report_dict["economics"]["adaptations_performed"] if report_dict is not None else 0
        ),
        "rollbacks": (
            report_dict["economics"]["rollbacks_performed"] if report_dict is not None else 0
        ),
        "drift_events": len(report_dict["drift_events"]) if report_dict is not None else 0,
        "monitoring_overhead_fraction": (
            report_dict["economics"]["monitoring_overhead_fraction"]
            if report_dict is not None
            else None
        ),
        "lingering_children": _count_live_children(),
    }


SCENARIO_NAMES = (
    "stable_compute_bound",
    "stable_data_loading_bound",
    "increasing_cpu_contention",
    "decreasing_cpu_contention",
    "memory_pressure_change",
    "storage_performance_change",
    "variable_transform_complexity",
    "short_training_horizon",
    "long_training_horizon",
    "noisy_workload_negative_control",
    "configuration_failure_fallback",
    "persistent_worker_transition_cleanup",
)


def run_single_controlled_scenario(scenario: str) -> dict[str, Any]:
    out_dir = EVIDENCE_DIR / "controlled"
    out_dir.mkdir(parents=True, exist_ok=True)
    has_cuda = torch.cuda.is_available()
    cuda_dev = torch.device("cuda:0") if has_cuda else torch.device("cpu")
    cpu_dev = torch.device("cpu")

    disk_tmp = tempfile.TemporaryDirectory(prefix="apdo_v140_disk_")
    disk_path = Path(disk_tmp.name)
    for idx in range(32):
        (disk_path / f"item_{idx}.bin").write_bytes(bytes([idx % 251]) * 65536)

    try:
        arms_to_run = (
            [
                "fixed_baseline",
                "best_static",
                "v130_predictive",
                "v140_observe",
                "v140_adaptive",
            ]
            if scenario
            in {
                "stable_compute_bound",
                "stable_data_loading_bound",
                "increasing_cpu_contention",
                "variable_transform_complexity",
                "short_training_horizon",
                "long_training_horizon",
            }
            else [
                "fixed_baseline",
                "best_static",
                "v140_observe",
                "v140_adaptive",
            ]
        )
        fail_on_nw: int | None = None
        constraints_override: RuntimeConstraints | None = None

        if scenario == "stable_compute_bound":
            dev = cuda_dev
            epochs = 5
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 12 if has_cuda else 4

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=256, cpu_iters=0), 32)
        elif scenario == "stable_data_loading_bound":
            dev = cpu_dev
            epochs = 8
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=256, cpu_iters=450), 32)
        elif scenario == "increasing_cpu_contention":
            dev = cpu_dev
            epochs = 8
            base_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=False)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 1

            # Starts light with worker respawn tax dominating; contention spikes at ep >= 3
            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=128, cpu_iters=10 if ep < 3 else 5), 32)

            constraints_override = RuntimeConstraints(
                max_workers=4,
                max_adaptations=3,
                min_stable_epochs=2,
                cooldown_epochs=1,
                min_expected_improvement=0.05,
                planned_epochs=epochs,
                drift_window=2,
                drift_hysteresis=1,
                knowledge_policy="off",
            )
        elif scenario == "decreasing_cpu_contention":
            dev = cpu_dev
            epochs = 8
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (
                    _ConfigurableWorkDataset(size=256, cpu_iters=120 if ep < 2 else 500),
                    32,
                )
        elif scenario == "memory_pressure_change":
            dev = cpu_dev
            epochs = 6
            base_cfg = LoaderConfig(num_workers=2, prefetch_factor=2, persistent_workers=True)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=192, cpu_iters=40), 32)

            # Low threshold triggers genuine memory-pressure rescue downscaling
            constraints_override = RuntimeConstraints(
                max_workers=4,
                max_adaptations=2,
                min_stable_epochs=1,
                cooldown_epochs=1,
                max_memory_pressure_fraction=0.15,
                planned_epochs=epochs,
                drift_window=2,
                drift_hysteresis=1,
                knowledge_policy="off",
            )
        elif scenario == "storage_performance_change":
            dev = cpu_dev
            epochs = 7
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=2, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (
                    _ConfigurableWorkDataset(
                        size=192,
                        cpu_iters=60 if ep < 2 else 350,
                        disk_dir=str(disk_path),
                        disk_reads_per_item=1 if ep < 2 else 4,
                    ),
                    32,
                )
        elif scenario == "variable_transform_complexity":
            dev = cpu_dev
            epochs = 9
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            # Light transforms epochs 0-2, heavy transforms epochs 3-8
            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=256, cpu_iters=5 if ep < 3 else 550), 32)
        elif scenario == "short_training_horizon":
            dev = cpu_dev
            epochs = 3
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=192, cpu_iters=250), 32)
        elif scenario == "long_training_horizon":
            dev = cpu_dev
            epochs = 10
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=256, cpu_iters=450), 32)
        elif scenario == "noisy_workload_negative_control":
            dev = cpu_dev
            epochs = 7
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (
                    _ConfigurableWorkDataset(size=192, cpu_iters=30, jitter_fraction=0.35),
                    32,
                )

            constraints_override = RuntimeConstraints(
                max_workers=4,
                max_adaptations=3,
                min_stable_epochs=2,
                cooldown_epochs=2,
                drift_hysteresis=2,
                drift_window=3,
                min_expected_improvement=0.10,
                planned_epochs=epochs,
                evaluate_initial_suboptimality=False,
                knowledge_policy="off",
            )
        elif scenario == "configuration_failure_fallback":
            dev = cpu_dev
            epochs = 6
            base_cfg = LoaderConfig(num_workers=0)
            best_cfg = LoaderConfig(num_workers=0)
            compute_rep = 1
            fail_on_nw = 1
            arms_to_run = ["fixed_baseline", "v140_observe", "v140_adaptive"]

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=192, cpu_iters=400), 32)
        elif scenario == "persistent_worker_transition_cleanup":
            dev = cpu_dev
            epochs = 6
            base_cfg = LoaderConfig(num_workers=2, prefetch_factor=2, persistent_workers=True)
            best_cfg = LoaderConfig(num_workers=4, prefetch_factor=2, persistent_workers=True)
            compute_rep = 1

            def ds_fn(ep: int) -> tuple[_ConfigurableWorkDataset, int]:
                return (_ConfigurableWorkDataset(size=256, cpu_iters=450), 32)
        else:
            raise ValueError(f"unknown scenario: {scenario}")

        arm_results: dict[str, Any] = {}
        for arm in arms_to_run:
            arm_results[arm] = _run_training_arm(
                arm=arm,
                scenario=scenario,
                device=dev,
                epochs=epochs,
                base_cfg=base_cfg,
                best_static_cfg=best_cfg,
                epoch_dataset_fn=ds_fn,
                compute_repeats=compute_rep,
                max_workers=4,
                constraints_override=constraints_override,
                fail_on_nw=fail_on_nw,
                report_prefix=out_dir / f"{scenario}_{arm}",
            )

        base_wall = arm_results["fixed_baseline"]["total_wall_s"]
        adapt_wall = arm_results["v140_adaptive"]["total_wall_s"]
        obs_wall = arm_results["v140_observe"]["total_wall_s"]
        net_vs_base_pct = ((base_wall - adapt_wall) / max(base_wall, 1e-9)) * 100.0
        obs_overhead_pct = ((obs_wall - base_wall) / max(base_wall, 1e-9)) * 100.0
        sample_eq = len({r["samples_total"] for r in arm_results.values()}) == 1
        step_eq = len({r["steps_total"] for r in arm_results.values()}) == 1

        scen_summary = {
            "scenario": scenario,
            "device": str(dev),
            "epochs": epochs,
            "arms": arm_results,
            "net_improvement_vs_baseline_percent": net_vs_base_pct,
            "observe_overhead_vs_baseline_percent": obs_overhead_pct,
            "sample_accounting_exact": sample_eq,
            "step_accounting_exact": step_eq,
            "max_lingering_children": max(r["lingering_children"] for r in arm_results.values()),
        }
        (out_dir / f"summary_{scenario}.json").write_text(
            json.dumps(scen_summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[{scenario}] base={base_wall:.2f}s adapt={adapt_wall:.2f}s "
            f"net={net_vs_base_pct:+.1f}% adapts={arm_results['v140_adaptive']['adaptations']} "
            f"rollbacks={arm_results['v140_adaptive']['rollbacks']} eq={sample_eq and step_eq}"
        )
        return scen_summary
    finally:
        disk_tmp.cleanup()


def run_all_controlled_isolated() -> dict[str, Any]:
    out_dir = EVIDENCE_DIR / "controlled"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    for scenario in SCENARIO_NAMES:
        cmd = [sys.executable, str(Path(__file__)), "--phase", "controlled", "--scenario", scenario]
        completed = subprocess.run(cmd, check=False)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Controlled scenario {scenario} failed with exit {completed.returncode}"
            )
        summaries[scenario] = json.loads(
            (out_dir / f"summary_{scenario}.json").read_text(encoding="utf-8")
        )

    dynamic_qualifying = [
        "stable_data_loading_bound",
        "increasing_cpu_contention",
        "decreasing_cpu_contention",
        "storage_performance_change",
        "variable_transform_complexity",
        "long_training_horizon",
    ]
    dyn_gains = [
        summaries[s]["net_improvement_vs_baseline_percent"]
        for s in dynamic_qualifying
        if s in summaries
    ]
    stable_controls = [
        "stable_compute_bound",
        "short_training_horizon",
        "noisy_workload_negative_control",
    ]
    stable_overheads = [
        summaries[s]["observe_overhead_vs_baseline_percent"]
        for s in stable_controls
        if s in summaries
    ]

    agg = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment().to_dict(),
        "scenario_count": len(summaries),
        "dynamic_qualifying_scenarios": dynamic_qualifying,
        "median_dynamic_net_improvement_percent": median(dyn_gains),
        "mean_dynamic_net_improvement_percent": mean(dyn_gains),
        "stable_control_scenarios": stable_controls,
        "median_stable_observe_overhead_percent": median(stable_overheads),
        "all_sample_accounting_exact": all(
            v["sample_accounting_exact"] for v in summaries.values()
        ),
        "all_step_accounting_exact": all(v["step_accounting_exact"] for v in summaries.values()),
        "max_lingering_children": max(v["max_lingering_children"] for v in summaries.values()),
        "scenarios": summaries,
    }
    (out_dir / "controlled_summary.json").write_text(
        json.dumps(agg, indent=2) + "\n", encoding="utf-8"
    )
    exact_ok = agg["all_sample_accounting_exact"] and agg["all_step_accounting_exact"]
    print(
        f"Controlled suite complete: median dynamic net gain="
        f"{agg['median_dynamic_net_improvement_percent']:.2f}%, "
        f"exact_accounting={exact_ok}"
    )
    return agg


def run_stress_20() -> dict[str, Any]:
    out_dir = EVIDENCE_DIR / "stress"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    max_children = 0

    with tempfile.TemporaryDirectory(prefix="apdo_v140_stress_") as ktmp:
        for i in range(20):
            t0 = time.perf_counter()
            variant = i % 5
            kdir = Path(ktmp) / f"k_{i}"
            status = "passed"
            details = ""
            try:
                if variant == 0:
                    # Normal multi-worker adaptation & clean exit
                    def fac0(cfg: LoaderConfig) -> DataLoader:
                        ds = _ConfigurableWorkDataset(size=96, cpu_iters=80)
                        return DataLoader(
                            ds,
                            batch_size=16,
                            sampler=SequentialSampler(ds),
                            **cfg.to_dataloader_kwargs(),
                        )

                    with RuntimeOptimizer(
                        loader_factory=fac0,
                        mode="adaptive",
                        device="cpu",
                        max_workers=2,
                        planned_epochs=4,
                        knowledge_policy="read_write",
                        knowledge_directory=kdir,
                    ) as ctrl:
                        for ep in range(4):
                            with ctrl.epoch(ep) as loader:
                                for _ in loader:
                                    ctrl.record_step(0.0005)
                        rep = ctrl.report()
                    assert rep.total_samples_processed == 96 * 4
                    details = f"adapt_normal adapts={rep.economics.adaptations_performed}"
                elif variant == 1:
                    # Forced worker transition + rollback
                    def fac1(cfg: LoaderConfig) -> DataLoader:
                        ds = _ConfigurableWorkDataset(
                            size=64, cpu_iters=150 if cfg.num_workers > 0 else 5
                        )
                        return DataLoader(
                            ds,
                            batch_size=16,
                            sampler=SequentialSampler(ds),
                            **cfg.to_dataloader_kwargs(),
                        )

                    with RuntimeOptimizer(
                        loader_factory=fac1,
                        mode="adaptive",
                        device="cpu",
                        max_workers=2,
                        planned_epochs=3,
                    ) as ctrl:
                        with ctrl.epoch(0) as l0:
                            for _ in l0:
                                pass
                        ctrl._pre_transition_epoch_wall_s = ctrl._epochs[0].epoch_wall_s
                        ctrl._pending_config = LoaderConfig(num_workers=1, prefetch_factor=2)
                        ctrl._pending_kind = "adaptation"
                        ctrl._set_state(0, "transition_pending", "stress_rb")
                        with ctrl.epoch(1) as l1:
                            for _ in l1:
                                pass
                        with ctrl.epoch(2) as l2:
                            for _ in l2:
                                pass
                        rep = ctrl.report()
                    assert rep.total_samples_processed == 64 * 3
                    details = f"rollback_cycle rollbacks={rep.economics.rollbacks_performed}"
                elif variant == 2:
                    # Recoverable failure -> safe_fallback
                    def fac2(cfg: LoaderConfig) -> DataLoader:
                        if cfg.num_workers > 0:
                            raise RuntimeError("stress worker boom")
                        ds = _ConfigurableWorkDataset(size=64, cpu_iters=10)
                        return DataLoader(
                            ds,
                            batch_size=16,
                            sampler=SequentialSampler(ds),
                            **cfg.to_dataloader_kwargs(),
                        )

                    with RuntimeOptimizer(
                        loader_factory=fac2, mode="adaptive", device="cpu", max_workers=2
                    ) as ctrl:
                        with ctrl.epoch(0) as l0:
                            for _ in l0:
                                pass
                        ctrl._pending_config = LoaderConfig(num_workers=2, prefetch_factor=2)
                        ctrl._pending_kind = "adaptation"
                        ctrl._set_state(0, "transition_pending", "stress_fail")
                        with ctrl.epoch(1) as l1:
                            for _ in l1:
                                pass
                        rep = ctrl.report()
                    assert any(t.kind == "safe_fallback" for t in rep.transitions)
                    details = "recoverable_fallback_ok"
                elif variant == 3:
                    # Persistent worker reuse + early exit
                    def fac3(cfg: LoaderConfig) -> DataLoader:
                        ds = _ConfigurableWorkDataset(size=64, cpu_iters=10)
                        return DataLoader(
                            ds,
                            batch_size=16,
                            sampler=SequentialSampler(ds),
                            **cfg.to_dataloader_kwargs(),
                        )

                    with RuntimeOptimizer(
                        loader_factory=fac3,
                        initial_config=LoaderConfig(
                            num_workers=1, prefetch_factor=2, persistent_workers=True
                        ),
                        mode="observe",
                        device="cpu",
                    ) as ctrl:
                        with ctrl.epoch(0) as l0:
                            for _ in l0:
                                pass
                        with ctrl.epoch(1) as l1:
                            for idx, _ in enumerate(l1):
                                if idx == 1:
                                    break
                        rep = ctrl.report()
                    assert rep.epochs[1].interrupted_reason == "early_exit"
                    details = "persistent_early_exit_ok"
                else:
                    # User exception propagation + cleanup
                    def fac4(cfg: LoaderConfig) -> DataLoader:
                        ds = _ConfigurableWorkDataset(size=64, cpu_iters=10)
                        return DataLoader(
                            ds,
                            batch_size=16,
                            sampler=SequentialSampler(ds),
                            **cfg.to_dataloader_kwargs(),
                        )

                    caught = False
                    with RuntimeOptimizer(
                        loader_factory=fac4,
                        initial_config=LoaderConfig(
                            num_workers=1, prefetch_factor=2, persistent_workers=True
                        ),
                        mode="adaptive",
                        device="cpu",
                    ) as ctrl:
                        try:
                            with ctrl.epoch(0) as l0:
                                for idx, _ in enumerate(l0):
                                    if idx == 1:
                                        raise RuntimeError("user crash")
                        except RuntimeError as exc:
                            caught = "user crash" in str(exc)
                    assert caught
                    details = "exception_propagation_cleanup_ok"
            except Exception as exc:
                status = f"failed: {type(exc).__name__}: {exc}"

            gc.collect()
            time.sleep(0.05)
            children = _count_live_children()
            max_children = max(max_children, children)
            runs.append(
                {
                    "run": i + 1,
                    "variant": variant,
                    "status": status,
                    "duration_s": time.perf_counter() - t0,
                    "lingering_children": children,
                    "details": details,
                }
            )

    passed = sum(1 for r in runs if r["status"] == "passed")
    payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runs": len(runs),
        "passed_runs": passed,
        "all_passed": passed == len(runs),
        "max_lingering_children": max_children,
        "runs": runs,
    }
    (out_dir / "runtime_stress20.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Stress 20 complete: {passed}/20 passed, max_lingering_children={max_children}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=("drift", "overhead", "controlled", "stress", "all"),
        default="all",
    )
    parser.add_argument("--scenario", choices=SCENARIO_NAMES, default=None)
    args = parser.parse_args()

    if args.phase == "drift":
        run_drift_comparison()
    elif args.phase == "overhead":
        run_monitoring_overhead()
    elif args.phase == "stress":
        run_stress_20()
    elif args.phase == "controlled":
        if args.scenario is not None:
            run_single_controlled_scenario(args.scenario)
        else:
            run_all_controlled_isolated()
    else:
        run_drift_comparison()
        run_monitoring_overhead()
        run_all_controlled_isolated()
        run_stress_20()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
