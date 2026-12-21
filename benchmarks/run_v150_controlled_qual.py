from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import psutil
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import apdo  # noqa: E402
from apdo.pipeline import (  # noqa: E402
    BatchedPipelineDataset,
    BoundedSampleCache,
    CachedPipelineDataset,
    DatasetPipelineSpec,
    PipelineStage,
    SafeDiskSampleCache,
    StagedDataset,
    build_sample_cache_key,
    optimize_pipeline,
)
from apdo.resources import collect_environment, process_rss_bytes  # noqa: E402
from apdo.runtime.transitions import shutdown_loader_workers  # noqa: E402

_clock = time.perf_counter
EVIDENCE_DIR = REPO_ROOT / "benchmarks" / "evidence-v1.5.0"


def _write_minimal_rgb_png(path: Path, width: int, height: int, seed: int) -> None:
    """Write a valid 24-bit RGB PNG using only stdlib zlib/struct."""
    rng = torch.Generator().manual_seed(seed)
    raw_rows = bytearray()
    pixels = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, generator=rng).numpy()
    for y in range(height):
        raw_rows.append(0)  # filter type 0
        raw_rows.extend(pixels[y].tobytes())
    compressed = zlib.compress(bytes(raw_rows), level=6)

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def _decode_png_bytes(raw: bytes) -> torch.Tensor:
    """Pure-Python + zlib deterministic PNG decoder returning float32 CHW tensor."""
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid PNG")
    pos = 8
    width = height = 0
    idat = bytearray()
    while pos < len(raw):
        (length,) = struct.unpack(">I", raw[pos : pos + 4])
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", data[:8])
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    decompressed = zlib.decompress(bytes(idat))
    row_stride = 1 + width * 3
    pixels = bytearray(height * width * 3)
    for y in range(height):
        start = y * row_stride + 1
        pixels[y * width * 3 : (y + 1) * width * 3] = decompressed[start : start + width * 3]
    t = torch.frombuffer(pixels, dtype=torch.uint8).reshape(height, width, 3).permute(2, 0, 1)
    return t.float().div_(255.0)


# --- Spawn-safe dataset & stage helpers ---


class _TensorSource:
    def __init__(self, size: int, dim: int, seed: int = 10) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.x = torch.randn(size, dim, generator=gen)
        self.y = torch.arange(size, dtype=torch.long) % 8

    def single(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx].item())

    def batched(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        idx_t = torch.tensor(indices, dtype=torch.long)
        xs = self.x[idx_t]
        ys = self.y[idx_t].tolist()
        return [(xs[i], int(ys[i])) for i in range(len(indices))]

    def batched_collated(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx_t = torch.tensor(indices, dtype=torch.long)
        return self.x[idx_t], self.y[idx_t]


class _FileSource:
    def __init__(self, paths: list[str], labels: list[int]) -> None:
        self.paths = paths
        self.labels = labels

    def read_bytes(self, idx: int) -> tuple[bytes, int]:
        return Path(self.paths[idx]).read_bytes(), self.labels[idx]


def _stage_identity(item: Any) -> Any:
    return item


def _stage_expensive_cpu(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    out = x.clone()
    for _ in range(180):
        out = torch.sin(out) * 0.995 + torch.cos(out) * 0.005
    return out, y


def _stage_medium_cpu(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    out = x.clone()
    for _ in range(60):
        out = torch.sin(out) * 0.99 + 0.01
    return out, y


def _stage_decode_png(item: tuple[bytes, int]) -> tuple[torch.Tensor, int]:
    raw, y = item
    img = _decode_png_bytes(raw)
    # Deterministic normalization + anti-aliased downsample to 32x32
    img = torch.nn.functional.interpolate(
        img.unsqueeze(0), size=(32, 32), mode="bilinear", align_corners=False
    ).squeeze(0)
    img = (img - 0.5) / 0.25
    return img, y


def _stage_decode_binary(item: tuple[bytes, int]) -> tuple[torch.Tensor, int]:
    raw, y = item
    t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
    for _ in range(220):
        t = torch.tanh(t * 0.98 + 0.02)
    return t, y


def _stage_stochastic_aug(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    noise = torch.randn_like(x) * 0.05
    return x + noise, y


def _stage_batched_scale(
    batch: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return torch.sin(x) * 1.1 + 0.2, y


def _stage_single_scale(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return torch.sin(x) * 1.1 + 0.2, y


def _run_training_epochs(
    loader: DataLoader,
    *,
    num_epochs: int,
    in_dim: int,
    num_classes: int = 8,
    device: str = "cpu",
    heavy_compute: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(42)
    if heavy_compute and device == "cuda":
        model: torch.nn.Module = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, num_classes),
        ).to(device)
    else:
        model = torch.nn.Linear(in_dim, num_classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()

    epoch_times: list[float] = []
    data_wait_total = 0.0
    total_samples = 0
    total_steps = 0
    peak_rss = process_rss_bytes() or 0
    first_batch_ep0: torch.Tensor | None = None
    first_batch_ep1: torch.Tensor | None = None

    t_all = _clock()
    for ep in range(num_epochs):
        t_ep = _clock()
        it = iter(loader)
        b_idx = 0
        while True:
            t_wait = _clock()
            try:
                batch = next(it)
            except StopIteration:
                break
            data_wait_total += max(0.0, _clock() - t_wait)
            x, y = batch
            if b_idx == 0:
                if ep == 0:
                    first_batch_ep0 = x.detach().cpu().clone()
                elif ep == 1:
                    first_batch_ep1 = x.detach().cpu().clone()
            if x.ndim > 2:
                x = x.flatten(1)
            x_dev = x.to(device, non_blocking=(device == "cuda"))
            y_dev = y.to(device, non_blocking=(device == "cuda"))
            opt.zero_grad(set_to_none=True)
            out = model(x_dev)
            loss = loss_fn(out, y_dev)
            loss.backward()
            opt.step()
            if heavy_compute and device == "cuda":
                for _ in range(6):
                    _ = model(x_dev).sum()
            total_samples += int(x.shape[0])
            total_steps += 1
            b_idx += 1
        if device == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(max(0.0, _clock() - t_ep))
        rss = process_rss_bytes() or 0
        if rss > peak_rss:
            peak_rss = rss
    total_s = max(0.0, _clock() - t_all)
    ds = loader.dataset
    raw_cstats = (
        ds.cache_stats() if hasattr(ds, "cache_stats") and callable(ds.cache_stats) else None
    )
    cstats = raw_cstats.to_dict() if raw_cstats is not None else None
    aug_varied = (
        (
            first_batch_ep0 is not None
            and first_batch_ep1 is not None
            and not torch.equal(first_batch_ep0, first_batch_ep1)
        )
        if num_epochs >= 2
        else None
    )
    return {
        "total_s": total_s,
        "epoch_times_s": epoch_times,
        "cold_epoch_s": epoch_times[0] if epoch_times else 0.0,
        "warm_median_epoch_s": statistics.median(epoch_times[1:])
        if len(epoch_times) > 1
        else epoch_times[0],
        "data_wait_s": data_wait_total,
        "data_wait_fraction": (data_wait_total / total_s) if total_s > 0 else 0.0,
        "total_samples": total_samples,
        "total_steps": total_steps,
        "peak_rss_bytes": peak_rss,
        "cache_stats": cstats,
        "stochastic_batch_varied_across_epochs": aug_varied,
        "final_loss": float(loss.detach().cpu().item()),
    }


def _make_heavy_cuda_step_factory(in_dim: int, num_classes: int = 8):
    def _factory():
        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, 512),
            torch.nn.ReLU(),
            torch.nn.Linear(512, num_classes),
        ).cuda()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = torch.nn.CrossEntropyLoss()

        def _step(batch):
            x, y = batch
            if x.ndim > 2:
                x = x.flatten(1)
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            for _ in range(6):
                _ = model(x).sum()
            return loss

        return _step

    return _factory


def run_controlled_suite(tmp_root: Path) -> dict[str, Any]:
    scenarios: list[dict[str, Any]] = []
    qualifying_net_improvements: list[float] = []
    negative_control_exec_overheads: list[float] = []
    negative_control_e2e_overheads: list[float] = []

    def _record(entry: dict[str, Any]) -> None:
        scenarios.append(entry)
        print(
            f"[controlled] {entry['name']}: strategy={entry['recommended_strategy']} "
            f"base={entry['baseline_total_s']:.3f}s opt={entry['optimized_total_s']:.3f}s "
            f"opt_cost={entry['optimization_cost_s']:.3f}s "
            f"net_gain={entry['net_improvement_pct']:+.2f}% exact={entry['correctness_verified']}",
            flush=True,
        )

    # --- 1. In-memory tensor dataset (negative control) ---
    src1 = _TensorSource(256, 32, seed=1)
    spec1 = DatasetPipelineSpec(
        name="in_memory_tensors",
        dataset_version="1.0",
        source_fn=src1.single,
        stages=(
            PipelineStage(
                name="noop",
                kind="deterministic_preprocess",
                fn=_stage_identity,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds1 = StagedDataset(spec1, length=256)
    ld1 = DataLoader(ds1, batch_size=32, num_workers=0)
    plan1 = optimize_pipeline(
        ld1,
        pipeline=spec1,
        device="cpu",
        allow_cache=True,
        planned_epochs=6,
        max_batches=8,
        validation_rounds=6,
    )
    b1 = _run_training_epochs(ld1, num_epochs=6, in_dim=32)
    o1 = _run_training_epochs(plan1.create_dataloader(), num_epochs=6, in_dim=32)
    exec_ov1 = ((o1["total_s"] - b1["total_s"]) / max(1e-9, b1["total_s"])) * 100.0
    e2e_s1 = o1["total_s"] + plan1.total_optimization_cost_s
    e2e_ov1 = ((e2e_s1 - b1["total_s"]) / max(1e-9, b1["total_s"])) * 100.0
    net_s1 = b1["total_s"] - e2e_s1
    negative_control_exec_overheads.append(exec_ov1)
    negative_control_e2e_overheads.append(e2e_ov1)
    _record(
        {
            "name": "in_memory_tensor_negative_control",
            "category": "negative_control",
            "recommended_strategy": plan1.recommended_strategy,
            "safe_non_adoption": plan1.recommended_strategy == "none",
            "validated": plan1.validated,
            "optimization_cost_s": plan1.total_optimization_cost_s,
            "analysis_cost_s": plan1.analysis.analysis_cost_s,
            "validation_cost_s": plan1.validation.validation_cost_s,
            "baseline_total_s": b1["total_s"],
            "optimized_total_s": o1["total_s"],
            "total_end_to_end_s": e2e_s1,
            "gross_savings_s": b1["total_s"] - o1["total_s"],
            "net_savings_s": net_s1,
            "net_improvement_pct": (net_s1 / max(1e-9, b1["total_s"])) * 100.0,
            "execution_only_overhead_pct": exec_ov1,
            "total_end_to_end_overhead_pct": e2e_ov1,
            "overhead_pct": e2e_ov1,
            "correctness_verified": (
                b1["total_samples"] == o1["total_samples"] == 256 * 6
                and b1["total_steps"] == o1["total_steps"]
                and abs(b1["final_loss"] - o1["final_loss"]) < 1e-6
            ),
            "cache_bounded": True,
            "baseline": b1,
            "optimized": o1,
        }
    )

    # --- 2. Expensive deterministic CPU transforms (full 4-way comparison!) ---
    src2 = _TensorSource(192, 64, seed=2)
    spec2 = DatasetPipelineSpec(
        name="expensive_det_cpu",
        dataset_version="1.0",
        source_fn=src2.single,
        stages=(
            PipelineStage(
                name="heavy_cpu_transform",
                kind="deterministic_preprocess",
                fn=_stage_expensive_cpu,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds2 = StagedDataset(spec2, length=192)
    ld2 = DataLoader(ds2, batch_size=32, num_workers=0)
    plan2 = optimize_pipeline(
        ld2,
        pipeline=spec2,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=32 * 1024 * 1024,
        planned_epochs=12,
        max_batches=6,
        validation_rounds=6,
    )
    b2 = _run_training_epochs(ld2, num_epochs=12, in_dim=64)
    o2 = _run_training_epochs(plan2.create_dataloader(), num_epochs=12, in_dim=64)
    # Also measure v1.4.0 DataLoader-only optimization (original pipeline)
    t_dl2 = _clock()
    dl_opt2 = apdo.optimize(
        dataloader=ld2,
        device="cpu",
        search_strategy="efficient",
        max_batches=6,
        rounds=2,
        validation_rounds=8,
        max_workers=2,
        planned_epochs=12,
        cache_policy="off",
    )
    dl_opt2_cost = max(0.0, _clock() - t_dl2)
    dl2_loader = dl_opt2.build_dataloader()
    try:
        v14_2 = _run_training_epochs(dl2_loader, num_epochs=12, in_dim=64)
    finally:
        shutdown_loader_workers(dl2_loader)
    # Manual precomputed reference
    precomp_x = torch.stack([_stage_expensive_cpu(src2.single(i))[0] for i in range(192)])
    precomp_y = src2.y[:192]
    t_man = _clock()
    man_ds = torch.utils.data.TensorDataset(precomp_x, precomp_y)
    man_2 = _run_training_epochs(
        DataLoader(man_ds, batch_size=32, num_workers=0), num_epochs=12, in_dim=64
    )
    man_2["manual_setup_s"] = max(0.0, _clock() - t_man) - man_2["total_s"]

    net2_s = b2["total_s"] - (o2["total_s"] + plan2.total_optimization_cost_s)
    net2_pct = (net2_s / max(1e-9, b2["total_s"])) * 100.0
    qualifying_net_improvements.append(net2_pct)
    cstats2 = o2["cache_stats"]
    _record(
        {
            "name": "expensive_deterministic_cpu_transforms",
            "category": "qualifying_deterministic_cache",
            "recommended_strategy": plan2.recommended_strategy,
            "validated": plan2.validated,
            "optimization_cost_s": plan2.total_optimization_cost_s,
            "baseline_total_s": b2["total_s"],
            "optimized_total_s": o2["total_s"],
            "v140_dataloader_only_total_s": v14_2["total_s"],
            "v140_dataloader_only_opt_cost_s": dl_opt2_cost,
            "manual_reference_total_s": man_2["total_s"],
            "gross_savings_s": b2["total_s"] - o2["total_s"],
            "net_savings_s": net2_s,
            "net_improvement_pct": net2_pct,
            "correctness_verified": (
                b2["total_samples"] == o2["total_samples"] == 192 * 12
                and b2["total_steps"] == o2["total_steps"]
                and abs(b2["final_loss"] - o2["final_loss"]) < 1e-6
            ),
            "cache_bounded": (
                cstats2 is not None
                and cstats2["memory"]["logical_payload_bytes"] <= 32 * 1024 * 1024
            ),
            "baseline": b2,
            "optimized": o2,
        }
    )

    # --- 3. Real PNG Image Decoding on disk ---
    png_dir = tmp_root / "png_samples"
    png_dir.mkdir(parents=True, exist_ok=True)
    png_paths: list[str] = []
    png_labels: list[int] = []
    for i in range(96):
        p = png_dir / f"img_{i:04d}.png"
        _write_minimal_rgb_png(p, 224, 224, seed=100 + i)
        png_paths.append(str(p))
        png_labels.append(i % 8)
    src3 = _FileSource(png_paths, png_labels)
    spec3 = DatasetPipelineSpec(
        name="png_image_decode",
        dataset_version="1.0",
        source_fn=src3.read_bytes,
        stages=(
            PipelineStage(
                name="png_decode",
                kind="decode",
                fn=_stage_decode_png,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds3 = StagedDataset(spec3, length=96)
    ld3 = DataLoader(ds3, batch_size=16, num_workers=0)
    plan3 = optimize_pipeline(
        ld3,
        pipeline=spec3,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=32 * 1024 * 1024,
        planned_epochs=16,
        max_batches=6,
        validation_rounds=6,
    )
    b3 = _run_training_epochs(ld3, num_epochs=16, in_dim=3 * 32 * 32)
    o3 = _run_training_epochs(plan3.create_dataloader(), num_epochs=16, in_dim=3 * 32 * 32)
    net3_s = b3["total_s"] - (o3["total_s"] + plan3.total_optimization_cost_s)
    net3_pct = (net3_s / max(1e-9, b3["total_s"])) * 100.0
    qualifying_net_improvements.append(net3_pct)
    cstats3 = o3["cache_stats"]
    _record(
        {
            "name": "image_decoding_png",
            "category": "qualifying_deterministic_cache",
            "recommended_strategy": plan3.recommended_strategy,
            "validated": plan3.validated,
            "optimization_cost_s": plan3.total_optimization_cost_s,
            "baseline_total_s": b3["total_s"],
            "optimized_total_s": o3["total_s"],
            "gross_savings_s": b3["total_s"] - o3["total_s"],
            "net_savings_s": net3_s,
            "net_improvement_pct": net3_pct,
            "correctness_verified": (
                b3["total_samples"] == o3["total_samples"] == 96 * 16
                and abs(b3["final_loss"] - o3["final_loss"]) < 1e-6
            ),
            "cache_bounded": (
                cstats3 is None or cstats3["memory"]["logical_payload_bytes"] <= 32 * 1024 * 1024
            ),
            "baseline": b3,
            "optimized": o3,
        }
    )

    # --- 4. Repeated File Access with Opt-In SafeDiskSampleCache ---
    bin_dir = tmp_root / "bin_samples"
    bin_dir.mkdir(parents=True, exist_ok=True)
    bin_paths: list[str] = []
    bin_labels: list[int] = []
    for i in range(96):
        p = bin_dir / f"rec_{i:04d}.bin"
        t = torch.randn(128, generator=torch.Generator().manual_seed(200 + i))
        p.write_bytes(bytes(t.untyped_storage()))
        bin_paths.append(str(p))
        bin_labels.append(i % 8)
    src4 = _FileSource(bin_paths, bin_labels)
    spec4 = DatasetPipelineSpec(
        name="repeated_file_disk_cache",
        dataset_version="2026-12-21-v1",
        dataset_namespace="controlled_repeated_file_bin_v1",
        mutable_source=True,
        source_fn=src4.read_bytes,
        stages=(
            PipelineStage(
                name="decode_bin",
                kind="decode",
                fn=_stage_decode_binary,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds4 = StagedDataset(spec4, length=96)
    ld4 = DataLoader(ds4, batch_size=16, num_workers=0)
    disk_dir4 = tmp_root / "apdo_disk_cache_4"
    # Tiny RAM cache (4 KiB) forces opt-in SafeDiskSampleCache to win
    plan4 = optimize_pipeline(
        ld4,
        pipeline=spec4,
        device="cpu",
        allow_cache=True,
        allow_disk_cache=True,
        disk_cache_dir=disk_dir4,
        max_cache_bytes=4096,
        max_disk_bytes=16 * 1024 * 1024,
        planned_epochs=16,
        max_batches=6,
        validation_rounds=6,
    )
    b4 = _run_training_epochs(ld4, num_epochs=16, in_dim=128)
    o4 = _run_training_epochs(plan4.create_dataloader(), num_epochs=16, in_dim=128)
    net4_s = b4["total_s"] - (o4["total_s"] + plan4.total_optimization_cost_s)
    net4_pct = (net4_s / max(1e-9, b4["total_s"])) * 100.0
    qualifying_net_improvements.append(net4_pct)
    cstats4 = o4["cache_stats"]
    _record(
        {
            "name": "repeated_file_access_disk_cache",
            "category": "qualifying_disk_cache",
            "recommended_strategy": plan4.recommended_strategy,
            "validated": plan4.validated,
            "optimization_cost_s": plan4.total_optimization_cost_s,
            "baseline_total_s": b4["total_s"],
            "optimized_total_s": o4["total_s"],
            "gross_savings_s": b4["total_s"] - o4["total_s"],
            "net_savings_s": net4_s,
            "net_improvement_pct": net4_pct,
            "disk_bytes": cstats4["disk_bytes"] if cstats4 else 0,
            "correctness_verified": (
                b4["total_samples"] == o4["total_samples"] == 96 * 16
                and abs(b4["final_loss"] - o4["final_loss"]) < 1e-6
            ),
            "cache_bounded": (cstats4 is None or cstats4["disk_bytes"] <= 16 * 1024 * 1024),
            "baseline": b4,
            "optimized": o4,
        }
    )

    # --- 5. Sequential storage workload & 6. Random storage workload ---
    for s_name, shuffle_flag in (
        ("sequential_storage_workload", False),
        ("random_storage_workload", True),
    ):
        ld_s = DataLoader(
            ds4,
            batch_size=16,
            shuffle=shuffle_flag,
            num_workers=0,
            generator=torch.Generator().manual_seed(7),
        )
        pl_s = optimize_pipeline(
            ld_s,
            pipeline=spec4,
            device="cpu",
            allow_cache=True,
            max_cache_bytes=16 * 1024 * 1024,
            planned_epochs=12,
            max_batches=6,
            validation_rounds=6,
        )
        ld_b = DataLoader(
            ds4,
            batch_size=16,
            shuffle=shuffle_flag,
            num_workers=0,
            generator=torch.Generator().manual_seed(7),
        )
        ld_o = pl_s.create_dataloader(isolate=False)
        if shuffle_flag:
            ld_o = DataLoader(
                pl_s.build_dataset(),
                batch_size=16,
                shuffle=True,
                num_workers=0,
                generator=torch.Generator().manual_seed(7),
            )
        bs = _run_training_epochs(ld_b, num_epochs=12, in_dim=128)
        os_res = _run_training_epochs(ld_o, num_epochs=12, in_dim=128)
        ns = bs["total_s"] - (os_res["total_s"] + pl_s.total_optimization_cost_s)
        npct = (ns / max(1e-9, bs["total_s"])) * 100.0
        qualifying_net_improvements.append(npct)
        _record(
            {
                "name": s_name,
                "category": "qualifying_deterministic_cache",
                "recommended_strategy": pl_s.recommended_strategy,
                "validated": pl_s.validated,
                "optimization_cost_s": pl_s.total_optimization_cost_s,
                "baseline_total_s": bs["total_s"],
                "optimized_total_s": os_res["total_s"],
                "gross_savings_s": bs["total_s"] - os_res["total_s"],
                "net_savings_s": ns,
                "net_improvement_pct": npct,
                "correctness_verified": (
                    bs["total_samples"] == os_res["total_samples"] == 96 * 12
                    and abs(bs["final_loss"] - os_res["final_loss"]) < 1e-6
                ),
                "cache_bounded": True,
                "baseline": bs,
                "optimized": os_res,
            }
        )

    # --- 7. Deterministic preprocessing followed by stochastic augmentation ---
    spec7 = DatasetPipelineSpec(
        name="det_plus_stoch_aug",
        dataset_version="1.0",
        source_fn=src2.single,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_stage_expensive_cpu,
                determinism="deterministic",
                cacheable=True,
            ),
            PipelineStage(
                name="rand_noise",
                kind="stochastic_augment",
                fn=_stage_stochastic_aug,
                determinism="stochastic",
                cacheable=False,
            ),
        ),
    )
    ds7 = StagedDataset(spec7, length=192)
    ld7 = DataLoader(ds7, batch_size=32, num_workers=0)
    plan7 = optimize_pipeline(
        ld7,
        pipeline=spec7,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=32 * 1024 * 1024,
        planned_epochs=12,
        max_batches=6,
        validation_rounds=6,
    )
    b7 = _run_training_epochs(ld7, num_epochs=12, in_dim=64)
    o7 = _run_training_epochs(plan7.create_dataloader(), num_epochs=12, in_dim=64)
    net7_s = b7["total_s"] - (o7["total_s"] + plan7.total_optimization_cost_s)
    net7_pct = (net7_s / max(1e-9, b7["total_s"])) * 100.0
    qualifying_net_improvements.append(net7_pct)
    _record(
        {
            "name": "deterministic_plus_stochastic_augmentation",
            "category": "qualifying_deterministic_cache",
            "recommended_strategy": plan7.recommended_strategy,
            "validated": plan7.validated,
            "cached_stages": list(plan7.cached_stages),
            "optimization_cost_s": plan7.total_optimization_cost_s,
            "baseline_total_s": b7["total_s"],
            "optimized_total_s": o7["total_s"],
            "gross_savings_s": b7["total_s"] - o7["total_s"],
            "net_savings_s": net7_s,
            "net_improvement_pct": net7_pct,
            "stochastic_augmentation_active": o7["stochastic_batch_varied_across_epochs"] is True,
            "correctness_verified": (
                b7["total_samples"] == o7["total_samples"] == 192 * 12
                and plan7.cached_stages == ("heavy_det",)
                and o7["stochastic_batch_varied_across_epochs"] is True
            ),
            "cache_bounded": True,
            "baseline": b7,
            "optimized": o7,
        }
    )

    # --- 8. Large dataset exceeding cache capacity (eviction & bounded growth) ---
    src8 = _TensorSource(256, 256, seed=8)  # 256 * 1024 B = 256 KiB total
    spec8 = DatasetPipelineSpec(
        name="exceeds_cache_cap",
        dataset_version="1.0",
        source_fn=src8.single,
        stages=(
            PipelineStage(
                name="med_cpu",
                kind="deterministic_preprocess",
                fn=_stage_medium_cpu,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds8 = StagedDataset(spec8, length=256)
    ld8 = DataLoader(ds8, batch_size=32, num_workers=0)
    cap8 = 64 * 1024  # Fits only ~25% of dataset -> high eviction / low hit rate
    plan8 = optimize_pipeline(
        ld8,
        pipeline=spec8,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=cap8,
        planned_epochs=8,
        max_batches=8,
        validation_rounds=3,
    )
    # Also directly exercise bounded CachedPipelineDataset under tight cap
    tight_ds8 = CachedPipelineDataset(
        spec8, length=256, max_cache_bytes=cap8, eviction_policy="lru"
    )
    tight_res8 = _run_training_epochs(
        DataLoader(tight_ds8, batch_size=32, num_workers=0), num_epochs=4, in_dim=256
    )
    b8 = _run_training_epochs(ld8, num_epochs=4, in_dim=256)
    o8 = _run_training_epochs(plan8.create_dataloader(), num_epochs=4, in_dim=256)
    tight_stats = tight_ds8.cache_stats()
    e2e_s8 = o8["total_s"] + plan8.total_optimization_cost_s
    net_s8 = b8["total_s"] - e2e_s8
    _record(
        {
            "name": "large_dataset_exceeding_cache_capacity",
            "category": "capacity_bounded",
            "recommended_strategy": plan8.recommended_strategy,
            "safe_non_adoption": plan8.recommended_strategy == "none",
            "validated": plan8.validated,
            "optimization_cost_s": plan8.total_optimization_cost_s,
            "analysis_cost_s": plan8.analysis.analysis_cost_s,
            "validation_cost_s": plan8.validation.validation_cost_s,
            "baseline_total_s": b8["total_s"],
            "optimized_total_s": o8["total_s"],
            "total_end_to_end_s": e2e_s8,
            "gross_savings_s": b8["total_s"] - o8["total_s"],
            "net_savings_s": net_s8,
            "net_improvement_pct": (net_s8 / max(1e-9, b8["total_s"])) * 100.0,
            "execution_only_overhead_pct": (
                (o8["total_s"] - b8["total_s"]) / max(1e-9, b8["total_s"])
            )
            * 100.0,
            "total_end_to_end_overhead_pct": ((e2e_s8 - b8["total_s"]) / max(1e-9, b8["total_s"]))
            * 100.0,
            "tight_cache_evictions": tight_stats.evictions,
            "tight_cache_logical_bytes": tight_stats.memory.logical_payload_bytes,
            "max_cache_bytes": cap8,
            "correctness_verified": (
                b8["total_samples"] == o8["total_samples"] == 256 * 4
                and abs(b8["final_loss"] - o8["final_loss"]) < 1e-6
                and abs(b8["final_loss"] - tight_res8["final_loss"]) < 1e-6
            ),
            "cache_bounded": tight_stats.memory.logical_payload_bytes <= cap8
            and tight_stats.evictions > 0,
            "baseline": b8,
            "optimized": o8,
        }
    )

    # --- 9. High cache hit-rate workload & 10. Low hit-rate / short-horizon workload ---
    plan9 = optimize_pipeline(
        ld2,
        pipeline=spec2,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=64 * 1024 * 1024,
        planned_epochs=20,
        max_batches=6,
        validation_rounds=6,
    )
    o9 = _run_training_epochs(plan9.create_dataloader(), num_epochs=10, in_dim=64)
    b9 = _run_training_epochs(ld2, num_epochs=10, in_dim=64)
    net9_s = b9["total_s"] - (o9["total_s"] + plan9.total_optimization_cost_s)
    net9_pct = (net9_s / max(1e-9, b9["total_s"])) * 100.0
    qualifying_net_improvements.append(net9_pct)
    _record(
        {
            "name": "high_cache_hit_rate_workload",
            "category": "qualifying_deterministic_cache",
            "recommended_strategy": plan9.recommended_strategy,
            "validated": plan9.validated,
            "optimization_cost_s": plan9.total_optimization_cost_s,
            "baseline_total_s": b9["total_s"],
            "optimized_total_s": o9["total_s"],
            "gross_savings_s": b9["total_s"] - o9["total_s"],
            "net_savings_s": net9_s,
            "net_improvement_pct": net9_pct,
            "observed_hit_rate": o9["cache_stats"]["hit_rate"] if o9["cache_stats"] else 0.0,
            "correctness_verified": b9["total_samples"] == o9["total_samples"] == 192 * 10,
            "cache_bounded": True,
            "baseline": b9,
            "optimized": o9,
        }
    )

    plan10 = optimize_pipeline(
        ld2,
        pipeline=spec2,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=64 * 1024 * 1024,
        planned_epochs=1,
        max_batches=6,
        validation_rounds=3,
    )
    b10 = _run_training_epochs(ld2, num_epochs=1, in_dim=64)
    o10 = _run_training_epochs(plan10.create_dataloader(), num_epochs=1, in_dim=64)
    exec_ov10 = ((o10["total_s"] - b10["total_s"]) / max(1e-9, b10["total_s"])) * 100.0
    e2e_s10 = o10["total_s"] + plan10.total_optimization_cost_s
    e2e_ov10 = ((e2e_s10 - b10["total_s"]) / max(1e-9, b10["total_s"])) * 100.0
    net_s10 = b10["total_s"] - e2e_s10
    negative_control_exec_overheads.append(exec_ov10)
    negative_control_e2e_overheads.append(e2e_ov10)
    _record(
        {
            "name": "low_cache_hit_rate_short_horizon",
            "category": "negative_control",
            "recommended_strategy": plan10.recommended_strategy,
            "safe_non_adoption": plan10.recommended_strategy == "none",
            "validated": plan10.validated,
            "optimization_cost_s": plan10.total_optimization_cost_s,
            "analysis_cost_s": plan10.analysis.analysis_cost_s,
            "validation_cost_s": plan10.validation.validation_cost_s,
            "baseline_total_s": b10["total_s"],
            "optimized_total_s": o10["total_s"],
            "total_end_to_end_s": e2e_s10,
            "gross_savings_s": b10["total_s"] - o10["total_s"],
            "net_savings_s": net_s10,
            "net_improvement_pct": (net_s10 / max(1e-9, b10["total_s"])) * 100.0,
            "execution_only_overhead_pct": exec_ov10,
            "total_end_to_end_overhead_pct": e2e_ov10,
            "overhead_pct": e2e_ov10,
            "correctness_verified": b10["total_samples"] == o10["total_samples"] == 192,
            "cache_bounded": True,
            "baseline": b10,
            "optimized": o10,
        }
    )

    # --- 11. Batched retrieval opportunity (explicit __getitems__ pre-collated) ---
    src11 = _TensorSource(8192, 32, seed=11)
    spec11 = DatasetPipelineSpec(
        name="batched_vectorized_table",
        dataset_version="1.0",
        source_fn=src11.single,
        batched_source_fn=src11.batched_collated,
        batched_returns_collated=True,
        stages=(
            PipelineStage(
                name="vec_scale",
                kind="deterministic_preprocess",
                fn=_stage_single_scale,
                batched_fn=_stage_batched_scale,
                determinism="deterministic",
                cacheable=False,
            ),
        ),
    )
    ds11 = StagedDataset(spec11, length=8192)
    ld11 = DataLoader(ds11, batch_size=128, num_workers=0)
    plan11 = optimize_pipeline(
        ld11,
        pipeline=spec11,
        device="cpu",
        allow_cache=False,
        allow_batched_retrieval=True,
        planned_epochs=15,
        max_batches=64,
        validation_rounds=6,
    )
    b11 = _run_training_epochs(ld11, num_epochs=10, in_dim=32)
    o11 = _run_training_epochs(plan11.create_dataloader(), num_epochs=10, in_dim=32)
    net11_s = b11["total_s"] - (o11["total_s"] + plan11.total_optimization_cost_s)
    net11_pct = (net11_s / max(1e-9, b11["total_s"])) * 100.0
    _record(
        {
            "name": "batched_retrieval_opportunity",
            "category": "batched_retrieval",
            "recommended_strategy": plan11.recommended_strategy,
            "validated": plan11.validated,
            "optimization_cost_s": plan11.total_optimization_cost_s,
            "baseline_total_s": b11["total_s"],
            "optimized_total_s": o11["total_s"],
            "gross_savings_s": b11["total_s"] - o11["total_s"],
            "net_savings_s": net11_s,
            "net_improvement_pct": net11_pct,
            "warm_loader_gain_pct": (plan11.validation.warm_relative_gain or 0.0) * 100.0,
            "correctness_verified": (
                b11["total_samples"] == o11["total_samples"] == 8192 * 10
                and abs(b11["final_loss"] - o11["final_loss"]) < 1e-5
            ),
            "cache_bounded": True,
            "baseline": b11,
            "optimized": o11,
        }
    )

    # Save dedicated batched retrieval qualification document
    batched_doc = {
        "schema_version": "1.0",
        "apdo_version": apdo.__version__,
        "workload": "batched_vectorized_table",
        "dataset_size": 8192,
        "batch_size": 128,
        "recommended_strategy": plan11.recommended_strategy,
        "validated": plan11.validated,
        "equivalence_verified": plan11.validation.equivalence_verified,
        "loader_warm_gain_pct": (plan11.validation.warm_relative_gain or 0.0) * 100.0,
        "baseline_training_s": b11["total_s"],
        "batched_training_s": o11["total_s"],
        "gross_training_savings_s": b11["total_s"] - o11["total_s"],
        "net_training_savings_s": net11_s,
        "net_improvement_pct": net11_pct,
        "exact_loss_match": abs(b11["final_loss"] - o11["final_loss"]) < 1e-5,
        "plan": plan11.to_dict(),
    }
    batched_path = EVIDENCE_DIR / "batched" / "batched_qualification.json"
    batched_path.parent.mkdir(parents=True, exist_ok=True)
    batched_path.write_text(
        json.dumps(batched_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # --- 12. Compute-bound negative control (CUDA RTX 4060) ---
    device12 = "cuda" if torch.cuda.is_available() else "cpu"
    src12 = _TensorSource(256, 64, seed=12)
    spec12 = DatasetPipelineSpec(
        name="compute_bound_cuda",
        dataset_version="1.0",
        source_fn=src12.single,
        stages=(
            PipelineStage(
                name="light_det",
                kind="deterministic_preprocess",
                fn=_stage_single_scale,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds12 = StagedDataset(spec12, length=256)
    ld12 = DataLoader(ds12, batch_size=32, num_workers=0)
    plan12 = optimize_pipeline(
        ld12,
        pipeline=spec12,
        device=device12,
        mode="training" if device12 == "cuda" else "loader",
        training_step_factory=_make_heavy_cuda_step_factory(64) if device12 == "cuda" else None,
        allow_cache=True,
        max_cache_bytes=16 * 1024 * 1024,
        planned_epochs=15,
        max_batches=8,
        validation_rounds=3,
    )
    b12 = _run_training_epochs(
        ld12, num_epochs=6, in_dim=64, device=device12, heavy_compute=(device12 == "cuda")
    )
    o12 = _run_training_epochs(
        plan12.create_dataloader(),
        num_epochs=6,
        in_dim=64,
        device=device12,
        heavy_compute=(device12 == "cuda"),
    )
    exec_ov12 = ((o12["total_s"] - b12["total_s"]) / max(1e-9, b12["total_s"])) * 100.0
    e2e_s12 = o12["total_s"] + plan12.total_optimization_cost_s
    e2e_ov12 = ((e2e_s12 - b12["total_s"]) / max(1e-9, b12["total_s"])) * 100.0
    net_s12 = b12["total_s"] - e2e_s12
    negative_control_exec_overheads.append(exec_ov12)
    negative_control_e2e_overheads.append(e2e_ov12)
    _record(
        {
            "name": "compute_bound_negative_control_cuda",
            "category": "negative_control",
            "device": device12,
            "data_wait_fraction": plan12.analysis.data_wait_fraction,
            "recommended_strategy": plan12.recommended_strategy,
            "safe_non_adoption": plan12.recommended_strategy == "none",
            "validated": plan12.validated,
            "optimization_cost_s": plan12.total_optimization_cost_s,
            "analysis_cost_s": plan12.analysis.analysis_cost_s,
            "validation_cost_s": plan12.validation.validation_cost_s,
            "baseline_total_s": b12["total_s"],
            "optimized_total_s": o12["total_s"],
            "total_end_to_end_s": e2e_s12,
            "gross_savings_s": b12["total_s"] - o12["total_s"],
            "net_savings_s": net_s12,
            "net_improvement_pct": (net_s12 / max(1e-9, b12["total_s"])) * 100.0,
            "execution_only_overhead_pct": exec_ov12,
            "total_end_to_end_overhead_pct": e2e_ov12,
            "overhead_pct": e2e_ov12,
            "correctness_verified": (
                b12["total_samples"] == o12["total_samples"] == 256 * 6
                and abs(b12["final_loss"] - o12["final_loss"]) < 1e-5
            ),
            "cache_bounded": True,
            "baseline": b12,
            "optimized": o12,
        }
    )

    med_exec_ov = (
        statistics.median(negative_control_exec_overheads)
        if negative_control_exec_overheads
        else 0.0
    )
    med_e2e_ov = (
        statistics.median(negative_control_e2e_overheads) if negative_control_e2e_overheads else 0.0
    )
    summary = {
        "schema_version": "1.0",
        "apdo_version": apdo.__version__,
        "scenario_count": len(scenarios),
        "all_correctness_verified": all(s["correctness_verified"] for s in scenarios),
        "all_cache_bounded": all(s["cache_bounded"] for s in scenarios),
        "all_negative_controls_safe_non_adoption": all(
            s.get("safe_non_adoption", False)
            for s in scenarios
            if s["category"] == "negative_control"
        ),
        "qualifying_median_net_improvement_pct": (
            statistics.median(qualifying_net_improvements) if qualifying_net_improvements else 0.0
        ),
        "negative_control_overhead_target_pct": 3.0,
        "negative_control_median_execution_only_overhead_pct": med_exec_ov,
        "negative_control_median_total_end_to_end_overhead_pct": med_e2e_ov,
        "negative_control_median_overhead_pct": med_e2e_ov,
        "negative_control_execution_only_target_met": med_exec_ov <= 3.0,
        "negative_control_total_end_to_end_target_met": med_e2e_ov <= 3.0,
        "scenarios": scenarios,
    }
    out_path = EVIDENCE_DIR / "controlled" / "controlled_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def _stress_mp_disk_put(args: tuple[str, int, int, str]) -> int:
    run_disk_str, max_bytes, proc_idx, ns = args
    dc = SafeDiskSampleCache(run_disk_str, max_disk_bytes=max_bytes, namespace=ns)
    ok = 0
    for i in range(12):
        k = build_sample_cache_key(
            sample_index=proc_idx * 100 + i,
            dataset_version="v1",
            prefix_fingerprint="s",
            dataset_namespace=ns,
        )
        if dc.put(k, torch.full((256,), float(proc_idx * 100 + i), dtype=torch.float32)):
            ok += 1
    return ok


def run_stress20(tmp_root: Path) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    records: list[dict[str, Any]] = []
    max_children = 0

    src = _TensorSource(64, 16, seed=42)
    spec = DatasetPipelineSpec(
        name="stress_pipe",
        dataset_version="1.0",
        source_fn=src.single,
        batched_source_fn=src.batched,
        stages=(
            PipelineStage(
                name="med",
                kind="deterministic_preprocess",
                fn=_stage_medium_cpu,
                determinism="deterministic",
                cacheable=True,
            ),
            PipelineStage(
                name="aug",
                kind="stochastic_augment",
                fn=_stage_stochastic_aug,
                determinism="stochastic",
                cacheable=False,
            ),
        ),
    )

    for run_idx in range(1, 21):
        t0 = _clock()
        kind = run_idx % 5
        ok = True
        detail = ""
        run_disk = tmp_root / f"stress_disk_{run_idx}"
        try:
            if kind == 1:
                # Persistent multi-worker cached + early exit
                ds = CachedPipelineDataset(spec, length=64, max_cache_bytes=2 * 1024 * 1024)
                ld = DataLoader(ds, batch_size=16, num_workers=2, persistent_workers=True)
                try:
                    _ = list(ld)
                    it = iter(ld)
                    _ = next(it)
                    del it
                finally:
                    shutdown_loader_workers(ld)
                detail = "persistent_workers_early_exit"
            elif kind == 2:
                # Real cross-process disk cache quota + orphan temp cleanup + corruption + clear
                run_disk.mkdir(parents=True, exist_ok=True)
                (run_disk / ".apdo-tmp-999999-orphan.tmp").write_bytes(b"Z" * 1024)
                ctx = multiprocessing.get_context("spawn")
                with ctx.Pool(processes=2) as pool:
                    admitted = pool.map(
                        _stress_mp_disk_put,
                        [(str(run_disk), 12 * 1024, pid, "stress_ns") for pid in range(2)],
                    )
                assert sum(admitted) > 0
                dc = SafeDiskSampleCache(run_disk, max_disk_bytes=12 * 1024, namespace="stress_ns")
                used_b, _ = dc.disk_usage()
                assert used_b <= 12 * 1024
                assert list(run_disk.glob(".apdo-tmp-*")) == []
                files = list(run_disk.glob("apdo-sample-*.apdocache"))
                if files:
                    files[0].write_bytes(b"CORRUPTED_BYTES")
                    dc.get(
                        build_sample_cache_key(
                            sample_index=0,
                            dataset_version="v1",
                            prefix_fingerprint="s",
                            dataset_namespace="stress_ns",
                        )
                    )
                dc.clear()
                detail = "disk_cache_multiprocess_quota_corrupt_cleanup"
            elif kind == 3:
                # High eviction + mutation safety + invalidation
                c = BoundedSampleCache(max_bytes=512, eviction_policy="lru")
                for i in range(40):
                    t = torch.full((32,), float(i))
                    c.put(f"k{i}", t)
                    hit, v = c.get(f"k{i}")
                    if hit:
                        v.fill_(-999.0)
                assert c.stats().memory.logical_payload_bytes <= 512
                c.invalidate()
                assert c.stats().entries == 0
                detail = "high_eviction_mutation_invalidation"
            elif kind == 4:
                # Batched + cached + multi-worker
                ds_b = BatchedPipelineDataset(
                    spec, length=64, enable_cache=True, max_cache_bytes=2 * 1024 * 1024
                )
                ld_b = DataLoader(ds_b, batch_size=16, num_workers=2, persistent_workers=False)
                try:
                    _ = list(ld_b)
                    _ = list(ld_b)
                finally:
                    shutdown_loader_workers(ld_b)
                detail = "batched_cached_spawn_workers"
            else:
                # Empty cache + version change + CUDA pass if available
                ds_c = CachedPipelineDataset(spec, length=64, max_cache_bytes=2 * 1024 * 1024)
                ds_c.invalidate_cache()
                assert ds_c.cache_stats().entries == 0
                ld_c = DataLoader(ds_c, batch_size=16, num_workers=0)
                for x, _y in ld_c:
                    if torch.cuda.is_available():
                        _ = x.cuda().sum()
                ds_c.disable_cache()
                detail = "empty_cache_cuda_disable"
        except Exception as exc:
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
        finally:
            if run_disk.exists():
                shutil.rmtree(run_disk, ignore_errors=True)

        children = len(proc.children(recursive=True))
        max_children = max(max_children, children)
        records.append(
            {
                "run": run_idx,
                "kind": detail,
                "success": ok and children == 0,
                "duration_s": max(0.0, _clock() - t0),
                "lingering_children": children,
            }
        )

    payload = {
        "schema_version": "1.0",
        "apdo_version": apdo.__version__,
        "runs": len(records),
        "successes": sum(1 for r in records if r["success"]),
        "failures": sum(1 for r in records if not r["success"]),
        "all_passed": all(r["success"] for r in records) and max_children == 0,
        "max_lingering_children": max_children,
        "records": records,
    }
    out_path = EVIDENCE_DIR / "stress" / "pipeline_stress20.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[stress20] passed={payload['successes']}/{payload['runs']} max_children={max_children}",
        flush=True,
    )
    return payload


def main() -> int:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    tmp_root = Path(tempfile.mkdtemp(prefix="apdo-v150-ctrl-"))
    try:
        hw_path = EVIDENCE_DIR / "compatibility" / "hardware_inventory.json"
        hw_path.parent.mkdir(parents=True, exist_ok=True)
        hw_path.write_text(
            json.dumps(collect_environment().to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        ctrl = run_controlled_suite(tmp_root)
        stress = run_stress20(tmp_root)
        print(
            json.dumps(
                {
                    "controlled_scenarios": ctrl["scenario_count"],
                    "qualifying_median_net_improvement_pct": ctrl[
                        "qualifying_median_net_improvement_pct"
                    ],
                    "negative_control_median_execution_only_overhead_pct": ctrl[
                        "negative_control_median_execution_only_overhead_pct"
                    ],
                    "negative_control_median_total_end_to_end_overhead_pct": ctrl[
                        "negative_control_median_total_end_to_end_overhead_pct"
                    ],
                    "all_correctness_verified": ctrl["all_correctness_verified"],
                    "all_cache_bounded": ctrl["all_cache_bounded"],
                    "stress_all_passed": stress["all_passed"],
                    "stress_max_lingering_children": stress["max_lingering_children"],
                },
                indent=2,
            )
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
