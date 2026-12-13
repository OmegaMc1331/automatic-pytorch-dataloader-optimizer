from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed


class ControlledDistributedDataset(Dataset):
    def __init__(
        self,
        size: int = 256,
        feature_dim: int = 32,
        *,
        item_work_ms: float = 0.0,
        rank_delay_ms: float = 0.0,
        slow_rank: int | None = None,
        rank: int = 0,
    ) -> None:
        gen = torch.Generator().manual_seed(42)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 2, (size,), generator=gen).to(torch.float32)
        self.item_work_s = item_work_ms / 1000.0
        self.rank_delay_s = (
            rank_delay_ms / 1000.0 if slow_rank is not None and rank == slow_rank else 0.0
        )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        delay = self.item_work_s + self.rank_delay_s
        if delay > 0.0:
            time.sleep(delay)
        return self.features[index], self.labels[index]


class QualificationDdpModel(nn.Module):
    def __init__(self, feature_dim: int = 32, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class DdpStepFactory:
    def __init__(
        self,
        device_str: str,
        local_rank: int,
        *,
        feature_dim: int = 32,
        hidden_dim: int = 128,
        compute_repeats: int = 1,
    ) -> None:
        self.device_str = device_str
        self.local_rank = local_rank
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.compute_repeats = compute_repeats

    def __call__(self):
        device = torch.device(self.device_str)
        torch.manual_seed(2026)
        base_model = QualificationDdpModel(self.feature_dim, self.hidden_dim).to(device)
        if device.type == "cuda":
            model = DistributedDataParallel(
                base_model,
                device_ids=[device.index],
                output_device=device.index,
            )
        else:
            model = DistributedDataParallel(base_model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()
        repeats = self.compute_repeats

        def step(batch) -> None:
            x, y = batch
            x = x.to(device, non_blocking=device.type == "cuda")
            y = y.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            for _ in range(repeats - 1):
                out = out + model(x) * 0.01
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()

        return step


def _hardware_inventory() -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "uuid": str(getattr(props, "uuid", "")),
                    "total_memory_bytes": int(props.total_memory),
                }
            )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nccl_available": dist.is_nccl_available(),
        "gloo_available": dist.is_gloo_available(),
        "cuda_devices": gpus,
        "distinct_physical_gpu_count": len({g["uuid"] or str(g["index"]) for g in gpus}),
    }


def _verify_post_apdo_group(device: torch.device, rank: int, world_size: int) -> bool:
    probe = torch.tensor([rank + 1], dtype=torch.int64, device=device)
    dist.all_reduce(probe, op=dist.ReduceOp.SUM)
    expected = world_size * (world_size + 1) // 2
    return int(probe.item()) == expected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible multi-GPU NCCL / Gloo distributed qualification for APDO v1.2.0"
    )
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--output-dir", default="benchmarks/evidence-v1.2.0")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--max-total-workers", type=int, default=4)
    parser.add_argument("--validation-rounds", type=int, default=10)
    parser.add_argument("--stress-runs", type=int, default=20)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if world_size < 2:
        raise SystemExit(
            "Launch with torchrun --standalone --nnodes=1 --nproc-per-node=2 "
            "benchmarks/qualify_nccl_v120.py"
        )
    if args.backend == "nccl":
        if sys.platform != "linux" or not torch.cuda.is_available() or not dist.is_nccl_available():
            raise SystemExit("NCCL qualification requires Linux + CUDA + NCCL.")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    dist.init_process_group(args.backend, rank=rank, world_size=world_size)
    out_root = Path(args.output_dir)
    sub = "nccl" if args.backend == "nccl" else "gloo"
    try:
        # 1. Data-loading-bound controlled workload (efficient + grid + adaptive)
        ds_io = ControlledDistributedDataset(size=256, item_work_ms=1.5, rank=rank)
        sampler_io = DistributedSampler(ds_io, num_replicas=world_size, rank=rank, shuffle=True)
        loader_io = DataLoader(ds_io, batch_size=16, sampler=sampler_io, num_workers=0)
        res_io_eff = optimize_distributed(
            loader_io,
            backend=args.backend,
            device=device,
            search_strategy="efficient",
            recommendation_policy="profitable",
            planned_epochs=50,
            max_workers=args.max_workers,
            max_total_workers=args.max_total_workers,
            max_batches=None,
            epochs=2,
            warmup_runs=1,
            rounds=2,
            validation_rounds=args.validation_rounds,
            seed=42,
        )
        post_ok_io = _verify_post_apdo_group(device, rank, world_size)

        # 2. DDP training qualification with persistent workers & rank-0 authority
        ds_ddp = ControlledDistributedDataset(size=256, item_work_ms=0.2, rank=rank)
        sampler_ddp = DistributedSampler(ds_ddp, num_replicas=world_size, rank=rank, shuffle=True)
        loader_ddp = DataLoader(ds_ddp, batch_size=16, sampler=sampler_ddp, num_workers=0)
        res_ddp = optimize_distributed(
            loader_ddp,
            backend=args.backend,
            device=device,
            mode="training",
            allow_experimental_training=True,
            training_step_factory=DdpStepFactory(str(device), local_rank, compute_repeats=4),
            epochs=2,
            max_workers=args.max_workers,
            max_total_workers=args.max_total_workers,
            max_batches=None,
            warmup_runs=1,
            rounds=2,
            training_rounds=2,
            validation_rounds=args.validation_rounds,
            search_strategy="efficient",
            seed=42,
        )
        post_ok_ddp = _verify_post_apdo_group(device, rank, world_size)

        # 3. Rank-imbalance controlled workload
        ds_imb = ControlledDistributedDataset(
            size=128, item_work_ms=0.2, rank_delay_ms=2.0, slow_rank=world_size - 1, rank=rank
        )
        sampler_imb = DistributedSampler(ds_imb, num_replicas=world_size, rank=rank, shuffle=False)
        loader_imb = DataLoader(ds_imb, batch_size=16, sampler=sampler_imb, num_workers=0)
        res_imb = optimize_distributed(
            loader_imb,
            backend=args.backend,
            device=device,
            search_strategy="efficient",
            max_workers=args.max_workers,
            max_total_workers=args.max_total_workers,
            max_batches=None,
            warmup_runs=0,
            rounds=1,
            validation=False,
            seed=42,
        )

        # 4. Repeated stress qualification
        stress_records: list[dict[str, Any]] = []
        ds_stress = ControlledDistributedDataset(size=64, rank=rank)
        for run_idx in range(args.stress_runs):
            s_sampler = DistributedSampler(
                ds_stress, num_replicas=world_size, rank=rank, shuffle=False
            )
            s_loader = DataLoader(ds_stress, batch_size=8, sampler=s_sampler, num_workers=0)
            t0 = time.perf_counter()
            s_res = optimize_distributed(
                s_loader,
                backend=args.backend,
                device=device,
                max_workers=1,
                max_batches=4,
                warmup_runs=0,
                rounds=1,
                validation=False,
                seed=100 + run_idx,
            )
            usable = _verify_post_apdo_group(device, rank, world_size)
            stress_records.append(
                {
                    "run_index": run_idx,
                    "duration_s": time.perf_counter() - t0,
                    "best_config": s_res.best_config.to_dict(),
                    "group_usable_after": usable,
                }
            )

        if rank == 0:
            (out_root / sub).mkdir(parents=True, exist_ok=True)
            (out_root / "ddp").mkdir(parents=True, exist_ok=True)
            (out_root / "stress").mkdir(parents=True, exist_ok=True)
            (out_root / "hardware").mkdir(parents=True, exist_ok=True)
            (out_root / "hardware" / f"inventory_{sub}.json").write_text(
                json.dumps(_hardware_inventory(), indent=2) + "\n", encoding="utf-8"
            )
            res_io_eff.to_json(out_root / sub / f"io_bound_{sub}_w{world_size}.json")
            res_ddp.to_json(out_root / "ddp" / f"ddp_training_{sub}_w{world_size}.json")
            res_imb.to_json(out_root / sub / f"rank_imbalance_{sub}_w{world_size}.json")
            (out_root / "stress" / f"distributed_stress_{sub}_w{world_size}.json").write_text(
                json.dumps(
                    {
                        "backend": args.backend,
                        "world_size": world_size,
                        "planned_runs": args.stress_runs,
                        "completed_runs": len(stress_records),
                        "all_groups_usable": all(r["group_usable_after"] for r in stress_records),
                        "post_ok_io": post_ok_io,
                        "post_ok_ddp": post_ok_ddp,
                        "runs": stress_records,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"Completed {args.backend} w={world_size} qualification -> {out_root}", flush=True
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
