"""Single-node distributed DataLoader optimization quickstart (NCCL CUDA and Gloo CPU).

Linux multi-GPU NCCL invocation (requires >= 2 distinct physical NVIDIA GPUs):
    torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/distributed_quickstart.py

Local CPU Gloo fallback (Linux or Windows):
    python examples/distributed_quickstart.py
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed


class SyntheticDataset(Dataset):
    def __init__(self, size: int = 256, feature_dim: int = 16) -> None:
        gen = torch.Generator().manual_seed(42)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 2, (size,), generator=gen).to(torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]


def _run_worker(rank: int, world_size: int, backend: str, local_rank: int) -> None:
    if backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    dist.init_process_group(backend, rank=rank, world_size=world_size)
    try:
        dataset = SyntheticDataset()
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
        loader = DataLoader(dataset, batch_size=16, sampler=sampler, num_workers=0)

        result = optimize_distributed(
            loader,
            backend=backend,
            device=device,
            search_strategy="efficient",
            max_workers=2,
            max_total_workers=world_size * 2,
            max_batches=None,
            warmup_runs=1,
            rounds=2,
            validation_rounds=10,
            planned_epochs=20,
            seed=42,
        )

        # Build the recommended DataLoader and run one final epoch on the caller-owned group
        recommended_loader = result.build_dataloader()
        if isinstance(recommended_loader.sampler, DistributedSampler):
            recommended_loader.sampler.set_epoch(0)
        processed = sum(int(batch[0].shape[0]) for batch in recommended_loader)
        total = torch.tensor([processed], dtype=torch.int64, device=device)
        dist.all_reduce(total, op=dist.ReduceOp.SUM)

        if rank == 0:
            print(result.summary())
            print(f"Final epoch verified global samples: {int(total.item())}")
            os.makedirs("reports", exist_ok=True)
            result.to_json(f"reports/distributed_{backend}.json")
            result.to_html(f"reports/distributed_{backend}.html")
    finally:
        # Process-group lifecycle belongs to the caller; APDO never destroys it
        dist.destroy_process_group()


def _spawn_entry(rank: int, world_size: int, port: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    _run_worker(rank, world_size, "gloo", rank)


if __name__ == "__main__":
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        use_nccl = (
            sys.platform == "linux"
            and torch.cuda.is_available()
            and dist.is_nccl_available()
            and torch.cuda.device_count() >= world_size
        )
        _run_worker(rank, world_size, "nccl" if use_nccl else "gloo", local_rank)
    else:
        world_size = 2
        port = os.environ.get("APDO_DIST_PORT", "29580")
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = port
        mp.spawn(_spawn_entry, args=(world_size, port), nprocs=world_size, join=True)
