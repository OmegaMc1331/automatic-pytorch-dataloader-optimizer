from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed


class SyntheticDataset(Dataset):
    def __init__(self, size: int = 128, feature_dim: int = 8) -> None:
        self.features = torch.randn(size, feature_dim)
        self.labels = torch.randint(0, 2, (size,)).to(torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]


def run(rank: int, world_size: int, port: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        dataset = SyntheticDataset()
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler)

        result = optimize_distributed(
            loader,
            device="cpu",
            max_workers=2,
            max_batches=8,
            warmup_runs=1,
            rounds=2,
            validation_rounds=10,
            seed=42,
        )
        if rank == 0:
            print(result.summary())
            result.to_json("reports/distributed_gloo.json")
            result.to_html("reports/distributed_gloo.html")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    world_size = 2
    port = os.environ.get("APDO_DIST_PORT", "29580")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    mp.spawn(run, args=(world_size, port), nprocs=world_size, join=True)
