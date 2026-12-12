from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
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


class ToyModel(nn.Module):
    def __init__(self, feature_dim: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(feature_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(-1)


class _DdpStep:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.model = DistributedDataParallel(ToyModel().to(device))
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.loss_fn = nn.BCEWithLogitsLoss()

    def __call__(self, batch) -> None:
        features, labels = batch
        features = features.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.model(features), labels)
        loss.backward()
        self.optimizer.step()


def create_cpu_ddp_training_step() -> _DdpStep:
    return _DdpStep(torch.device("cpu"))


def run(rank: int, world_size: int, port: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        dataset = SyntheticDataset()
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        loader = DataLoader(dataset, batch_size=8, sampler=sampler)

        result = optimize_distributed(
            loader,
            device=device,
            mode="training",
            allow_experimental_training=True,
            epochs=1,
            training_step_factory=create_cpu_ddp_training_step,
            max_workers=1,
            max_batches=8,
            warmup_runs=1,
            rounds=2,
            validation=False,
            seed=42,
        )
        if rank == 0:
            print(result.summary())
            result.to_json("reports/ddp_training_gloo.json")
            result.to_html("reports/ddp_training_gloo.html")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    world_size = 2
    port = os.environ.get("APDO_DIST_PORT", "29581")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    mp.spawn(run, args=(world_size, port), nprocs=world_size, join=True)
