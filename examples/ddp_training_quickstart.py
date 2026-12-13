"""Single-node DistributedDataParallel training-aware optimization quickstart.

Linux multi-GPU NCCL invocation (requires >= 2 distinct physical NVIDIA GPUs):
    torchrun --standalone --nnodes=1 --nproc-per-node=2 examples/ddp_training_quickstart.py

Local CPU Gloo fallback (Linux or Windows):
    python examples/ddp_training_quickstart.py

Differences between Gloo CPU and NCCL CUDA:
- Gloo CPU runs with device="cpu" and does not use pin_memory or CUDA streams.
- NCCL CUDA requires Linux, one distinct physical GPU per rank (checked via device UUID),
  device="cuda:<local_rank>" (or device="auto"), and evaluates pin_memory=True candidates.
- Distributed training mode remains opt-in (allow_experimental_training=True); if a rank
  raises DistributedFatalError or DistributedTrainingError mid-collective, tear down and
  restart the process group from the caller.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed
from apdo.errors import DistributedFatalError, DistributedTrainingError


class SyntheticDataset(Dataset):
    def __init__(self, size: int = 128, feature_dim: int = 8) -> None:
        gen = torch.Generator().manual_seed(42)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 2, (size,), generator=gen).to(torch.float32)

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
        torch.manual_seed(101)
        base = ToyModel().to(device)
        if device.type == "cuda":
            self.model = DistributedDataParallel(
                base,
                device_ids=[device.index],
                output_device=device.index,
            )
        else:
            self.model = DistributedDataParallel(base)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.loss_fn = nn.BCEWithLogitsLoss()

    def __call__(self, batch) -> None:
        features, labels = batch
        non_blocking = self.device.type == "cuda"
        features = features.to(self.device, non_blocking=non_blocking)
        labels = labels.to(self.device, non_blocking=non_blocking)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.model(features), labels)
        loss.backward()
        self.optimizer.step()


class DdpTrainingStepFactory:
    def __init__(self, device_str: str) -> None:
        self.device_str = device_str

    def __call__(self) -> _DdpStep:
        return _DdpStep(torch.device(self.device_str))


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
        loader = DataLoader(dataset, batch_size=8, sampler=sampler)

        result = optimize_distributed(
            loader,
            backend=backend,
            device=device,
            mode="training",
            allow_experimental_training=True,
            epochs=1,
            training_step_factory=DdpTrainingStepFactory(str(device)),
            max_workers=1,
            max_batches=8,
            warmup_runs=1,
            rounds=2,
            validation=False,
            seed=42,
        )
        if rank == 0:
            print(result.summary())
            os.makedirs("reports", exist_ok=True)
            result.to_json(f"reports/ddp_training_{backend}.json")
            result.to_html(f"reports/ddp_training_{backend}.html")
    except (DistributedFatalError, DistributedTrainingError) as exc:
        print(f"rank {rank}: fatal distributed failure, restart required: {exc}", flush=True)
        raise
    finally:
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
        port = os.environ.get("APDO_DIST_PORT", "29581")
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = port
        mp.spawn(_spawn_entry, args=(world_size, port), nprocs=world_size, join=True)
