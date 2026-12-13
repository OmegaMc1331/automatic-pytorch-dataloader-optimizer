from __future__ import annotations

import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION, optimize_distributed


def _has_two_distinct_physical_gpus() -> bool:
    if sys.platform != "linux" or not torch.cuda.is_available() or not dist.is_nccl_available():
        return False
    count = torch.cuda.device_count()
    if count < 2:
        return False
    uuids = set()
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        uid = getattr(props, "uuid", None)
        uuids.add(str(uid) if uid is not None else f"idx:{idx}")
    return len(uuids) >= 2


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not _has_two_distinct_physical_gpus(),
        reason=(
            "Requires Linux with NCCL and at least 2 distinct physical NVIDIA CUDA GPUs; "
            "skipped rather than simulated."
        ),
    ),
]


class _NcclSyntheticDataset(Dataset):
    def __init__(self, size: int = 256, feature_dim: int = 32) -> None:
        gen = torch.Generator().manual_seed(42)
        self.x = torch.randn(size, feature_dim, generator=gen)
        self.y = torch.randint(0, 2, (size,), generator=gen).to(torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


class _NcclDdpModel(nn.Module):
    def __init__(self, feature_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _NcclDdpStepFactory:
    def __init__(self, local_rank: int) -> None:
        self.local_rank = local_rank

    def __call__(self):
        device = torch.device(f"cuda:{self.local_rank}")
        torch.manual_seed(777)
        model = DistributedDataParallel(
            _NcclDdpModel().to(device),
            device_ids=[self.local_rank],
            output_device=self.local_rank,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = nn.BCEWithLogitsLoss()

        def step(batch) -> None:
            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        return step


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _nccl_smoke_worker(rank: int, world_size: int, port: int, queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        ds = _NcclSyntheticDataset()
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True)
        loader = DataLoader(ds, batch_size=16, sampler=sampler, num_workers=0)
        result = optimize_distributed(
            loader,
            backend="nccl",
            device="auto",
            mode="training",
            allow_experimental_training=True,
            training_step_factory=_NcclDdpStepFactory(rank),
            epochs=2,
            max_workers=2,
            max_total_workers=4,
            max_batches=8,
            warmup_runs=1,
            rounds=2,
            training_rounds=2,
            validation_rounds=8,
            search_strategy="efficient",
            seed=42,
        )
        # Verify caller-owned NCCL process group remains usable after return (§58)
        probe = torch.tensor([rank + 1], dtype=torch.int64, device=f"cuda:{rank}")
        dist.all_reduce(probe, op=dist.ReduceOp.SUM)
        queue.put(
            {
                "rank": rank,
                "ok": True,
                "protocol": result.distributed["protocol_version"],
                "backend": result.distributed["backend"],
                "device_identities": result.distributed["device_identity_by_rank"],
                "device_identity_verified": result.distributed["device_identity_verified"],
                "best_config": result.best_config.to_dict(),
                "probe_sum": int(probe.item()),
                "gpu_resource_time_available": (
                    result.distributed["economic_accounting"]["gpu_resource_time"]["available"]
                ),
            }
        )
    except BaseException as exc:
        queue.put({"rank": rank, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        dist.destroy_process_group()


def test_real_two_gpu_nccl_ddp_qualification() -> None:
    world_size = 2
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    mp.spawn(_nccl_smoke_worker, args=(world_size, port, queue), nprocs=world_size, join=True)
    items = [queue.get(timeout=30) for _ in range(world_size)]
    assert all(item["ok"] for item in items), items
    assert {item["protocol"] for item in items} == {DISTRIBUTED_PROTOCOL_VERSION}
    assert {item["backend"] for item in items} == {"nccl"}
    assert all(item["device_identity_verified"] for item in items)
    assert len(set(items[0]["device_identities"])) == world_size
    assert items[0]["best_config"] == items[1]["best_config"]
    assert {item["probe_sum"] for item in items} == {3}
    assert all(item["gpu_resource_time_available"] for item in items)
