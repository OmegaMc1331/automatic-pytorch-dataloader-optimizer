from __future__ import annotations

import os
import socket
import sys
from dataclasses import asdict

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from benchmarks.supervisor import ProcessSpec, ProcessSupervisor
from torch.utils.data import DataLoader, Dataset, DistributedSampler

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("APDO_RUN_FOUR_RANK") != "1",
    reason=(
        "Four-rank Windows qualification is run separately; repeated torch DLL "
        "loads in the full suite are resource-sensitive. The Ubuntu CI job runs it."
    ),
)


class _ToyDataset(Dataset):
    def __init__(self, size: int = 32) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor([float(index % 7)], dtype=torch.float32)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def _loader(rank: int, world_size: int) -> DataLoader:
    dataset = _ToyDataset()
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    )
    return DataLoader(dataset, batch_size=4, sampler=sampler)


def _worker(rank: int, world_size: int, port: int, queue) -> None:
    _setup(rank, world_size, port)
    try:
        from apdo.distributed import optimize_distributed

        result = optimize_distributed(
            _loader(rank, world_size),
            backend="gloo",
            device="cpu",
            max_batches=2,
            warmup_runs=0,
            repetitions=1,
            rounds=1,
            max_workers=1,
            validation=False,
        )
        queue.put(
            (
                rank,
                "ok",
                result.distributed["world_size"],
                result.distributed["protocol_version"],
            )
        )
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="GitHub Actions Windows runners cannot resolve the Gloo hostname.",
)
def test_four_rank_gloo_optimization() -> None:
    world_size = 4
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_port()
    specs = [
        ProcessSpec(rank=rank, target=_worker, args=(rank, world_size, port, queue))
        for rank in range(world_size)
    ]
    result = ProcessSupervisor(deadline_s=240.0, graceful_timeout_s=2.0).run(
        specs,
        queue=queue,
        message_count=world_size,
        context=context,
    )
    queue.close()
    queue.join_thread()
    assert not result.timed_out, [asdict(item) for item in result.outcomes]
    assert result.cleanup_verified, [asdict(item) for item in result.outcomes]
    assert all(item.exitcode == 0 for item in result.outcomes), result.outcomes
    messages = list(result.messages[:world_size])
    assert all(message[1] == "ok" for message in messages), messages
    assert {message[2] for message in messages} == {world_size}
    assert {message[3] for message in messages} == {"1.5"}
