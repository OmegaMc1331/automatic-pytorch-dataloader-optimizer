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
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason=(
        "GitHub Actions Windows runners expose a hostname that PyTorch Gloo "
        "cannot resolve; the Ubuntu distributed job covers this path."
    ),
)


class _ToyDataset(Dataset):
    def __init__(self, size: int = 32) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor([float(index % 7)], dtype=torch.float32)


def _different_collate(batch):
    return batch


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)


def _loader(rank: int, world_size: int, *, mismatch: bool) -> DataLoader:
    dataset = _ToyDataset()
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    )
    collate = _different_collate if mismatch and rank == 1 else None
    return DataLoader(dataset, batch_size=4, sampler=sampler, collate_fn=collate)


def _optimize_worker(rank: int, world_size: int, port: int, queue) -> None:
    _setup(rank, world_size, port)
    try:
        from apdo.distributed.coordinator import optimize_distributed

        result = optimize_distributed(
            _loader(rank, world_size, mismatch=False),
            backend="gloo",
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
                result.settings.selection_metric,
                result.distributed["protocol_version"],
                result.distributed["world_size"],
                result.profitability.status,
            )
        )
    except BaseException as exc:  # pragma: no cover - reported by the parent process
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _mismatch_worker(rank: int, world_size: int, port: int, queue) -> None:
    _setup(rank, world_size, port)
    try:
        from apdo.distributed.coordinator import optimize_distributed

        optimize_distributed(
            _loader(rank, world_size, mismatch=True),
            backend="gloo",
            max_batches=2,
            warmup_runs=0,
            repetitions=1,
            rounds=1,
            max_workers=1,
            validation=False,
        )
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _run(target, *, world_size: int = 2):
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_port()
    specs = [
        ProcessSpec(rank=rank, target=target, args=(rank, world_size, port, queue))
        for rank in range(world_size)
    ]
    result = ProcessSupervisor(deadline_s=120.0).run(
        specs,
        queue=queue,
        message_count=world_size,
        context=context,
    )
    queue.close()
    queue.join_thread()
    assert not result.timed_out, [asdict(item) for item in result.outcomes]
    assert all(item.exitcode == 0 for item in result.outcomes), result.outcomes
    return list(result.messages[:world_size])


def test_two_rank_optimization_uses_amortized_metric_and_collective_contract() -> None:
    messages = _run(_optimize_worker)
    assert all(message[1] == "ok" for message in messages), messages
    assert {message[2] for message in messages} == {"amortized"}
    assert {message[3] for message in messages} == {"1.4"}
    assert {message[4] for message in messages} == {2}
    assert {message[5] for message in messages} == {"insufficient_data"}


def test_collective_contract_mismatch_fails_every_rank_instead_of_hanging() -> None:
    messages = _run(_mismatch_worker)
    assert all(message[1] == "error" for message in messages), messages
    assert {message[2] for message in messages} == {"DistributedContractError"}
    assert all("contract" in message[3].lower() for message in messages), messages
