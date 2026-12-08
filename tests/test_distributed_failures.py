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


def _preflight_worker(rank: int, world_size: int, port: int, queue, stage: str) -> None:
    _setup(rank, world_size, port)
    try:
        from apdo.distributed import coordinator

        if rank == 1 and stage == "initial_config":
            coordinator.initial_loader_config = _raise_initial_config
        if rank == 1 and stage == "batch_plan":
            coordinator.DistributedLoaderTemplate.plan = _raise_batch_plan
        coordinator.optimize_distributed(
            _loader(rank, world_size),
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


def _raise_initial_config(dataloader):
    raise RuntimeError("injected initial configuration failure")


def _raise_batch_plan(self, max_batches):
    raise RuntimeError("injected batch plan failure")


def _raise_preparation(*args, **kwargs):
    raise RuntimeError("injected payload preparation failure")


def _raise_conversion(*args, **kwargs):
    raise RuntimeError("injected tensor conversion failure")


def _raise_backend(*args, **kwargs):
    raise RuntimeError("injected backend failure")


def _collective_worker(rank: int, world_size: int, port: int, queue, case: str) -> None:
    _setup(rank, world_size, port)
    try:
        from apdo.distributed import collectives
        from apdo.distributed.context import resolve_context
        from apdo.distributed.coordinator import _coordinated_decision

        context = resolve_context(backend="gloo")
        if case == "broadcast_unpicklable":
            collectives.broadcast_object(context, (lambda: None) if rank == 0 else None)
        elif case == "all_gather_unpicklable":
            collectives.all_gather_object(context, (lambda: None) if rank == 0 else None)
        elif case == "broadcast_oversized":
            collectives.MAX_PAYLOAD_BYTES = 1024
            collectives.broadcast_object(context, b"x" * 2048 if rank == 0 else None)
        elif case == "all_gather_aggregate_oversized":
            collectives.MAX_PAYLOAD_BYTES = 1024
            collectives.MAX_AGGREGATE_PAYLOAD_BYTES = 1024
            collectives.all_gather_object(context, b"x" * 600)
        elif case == "broadcast_malformed":
            if rank == 0:
                collectives._encode = lambda value: b"not-a-pickle"
            collectives.broadcast_object(context, {"value": 1})
        elif case == "coordinator_unpicklable":
            _coordinated_decision(context, "test", lambda: lambda: None)
        elif case == "broadcast_send_preparation":
            if rank == 0:
                collectives._bytes_to_tensor = _raise_preparation
            collectives.broadcast_object(context, {"value": 1})
        elif case == "all_gather_send_preparation":
            if rank == 1:
                collectives._bytes_to_tensor = _raise_preparation
            collectives.all_gather_object(context, {"value": rank})
        elif case == "broadcast_receive_allocation":
            if rank == 1:
                collectives._allocate_payload = _raise_preparation
            collectives.broadcast_object(context, {"value": 1})
        elif case == "all_gather_receive_allocation":
            if rank == 1:
                collectives._allocate_payload = _raise_preparation
            collectives.all_gather_object(context, {"value": rank})
        elif case == "broadcast_decode_conversion":
            if rank == 1:
                collectives._tensor_to_bytes = _raise_conversion
            collectives.broadcast_object(context, {"value": 1})
        elif case == "all_gather_decode_conversion":
            if rank == 1:
                collectives._tensor_to_bytes = _raise_conversion
            collectives.all_gather_object(context, {"value": rank})
        elif case == "broadcast_backend_failure":
            collectives.dist.broadcast = _raise_backend
            collectives.broadcast_object(context, {"value": 1})
        elif case == "all_gather_backend_failure":
            collectives.dist.all_gather = _raise_backend
            collectives.all_gather_object(context, {"value": rank})
        elif case == "broadcast_preparation_recovery":
            original = collectives._bytes_to_tensor
            if rank == 0:
                collectives._bytes_to_tensor = _raise_preparation
            try:
                collectives.broadcast_object(context, {"value": 1})
            except Exception as exc:
                observed = type(exc).__name__
            else:
                raise AssertionError("expected the preparation failure to be coordinated")
            finally:
                collectives._bytes_to_tensor = original
            values = collectives.all_gather_object(context, rank)
            queue.put((rank, "recovered", observed, list(values)))
            return
        else:
            raise AssertionError(f"unknown case {case}")
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _run(target, case: str, *, world_size: int = 2):
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_port()
    specs = [
        ProcessSpec(rank=rank, target=target, args=(rank, world_size, port, queue, case))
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


@pytest.mark.parametrize("stage", ["initial_config", "batch_plan"])
def test_preflight_failure_is_coordinated(stage: str) -> None:
    messages = _run(_preflight_worker, stage)
    assert all(message[1] == "error" for message in messages), messages
    assert {message[2] for message in messages} == {"DistributedConsensusError"}
    assert all(stage in message[3] for message in messages), messages


@pytest.mark.parametrize(
    "case",
    [
        "broadcast_unpicklable",
        "all_gather_unpicklable",
        "all_gather_aggregate_oversized",
        "broadcast_oversized",
        "broadcast_malformed",
        "coordinator_unpicklable",
        "broadcast_send_preparation",
        "all_gather_send_preparation",
        "broadcast_receive_allocation",
        "all_gather_receive_allocation",
        "broadcast_decode_conversion",
        "all_gather_decode_conversion",
    ],
)
def test_serialization_and_preparation_failure_is_coordinated(case: str) -> None:
    messages = _run(_collective_worker, case)
    assert all(message[1] == "error" for message in messages), messages
    assert {message[2] for message in messages} == {"DistributedCollectiveError"}


@pytest.mark.parametrize("case", ["broadcast_backend_failure", "all_gather_backend_failure"])
def test_backend_failure_is_explicit_and_fatal(case: str) -> None:
    messages = _run(_collective_worker, case)
    assert all(message[1] == "error" for message in messages), messages
    assert {message[2] for message in messages} == {"DistributedFatalError"}


def test_recoverable_preparation_failure_preserves_process_group() -> None:
    messages = _run(_collective_worker, "broadcast_preparation_recovery")
    assert all(message[1] == "recovered" for message in messages), messages
    assert {message[2] for message in messages} == {"DistributedCollectiveError"}
    assert all(message[3] == [0, 1] for message in messages), messages
