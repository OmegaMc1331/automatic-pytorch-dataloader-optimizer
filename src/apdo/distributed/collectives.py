from __future__ import annotations

import pickle
from typing import Any

import torch
import torch.distributed as dist

from apdo.errors import DistributedCollectiveError

from .context import DistributedContext

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024


def broadcast_object(context: DistributedContext, value: Any, *, src: int = 0) -> Any:
    payload = _serialize(value) if context.rank == src else b""
    size = torch.tensor(
        [len(payload)],
        dtype=torch.int64,
        device=_collective_device(context),
    )
    try:
        dist.broadcast(size, src=src, group=context.process_group)
        length = int(size.item())
        if length < 0 or length > MAX_PAYLOAD_BYTES:
            raise DistributedCollectiveError(
                f"distributed broadcast payload size {length} is outside the allowed range"
            )
        data = torch.zeros(
            length,
            dtype=torch.uint8,
            device=_collective_device(context),
        )
        if context.rank == src:
            data.copy_(torch.frombuffer(bytearray(payload), dtype=torch.uint8))
        dist.broadcast(data, src=src, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "broadcast", exc) from exc
    if context.rank == src:
        return value
    return _deserialize(bytes(data.cpu().tolist()))


def all_gather_object(context: DistributedContext, value: Any) -> tuple[Any, ...]:
    payload = _serialize(value)
    device = _collective_device(context)
    size = torch.tensor([len(payload)], dtype=torch.int64, device=device)
    sizes: list[torch.Tensor] = [torch.zeros_like(size) for _ in range(context.world_size)]
    try:
        dist.all_gather(sizes, size, group=context.process_group)
        maximum = max(int(item.item()) for item in sizes)
        if maximum < 0 or maximum > MAX_PAYLOAD_BYTES:
            raise DistributedCollectiveError(
                f"distributed all_gather payload size {maximum} is outside the allowed range"
            )
        data = torch.zeros(maximum, dtype=torch.uint8, device=device)
        data[: len(payload)] = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(device)
        gathered: list[torch.Tensor] = [torch.zeros_like(data) for _ in range(context.world_size)]
        dist.all_gather(gathered, data, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "all_gather", exc) from exc
    results: list[Any] = []
    for item, tensor in zip(sizes, gathered, strict=True):
        length = int(item.item())
        raw = bytes(tensor[:length].cpu().tolist())
        results.append(_deserialize(raw))
    return tuple(results)


def _collective_device(context: DistributedContext) -> torch.device:
    if context.backend == "nccl":
        return context.device
    return torch.device("cpu")


def _serialize(value: Any) -> bytes:
    try:
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise DistributedCollectiveError(
            f"could not serialize a distributed payload: {type(exc).__name__}: {exc}"
        ) from exc
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise DistributedCollectiveError(
            f"distributed payload is {len(payload)} bytes, above the {MAX_PAYLOAD_BYTES} limit"
        )
    return payload


def _deserialize(payload: bytes) -> Any:
    try:
        return pickle.loads(payload)
    except Exception as exc:
        raise DistributedCollectiveError(
            f"could not deserialize a distributed payload: {type(exc).__name__}: {exc}"
        ) from exc


def _collective_error(
    context: DistributedContext,
    operation: str,
    exc: BaseException,
) -> DistributedCollectiveError:
    return DistributedCollectiveError(
        f"rank {context.rank} failed during distributed {operation}: {type(exc).__name__}: {exc}"
    )
