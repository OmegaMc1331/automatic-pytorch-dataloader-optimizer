from __future__ import annotations

import pickle
from typing import Any

import torch
import torch.distributed as dist

from apdo.errors import DistributedCollectiveError

from .context import DistributedContext

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_AGGREGATE_PAYLOAD_BYTES = 256 * 1024 * 1024

_STATUS_OK = 0
_STATUS_SERIALIZATION = 1
_STATUS_OVERSIZE = 2
_STATUS_DESERIALIZATION = 3
_STATUS_INVALID_LENGTH = 4


class _PayloadError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def broadcast_object(context: DistributedContext, value: Any, *, src: int = 0) -> Any:
    payload = b""
    status = _STATUS_OK
    if context.rank == src:
        try:
            payload = _encode(value)
        except _PayloadError as exc:
            status = exc.status
    status_tensor = _status_tensor(context, status)
    try:
        dist.broadcast(status_tensor, src=src, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "broadcast status", exc) from exc
    shared_status = int(status_tensor.item())
    if shared_status != _STATUS_OK:
        raise _status_error(context, "broadcast", shared_status, source_rank=src)

    length_tensor = torch.tensor(
        [len(payload)],
        dtype=torch.int64,
        device=_collective_device(context),
    )
    try:
        dist.broadcast(length_tensor, src=src, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "broadcast length", exc) from exc
    length = int(length_tensor.item())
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
        data.copy_(_bytes_to_tensor(payload, context))
    try:
        dist.broadcast(data, src=src, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "broadcast payload", exc) from exc

    result: Any = value if context.rank == src else None
    local_status = _STATUS_OK
    if context.rank != src:
        try:
            result = _decode(_tensor_to_bytes(data))
        except _PayloadError as exc:
            local_status = exc.status
    _coordinate_status(context, local_status, "broadcast deserialization")
    return result


def all_gather_object(context: DistributedContext, value: Any) -> tuple[Any, ...]:
    payload = b""
    status = _STATUS_OK
    try:
        payload = _encode(value)
    except _PayloadError as exc:
        status = exc.status

    status_tensor = _status_tensor(context, status)
    statuses = _gather_ints(context, status_tensor, "all_gather status")
    failures = [(rank, item) for rank, item in enumerate(statuses) if item != _STATUS_OK]
    if failures:
        rank, code = failures[0]
        raise _status_error(context, "all_gather", code, source_rank=rank)

    device = _collective_device(context)
    size = torch.tensor([len(payload)], dtype=torch.int64, device=device)
    try:
        sizes: list[torch.Tensor] = [torch.zeros_like(size) for _ in range(context.world_size)]
        dist.all_gather(sizes, size, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "all_gather sizes", exc) from exc
    lengths = [int(item.item()) for item in sizes]
    for rank, length in enumerate(lengths):
        if length < 0 or length > MAX_PAYLOAD_BYTES:
            raise DistributedCollectiveError(
                f"distributed all_gather payload size {length} from rank {rank} is outside "
                "the allowed range"
            )
    maximum = max(lengths, default=0)
    total = sum(lengths)
    allocation = maximum * context.world_size
    if total > MAX_AGGREGATE_PAYLOAD_BYTES or allocation > MAX_AGGREGATE_PAYLOAD_BYTES:
        raise DistributedCollectiveError(
            "distributed all_gather would allocate "
            f"{allocation} bytes for a {total}-byte aggregate payload, above the "
            f"{MAX_AGGREGATE_PAYLOAD_BYTES}-byte collective limit"
        )

    data = torch.zeros(maximum, dtype=torch.uint8, device=device)
    if payload:
        data[: len(payload)] = _bytes_to_tensor(payload, context)
    try:
        gathered: list[torch.Tensor] = [torch.zeros_like(data) for _ in range(context.world_size)]
        dist.all_gather(gathered, data, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, "all_gather payload", exc) from exc

    results: list[Any] = []
    local_status = _STATUS_OK
    for length, tensor in zip(lengths, gathered, strict=True):
        raw = _tensor_to_bytes(tensor[:length])
        try:
            results.append(_decode(raw))
        except _PayloadError:
            local_status = _STATUS_DESERIALIZATION
            results.append(None)
    _coordinate_status(context, local_status, "all_gather deserialization")
    return tuple(results)


def _coordinate_status(
    context: DistributedContext,
    status: int,
    operation: str,
) -> None:
    status_tensor = _status_tensor(context, status)
    statuses = _gather_ints(context, status_tensor, f"{operation} status")
    failures = [(rank, item) for rank, item in enumerate(statuses) if item != _STATUS_OK]
    if failures:
        rank, code = failures[0]
        raise _status_error(context, operation, code, source_rank=rank)


def _status_tensor(context: DistributedContext, status: int) -> torch.Tensor:
    return torch.tensor([status], dtype=torch.int64, device=_collective_device(context))


def _gather_ints(
    context: DistributedContext,
    value: torch.Tensor,
    operation: str,
) -> list[int]:
    values: list[torch.Tensor] = [torch.zeros_like(value) for _ in range(context.world_size)]
    try:
        dist.all_gather(values, value, group=context.process_group)
    except Exception as exc:
        raise _collective_error(context, operation, exc) from exc
    return [int(item.item()) for item in values]


def _collective_device(context: DistributedContext) -> torch.device:
    if context.backend == "nccl":
        return context.device
    return torch.device("cpu")


def _encode(value: Any) -> bytes:
    try:
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise _PayloadError(
            _STATUS_SERIALIZATION,
            f"could not serialize a distributed payload: {type(exc).__name__}: {exc}",
        ) from exc
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise _PayloadError(
            _STATUS_OVERSIZE,
            f"distributed payload is {len(payload)} bytes, above the {MAX_PAYLOAD_BYTES} limit",
        )
    return payload


def _decode(payload: bytes) -> Any:
    try:
        return pickle.loads(payload)
    except Exception as exc:
        raise _PayloadError(
            _STATUS_DESERIALIZATION,
            f"could not deserialize a distributed payload: {type(exc).__name__}: {exc}",
        ) from exc


def _bytes_to_tensor(payload: bytes, context: DistributedContext) -> torch.Tensor:
    return torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(_collective_device(context))


def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().contiguous().view(-1)
    total = int(flat.numel())
    result = bytearray(total)
    chunk_size = 1 << 20
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        result[start:stop] = bytes(flat[start:stop].tolist())
    return bytes(result)


def _status_error(
    context: DistributedContext,
    operation: str,
    status: int,
    *,
    source_rank: int,
) -> DistributedCollectiveError:
    labels = {
        _STATUS_SERIALIZATION: "serialization",
        _STATUS_OVERSIZE: "payload-size",
        _STATUS_DESERIALIZATION: "deserialization",
        _STATUS_INVALID_LENGTH: "payload-length",
    }
    label = labels.get(status, "unknown")
    return DistributedCollectiveError(
        f"rank {source_rank} reported a {label} failure during distributed {operation}; "
        "all ranks are stopping before the next collective"
    )


def _collective_error(
    context: DistributedContext,
    operation: str,
    exc: BaseException,
) -> DistributedCollectiveError:
    return DistributedCollectiveError(
        f"rank {context.rank} failed during distributed {operation}: {type(exc).__name__}: {exc}"
    )
