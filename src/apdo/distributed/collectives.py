from __future__ import annotations

import pickle
from typing import Any

import torch
import torch.distributed as dist

from apdo.errors import DistributedCollectiveError, DistributedFatalError

from .context import DistributedContext

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_AGGREGATE_PAYLOAD_BYTES = 256 * 1024 * 1024

_STATUS_OK = 0
_STATUS_SERIALIZATION = 1
_STATUS_OVERSIZE = 2
_STATUS_DESERIALIZATION = 3
_STATUS_INVALID_LENGTH = 4
_STATUS_PREPARATION = 5
_STATUS_DECODE = 6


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
    _broadcast_tensor(context, status_tensor, "broadcast status", src)
    shared_status = int(status_tensor.item())
    if shared_status != _STATUS_OK:
        raise _status_error(context, "broadcast", shared_status, source_rank=src)

    length_tensor = _control_tensor(
        [len(payload) if context.rank == src else 0],
        context,
        "broadcast length",
    )
    _broadcast_tensor(context, length_tensor, "broadcast length", src)
    length = int(length_tensor.item())
    if length < 0 or length > MAX_PAYLOAD_BYTES:
        raise DistributedCollectiveError(
            f"distributed broadcast payload size {length} is outside the allowed range"
        )

    data: torch.Tensor | None = None
    preparation_status = _STATUS_OK
    try:
        data = _prepare_payload(
            payload if context.rank == src else b"",
            length,
            context,
        )
    except _PayloadError as exc:
        preparation_status = exc.status
    _coordinate_status(context, preparation_status, "broadcast preparation")
    if data is None:
        raise DistributedFatalError(
            "distributed broadcast preparation did not produce a payload buffer despite a "
            "successful collective status exchange"
        )

    _broadcast_tensor(context, data, "broadcast payload", src)

    result: Any = value if context.rank == src else None
    local_status = _STATUS_OK
    if context.rank != src:
        try:
            result = _decode(_tensor_to_bytes(data))
        except _PayloadError as exc:
            local_status = exc.status
        except Exception:
            local_status = _STATUS_DECODE
    _coordinate_status(context, local_status, "broadcast deserialization")
    return result


def all_gather_object(context: DistributedContext, value: Any) -> tuple[Any, ...]:
    size = _control_tensor([0], context, "all_gather size")
    sizes = _control_tensors(size, context.world_size, context, "all_gather sizes")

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

    size[0] = len(payload)
    _all_gather_tensors(context, sizes, size, "all_gather sizes")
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

    data: torch.Tensor | None = None
    gathered: list[torch.Tensor] | None = None
    preparation_status = _STATUS_OK
    try:
        data = _prepare_payload(payload, maximum, context)
        gathered = _allocate_receive_buffers(data, context.world_size, context)
    except _PayloadError as exc:
        preparation_status = exc.status
    _coordinate_status(context, preparation_status, "all_gather preparation")
    if data is None or gathered is None:
        raise DistributedFatalError(
            "distributed all_gather preparation did not produce payload buffers despite a "
            "successful collective status exchange"
        )

    _all_gather_tensors(context, gathered, data, "all_gather payload")

    results: list[Any] = []
    local_status = _STATUS_OK
    for length, tensor in zip(lengths, gathered, strict=True):
        try:
            raw = _tensor_to_bytes(tensor[:length])
            results.append(_decode(raw))
        except _PayloadError as exc:
            local_status = exc.status
            results.append(None)
        except Exception:
            local_status = _STATUS_DECODE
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
    return _control_tensor([status], context, "control status")


def _control_tensor(
    values: list[int],
    context: DistributedContext,
    operation: str,
) -> torch.Tensor:
    try:
        return torch.tensor(values, dtype=torch.int64, device=_collective_device(context))
    except Exception as exc:
        raise DistributedFatalError(
            f"rank {context.rank} could not allocate the {operation} control buffer on "
            f"{_collective_device(context)}: {type(exc).__name__}: {exc}; the process group "
            "cannot be coordinated safely"
        ) from exc


def _control_tensors(
    template: torch.Tensor,
    count: int,
    context: DistributedContext,
    operation: str,
) -> list[torch.Tensor]:
    try:
        return [torch.zeros_like(template) for _ in range(count)]
    except Exception as exc:
        raise DistributedFatalError(
            f"rank {context.rank} could not allocate the {operation} control buffers: "
            f"{type(exc).__name__}: {exc}; the process group cannot be coordinated safely"
        ) from exc


def _gather_ints(
    context: DistributedContext,
    value: torch.Tensor,
    operation: str,
) -> list[int]:
    values = _control_tensors(value, context.world_size, context, f"{operation} output")
    _all_gather_tensors(context, values, value, operation)
    return [int(item.item()) for item in values]


def _broadcast_tensor(
    context: DistributedContext,
    tensor: torch.Tensor,
    operation: str,
    src: int,
) -> None:
    try:
        dist.broadcast(tensor, src=src, group=context.process_group)
    except Exception as exc:
        raise _fatal_error(context, operation, exc) from exc


def _all_gather_tensors(
    context: DistributedContext,
    output: list[torch.Tensor],
    value: torch.Tensor,
    operation: str,
) -> None:
    try:
        dist.all_gather(output, value, group=context.process_group)
    except Exception as exc:
        raise _fatal_error(context, operation, exc) from exc


def _prepare_payload(
    payload: bytes,
    size: int,
    context: DistributedContext,
) -> torch.Tensor:
    try:
        data = _allocate_payload(size, context)
        if payload:
            data[: len(payload)] = _bytes_to_tensor(payload, context)
        return data
    except torch.cuda.OutOfMemoryError as exc:
        raise DistributedFatalError(
            f"rank {context.rank} could not allocate a {size}-byte distributed payload "
            f"buffer on {context.device}: {type(exc).__name__}: {exc}"
        ) from exc
    except Exception as exc:
        raise _PayloadError(
            _STATUS_PREPARATION,
            f"could not prepare a {size}-byte distributed payload buffer: "
            f"{type(exc).__name__}: {exc}",
        ) from exc


def _allocate_payload(size: int, context: DistributedContext) -> torch.Tensor:
    return torch.zeros(
        size,
        dtype=torch.uint8,
        device=_collective_device(context),
    )


def _allocate_receive_buffers(
    template: torch.Tensor,
    count: int,
    context: DistributedContext,
) -> list[torch.Tensor]:
    try:
        return [torch.zeros_like(template) for _ in range(count)]
    except torch.cuda.OutOfMemoryError as exc:
        raise DistributedFatalError(
            f"rank {context.rank} could not allocate {count} receive buffers on "
            f"{context.device}: {type(exc).__name__}: {exc}"
        ) from exc
    except Exception as exc:
        raise _PayloadError(
            _STATUS_PREPARATION,
            f"could not allocate {count} distributed receive buffers: {type(exc).__name__}: {exc}",
        ) from exc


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
        _STATUS_PREPARATION: "payload-preparation",
        _STATUS_DECODE: "payload-decoding",
    }
    label = labels.get(status, "unknown")
    return DistributedCollectiveError(
        f"rank {source_rank} reported a {label} failure during distributed {operation}; "
        "all ranks are stopping before the next collective"
    )


def _fatal_error(
    context: DistributedContext,
    operation: str,
    exc: BaseException,
) -> DistributedFatalError:
    return DistributedFatalError(
        f"rank {context.rank} encountered a potentially fatal transport failure during "
        f"distributed {operation}: {type(exc).__name__}: {exc}"
    )
