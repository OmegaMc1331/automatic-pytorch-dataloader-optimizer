from __future__ import annotations

import hashlib
import os
import platform
import sys
import uuid
from dataclasses import dataclass
from typing import Any

import torch

from apdo.errors import DistributedTopologyError

try:
    import torch.distributed as dist
except Exception:  # pragma: no cover - torch always provides the module in supported builds
    dist = None  # type: ignore[assignment]


@dataclass(frozen=True, slots=True)
class DistributedContext:
    backend: str
    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    device: torch.device
    process_group: Any = None
    host_fingerprint: str = ""
    device_identity: str | None = None
    single_node_verified: bool | None = None

    @property
    def is_coordinator(self) -> bool:
        return self.rank == 0

    @property
    def topology(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_rank": self.local_rank,
            "local_world_size": self.local_world_size,
            "device": str(self.device),
            "device_identity": self.device_identity,
            "host_fingerprint": self.host_fingerprint,
            "single_node": (
                self.single_node_verified
                if self.single_node_verified is not None
                else self.local_world_size == self.world_size
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return dict(self.topology)


def resolve_context(
    *,
    backend: str | None = None,
    device: str | torch.device = "auto",
    process_group: Any = None,
    local_rank: int | None = None,
) -> DistributedContext:
    if dist is None or not dist.is_available():
        raise DistributedTopologyError(
            "torch.distributed is required for distributed optimization but is unavailable"
        )
    if not dist.is_initialized():
        raise DistributedTopologyError(
            "initialize the user-owned torch.distributed process group before calling "
            "optimize_distributed"
        )

    if process_group is not None:
        group_world_size = dist.get_world_size(process_group)
        global_world_size = dist.get_world_size()
        if group_world_size != global_world_size:
            raise DistributedTopologyError(
                "only the full torch.distributed process group is supported; received a "
                f"group with {group_world_size} of {global_world_size} ranks"
            )
    group = process_group if process_group is not None else dist.group.WORLD
    global_world_size = dist.get_world_size(group)
    if global_world_size < 2:
        raise DistributedTopologyError(
            "distributed optimization requires at least two ranks in the user-owned group"
        )
    rank = dist.get_rank(group)
    actual_backend = _normalize_backend(dist.get_backend(group))
    if actual_backend not in {"gloo", "nccl"}:
        raise DistributedTopologyError(
            f"distributed optimization supports gloo and nccl backends, got {actual_backend!r}"
        )
    if backend is not None:
        requested_backend = _normalize_backend(backend)
        if requested_backend != actual_backend:
            raise DistributedTopologyError(
                "the requested backend does not match the initialized process group: "
                f"requested {requested_backend!r}, actual {actual_backend!r}"
            )
    resolved_backend = actual_backend

    local_world_size = _local_world_size(global_world_size)
    if local_world_size != global_world_size:
        raise DistributedTopologyError(
            "multi-node or inconsistent process groups are not supported; "
            f"LOCAL_WORLD_SIZE={local_world_size} does not match "
            f"world_size={global_world_size}"
        )
    node_rank = _optional_int_env("NODE_RANK")
    group_rank = _optional_int_env("GROUP_RANK")
    if (node_rank is not None and node_rank > 0) or (group_rank is not None and group_rank > 0):
        raise DistributedTopologyError(
            "multi-node process groups are not supported; run a single node with one "
            "local process per device"
        )

    resolved_local_rank = _optional_int_env("LOCAL_RANK") if local_rank is None else int(local_rank)
    if resolved_local_rank is None:
        resolved_local_rank = rank
    if resolved_local_rank < 0 or resolved_local_rank >= local_world_size:
        raise DistributedTopologyError(
            f"local_rank={resolved_local_rank} is outside local_world_size={local_world_size}"
        )

    resolved_device = _resolve_device(resolved_backend, device, resolved_local_rank)
    if resolved_backend == "gloo" and resolved_device.type != "cpu":
        raise DistributedTopologyError(
            "the gloo backend is supported with CPU devices only; use nccl for CUDA"
        )
    if resolved_backend == "nccl":
        if sys.platform == "win32":
            raise DistributedTopologyError(
                "NCCL is not supported on Windows; use the gloo backend with CPU devices"
            )
        if hasattr(dist, "is_nccl_available") and not dist.is_nccl_available():
            raise DistributedTopologyError("the nccl backend is unavailable in this PyTorch build")
        if resolved_device.type != "cuda":
            raise DistributedTopologyError("the nccl backend requires a CUDA device for each rank")
        if not torch.cuda.is_available():
            raise DistributedTopologyError("the nccl backend requires CUDA, which is unavailable")
        device_count = torch.cuda.device_count()
        if resolved_device.index is None or not 0 <= resolved_device.index < device_count:
            raise DistributedTopologyError(
                f"CUDA device index {resolved_device.index} is unavailable; "
                f"device_count={device_count}"
            )

    return DistributedContext(
        backend=resolved_backend,
        rank=rank,
        world_size=global_world_size,
        local_rank=resolved_local_rank,
        local_world_size=local_world_size,
        device=resolved_device,
        process_group=process_group,
        host_fingerprint=_host_fingerprint(),
        device_identity=_device_identity(resolved_device),
        single_node_verified=local_world_size == global_world_size,
    )


def _normalize_backend(value: Any) -> str:
    normalized = str(value).strip().lower()
    if normalized.startswith("cuda:"):
        normalized = normalized.split(":", 1)[1]
    return normalized


def _host_fingerprint() -> str:
    payload = f"{platform.node()}|{uuid.getnode()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _device_identity(device: torch.device) -> str | None:
    if device.type == "cpu":
        return "cpu"
    if device.type != "cuda":
        return None
    index = device.index
    if index is None:
        return None
    try:
        properties = torch.cuda.get_device_properties(index)
    except Exception:
        return None
    identifier = getattr(properties, "uuid", None)
    if identifier is not None:
        return str(identifier)
    pci_bus = getattr(properties, "pci_bus_id", None)
    if pci_bus is not None:
        pci_domain = getattr(properties, "pci_domain_id", 0)
        pci_dev = getattr(properties, "pci_device_id", 0)
        return f"pci:{pci_domain:04x}:{pci_bus:02x}:{pci_dev:02x}"
    return None


def device_metadata(device: torch.device) -> dict[str, Any]:
    if device.type == "cpu":
        return {"device": "cpu", "name": "cpu", "total_memory_bytes": None, "identity": "cpu"}
    if device.type != "cuda" or device.index is None:
        return {
            "device": str(device),
            "name": None,
            "total_memory_bytes": None,
            "identity": _device_identity(device),
        }
    name: str | None = None
    total_memory: int | None = None
    try:
        props = torch.cuda.get_device_properties(device.index)
        name = str(props.name)
        total_memory = int(props.total_memory)
    except Exception:
        pass
    return {
        "device": str(device),
        "name": name,
        "total_memory_bytes": total_memory,
        "identity": _device_identity(device),
    }


def _resolve_device(
    backend: str,
    device: str | torch.device,
    local_rank: int,
) -> torch.device:
    if isinstance(device, str) and device.strip().lower() == "auto":
        if backend != "nccl":
            return torch.device("cpu")
        if not torch.cuda.is_available():
            raise DistributedTopologyError("the nccl backend requires CUDA, which is unavailable")
        device_count = torch.cuda.device_count()
        if device_count <= 0:
            raise DistributedTopologyError(
                "the nccl backend requires at least one visible CUDA GPU"
            )
        if device_count == 1 and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
            return torch.device("cuda:0")
        if local_rank < 0 or local_rank >= device_count:
            raise DistributedTopologyError(
                f"CUDA device index {local_rank} is unavailable; device_count={device_count}"
            )
        return torch.device(f"cuda:{local_rank}")
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise DistributedTopologyError(f"invalid device {device!r}: {exc}") from exc
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise DistributedTopologyError("CUDA was requested but is unavailable")
        device_count = torch.cuda.device_count()
        if resolved.index is None:
            if device_count == 1 and os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
                resolved = torch.device("cuda:0")
            else:
                resolved = torch.device(f"cuda:{local_rank}")
        if resolved.index is not None and (resolved.index < 0 or resolved.index >= device_count):
            raise DistributedTopologyError(
                f"CUDA device index {resolved.index} is unavailable; device_count={device_count}"
            )
    elif resolved.type != "cpu":
        raise DistributedTopologyError(
            f"device type {resolved.type!r} is unsupported; use cpu, cuda, or auto"
        )
    return resolved


def _local_world_size(world_size: int) -> int:
    value = _optional_int_env("LOCAL_WORLD_SIZE")
    if value is None:
        return world_size
    return value


def _optional_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise DistributedTopologyError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 0:
        raise DistributedTopologyError(f"{name} must be non-negative, got {value}")
    return value


def bootstrap_context(*, process_group: Any = None) -> DistributedContext:
    if dist is None or not dist.is_available():
        raise DistributedTopologyError(
            "torch.distributed is required for distributed optimization but is unavailable"
        )
    if not dist.is_initialized():
        raise DistributedTopologyError(
            "initialize the user-owned torch.distributed process group before calling "
            "optimize_distributed"
        )
    if process_group is not None:
        group_world_size = dist.get_world_size(process_group)
        global_world_size = dist.get_world_size()
        if group_world_size != global_world_size:
            raise DistributedTopologyError(
                "only the full torch.distributed process group is supported; received a "
                f"group with {group_world_size} of {global_world_size} ranks"
            )
    group = process_group if process_group is not None else dist.group.WORLD
    world_size = dist.get_world_size(group)
    if world_size < 2:
        raise DistributedTopologyError(
            "distributed optimization requires at least two ranks in the user-owned group"
        )
    backend = _normalize_backend(dist.get_backend(group))
    if backend not in {"gloo", "nccl"}:
        raise DistributedTopologyError(
            f"distributed optimization supports gloo and nccl backends, got {backend!r}"
        )
    rank = dist.get_rank(group)
    local_world_size = _bootstrap_int("LOCAL_WORLD_SIZE", world_size)
    local_rank = _bootstrap_int("LOCAL_RANK", rank)
    if backend == "nccl":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            count = torch.cuda.device_count()
            cuda_index = local_rank if 0 <= local_rank < count else 0
            device = torch.device(f"cuda:{cuda_index}")
        else:
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    return DistributedContext(
        backend=backend,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=local_world_size,
        device=device,
        process_group=process_group,
        host_fingerprint=_host_fingerprint(),
        device_identity=None,
        single_node_verified=None,
    )


def _bootstrap_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default
