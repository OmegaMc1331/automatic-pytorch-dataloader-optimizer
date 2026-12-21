from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import math
import os
import struct
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from apdo.errors import ConfigurationError, DatasetError
from apdo.pipeline.spec import DatasetPipelineSpec
from apdo.profiler.instrumentation import record_stage_timing
from apdo.resources import process_rss_bytes, system_memory_bytes

_clock = time.perf_counter

CACHE_EVICTION_POLICIES = ("lru", "fifo")
CACHE_ADMISSION_POLICIES = ("always", "cost_threshold")

_DISK_MAGIC = b"APDOCACHE1"
_DISK_FORMAT_VERSION = 1
_SUPPORTED_TORCH_DTYPES: dict[str, torch.dtype] = {
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.bfloat16": torch.bfloat16,
    "torch.int8": torch.int8,
    "torch.uint8": torch.uint8,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.bool": torch.bool,
}
_DTYPE_TO_NAME: dict[torch.dtype, str] = {v: k for k, v in _SUPPORTED_TORCH_DTYPES.items()}

_PER_ENTRY_PYTHON_OVERHEAD_BYTES = 256


class UnsupportedCacheValueError(TypeError):
    """Raised internally when a value cannot be safely cloned or serialized for caching."""


def estimate_payload_bytes(value: Any, *, _depth: int = 0) -> int:
    """Estimate logical payload bytes for supported cacheable value types.

    Raises UnsupportedCacheValueError for arbitrary mutable objects that APDO
    cannot safely isolate or account for.
    """
    if _depth > 16:
        raise UnsupportedCacheValueError("nested container depth exceeds safe caching limit (16)")
    if value is None or isinstance(value, bool):
        return 16
    if isinstance(value, (int, float)):
        return 24
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, bytearray):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, torch.Tensor):
        if value.is_sparse or value.device.type != "cpu":
            raise UnsupportedCacheValueError(
                "only dense CPU tensors are eligible for sample caching"
            )
        return int(value.element_size() * value.nelement())
    if isinstance(value, (tuple, list)):
        total = 64
        for item in value:
            total += estimate_payload_bytes(item, _depth=_depth + 1)
        return total
    if isinstance(value, dict):
        total = 128
        for k, v in value.items():
            if not isinstance(k, (str, int)):
                raise UnsupportedCacheValueError(
                    f"unsupported dict key type for caching: {type(k).__name__}"
                )
            total += estimate_payload_bytes(k, _depth=_depth + 1)
            total += estimate_payload_bytes(v, _depth=_depth + 1)
        return total
    # Support numpy.ndarray without importing numpy eagerly
    type_mod = type(value).__module__
    type_name = type(value).__name__
    if type_mod == "numpy" and type_name == "ndarray":
        nbytes = getattr(value, "nbytes", None)
        if isinstance(nbytes, int) and nbytes >= 0:
            return nbytes
    raise UnsupportedCacheValueError(
        f"unsupported value type for safe deterministic caching: {type_mod}.{type_name}"
    )


def clone_cached_value(value: Any, *, _depth: int = 0) -> Any:
    """Create an isolated copy so downstream mutations cannot corrupt cached entries."""
    if _depth > 16:
        raise UnsupportedCacheValueError("nested container depth exceeds safe caching limit (16)")
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, bytearray):
        return bytearray(value)
    if isinstance(value, torch.Tensor):
        if value.is_sparse or value.device.type != "cpu":
            raise UnsupportedCacheValueError(
                "only dense CPU tensors are eligible for sample caching"
            )
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_cached_value(item, _depth=_depth + 1) for item in value)
    if isinstance(value, list):
        return [clone_cached_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if not isinstance(k, (str, int)):
                raise UnsupportedCacheValueError(
                    f"unsupported dict key type for caching: {type(k).__name__}"
                )
            out[k] = clone_cached_value(v, _depth=_depth + 1)
        return out
    type_mod = type(value).__module__
    type_name = type(value).__name__
    if type_mod == "numpy" and type_name == "ndarray":
        return value.copy()
    raise UnsupportedCacheValueError(
        f"unsupported value type for safe deterministic caching: {type_mod}.{type_name}"
    )


def build_sample_cache_key(
    *,
    sample_index: int,
    dataset_version: str,
    prefix_fingerprint: str,
    invalidation_token: str | None = None,
    config_signature: str = "",
) -> str:
    """Construct a structured composite cache key for one deterministic sample."""
    raw = json.dumps(
        {
            "idx": int(sample_index),
            "dv": dataset_version,
            "tok": invalidation_token or "",
            "pfx": prefix_fingerprint,
            "cfg": config_signature,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CacheMemoryAccounting:
    """Distinguishes logical payload size, per-process allocation, worker-replicated
    estimate, and directly observed process RSS."""

    logical_payload_bytes: int
    per_process_allocated_bytes: int
    worker_replication_factor: int
    aggregate_estimated_memory_bytes: int
    max_cache_bytes: int
    utilization_fraction: float
    observed_process_rss_bytes: int | None
    observed_process_rss_provenance: str
    host_memory_pressure_fraction: float | None
    memory_pressure_events: int
    hard_os_limit_claimed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_payload_bytes": self.logical_payload_bytes,
            "per_process_allocated_bytes": self.per_process_allocated_bytes,
            "worker_replication_factor": self.worker_replication_factor,
            "aggregate_estimated_memory_bytes": self.aggregate_estimated_memory_bytes,
            "max_cache_bytes": self.max_cache_bytes,
            "utilization_fraction": self.utilization_fraction,
            "observed_process_rss_bytes": self.observed_process_rss_bytes,
            "observed_process_rss_provenance": self.observed_process_rss_provenance,
            "host_memory_pressure_fraction": self.host_memory_pressure_fraction,
            "memory_pressure_events": self.memory_pressure_events,
            "hard_os_limit_claimed": self.hard_os_limit_claimed,
        }


@dataclass(frozen=True, slots=True)
class CacheStats:
    enabled: bool
    eviction_policy: str
    admission_policy: str
    entries: int
    hits: int
    misses: int
    admitted: int
    evictions: int
    rejected_oversize: int
    rejected_unsupported: int
    rejected_admission: int
    rejected_memory_pressure: int
    corrupted_entries: int
    invalidations: int
    population_time_s: float
    retrieval_time_s: float
    memory: CacheMemoryAccounting
    disk_bytes: int = 0
    disk_entries: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "eviction_policy": self.eviction_policy,
            "admission_policy": self.admission_policy,
            "entries": self.entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": self.hit_rate,
            "admitted": self.admitted,
            "evictions": self.evictions,
            "rejected_oversize": self.rejected_oversize,
            "rejected_unsupported": self.rejected_unsupported,
            "rejected_admission": self.rejected_admission,
            "rejected_memory_pressure": self.rejected_memory_pressure,
            "corrupted_entries": self.corrupted_entries,
            "invalidations": self.invalidations,
            "population_time_s": self.population_time_s,
            "retrieval_time_s": self.retrieval_time_s,
            "memory": self.memory.to_dict(),
            "disk_bytes": self.disk_bytes,
            "disk_entries": self.disk_entries,
        }


class BoundedSampleCache:
    """Thread-safe, bounded, mutation-safe in-memory cache for deterministic stage outputs.

    Strictly separate from APDO's ConfigCache and KnowledgeStore.
    """

    def __init__(
        self,
        *,
        max_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int | None = None,
        eviction_policy: str = "lru",
        admission_policy: str = "always",
        min_compute_time_s: float = 0.0,
        memory_pressure_threshold: float = 0.95,
        pressure_check_interval: int = 64,
        worker_replication_factor: int = 1,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ConfigurationError("max_bytes must be a positive integer")
        if max_entry_bytes is not None and (
            isinstance(max_entry_bytes, bool)
            or not isinstance(max_entry_bytes, int)
            or max_entry_bytes <= 0
        ):
            raise ConfigurationError("max_entry_bytes must be a positive integer or None")
        if eviction_policy not in CACHE_EVICTION_POLICIES:
            raise ConfigurationError(f"eviction_policy must be one of {CACHE_EVICTION_POLICIES}")
        if admission_policy not in CACHE_ADMISSION_POLICIES:
            raise ConfigurationError(f"admission_policy must be one of {CACHE_ADMISSION_POLICIES}")
        if (
            isinstance(min_compute_time_s, bool)
            or not isinstance(min_compute_time_s, (int, float))
            or not math.isfinite(min_compute_time_s)
            or min_compute_time_s < 0.0
        ):
            raise ConfigurationError("min_compute_time_s must be a non-negative finite number")
        if (
            isinstance(memory_pressure_threshold, bool)
            or not isinstance(memory_pressure_threshold, (int, float))
            or not (0.5 <= float(memory_pressure_threshold) <= 0.99)
        ):
            raise ConfigurationError("memory_pressure_threshold must be between 0.5 and 0.99")
        if (
            isinstance(worker_replication_factor, bool)
            or not isinstance(worker_replication_factor, int)
            or worker_replication_factor < 1
        ):
            raise ConfigurationError("worker_replication_factor must be a positive integer")

        self._max_bytes = max_bytes
        self._max_entry_bytes = (
            min(max_entry_bytes, max_bytes) if max_entry_bytes is not None else max_bytes
        )
        self._eviction_policy = eviction_policy
        self._admission_policy = admission_policy
        self._min_compute_time_s = float(min_compute_time_s)
        self._memory_pressure_threshold = float(memory_pressure_threshold)
        self._pressure_check_interval = max(1, int(pressure_check_interval))
        self._worker_replication_factor = worker_replication_factor

        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._logical_bytes = 0
        self._enabled = True

        self._hits = 0
        self._misses = 0
        self._admitted = 0
        self._evictions = 0
        self._rejected_oversize = 0
        self._rejected_unsupported = 0
        self._rejected_admission = 0
        self._rejected_memory_pressure = 0
        self._invalidations = 0
        self._memory_pressure_events = 0
        self._population_time_s = 0.0
        self._retrieval_time_s = 0.0
        self._ops_since_pressure_check = 0
        self._last_pressure_fraction: float | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def disable(self, *, clear_entries: bool = True) -> None:
        with self._lock:
            self._enabled = False
            if clear_entries:
                self._entries.clear()
                self._logical_bytes = 0

    def enable(self) -> None:
        with self._lock:
            self._enabled = True

    def invalidate(self) -> int:
        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            self._logical_bytes = 0
            self._invalidations += 1
            return removed

    def _sample_host_pressure(self) -> float | None:
        total, avail = system_memory_bytes()
        if total is None or avail is None or total <= 0:
            return None
        used = max(0, total - avail)
        return min(1.0, max(0.0, used / total))

    def _check_memory_pressure_locked(self) -> bool:
        self._ops_since_pressure_check += 1
        if self._ops_since_pressure_check < self._pressure_check_interval:
            return (
                self._last_pressure_fraction is not None
                and self._last_pressure_fraction >= self._memory_pressure_threshold
            )
        self._ops_since_pressure_check = 0
        pressure = self._sample_host_pressure()
        self._last_pressure_fraction = pressure
        if pressure is not None and pressure >= self._memory_pressure_threshold:
            self._memory_pressure_events += 1
            # Shrink cache by 25% under host memory pressure
            target = int(self._logical_bytes * 0.75)
            while self._entries and self._logical_bytes > target:
                _, (_, old_size) = self._entries.popitem(last=False)
                self._logical_bytes = max(0, self._logical_bytes - old_size)
                self._evictions += 1
            return True
        return False

    def get(self, key: str) -> tuple[bool, Any]:
        t0 = _clock()
        with self._lock:
            if not self._enabled:
                self._misses += 1
                return False, None
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return False, None
            if self._eviction_policy == "lru":
                self._entries.move_to_end(key)
            stored_value, _ = item
            self._hits += 1
        try:
            cloned = clone_cached_value(stored_value)
        except UnsupportedCacheValueError:
            with self._lock:
                self._entries.pop(key, None)
            return False, None
        dt = max(0.0, _clock() - t0)
        with self._lock:
            self._retrieval_time_s += dt
        return True, cloned

    def put(self, key: str, value: Any, *, compute_time_s: float = 0.0) -> bool:
        t0 = _clock()
        if not self._enabled:
            return False
        if self._admission_policy == "cost_threshold" and compute_time_s < self._min_compute_time_s:
            with self._lock:
                self._rejected_admission += 1
            return False
        try:
            nbytes = estimate_payload_bytes(value)
        except UnsupportedCacheValueError:
            with self._lock:
                self._rejected_unsupported += 1
            return False
        if nbytes > self._max_entry_bytes or nbytes > self._max_bytes:
            with self._lock:
                self._rejected_oversize += 1
            return False
        try:
            stored = clone_cached_value(value)
        except UnsupportedCacheValueError:
            with self._lock:
                self._rejected_unsupported += 1
            return False

        with self._lock:
            if not self._enabled:
                return False
            if self._check_memory_pressure_locked():
                self._rejected_memory_pressure += 1
                return False
            if key in self._entries:
                _, old_size = self._entries.pop(key)
                self._logical_bytes = max(0, self._logical_bytes - old_size)
            while self._entries and (self._logical_bytes + nbytes > self._max_bytes):
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._logical_bytes = max(0, self._logical_bytes - evicted_size)
                self._evictions += 1
            if self._logical_bytes + nbytes > self._max_bytes:
                self._rejected_oversize += 1
                return False
            self._entries[key] = (stored, nbytes)
            self._logical_bytes += nbytes
            self._admitted += 1
            self._population_time_s += max(0.0, _clock() - t0)
            return True

    def stats(self, *, disk_bytes: int = 0, disk_entries: int = 0) -> CacheStats:
        rss = process_rss_bytes()
        pressure = self._sample_host_pressure()
        with self._lock:
            n_entries = len(self._entries)
            logical = self._logical_bytes
            per_proc = logical + n_entries * _PER_ENTRY_PYTHON_OVERHEAD_BYTES
            agg = per_proc * self._worker_replication_factor
            util = min(1.0, logical / self._max_bytes) if self._max_bytes > 0 else 0.0
            mem = CacheMemoryAccounting(
                logical_payload_bytes=logical,
                per_process_allocated_bytes=per_proc,
                worker_replication_factor=self._worker_replication_factor,
                aggregate_estimated_memory_bytes=agg,
                max_cache_bytes=self._max_bytes,
                utilization_fraction=util,
                observed_process_rss_bytes=rss,
                observed_process_rss_provenance=(
                    "directly_observed" if rss is not None else "unavailable"
                ),
                host_memory_pressure_fraction=pressure,
                memory_pressure_events=self._memory_pressure_events,
                hard_os_limit_claimed=False,
            )
            return CacheStats(
                enabled=self._enabled,
                eviction_policy=self._eviction_policy,
                admission_policy=self._admission_policy,
                entries=n_entries,
                hits=self._hits,
                misses=self._misses,
                admitted=self._admitted,
                evictions=self._evictions,
                rejected_oversize=self._rejected_oversize,
                rejected_unsupported=self._rejected_unsupported,
                rejected_admission=self._rejected_admission,
                rejected_memory_pressure=self._rejected_memory_pressure,
                corrupted_entries=0,
                invalidations=self._invalidations,
                population_time_s=self._population_time_s,
                retrieval_time_s=self._retrieval_time_s,
                memory=mem,
                disk_bytes=disk_bytes,
                disk_entries=disk_entries,
            )


def _encode_safe_value(value: Any, blobs: list[bytes], *, _depth: int = 0) -> Any:
    if _depth > 16:
        raise UnsupportedCacheValueError("nested container depth exceeds safe disk cache limit")
    if value is None:
        return {"t": "none"}
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": value}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedCacheValueError("non-finite float cannot be serialized safely")
        return {"t": "float", "v": value}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if isinstance(value, (bytes, bytearray)):
        blob_idx = len(blobs)
        blobs.append(bytes(value))
        return {"t": "bytes" if isinstance(value, bytes) else "bytearray", "b": blob_idx}
    if isinstance(value, torch.Tensor):
        if value.is_sparse or value.device.type != "cpu":
            raise UnsupportedCacheValueError("only dense CPU tensors can be disk-cached")
        dtype_name = _DTYPE_TO_NAME.get(value.dtype)
        if dtype_name is None:
            raise UnsupportedCacheValueError(
                f"unsupported tensor dtype for disk cache: {value.dtype}"
            )
        contig = value.detach().contiguous()
        raw = (
            b""
            if contig.numel() == 0
            else ctypes.string_at(contig.data_ptr(), contig.numel() * contig.element_size())
        )
        blob_idx = len(blobs)
        blobs.append(raw)
        return {
            "t": "tensor",
            "dtype": dtype_name,
            "shape": list(contig.shape),
            "b": blob_idx,
        }
    if isinstance(value, tuple):
        return {
            "t": "tuple",
            "v": [_encode_safe_value(item, blobs, _depth=_depth + 1) for item in value],
        }
    if isinstance(value, list):
        return {
            "t": "list",
            "v": [_encode_safe_value(item, blobs, _depth=_depth + 1) for item in value],
        }
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            if not isinstance(k, (str, int)):
                raise UnsupportedCacheValueError(f"unsupported dict key type: {type(k).__name__}")
            items.append([k, _encode_safe_value(v, blobs, _depth=_depth + 1)])
        return {"t": "dict", "v": items}
    raise UnsupportedCacheValueError(
        "unsupported value type for safe disk cache: "
        f"{type(value).__module__}.{type(value).__name__}"
    )


def _decode_safe_value(node: Any, blobs: list[bytes], *, _depth: int = 0) -> Any:
    if _depth > 16 or not isinstance(node, dict):
        raise ValueError("invalid encoded node")
    kind = node.get("t")
    if kind == "none":
        return None
    if kind == "bool":
        return bool(node["v"])
    if kind == "int":
        return int(node["v"])
    if kind == "float":
        return float(node["v"])
    if kind == "str":
        return str(node["v"])
    if kind == "bytes":
        return bytes(blobs[int(node["b"])])
    if kind == "bytearray":
        return bytearray(blobs[int(node["b"])])
    if kind == "tensor":
        dtype = _SUPPORTED_TORCH_DTYPES.get(str(node["dtype"]))
        if dtype is None:
            raise ValueError(f"unsupported tensor dtype: {node.get('dtype')!r}")
        shape = [int(d) for d in node["shape"]]
        raw = blobs[int(node["b"])]
        if not raw:
            return torch.empty(shape, dtype=dtype)
        buf = bytearray(raw)
        tensor = torch.frombuffer(buf, dtype=dtype).reshape(shape).clone()
        return tensor
    if kind == "tuple":
        return tuple(_decode_safe_value(item, blobs, _depth=_depth + 1) for item in node["v"])
    if kind == "list":
        return [_decode_safe_value(item, blobs, _depth=_depth + 1) for item in node["v"]]
    if kind == "dict":
        return {
            pair[0]: _decode_safe_value(pair[1], blobs, _depth=_depth + 1) for pair in node["v"]
        }
    raise ValueError(f"unknown encoded node type: {kind!r}")


class SafeDiskSampleCache:
    """Strictly opt-in, bounded local disk cache using safe non-pickle serialization.

    SECURITY & PRIVACY NOTICE: When explicitly opted into by the user, this cache
    writes actual deterministic dataset sample outputs to local disk inside the
    configured directory. No data is ever uploaded. Zero pickle or arbitrary
    deserialization is used.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        max_disk_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        if (
            isinstance(max_disk_bytes, bool)
            or not isinstance(max_disk_bytes, int)
            or max_disk_bytes <= 0
        ):
            raise ConfigurationError("max_disk_bytes must be a positive integer")
        self.directory = Path(directory).expanduser().resolve()
        self.max_disk_bytes = max_disk_bytes
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._corrupted = 0
        self._evictions = 0
        self._rejected_oversize = 0
        self._rejected_unsupported = 0
        self._population_time_s = 0.0
        self._retrieval_time_s = 0.0
        self._enabled = True

    def _entry_path(self, key: str) -> Path:
        safe_hex = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.directory / f"apdo-sample-{safe_hex}.apdocache"

    def disable(self) -> None:
        self._enabled = False

    def clear(self) -> int:
        if not self.directory.is_dir():
            return 0
        removed = 0
        for path in self.directory.glob("apdo-sample-*.apdocache"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                continue
        return removed

    def disk_usage(self) -> tuple[int, int]:
        if not self.directory.is_dir():
            return 0, 0
        total = 0
        count = 0
        for path in self.directory.glob("apdo-sample-*.apdocache"):
            try:
                total += path.stat().st_size
                count += 1
            except OSError:
                continue
        return total, count

    def get(self, key: str) -> tuple[bool, Any]:
        if not self._enabled:
            self._misses += 1
            return False, None
        path = self._entry_path(key)
        if not path.is_file():
            self._misses += 1
            return False, None
        t0 = _clock()
        try:
            raw = path.read_bytes()
            if len(raw) < len(_DISK_MAGIC) + 4 or raw[: len(_DISK_MAGIC)] != _DISK_MAGIC:
                raise ValueError("invalid magic header")
            pos = len(_DISK_MAGIC)
            (header_len,) = struct.unpack(">I", raw[pos : pos + 4])
            pos += 4
            if header_len <= 0 or pos + header_len > len(raw):
                raise ValueError("invalid header length")
            header = json.loads(raw[pos : pos + header_len].decode("utf-8"))
            pos += header_len
            if header.get("format_version") != _DISK_FORMAT_VERSION:
                raise ValueError("unsupported format version")
            if header.get("key") != key:
                raise ValueError("cache key mismatch")
            payload_bytes = raw[pos:]
            expected_sha = header.get("payload_sha256")
            if hashlib.sha256(payload_bytes).hexdigest() != expected_sha:
                raise ValueError("payload SHA-256 mismatch")
            blob_sizes = header.get("blob_sizes", [])
            blobs: list[bytes] = []
            cursor = 0
            for size in blob_sizes:
                size_int = int(size)
                if size_int < 0 or cursor + size_int > len(payload_bytes):
                    raise ValueError("truncated blob payload")
                blobs.append(payload_bytes[cursor : cursor + size_int])
                cursor += size_int
            if cursor != len(payload_bytes):
                raise ValueError("trailing payload bytes")
            value = _decode_safe_value(header["tree"], blobs)
            self._hits += 1
            self._retrieval_time_s += max(0.0, _clock() - t0)
            return True, value
        except Exception:
            self._corrupted += 1
            self._misses += 1
            with contextlib.suppress(OSError):
                path.unlink()
            return False, None

    def put(self, key: str, value: Any) -> bool:
        if not self._enabled:
            return False
        t0 = _clock()
        try:
            blobs: list[bytes] = []
            tree = _encode_safe_value(value, blobs)
            payload_bytes = b"".join(blobs)
            header = {
                "format_version": _DISK_FORMAT_VERSION,
                "key": key,
                "blob_sizes": [len(b) for b in blobs],
                "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
                "tree": tree,
            }
            header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
            full_bytes = (
                _DISK_MAGIC + struct.pack(">I", len(header_bytes)) + header_bytes + payload_bytes
            )
        except UnsupportedCacheValueError:
            self._rejected_unsupported += 1
            return False

        if len(full_bytes) > self.max_disk_bytes:
            self._rejected_oversize += 1
            return False

        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._enforce_quota_locked(incoming_bytes=len(full_bytes))
            target = self._entry_path(key)
            fd, tmp_name = tempfile.mkstemp(prefix=".apdo-tmp-", dir=str(self.directory))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(full_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_path, target)
            except OSError:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                return False
            self._population_time_s += max(0.0, _clock() - t0)
            return True

    def _enforce_quota_locked(self, *, incoming_bytes: int) -> None:
        files: list[tuple[float, int, Path]] = []
        total = 0
        for path in self.directory.glob("apdo-sample-*.apdocache"):
            try:
                st = path.stat()
                files.append((st.st_mtime, st.st_size, path))
                total += st.st_size
            except OSError:
                continue
        if total + incoming_bytes <= self.max_disk_bytes:
            return
        files.sort(key=lambda item: item[0])
        for _, size, path in files:
            if total + incoming_bytes <= self.max_disk_bytes:
                break
            try:
                path.unlink()
                total = max(0, total - size)
                self._evictions += 1
            except OSError:
                continue


class CachedPipelineDataset(Dataset):
    """Map-style PyTorch Dataset caching only the declared deterministic prefix.

    Post-cache stages (including stochastic augmentations) ALWAYS execute freshly on
    every ``__getitem__`` call. Process-local in-memory cache is spawn-safe with no
    hidden shared memory allocations.
    """

    def __init__(
        self,
        spec: DatasetPipelineSpec,
        *,
        base_dataset: Dataset | None = None,
        length: int | None = None,
        max_cache_bytes: int = 256 * 1024 * 1024,
        max_entry_bytes: int | None = None,
        eviction_policy: str = "lru",
        admission_policy: str = "always",
        min_compute_time_s: float = 0.0,
        memory_pressure_threshold: float = 0.95,
        worker_replication_factor: int = 1,
        disk_cache_dir: str | Path | None = None,
        max_disk_bytes: int = 512 * 1024 * 1024,
        emit_stage_timings: bool = False,
    ) -> None:
        if not isinstance(spec, DatasetPipelineSpec):
            raise ConfigurationError("spec must be a DatasetPipelineSpec")
        cache_ok, cache_reason = spec.supports_caching()
        if not cache_ok:
            raise ConfigurationError(
                f"pipeline is not eligible for deterministic caching: {cache_reason}"
            )
        if base_dataset is None and spec.source_fn is None:
            raise ConfigurationError("provide either base_dataset or spec.source_fn")
        if base_dataset is not None:
            if not hasattr(base_dataset, "__len__") or not hasattr(base_dataset, "__getitem__"):
                raise DatasetError("base_dataset must be a map-style dataset")
            resolved_len = len(base_dataset)
        else:
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ConfigurationError("length must be a positive integer")
            resolved_len = length
        if resolved_len <= 0:
            raise DatasetError("dataset is empty")

        self.spec = spec
        self.base_dataset = base_dataset
        self._length = resolved_len
        self.emit_stage_timings = bool(emit_stage_timings)
        self._prefix_stages = spec.deterministic_prefix()
        self._post_stages = tuple(
            s
            for s in spec.post_cache_stages()
            if s.kind not in {"collate", "transfer"} and s.fn is not None
        )
        self._prefix_fingerprint = spec.prefix_fingerprint()
        self._dataset_version = spec.dataset_version
        self._invalidation_token = spec.invalidation_token

        self._max_cache_bytes = max_cache_bytes
        self._max_entry_bytes = max_entry_bytes
        self._eviction_policy = eviction_policy
        self._admission_policy = admission_policy
        self._min_compute_time_s = min_compute_time_s
        self._memory_pressure_threshold = memory_pressure_threshold
        self._worker_replication_factor = worker_replication_factor
        self._disk_cache_dir = (
            Path(disk_cache_dir).expanduser().resolve() if disk_cache_dir else None
        )
        self._max_disk_bytes = max_disk_bytes

        self._memory_cache = BoundedSampleCache(
            max_bytes=max_cache_bytes,
            max_entry_bytes=max_entry_bytes,
            eviction_policy=eviction_policy,
            admission_policy=admission_policy,
            min_compute_time_s=min_compute_time_s,
            memory_pressure_threshold=memory_pressure_threshold,
            worker_replication_factor=worker_replication_factor,
        )
        self._disk_cache = (
            SafeDiskSampleCache(self._disk_cache_dir, max_disk_bytes=max_disk_bytes)
            if self._disk_cache_dir is not None
            else None
        )

    def __getstate__(self) -> dict[str, Any]:
        # Spawn-safe pickling: reconstruct a fresh process-local in-memory cache in worker
        # processes instead of serializing cached tensors across IPC pipes.
        return {
            "spec": self.spec,
            "base_dataset": self.base_dataset,
            "_length": self._length,
            "emit_stage_timings": self.emit_stage_timings,
            "_max_cache_bytes": self._max_cache_bytes,
            "_max_entry_bytes": self._max_entry_bytes,
            "_eviction_policy": self._eviction_policy,
            "_admission_policy": self._admission_policy,
            "_min_compute_time_s": self._min_compute_time_s,
            "_memory_pressure_threshold": self._memory_pressure_threshold,
            "_worker_replication_factor": self._worker_replication_factor,
            "_disk_cache_dir": str(self._disk_cache_dir) if self._disk_cache_dir else None,
            "_max_disk_bytes": self._max_disk_bytes,
            "_cache_enabled": self._memory_cache.enabled,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.spec = state["spec"]
        self.base_dataset = state["base_dataset"]
        self._length = state["_length"]
        self.emit_stage_timings = state["emit_stage_timings"]
        self._prefix_stages = self.spec.deterministic_prefix()
        self._post_stages = tuple(
            s
            for s in self.spec.post_cache_stages()
            if s.kind not in {"collate", "transfer"} and s.fn is not None
        )
        self._prefix_fingerprint = self.spec.prefix_fingerprint()
        self._dataset_version = self.spec.dataset_version
        self._invalidation_token = self.spec.invalidation_token
        self._max_cache_bytes = state["_max_cache_bytes"]
        self._max_entry_bytes = state["_max_entry_bytes"]
        self._eviction_policy = state["_eviction_policy"]
        self._admission_policy = state["_admission_policy"]
        self._min_compute_time_s = state["_min_compute_time_s"]
        self._memory_pressure_threshold = state["_memory_pressure_threshold"]
        self._worker_replication_factor = state["_worker_replication_factor"]
        self._disk_cache_dir = Path(state["_disk_cache_dir"]) if state["_disk_cache_dir"] else None
        self._max_disk_bytes = state["_max_disk_bytes"]
        self._memory_cache = BoundedSampleCache(
            max_bytes=self._max_cache_bytes,
            max_entry_bytes=self._max_entry_bytes,
            eviction_policy=self._eviction_policy,
            admission_policy=self._admission_policy,
            min_compute_time_s=self._min_compute_time_s,
            memory_pressure_threshold=self._memory_pressure_threshold,
            worker_replication_factor=self._worker_replication_factor,
        )
        if not state.get("_cache_enabled", True):
            self._memory_cache.disable()
        self._disk_cache = (
            SafeDiskSampleCache(self._disk_cache_dir, max_disk_bytes=self._max_disk_bytes)
            if self._disk_cache_dir is not None
            else None
        )

    @property
    def apdo_pipeline_signature(self) -> str:
        disk_tag = str(self._disk_cache_dir) if self._disk_cache_dir else "none"
        raw = json.dumps(
            {
                "mode": "cached",
                "pipeline_fp": self.spec.pipeline_fingerprint(),
                "prefix_fp": self._prefix_fingerprint,
                "max_cache_bytes": self._max_cache_bytes,
                "eviction": self._eviction_policy,
                "disk": disk_tag,
                "enabled": self._memory_cache.enabled,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"cached:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"

    def __len__(self) -> int:
        return self._length

    def cache_stats(self) -> CacheStats:
        disk_bytes, disk_entries = self._disk_cache.disk_usage() if self._disk_cache else (0, 0)
        base = self._memory_cache.stats(disk_bytes=disk_bytes, disk_entries=disk_entries)
        if self._disk_cache is not None:
            return CacheStats(
                enabled=base.enabled,
                eviction_policy=base.eviction_policy,
                admission_policy=base.admission_policy,
                entries=base.entries,
                hits=base.hits + self._disk_cache._hits,
                misses=base.misses,
                admitted=base.admitted,
                evictions=base.evictions + self._disk_cache._evictions,
                rejected_oversize=base.rejected_oversize + self._disk_cache._rejected_oversize,
                rejected_unsupported=(
                    base.rejected_unsupported + self._disk_cache._rejected_unsupported
                ),
                rejected_admission=base.rejected_admission,
                rejected_memory_pressure=base.rejected_memory_pressure,
                corrupted_entries=self._disk_cache._corrupted,
                invalidations=base.invalidations,
                population_time_s=base.population_time_s + self._disk_cache._population_time_s,
                retrieval_time_s=base.retrieval_time_s + self._disk_cache._retrieval_time_s,
                memory=base.memory,
                disk_bytes=disk_bytes,
                disk_entries=disk_entries,
            )
        return base

    def invalidate_cache(self, *, clear_disk: bool = True) -> int:
        removed = self._memory_cache.invalidate()
        if clear_disk and self._disk_cache is not None:
            removed += self._disk_cache.clear()
        return removed

    def disable_cache(self, *, clear_entries: bool = True) -> None:
        self._memory_cache.disable(clear_entries=clear_entries)
        if self._disk_cache is not None:
            self._disk_cache.disable()

    def _fetch_raw(self, index: int) -> Any:
        if self.base_dataset is not None:
            return self.base_dataset[index]
        assert self.spec.source_fn is not None
        return self.spec.source_fn(index)

    def _compute_prefix(self, index: int) -> tuple[Any, float]:
        t0 = _clock()
        value = self._fetch_raw(index)
        if self.emit_stage_timings:
            record_stage_timing("storage", max(0.0, _clock() - t0))
        for stage in self._prefix_stages:
            assert stage.fn is not None
            ts = _clock()
            value = stage.fn(value)
            if self.emit_stage_timings:
                dt = max(0.0, _clock() - ts)
                record_stage_timing(f"pipeline:{stage.name}", dt)
                record_stage_timing(stage.profiler_stage_name, dt)
        return value, max(0.0, _clock() - t0)

    def __getitem__(self, index: int) -> Any:
        t_total = _clock() if self.emit_stage_timings else 0.0
        idx = int(index)
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(f"index {index} out of range for dataset of length {self._length}")

        key = build_sample_cache_key(
            sample_index=idx,
            dataset_version=self._dataset_version,
            invalidation_token=self._invalidation_token,
            prefix_fingerprint=self._prefix_fingerprint,
        )

        hit, value = self._memory_cache.get(key)
        if not hit and self._disk_cache is not None:
            hit, value = self._disk_cache.get(key)
            if hit:
                self._memory_cache.put(key, value)
        if not hit:
            value, compute_s = self._compute_prefix(idx)
            if self._memory_cache.enabled:
                self._memory_cache.put(key, value, compute_time_s=compute_s)
            if self._disk_cache is not None:
                self._disk_cache.put(key, value)

        # Post-cache stages (e.g., stochastic augmentation) ALWAYS execute freshly
        for stage in self._post_stages:
            assert stage.fn is not None
            ts = _clock()
            value = stage.fn(value)
            if self.emit_stage_timings:
                dt = max(0.0, _clock() - ts)
                record_stage_timing(f"pipeline:{stage.name}", dt)
                record_stage_timing(stage.profiler_stage_name, dt)

        if self.emit_stage_timings:
            record_stage_timing("dataset_getitem", max(0.0, _clock() - t_total))
        return value
