from __future__ import annotations

import hashlib
import json
import time
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader, Dataset

from apdo.errors import ConfigurationError, DatasetError
from apdo.pipeline.cache import (
    BoundedSampleCache,
    CacheStats,
    SafeDiskSampleCache,
    _check_or_shutdown_loaders,
    _validate_namespace,
    build_sample_cache_key,
    compute_dataset_identity,
)
from apdo.pipeline.spec import DatasetPipelineSpec
from apdo.profiler.instrumentation import record_stage_timing

_clock = time.perf_counter


def unwrap_precollated_batch(items: Sequence[Any]) -> Any:
    """Collate adapter for batched sources that explicitly return an already-collated batch."""
    if len(items) == 1:
        return items[0]
    return items


class BatchedPipelineDataset(Dataset):
    """Map-style PyTorch Dataset supporting explicit batch-aware retrieval via ``__getitems__``.

    PyTorch's standard ``DataLoader`` invokes ``dataset.__getitems__(indices)`` when defined,
    preserving exact sampler order, batch composition, label alignment, ``drop_last``,
    ``collate_fn``, and exception semantics with zero monkey-patching.

    Never auto-vectorizes arbitrary user callables; requires an explicit ``batched_source_fn``
    or per-stage ``batched_fn`` declared on ``DatasetPipelineSpec``.
    """

    def __init__(
        self,
        spec: DatasetPipelineSpec,
        *,
        base_dataset: Dataset | None = None,
        length: int | None = None,
        enable_cache: bool = False,
        max_cache_bytes: int = 256 * 1024 * 1024,
        eviction_policy: str = "lru",
        worker_replication_factor: int = 1,
        disk_cache_dir: str | Path | None = None,
        max_disk_bytes: int = 512 * 1024 * 1024,
        dataset_namespace: str | None = None,
        emit_stage_timings: bool = False,
    ) -> None:
        if not isinstance(spec, DatasetPipelineSpec):
            raise ConfigurationError("spec must be a DatasetPipelineSpec")
        batched_ok, batched_reason = spec.supports_batched_retrieval()
        if not batched_ok:
            raise ConfigurationError(
                f"pipeline is not eligible for batched retrieval: {batched_reason}"
            )
        if base_dataset is None and spec.source_fn is None and spec.batched_source_fn is None:
            raise ConfigurationError(
                "provide base_dataset, spec.source_fn, or spec.batched_source_fn"
            )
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

        if enable_cache:
            cache_ok, cache_reason = spec.supports_caching()
            if not cache_ok:
                raise ConfigurationError(
                    f"deterministic caching requested but not eligible: {cache_reason}"
                )
            if spec.batched_returns_collated:
                raise ConfigurationError(
                    "sample-level deterministic caching cannot be combined with "
                    "batched_returns_collated=True; return per-sample outputs from "
                    "batched_source_fn or disable sample caching"
                )

        self.spec = spec
        self.base_dataset = base_dataset
        self._length = resolved_len
        self.enable_cache = bool(enable_cache)
        self.emit_stage_timings = bool(emit_stage_timings)
        self._prefix_stages = spec.deterministic_prefix() if self.enable_cache else ()
        self._post_stages = (
            tuple(s for s in spec.post_cache_stages() if s.kind not in {"collate", "transfer"})
            if self.enable_cache
            else tuple(s for s in spec.stages if s.kind not in {"collate", "transfer"})
        )
        resolved_namespace = (
            _validate_namespace(dataset_namespace)
            if dataset_namespace is not None
            else spec.dataset_namespace
        )
        resolved_disk_dir = (
            Path(disk_cache_dir).expanduser().resolve()
            if (self.enable_cache and disk_cache_dir)
            else None
        )
        if resolved_disk_dir is not None and resolved_namespace is None:
            raise ConfigurationError(
                "Persistent disk caching requires an explicit, stable dataset_namespace on "
                "DatasetPipelineSpec (or dataset_namespace=...) to isolate cached samples across "
                "datasets."
            )

        self._prefix_fingerprint = spec.prefix_fingerprint()
        self._dataset_namespace = resolved_namespace
        self._dataset_identity = (
            compute_dataset_identity(
                base_dataset=base_dataset,
                spec=spec,
                length=resolved_len,
                dataset_namespace=resolved_namespace,
            )
            if self.enable_cache
            else ""
        )
        self._invalidation_generation = 0
        self._tracked_loaders: list[weakref.ref[DataLoader]] = []
        self._max_cache_bytes = max_cache_bytes
        self._eviction_policy = eviction_policy
        self._worker_replication_factor = worker_replication_factor
        self._disk_cache_dir = resolved_disk_dir
        self._max_disk_bytes = max_disk_bytes
        self._batched_calls = 0

        self._memory_cache = (
            BoundedSampleCache(
                max_bytes=max_cache_bytes,
                eviction_policy=eviction_policy,
                worker_replication_factor=worker_replication_factor,
            )
            if self.enable_cache
            else None
        )
        self._disk_cache = (
            SafeDiskSampleCache(
                self._disk_cache_dir,
                max_disk_bytes=max_disk_bytes,
                namespace=resolved_namespace or "default",
            )
            if (self.enable_cache and self._disk_cache_dir is not None)
            else None
        )

    def register_dataloader(self, loader: DataLoader) -> None:
        self._tracked_loaders = [ref for ref in self._tracked_loaders if ref() is not None]
        self._tracked_loaders.append(weakref.ref(loader))

    def _active_tracked_loaders(self, extra: DataLoader | None = None) -> list[DataLoader]:
        loaders: list[DataLoader] = []
        kept: list[weakref.ref[DataLoader]] = []
        for ref in self._tracked_loaders:
            ld = ref()
            if ld is not None:
                kept.append(ref)
                loaders.append(ld)
        self._tracked_loaders = kept
        if extra is not None and extra not in loaders:
            loaders.append(extra)
        return loaders

    def __getstate__(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "base_dataset": self.base_dataset,
            "_length": self._length,
            "enable_cache": self.enable_cache,
            "emit_stage_timings": self.emit_stage_timings,
            "_max_cache_bytes": self._max_cache_bytes,
            "_eviction_policy": self._eviction_policy,
            "_worker_replication_factor": self._worker_replication_factor,
            "_disk_cache_dir": str(self._disk_cache_dir) if self._disk_cache_dir else None,
            "_max_disk_bytes": self._max_disk_bytes,
            "_dataset_namespace": self._dataset_namespace,
            "_dataset_identity": self._dataset_identity,
            "_invalidation_generation": self._invalidation_generation,
            "_cache_enabled": self._memory_cache.enabled if self._memory_cache else False,
            "_disk_cache_enabled": self._disk_cache.enabled if self._disk_cache else False,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.spec = state["spec"]
        self.base_dataset = state["base_dataset"]
        self._length = state["_length"]
        self.enable_cache = state["enable_cache"]
        self.emit_stage_timings = state["emit_stage_timings"]
        self._prefix_stages = self.spec.deterministic_prefix() if self.enable_cache else ()
        self._post_stages = (
            tuple(s for s in self.spec.post_cache_stages() if s.kind not in {"collate", "transfer"})
            if self.enable_cache
            else tuple(s for s in self.spec.stages if s.kind not in {"collate", "transfer"})
        )
        self._prefix_fingerprint = self.spec.prefix_fingerprint()
        self._dataset_namespace = state.get("_dataset_namespace")
        self._dataset_identity = state.get("_dataset_identity", "")
        self._invalidation_generation = int(state.get("_invalidation_generation", 0))
        self._tracked_loaders = []
        self._max_cache_bytes = state["_max_cache_bytes"]
        self._eviction_policy = state["_eviction_policy"]
        self._worker_replication_factor = state["_worker_replication_factor"]
        self._disk_cache_dir = Path(state["_disk_cache_dir"]) if state["_disk_cache_dir"] else None
        self._max_disk_bytes = state["_max_disk_bytes"]
        self._batched_calls = 0
        self._memory_cache = (
            BoundedSampleCache(
                max_bytes=self._max_cache_bytes,
                eviction_policy=self._eviction_policy,
                worker_replication_factor=self._worker_replication_factor,
            )
            if self.enable_cache
            else None
        )
        if self._memory_cache is not None and not state.get("_cache_enabled", True):
            self._memory_cache.disable()
        self._disk_cache = (
            SafeDiskSampleCache(
                self._disk_cache_dir,
                max_disk_bytes=self._max_disk_bytes,
                namespace=self._dataset_namespace or "default",
            )
            if (self.enable_cache and self._disk_cache_dir is not None)
            else None
        )
        if self._disk_cache is not None and not state.get("_disk_cache_enabled", True):
            self._disk_cache.disable()

    @property
    def apdo_pipeline_signature(self) -> str:
        raw = json.dumps(
            {
                "mode": "cached_batched" if self.enable_cache else "batched",
                "pipeline_fp": self.spec.pipeline_fingerprint(),
                "dataset_ns": self._dataset_namespace or "",
                "dataset_id": self._dataset_identity,
                "enable_cache": self.enable_cache,
                "max_cache_bytes": self._max_cache_bytes if self.enable_cache else 0,
                "disk": str(self._disk_cache_dir) if self._disk_cache_dir else "none",
                "batched_returns_collated": self.spec.batched_returns_collated,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"batched:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"

    @property
    def batched_calls(self) -> int:
        return self._batched_calls

    def cache_stats(self) -> CacheStats | None:
        if self._memory_cache is None:
            return None
        disk_bytes, disk_entries = (
            self._disk_cache.disk_usage(namespace_only=True) if self._disk_cache else (0, 0)
        )
        return self._memory_cache.stats(disk_bytes=disk_bytes, disk_entries=disk_entries)

    def invalidate_cache(
        self,
        *,
        clear_disk: bool = True,
        dataloader: DataLoader | None = None,
        shutdown_workers: bool = False,
    ) -> int:
        _check_or_shutdown_loaders(
            self._active_tracked_loaders(dataloader),
            operation="cache invalidation",
            shutdown_workers=shutdown_workers,
        )
        self._invalidation_generation += 1
        removed = self._memory_cache.invalidate() if self._memory_cache is not None else 0
        if clear_disk and self._disk_cache is not None:
            removed += self._disk_cache.clear()
        return removed

    def disable_cache(
        self,
        *,
        dataloader: DataLoader | None = None,
        shutdown_workers: bool = False,
    ) -> None:
        _check_or_shutdown_loaders(
            self._active_tracked_loaders(dataloader),
            operation="cache disabling",
            shutdown_workers=shutdown_workers,
        )
        if self._memory_cache is not None:
            self._memory_cache.disable()
        if self._disk_cache is not None:
            self._disk_cache.disable()

    def __len__(self) -> int:
        return self._length

    def _normalize_index(self, index: int) -> int:
        idx = int(index)
        if idx < 0:
            idx += self._length
        if idx < 0 or idx >= self._length:
            raise IndexError(f"index {index} out of range for dataset of length {self._length}")
        return idx

    def _fetch_raw_single(self, index: int) -> Any:
        if self.base_dataset is not None:
            return self.base_dataset[index]
        if self.spec.source_fn is not None:
            return self.spec.source_fn(index)
        assert self.spec.batched_source_fn is not None
        out = self.spec.batched_source_fn([index])
        if self.spec.batched_returns_collated:
            return out
        return out[0]

    def _fetch_raw_batch(self, indices: list[int]) -> Any:
        t0 = _clock()
        if self.spec.batched_source_fn is not None:
            items = self.spec.batched_source_fn(indices)
        elif self.base_dataset is not None:
            items = [self.base_dataset[i] for i in indices]
        else:
            assert self.spec.source_fn is not None
            items = [self.spec.source_fn(i) for i in indices]
        if self.emit_stage_timings:
            record_stage_timing("storage", max(0.0, _clock() - t0))
        return items

    def _apply_stages_batch(self, items: Any, stages: tuple[Any, ...]) -> Any:
        current = items
        for stage in stages:
            ts = _clock()
            if stage.batched_fn is not None:
                current = stage.batched_fn(current)
            elif stage.fn is not None:
                if self.spec.batched_returns_collated:
                    current = stage.fn(current)
                else:
                    current = [stage.fn(x) for x in current]
            if self.emit_stage_timings:
                dt = max(0.0, _clock() - ts)
                record_stage_timing(f"pipeline:{stage.name}", dt)
                record_stage_timing(stage.profiler_stage_name, dt)
        return current

    def __getitem__(self, index: int) -> Any:
        idx = self._normalize_index(index)
        result = self.__getitems__([idx])
        if self.spec.batched_returns_collated:
            return result[0]
        return result[0]

    def __getitems__(self, indices: Sequence[int]) -> list[Any]:
        t_total = _clock() if self.emit_stage_timings else 0.0
        norm_indices = [self._normalize_index(i) for i in indices]
        self._batched_calls += 1

        if self.spec.batched_returns_collated:
            raw_batch = self._fetch_raw_batch(norm_indices)
            processed = self._apply_stages_batch(raw_batch, self._post_stages)
            if self.emit_stage_timings:
                record_stage_timing("dataset_getitem", max(0.0, _clock() - t_total))
            return [processed]

        if not self.enable_cache or self._memory_cache is None:
            raw_items = list(self._fetch_raw_batch(norm_indices))
            if len(raw_items) != len(norm_indices):
                raise DatasetError(
                    f"batched_source_fn returned {len(raw_items)} items for "
                    f"{len(norm_indices)} requested indices"
                )
            processed_items = list(self._apply_stages_batch(raw_items, self._post_stages))
            if len(processed_items) != len(norm_indices):
                raise DatasetError(
                    f"batched stage returned {len(processed_items)} items for "
                    f"{len(norm_indices)} requested indices"
                )
            if self.emit_stage_timings:
                record_stage_timing("dataset_getitem", max(0.0, _clock() - t_total))
            return processed_items

        # Cached + batched path: fetch only missed indices in one batched call
        keys = [
            build_sample_cache_key(
                sample_index=idx,
                dataset_version=self.spec.dataset_version,
                invalidation_token=self.spec.invalidation_token,
                prefix_fingerprint=self._prefix_fingerprint,
                dataset_namespace=self._dataset_namespace,
                dataset_identity=self._dataset_identity,
                invalidation_generation=self._invalidation_generation,
            )
            for idx in norm_indices
        ]
        results: list[Any] = [None] * len(norm_indices)
        miss_positions: list[int] = []
        miss_indices: list[int] = []

        for pos, (idx, key) in enumerate(zip(norm_indices, keys, strict=True)):
            hit, val = self._memory_cache.get(key)
            if not hit and self._disk_cache is not None:
                hit, val = self._disk_cache.get(key)
                if hit:
                    self._memory_cache.put(key, val)
            if hit:
                results[pos] = val
            else:
                miss_positions.append(pos)
                miss_indices.append(idx)

        if miss_indices:
            t_miss = _clock()
            raw_misses = list(self._fetch_raw_batch(miss_indices))
            if len(raw_misses) != len(miss_indices):
                raise DatasetError(
                    f"batched_source_fn returned {len(raw_misses)} items for "
                    f"{len(miss_indices)} requested indices"
                )
            prefix_misses = list(self._apply_stages_batch(raw_misses, self._prefix_stages))
            if len(prefix_misses) != len(miss_indices):
                raise DatasetError(
                    f"batched prefix stage returned {len(prefix_misses)} items for "
                    f"{len(miss_indices)} requested indices"
                )
            per_item_s = max(0.0, _clock() - t_miss) / max(1, len(miss_indices))
            for pos, computed in zip(miss_positions, prefix_misses, strict=True):
                results[pos] = computed
                key = keys[pos]
                if self._memory_cache.enabled:
                    self._memory_cache.put(key, computed, compute_time_s=per_item_s)
                if self._disk_cache is not None:
                    self._disk_cache.put(key, computed)

        # Post-cache stages always run freshly on every batch
        final_items = list(self._apply_stages_batch(results, self._post_stages))
        if len(final_items) != len(norm_indices):
            raise DatasetError(
                f"post-cache batched stage returned {len(final_items)} items for "
                f"{len(norm_indices)} requested indices"
            )
        if self.emit_stage_timings:
            record_stage_timing("dataset_getitem", max(0.0, _clock() - t_total))
        return final_items
