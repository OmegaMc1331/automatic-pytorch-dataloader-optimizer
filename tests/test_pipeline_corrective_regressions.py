from __future__ import annotations

import hashlib
import json
import multiprocessing
import struct
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.pipeline import (
    CachedPipelineDataset,
    DatasetPipelineSpec,
    PipelineStage,
    SafeDiskSampleCache,
    StagedDataset,
    build_sample_cache_key,
    optimize_pipeline,
)
from apdo.runtime.transitions import shutdown_loader_workers

# --- Spawn-safe top-level helpers ---


class _ValueDataset(Dataset):
    def __init__(self, fill_value: float, size: int = 32, dim: int = 8) -> None:
        self.data = torch.full((size, dim), fill_value, dtype=torch.float32)
        self.labels = torch.arange(size, dtype=torch.long) % 4

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.data[index], int(self.labels[index].item())


class _ExpensiveBatchedSource:
    def __init__(self, size: int = 48, dim: int = 16, seed: int = 7) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.x = torch.randn(size, dim, generator=gen)
        self.y = torch.arange(size, dtype=torch.long) % 4

    def single(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx].item())

    def batched(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        idx_t = torch.tensor(indices, dtype=torch.long)
        xs = self.x[idx_t]
        ys = self.y[idx_t].tolist()
        return [(xs[i], int(ys[i])) for i in range(len(indices))]

    def wrong_batched(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        # Intentionally corrupt deterministic prefix output (adds +100.0)
        idx_t = torch.tensor(indices, dtype=torch.long)
        xs = self.x[idx_t] + 100.0
        ys = self.y[idx_t].tolist()
        return [(xs[i], int(ys[i])) for i in range(len(indices))]


def _heavy_det_single(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    out = x.clone()
    for _ in range(200):
        out = torch.sin(out) * 0.99 + 0.01
    return out, y


def _heavy_det_batched(items: list[tuple[torch.Tensor, int]]) -> list[tuple[torch.Tensor, int]]:
    xs = torch.stack([it[0] for it in items], dim=0)
    out = xs.clone()
    for _ in range(200):
        out = torch.sin(out) * 0.99 + 0.01
    return [(out[i], items[i][1]) for i in range(len(items))]


def _fast_scale(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return x * 2.0, y


def _stochastic_jitter(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return x + torch.randn_like(x) * 0.05, y


def _heavy_stochastic_stage(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    out = x.clone()
    for _ in range(120):
        out = torch.sin(out) * 0.99 + 0.01
    return out + torch.randn_like(out) * 0.05, y


def _mp_disk_writer_worker(args: tuple[str, int, int, int, str]) -> dict[str, Any]:
    cache_dir, max_bytes, proc_idx, n_items, namespace = args
    cache = SafeDiskSampleCache(cache_dir, max_disk_bytes=max_bytes, namespace=namespace)
    admitted = 0
    max_observed_bytes = 0
    for i in range(n_items):
        key = build_sample_cache_key(
            sample_index=proc_idx * 1000 + i,
            dataset_version="v1",
            prefix_fingerprint="mp_test",
            dataset_namespace=namespace,
        )
        tensor = torch.full((256,), float(proc_idx * 1000 + i), dtype=torch.float32)  # 1024 B
        if cache.put(key, tensor):
            admitted += 1
        used_bytes, _ = cache.disk_usage()
        if used_bytes > max_observed_bytes:
            max_observed_bytes = used_bytes
    return {"admitted": admitted, "max_observed_bytes": max_observed_bytes}


def _craft_disk_cache_file(
    path: Path,
    *,
    header: dict[str, Any],
    payload_bytes: bytes,
) -> None:
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw = b"APDOCACHE1" + struct.pack(">I", len(header_bytes)) + header_bytes + payload_bytes
    path.write_bytes(raw)


# --- 1. Mandatory disk-cache authorization regression ---


def test_cached_batched_never_writes_disk_when_allow_disk_cache_false(tmp_path: Path) -> None:
    forbidden_dir = tmp_path / "forbidden_disk_cache"
    src = _ExpensiveBatchedSource(size=48, dim=16, seed=11)
    spec = DatasetPipelineSpec(
        name="auth_cached_batched",
        dataset_version="1.0",
        dataset_namespace="ns_auth_test",
        source_fn=src.single,
        batched_source_fn=src.batched,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                batched_fn=_heavy_det_batched,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    staged_ds = StagedDataset(spec, length=48)
    loader = DataLoader(staged_ds, batch_size=16, num_workers=0)

    plan = optimize_pipeline(
        loader,
        pipeline=spec,
        device="cpu",
        allow_cache=True,
        allow_disk_cache=False,
        allow_batched_retrieval=True,
        disk_cache_dir=forbidden_dir,
        max_cache_bytes=16 * 1024 * 1024,
        planned_epochs=30,
        max_batches=3,
        validation_rounds=3,
    )
    assert plan.recommended_strategy in {"cached_batched", "memory_cache", "batched_retrieval"}
    # Neither validation nor final loader nor spawned workers may write any disk cache file
    assert not forbidden_dir.exists() or not list(forbidden_dir.glob("apdo-sample-*.apdocache"))

    opt_loader = plan.create_dataloader(config=LoaderConfig(num_workers=0))
    _ = list(opt_loader)
    _ = list(opt_loader)
    assert not forbidden_dir.exists() or not list(forbidden_dir.glob("apdo-sample-*.apdocache"))

    # Also test spawned worker reconstruction
    mp_loader = plan.create_dataloader(config=LoaderConfig(num_workers=2, persistent_workers=False))
    try:
        _ = list(mp_loader)
    finally:
        shutdown_loader_workers(mp_loader)
    assert not forbidden_dir.exists() or not list(forbidden_dir.glob("*.apdocache"))


# --- 2. Cross-process disk quota enforcement & orphan temp cleanup ---


def test_multiprocess_disk_cache_quota_and_orphan_cleanup(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mp_quota_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Seed an orphaned temp file simulating an interrupted writer
    orphan_tmp = cache_dir / ".apdo-tmp-999999-orphan.tmp"
    orphan_tmp.write_bytes(b"X" * 4096)

    max_disk_bytes = 12 * 1024  # ~12 KiB strict quota across 4 independent processes
    ctx = multiprocessing.get_context("spawn")
    worker_args = [(str(cache_dir), max_disk_bytes, pid, 20, "mp_shared_ns") for pid in range(4)]
    with ctx.Pool(processes=4) as pool:
        results = pool.map(_mp_disk_writer_worker, worker_args)

    assert sum(r["admitted"] for r in results) > 0
    cache = SafeDiskSampleCache(cache_dir, max_disk_bytes=max_disk_bytes, namespace="mp_shared_ns")
    final_bytes, final_entries = cache.disk_usage()
    assert final_entries > 0
    assert final_bytes <= max_disk_bytes
    assert all(r["max_observed_bytes"] <= max_disk_bytes for r in results)
    # Orphan temp file must have been cleaned up
    assert not orphan_tmp.exists()
    assert list(cache_dir.glob(".apdo-tmp-*")) == []


def test_disk_cache_refuses_write_when_eviction_cannot_free_quota(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "failed_eviction"
    cache = SafeDiskSampleCache(cache_dir, max_disk_bytes=3000, namespace="evict_fail_ns")
    k1 = build_sample_cache_key(
        sample_index=0,
        dataset_version="v1",
        prefix_fingerprint="p",
        dataset_namespace="evict_fail_ns",
    )
    k2 = build_sample_cache_key(
        sample_index=1,
        dataset_version="v1",
        prefix_fingerprint="p",
        dataset_namespace="evict_fail_ns",
    )
    assert cache.put(k1, torch.ones(400, dtype=torch.float32)) is True  # ~1800 B

    # Simulate un-evictable existing entry (e.g. locked by another process on Windows)
    orig_unlink = Path.unlink

    def _blocked_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self.name.startswith("apdo-sample-"):
            raise PermissionError("simulated locked cache entry")
        orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _blocked_unlink)
    assert cache.put(k2, torch.ones(400, dtype=torch.float32)) is False
    used_bytes, _ = cache.disk_usage()
    assert used_bytes <= 3000


# --- 3. Dataset identity, namespace isolation, and persistent worker invalidation ---


def test_persistent_disk_cache_requires_dataset_namespace_and_isolates_datasets(
    tmp_path: Path,
) -> None:
    shared_dir = tmp_path / "shared_disk_dir"
    ds_a = _ValueDataset(fill_value=1.0, size=16, dim=8)
    ds_b = _ValueDataset(fill_value=2.0, size=16, dim=8)

    spec_no_ns = DatasetPipelineSpec(
        name="shared_spec",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_scale,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    # Persistent disk cache without explicit dataset_namespace must be rejected
    with pytest.raises(ConfigurationError, match="dataset_namespace"):
        CachedPipelineDataset(spec_no_ns, base_dataset=ds_a, disk_cache_dir=shared_dir)

    with pytest.raises(ConfigurationError, match="dataset_namespace"):
        optimize_pipeline(
            DataLoader(StagedDataset(spec_no_ns, base_dataset=ds_a), batch_size=8),
            pipeline=spec_no_ns,
            device="cpu",
            allow_cache=True,
            allow_disk_cache=True,
            disk_cache_dir=shared_dir,
            planned_epochs=5,
        )

    # Even if two different datasets accidentally share the same spec + namespace + dir,
    # their values must remain isolated AND separate namespaces must not clear each other.
    spec_a = DatasetPipelineSpec(
        name="shared_spec",
        dataset_version="1.0",
        dataset_namespace="dataset_alpha",
        stages=spec_no_ns.stages,
    )
    spec_b = DatasetPipelineSpec(
        name="shared_spec",
        dataset_version="1.0",
        dataset_namespace="dataset_beta",
        stages=spec_no_ns.stages,
    )
    cached_a = CachedPipelineDataset(spec_a, base_dataset=ds_a, disk_cache_dir=shared_dir)
    cached_b = CachedPipelineDataset(spec_b, base_dataset=ds_b, disk_cache_dir=shared_dir)

    x_a0, _ = cached_a[0]
    x_b0, _ = cached_b[0]
    assert torch.all(x_a0 == 2.0)
    assert torch.all(x_b0 == 4.0)

    # Clearing dataset A's cache must NOT remove dataset B's disk cache entries!
    removed_a = cached_a.invalidate_cache(clear_disk=True)
    assert removed_a >= 1
    assert cached_b._disk_cache is not None
    b_pattern = f"apdo-sample-{cached_b._disk_cache.namespace_tag}-*.apdocache"
    b_entries = list(shared_dir.glob(b_pattern))
    assert len(b_entries) == 1

    # Defense in depth: even with identical namespace string, different datasets stay isolated!
    cached_b_same_ns = CachedPipelineDataset(spec_a, base_dataset=ds_b, disk_cache_dir=shared_dir)
    _ = cached_a[1]  # populates disk cache for ds_a
    x_b1, _ = cached_b_same_ns[1]
    assert torch.all(x_b1 == 4.0), "Cross-dataset cache poisoning occurred!"


def test_persistent_worker_invalidation_and_disable_enforcement() -> None:
    ds_base = _ValueDataset(fill_value=1.0, size=32, dim=8)
    spec = DatasetPipelineSpec(
        name="pw_invalidation",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="heavy",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    staged = StagedDataset(spec, base_dataset=ds_base)
    loader = DataLoader(staged, batch_size=8, num_workers=0)
    plan = optimize_pipeline(
        loader,
        pipeline=spec,
        device="cpu",
        allow_cache=True,
        planned_epochs=30,
        max_batches=4,
        validation_rounds=3,
    )
    assert plan.recommended_strategy == "memory_cache"

    pw_loader = plan.create_dataloader(config=LoaderConfig(num_workers=2, persistent_workers=True))
    try:
        # First epoch spawns persistent workers and keeps _iterator alive
        _ = list(pw_loader)
        assert getattr(pw_loader, "_iterator", None) is not None

        # Immediate invalidation/disable with active persistent workers must be rejected
        with pytest.raises(ConfigurationError, match="persistent"):
            plan.invalidate_cache()
        with pytest.raises(ConfigurationError, match="persistent"):
            plan.disable_cache()

        # Explicit epoch-boundary worker reconstruction succeeds and cleanly shuts down workers
        plan.disable_cache(shutdown_workers=True)
        assert getattr(pw_loader, "_iterator", None) is None
        # Next epoch respawns workers with disabled cache
        batches = list(pw_loader)
        assert len(batches) == 4
    finally:
        shutdown_loader_workers(pw_loader)


# --- 4. Semantic validation correctness (stochastic prefix, coverage, evidence level) ---


def test_stochastic_pipeline_rejects_wrong_deterministic_prefix() -> None:
    src = _ExpensiveBatchedSource(size=48, dim=16, seed=21)
    # Intentionally wrong batched_source_fn (+100.0) followed by stochastic augmentation!
    bad_spec = DatasetPipelineSpec(
        name="bad_prefix_stoch",
        dataset_version="1.0",
        source_fn=src.single,
        batched_source_fn=src.wrong_batched,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                batched_fn=_heavy_det_batched,
                determinism="deterministic",
                cacheable=True,
            ),
            PipelineStage(
                name="stoch_aug",
                kind="stochastic_augment",
                fn=_stochastic_jitter,
                determinism="stochastic",
                cacheable=False,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(bad_spec, length=48), batch_size=16, num_workers=0)
    plan = optimize_pipeline(
        loader,
        pipeline=bad_spec,
        device="cpu",
        allow_cache=False,
        allow_batched_retrieval=True,
        planned_epochs=20,
        max_batches=3,
        validation_rounds=3,
    )
    assert plan.recommended_strategy == "none"
    assert any(
        r.evidence.get("status") == "rejected_equivalence_mismatch"
        and r.evidence.get("equivalence_verified") is False
        for r in plan.rejected_optimizations
    )


def test_validation_separates_equivalence_coverage_and_statistical_strength() -> None:
    src = _ExpensiveBatchedSource(size=96, dim=16, seed=31)
    stoch_spec = DatasetPipelineSpec(
        name="good_prefix_stoch",
        dataset_version="1.0",
        source_fn=src.single,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                determinism="deterministic",
                cacheable=True,
            ),
            PipelineStage(
                name="stoch_aug",
                kind="stochastic_augment",
                fn=_stochastic_jitter,
                determinism="stochastic",
                cacheable=False,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(stoch_spec, length=96), batch_size=16, num_workers=0)
    # 6 expected batches, capped at 2 batches, and only 2 validation rounds
    plan = optimize_pipeline(
        loader,
        pipeline=stoch_spec,
        device="cpu",
        allow_cache=True,
        planned_epochs=30,
        max_batches=2,
        validation_rounds=2,
    )
    assert plan.recommended_strategy == "memory_cache"
    val = plan.validation
    assert val.equivalence_status == "verified_deterministic_prefix_with_stochastic_execution"
    assert val.deterministic_prefix_verified is True
    assert val.stochastic_execution_verified is True
    assert val.validated_batches == 2
    assert val.expected_batches == 6
    assert val.full_dataset_equivalence_verified is False
    # 2 pairs must NOT be presented as strong statistical confirmation
    assert val.validation_evidence_level == "paired_screening_only"
    assert val.statistically_confirmed is False
    assert val.sign_test_p_value is not None and val.sign_test_p_value >= 0.25

    # Skipped validation must never report equivalence_verified=True
    skipped_plan = optimize_pipeline(
        loader,
        pipeline=stoch_spec,
        device="cpu",
        allow_cache=True,
        planned_epochs=1,
        max_batches=2,
    )
    assert skipped_plan.validation.equivalence_verified is False
    assert skipped_plan.validation.equivalence_status == "skipped"


# --- 5. Post-reoptimization profitability rejection ---


def test_unprofitable_dataloader_reoptimization_prevents_adoption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _ExpensiveBatchedSource(size=48, dim=16, seed=41)
    spec = DatasetPipelineSpec(
        name="reopt_unprofitable",
        dataset_version="1.0",
        source_fn=src.single,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(spec, length=48), batch_size=16, num_workers=0)

    class _FakeOptResult:
        # Returning num_workers=2, persistent_workers=False kills cross-epoch RAM cache reuse!
        best_config = LoaderConfig(num_workers=2, persistent_workers=False)

    monkeypatch.setattr(
        "apdo.pipeline.optimizer.optimize_dataloader",
        lambda *args, **kwargs: _FakeOptResult(),
    )

    plan = optimize_pipeline(
        loader,
        pipeline=spec,
        device="cpu",
        allow_cache=True,
        planned_epochs=120,
        max_batches=3,
        validation_rounds=3,
        reoptimize_dataloader=True,
    )
    assert plan.recommended_strategy == "none"
    assert plan.loader_config == LoaderConfig(num_workers=0)
    assert plan.economics.profitable is False
    assert any("reoptimization" in r.reason.lower() for r in plan.rejected_optimizations)


# --- 6. Disk cache serialization security boundaries ---


def test_disk_cache_rejects_malformed_and_amplification_entries(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sec_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = SafeDiskSampleCache(cache_dir, max_disk_bytes=64 * 1024, namespace="sec_ns")

    def _key(idx: int) -> str:
        return build_sample_cache_key(
            sample_index=idx,
            dataset_version="v1",
            prefix_fingerprint="sec",
            dataset_namespace="sec_ns",
        )

    # 1. Shape-bomb: huge claimed tensor shape with empty blob (would OOM torch.empty!)
    k1 = _key(1)
    p1 = cache._entry_path(k1)
    _craft_disk_cache_file(
        p1,
        header={
            "format_version": 1,
            "namespace": "sec_ns",
            "key": k1,
            "blob_sizes": [0],
            "payload_sha256": hashlib.sha256(b"").hexdigest(),
            "tree": {"t": "tensor", "dtype": "torch.float32", "shape": [10**9, 10**9], "b": 0},
        },
        payload_bytes=b"",
    )
    assert cache.get(k1) == (False, None)
    assert not p1.exists()

    # 2. Negative tensor dimension
    k2 = _key(2)
    p2 = cache._entry_path(k2)
    raw16 = b"\x00" * 16
    _craft_disk_cache_file(
        p2,
        header={
            "format_version": 1,
            "namespace": "sec_ns",
            "key": k2,
            "blob_sizes": [16],
            "payload_sha256": hashlib.sha256(raw16).hexdigest(),
            "tree": {"t": "tensor", "dtype": "torch.float32", "shape": [-1, 4], "b": 0},
        },
        payload_bytes=raw16,
    )
    assert cache.get(k2) == (False, None)
    assert not p2.exists()

    # 3. Blob-reuse amplification attack (same blob index referenced twice)
    k3 = _key(3)
    p3 = cache._entry_path(k3)
    _craft_disk_cache_file(
        p3,
        header={
            "format_version": 1,
            "namespace": "sec_ns",
            "key": k3,
            "blob_sizes": [16],
            "payload_sha256": hashlib.sha256(raw16).hexdigest(),
            "tree": {
                "t": "list",
                "v": [
                    {"t": "tensor", "dtype": "torch.float32", "shape": [4], "b": 0},
                    {"t": "tensor", "dtype": "torch.float32", "shape": [4], "b": 0},
                ],
            },
        },
        payload_bytes=raw16,
    )
    assert cache.get(k3) == (False, None)
    assert not p3.exists()

    # 4. Oversized file exceeding max_disk_bytes rejected before full read
    k4 = _key(4)
    p4 = cache._entry_path(k4)
    p4.write_bytes(b"APDOCACHE1" + b"\x00" * (70 * 1024))
    assert cache.get(k4) == (False, None)
    assert not p4.exists()

    # 5. NaN float constant in JSON header rejected
    k5 = _key(5)
    p5 = cache._entry_path(k5)
    bad_json = (
        f'{{"format_version":1,"namespace":"sec_ns","key":"{k5}","blob_sizes":[],'
        f'"payload_sha256":"{hashlib.sha256(b"").hexdigest()}","tree":{{"t":"float","v":NaN}}}}'
    ).encode()
    p5.write_bytes(b"APDOCACHE1" + struct.pack(">I", len(bad_json)) + bad_json)
    assert cache.get(k5) == (False, None)
    assert not p5.exists()

    # 6. Wrong namespace in header rejected
    k6 = _key(6)
    p6 = cache._entry_path(k6)
    _craft_disk_cache_file(
        p6,
        header={
            "format_version": 1,
            "namespace": "other_ns",
            "key": k6,
            "blob_sizes": [],
            "payload_sha256": hashlib.sha256(b"").hexdigest(),
            "tree": {"t": "int", "v": 42},
        },
        payload_bytes=b"",
    )
    assert cache.get(k6) == (False, None)
    assert not p6.exists()

    # 7. Negative blob index and invalid dict key rejected
    k7 = _key(7)
    p7 = cache._entry_path(k7)
    _craft_disk_cache_file(
        p7,
        header={
            "format_version": 1,
            "namespace": "sec_ns",
            "key": k7,
            "blob_sizes": [4],
            "payload_sha256": hashlib.sha256(b"abcd").hexdigest(),
            "tree": {"t": "bytes", "b": -1},
        },
        payload_bytes=b"abcd",
    )
    assert cache.get(k7) == (False, None)
    assert not p7.exists()

    k8 = _key(8)
    p8 = cache._entry_path(k8)
    _craft_disk_cache_file(
        p8,
        header={
            "format_version": 1,
            "namespace": "sec_ns",
            "key": k8,
            "blob_sizes": [],
            "payload_sha256": hashlib.sha256(b"").hexdigest(),
            "tree": {"t": "dict", "v": [[True, {"t": "int", "v": 1}]]},
        },
        payload_bytes=b"",
    )
    assert cache.get(k8) == (False, None)
    assert not p8.exists()


def test_dataloader_workers_share_disk_cache_under_strict_quota(tmp_path: Path) -> None:
    cache_dir = tmp_path / "dl_workers_disk_quota"
    max_disk_bytes = 24 * 1024
    ds_base = _ValueDataset(fill_value=3.0, size=64, dim=128)  # 512 B tensors
    spec = DatasetPipelineSpec(
        name="dl_worker_disk_quota",
        dataset_version="1.0",
        dataset_namespace="dl_workers_ns",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_scale,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    cached_ds = CachedPipelineDataset(
        spec,
        base_dataset=ds_base,
        max_cache_bytes=4096,
        disk_cache_dir=cache_dir,
        max_disk_bytes=max_disk_bytes,
    )
    loader = DataLoader(cached_ds, batch_size=8, num_workers=2, persistent_workers=False)
    try:
        batches = list(loader)
    finally:
        shutdown_loader_workers(loader)

    assert len(batches) == 8
    for x, _ in batches:
        assert torch.all(x == 6.0)
    assert cached_ds._disk_cache is not None
    used_bytes, entries = cached_ds._disk_cache.disk_usage()
    assert entries > 0
    assert used_bytes <= max_disk_bytes
    assert list(cache_dir.glob(".apdo-tmp-*")) == []


def test_cached_batched_reoptimize_never_writes_unauthorized_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forbidden_dir = tmp_path / "forbidden_reopt_disk"
    src = _ExpensiveBatchedSource(size=48, dim=16, seed=19)
    spec = DatasetPipelineSpec(
        name="reopt_auth_cached_batched",
        dataset_version="1.0",
        dataset_namespace="reopt_auth_ns",
        source_fn=src.single,
        batched_source_fn=src.batched,
        stages=(
            PipelineStage(
                name="heavy_det",
                kind="deterministic_preprocess",
                fn=_heavy_det_single,
                batched_fn=_heavy_det_batched,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(spec, length=48), batch_size=16, num_workers=0)

    class _KeepNw0OptResult:
        best_config = LoaderConfig(num_workers=0)

    monkeypatch.setattr(
        "apdo.pipeline.optimizer.optimize_dataloader",
        lambda *args, **kwargs: _KeepNw0OptResult(),
    )

    plan = optimize_pipeline(
        loader,
        pipeline=spec,
        device="cpu",
        allow_cache=True,
        allow_disk_cache=False,
        allow_batched_retrieval=True,
        disk_cache_dir=forbidden_dir,
        planned_epochs=30,
        max_batches=3,
        validation_rounds=6,
        reoptimize_dataloader=True,
    )
    assert plan.recommended_strategy == "cached_batched"
    assert plan.validation.statistically_confirmed is True
    assert plan.validation.validation_evidence_level == "statistical_paired_sign_test"
    assert plan.validation.sign_test_p_value is not None
    assert plan.validation.sign_test_p_value <= 0.05
    _ = list(plan.create_dataloader())
    assert not forbidden_dir.exists() or not list(forbidden_dir.glob("*.apdocache"))


def test_stochastic_first_stage_reports_unverified_stochastic() -> None:
    src = _ExpensiveBatchedSource(size=48, dim=16, seed=29)
    stoch_first_spec = DatasetPipelineSpec(
        name="stoch_first_batched",
        dataset_version="1.0",
        source_fn=src.single,
        batched_source_fn=src.batched,
        stages=(
            PipelineStage(
                name="stoch_first",
                kind="stochastic_augment",
                fn=_heavy_stochastic_stage,
                determinism="stochastic",
                cacheable=False,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(stoch_first_spec, length=48), batch_size=16, num_workers=0)
    plan = optimize_pipeline(
        loader,
        pipeline=stoch_first_spec,
        device="cpu",
        allow_cache=False,
        allow_batched_retrieval=True,
        planned_epochs=50,
        max_batches=3,
        validation_rounds=3,
    )
    assert plan.recommended_strategy == "none"
    assert any(
        r.evidence.get("equivalence_status") == "unverified_stochastic"
        and r.evidence.get("equivalence_verified") is False
        for r in plan.rejected_optimizations
    )
