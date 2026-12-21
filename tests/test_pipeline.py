from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, TensorDataset

import apdo
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.pipeline import (
    PIPELINE_SCHEMA_VERSION,
    BatchedPipelineDataset,
    BoundedSampleCache,
    CachedPipelineDataset,
    DatasetPipelineSpec,
    PipelineStage,
    SafeDiskSampleCache,
    StagedDataset,
    analyze_pipeline,
    build_sample_cache_key,
    estimate_cache_hit_rate,
    evaluate_pipeline_economics,
    load_pipeline_report_json,
    optimize_pipeline,
    render_pipeline_html,
    unwrap_precollated_batch,
)

# --- Spawn-safe top-level helpers for multiprocessing tests ---


class _DeterministicBaseDataset(Dataset):
    def __init__(self, size: int = 64, dim: int = 16) -> None:
        gen = torch.Generator().manual_seed(123)
        self.data = torch.randn(size, dim, generator=gen)
        self.labels = torch.arange(size, dtype=torch.long) % 4

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.data[index], int(self.labels[index].item())


def _expensive_det_stage(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    # Pure deterministic CPU work so caching is unambiguously profitable even on fast CI CPUs
    out = x.clone()
    for _ in range(240):
        out = torch.sin(out) * 0.99 + 0.01
    return out, y


def _fast_det_stage(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return x * 2.0 + 1.0, y


def _stochastic_noise_stage(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return x + torch.randn_like(x) * 0.25, y


def _failing_stage(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    _, y = item
    if y == 2:
        raise RuntimeError("intentional worker stage failure")
    return item


class _BatchedTableSource:
    def __init__(self, size: int = 128, dim: int = 16) -> None:
        gen = torch.Generator().manual_seed(99)
        self.x = torch.randn(size, dim, generator=gen)
        self.y = torch.arange(size, dtype=torch.long) % 5

    def single(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.x[idx], int(self.y[idx].item())

    def batched(self, indices: list[int]) -> list[tuple[torch.Tensor, int]]:
        idx_t = torch.tensor(indices, dtype=torch.long)
        xs = self.x[idx_t]
        ys = self.y[idx_t].tolist()
        return [(xs[i], int(ys[i])) for i in range(len(indices))]

    def batched_collated(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx_t = torch.tensor(indices, dtype=torch.long)
        return self.x[idx_t], self.y[idx_t]


def _batched_scale_fn(items: list[tuple[torch.Tensor, int]]) -> list[tuple[torch.Tensor, int]]:
    xs = torch.stack([it[0] for it in items], dim=0) * 2.0 + 1.0
    return [(xs[i], items[i][1]) for i in range(len(items))]


def _batched_collated_scale_fn(
    batch: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return x * 2.0 + 1.0, y


def _cli_sample_dataset() -> DataLoader:
    ds = _DeterministicBaseDataset(size=32, dim=8)
    spec = DatasetPipelineSpec(
        name="cli_test_pipe",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
        ),
    )
    return DataLoader(StagedDataset(spec, base_dataset=ds), batch_size=8, num_workers=0)


class _CustomOpaqueObject:
    def __init__(self, payload: int) -> None:
        self.payload = payload


# --- 1. Stage declaration & determinism contract tests ---


def test_stage_determinism_and_cache_eligibility_contracts() -> None:
    # Unknown stage defaults to non-cacheable
    unknown = PipelineStage(name="mystery", fn=_fast_det_stage)
    assert unknown.determinism == "unknown"
    assert unknown.cacheable is False

    # Rejects cacheable=True on unknown or stochastic stages
    with pytest.raises(ConfigurationError):
        PipelineStage(
            name="bad_unknown",
            kind="deterministic_preprocess",
            determinism="unknown",
            cacheable=True,
        )
    with pytest.raises(ConfigurationError):
        PipelineStage(
            name="bad_stoch", kind="stochastic_augment", determinism="stochastic", cacheable=True
        )
    with pytest.raises(ConfigurationError):
        PipelineStage(
            name="bad_combo",
            kind="stochastic_augment",
            determinism="deterministic",
            cacheable=False,
        )

    # Prefix stops immediately before stochastic/unknown stage
    spec = DatasetPipelineSpec(
        name="mixed_pipe",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="decode",
                kind="decode",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
            PipelineStage(
                name="augment",
                kind="stochastic_augment",
                fn=_stochastic_noise_stage,
                determinism="stochastic",
                cacheable=False,
            ),
            PipelineStage(
                name="post_det",
                kind="tensor_convert",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    assert [s.name for s in spec.deterministic_prefix()] == ["decode"]
    assert [s.name for s in spec.post_cache_stages()] == ["augment", "post_det"]
    assert spec.has_stochastic_stages() is True

    # Mutable dataset source requires explicit version or invalidation token
    mutable_default = DatasetPipelineSpec(
        name="mutable_bad",
        mutable_source=True,
        stages=(
            PipelineStage(
                name="det",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ok, reason = mutable_default.supports_caching()
    assert ok is False
    assert "Mutable dataset source" in reason

    mutable_versioned = DatasetPipelineSpec(
        name="mutable_ok",
        dataset_version="2026-12-21-rev2",
        mutable_source=True,
        stages=mutable_default.stages,
    )
    assert mutable_versioned.supports_caching()[0] is True


# --- 2. Bounded in-memory cache, mutation safety, eviction, invalidation ---


def test_bounded_sample_cache_eviction_mutation_and_unsupported_types() -> None:
    # Mutation isolation: mutating returned tensor/dict/list cannot corrupt cache
    cache = BoundedSampleCache(max_bytes=4096, eviction_policy="lru")
    orig_tensor = torch.ones(16, dtype=torch.float32)  # 64 bytes
    orig_dict = {"x": orig_tensor, "meta": [1, 2, 3]}
    assert cache.put("k1", orig_dict) is True

    # Mutate original after put
    orig_tensor.fill_(99.0)
    orig_dict["meta"].append(4)

    hit, out1 = cache.get("k1")
    assert hit is True
    assert torch.all(out1["x"] == 1.0)
    assert out1["meta"] == [1, 2, 3]

    # Mutate retrieved output in place
    out1["x"].add_(50.0)
    out1["meta"].clear()
    hit2, out2 = cache.get("k1")
    assert hit2 is True
    assert torch.all(out2["x"] == 1.0)
    assert out2["meta"] == [1, 2, 3]

    # Unsupported custom mutable objects are rejected conservatively
    assert cache.put("bad", _CustomOpaqueObject(7)) is False
    assert cache.stats().rejected_unsupported == 1

    # Bounded capacity & LRU eviction
    small_cache = BoundedSampleCache(max_bytes=160, eviction_policy="lru")
    t = torch.zeros(16, dtype=torch.float32)  # 64 bytes each -> max 2 entries
    assert small_cache.put("a", t) is True
    assert small_cache.put("b", t) is True
    assert small_cache.get("a")[0] is True  # refresh 'a', making 'b' LRU
    assert small_cache.put("c", t) is True  # evicts 'b'
    assert small_cache.get("a")[0] is True
    assert small_cache.get("b")[0] is False
    assert small_cache.get("c")[0] is True
    st = small_cache.stats()
    assert st.evictions >= 1
    assert st.memory.logical_payload_bytes <= 160
    assert st.memory.hard_os_limit_claimed is False

    # FIFO eviction policy
    fifo = BoundedSampleCache(max_bytes=160, eviction_policy="fifo")
    assert fifo.put("a", t) is True
    assert fifo.put("b", t) is True
    assert fifo.get("a")[0] is True  # FIFO ignores recency
    assert fifo.put("c", t) is True  # evicts 'a'
    assert fifo.get("a")[0] is False
    assert fifo.get("b")[0] is True

    # Oversize rejection
    huge = torch.zeros(1024, dtype=torch.float32)  # 4096 bytes > 160
    assert fifo.put("huge", huge) is False
    assert fifo.stats().rejected_oversize == 1

    # Cost-threshold admission policy
    gated = BoundedSampleCache(
        max_bytes=4096, admission_policy="cost_threshold", min_compute_time_s=0.01
    )
    assert gated.put("cheap", t, compute_time_s=0.0001) is False
    assert gated.put("costly", t, compute_time_s=0.02) is True
    assert gated.stats().rejected_admission == 1

    # Invalidation and disable
    assert small_cache.invalidate() >= 1
    assert small_cache.stats().entries == 0
    small_cache.disable()
    assert small_cache.put("x", t) is False
    assert small_cache.get("x")[0] is False


def test_cache_memory_accounting_worker_replication() -> None:
    cache = BoundedSampleCache(max_bytes=1024 * 1024, worker_replication_factor=4)
    cache.put("k", torch.ones(256, dtype=torch.float32))
    st = cache.stats()
    assert st.memory.logical_payload_bytes == 1024
    assert st.memory.per_process_allocated_bytes > st.memory.logical_payload_bytes
    assert st.memory.worker_replication_factor == 4
    assert st.memory.aggregate_estimated_memory_bytes == st.memory.per_process_allocated_bytes * 4
    assert st.memory.observed_process_rss_provenance in {"directly_observed", "unavailable"}


# --- 3. Safe opt-in disk cache (zero pickle, atomic, corruption recovery, quota) ---


def test_safe_disk_sample_cache_roundtrip_corruption_quota_and_concurrency(tmp_path: Path) -> None:
    disk_dir = tmp_path / "disk_cache"
    cache = SafeDiskSampleCache(disk_dir, max_disk_bytes=16 * 1024)

    payload = {
        "tensor": torch.arange(24, dtype=torch.float32).reshape(4, 6),
        "label": 3,
        "meta": ("ok", True, None, 1.5, b"raw"),
    }
    key = build_sample_cache_key(sample_index=0, dataset_version="v1", prefix_fingerprint="abc123")
    assert cache.put(key, payload) is True

    # Ensure no pickle bytes are used (starts with APDOCACHE1 magic)
    files = list(disk_dir.glob("apdo-sample-*.apdocache"))
    assert len(files) == 1
    assert files[0].read_bytes().startswith(b"APDOCACHE1")

    hit, restored = cache.get(key)
    assert hit is True
    assert torch.equal(restored["tensor"], payload["tensor"])
    assert restored["label"] == 3
    assert restored["meta"] == payload["meta"]

    # Corrupt payload bytes -> recovers gracefully as miss & deletes corrupt file
    raw = bytearray(files[0].read_bytes())
    raw[-1] ^= 0xFF
    files[0].write_bytes(bytes(raw))
    hit_corrupt, _ = cache.get(key)
    assert hit_corrupt is False
    assert cache._corrupted == 1
    assert not files[0].exists()

    # Unsupported object rejected without pickle
    assert cache.put("bad", _CustomOpaqueObject(1)) is False
    assert cache._rejected_unsupported == 1

    # Quota enforcement & concurrent writes
    def _write_entry(i: int) -> bool:
        k = build_sample_cache_key(sample_index=i, dataset_version="v1", prefix_fingerprint="p")
        return cache.put(k, torch.full((256,), float(i), dtype=torch.float32))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_write_entry, range(30)))
    assert all(results)
    disk_bytes, _ = cache.disk_usage()
    assert disk_bytes <= 16 * 1024

    # Safe deletion removes only apdo-sample-*.apdocache files
    sentinel = disk_dir / "keep_me.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    removed = cache.clear()
    assert removed >= 1
    assert sentinel.exists()


# --- 4. Semantic correctness: deterministic prefix + stochastic post-cache stages ---


def test_cached_pipeline_preserves_exact_order_and_fresh_stochastic_augmentation() -> None:
    base = _DeterministicBaseDataset(size=48, dim=8)

    # Pure deterministic pipeline: exact sample-for-sample and batch-for-batch equivalence
    det_spec = DatasetPipelineSpec(
        name="det_only",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
        ),
    )
    orig_ds = StagedDataset(det_spec, base_dataset=base)
    cached_ds = CachedPipelineDataset(det_spec, base_dataset=base, max_cache_bytes=4 * 1024 * 1024)

    gen1 = torch.Generator().manual_seed(777)
    gen2 = torch.Generator().manual_seed(777)
    orig_loader = DataLoader(
        orig_ds, batch_size=8, sampler=RandomSampler(orig_ds, generator=gen1), drop_last=True
    )
    cached_loader = DataLoader(
        cached_ds, batch_size=8, sampler=RandomSampler(cached_ds, generator=gen2), drop_last=True
    )

    for _epoch in range(2):
        orig_batches = list(orig_loader)
        cached_batches = list(cached_loader)
        assert len(orig_batches) == len(cached_batches) == 6
        for (ox, oy), (cx, cy) in zip(orig_batches, cached_batches, strict=True):
            assert torch.equal(ox, cx)
            assert torch.equal(oy, cy)
    stats = cached_ds.cache_stats()
    assert stats.hits >= 48
    assert stats.entries == 48

    # Deterministic prefix + stochastic post-cache stage must not freeze across epochs
    stoch_spec = DatasetPipelineSpec(
        name="det_plus_stoch",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
            PipelineStage(
                name="noise",
                kind="stochastic_augment",
                fn=_stochastic_noise_stage,
                determinism="stochastic",
                cacheable=False,
                version="1",
            ),
        ),
    )
    stoch_cached = CachedPipelineDataset(
        stoch_spec, base_dataset=base, max_cache_bytes=4 * 1024 * 1024
    )
    ep1_x0, ep1_y0 = stoch_cached[0]
    ep2_x0, ep2_y0 = stoch_cached[0]
    assert ep1_y0 == ep2_y0
    assert not torch.equal(ep1_x0, ep2_x0), "Stochastic post-cache augmentation became frozen!"
    assert stoch_cached.cache_stats().hits == 1

    # Dataset version invalidation produces distinct keys
    k_v1 = build_sample_cache_key(
        sample_index=0, dataset_version="v1", prefix_fingerprint=det_spec.prefix_fingerprint()
    )
    k_v2 = build_sample_cache_key(
        sample_index=0, dataset_version="v2", prefix_fingerprint=det_spec.prefix_fingerprint()
    )
    assert k_v1 != k_v2


# --- 5. Explicit batched dataset retrieval (__getitems__) ---


def test_batched_pipeline_dataset_equivalence_and_cached_batched() -> None:
    src = _BatchedTableSource(size=64, dim=12)

    # Standard per-sample spec vs batched spec
    spec = DatasetPipelineSpec(
        name="batched_pipe",
        dataset_version="1.0",
        source_fn=src.single,
        batched_source_fn=src.batched,
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                batched_fn=_batched_scale_fn,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ref_ds = StagedDataset(spec, length=64)
    batched_ds = BatchedPipelineDataset(spec, length=64, enable_cache=False)
    cached_batched_ds = BatchedPipelineDataset(spec, length=64, enable_cache=True)

    g1, g2, g3 = (
        torch.Generator().manual_seed(55),
        torch.Generator().manual_seed(55),
        torch.Generator().manual_seed(55),
    )
    ref_loader = DataLoader(
        ref_ds, batch_size=16, sampler=RandomSampler(ref_ds, generator=g1), drop_last=False
    )
    b_loader = DataLoader(
        batched_ds, batch_size=16, sampler=RandomSampler(batched_ds, generator=g2), drop_last=False
    )
    cb_loader = DataLoader(
        cached_batched_ds,
        batch_size=16,
        sampler=RandomSampler(cached_batched_ds, generator=g3),
        drop_last=False,
    )

    ref_batches = list(ref_loader)
    b_batches = list(b_loader)
    cb_batches_ep1 = list(cb_loader)
    assert batched_ds.batched_calls == 4  # 64 / 16 = 4 batched calls, not 64 per-sample calls!
    for (rx, ry), (bx, by), (cx, cy) in zip(ref_batches, b_batches, cb_batches_ep1, strict=True):
        assert torch.allclose(rx, bx)
        assert torch.equal(ry, by)
        assert torch.allclose(rx, cx)
        assert torch.equal(ry, cy)

    # Second epoch hits cache on cached_batched_ds
    _ = list(cb_loader)
    assert cached_batched_ds.cache_stats() is not None
    assert cached_batched_ds.cache_stats().hits >= 64

    # Pre-collated batched source mode
    collated_spec = DatasetPipelineSpec(
        name="collated_pipe",
        dataset_version="1.0",
        source_fn=src.single,
        batched_source_fn=src.batched_collated,
        batched_returns_collated=True,
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                batched_fn=_batched_collated_scale_fn,
                determinism="deterministic",
                cacheable=False,
            ),
        ),
    )
    col_ds = BatchedPipelineDataset(collated_spec, length=64, enable_cache=False)
    col_loader = DataLoader(
        col_ds, batch_size=16, shuffle=False, collate_fn=unwrap_precollated_batch
    )
    ref_seq = list(DataLoader(ref_ds, batch_size=16, shuffle=False))
    col_seq = list(col_loader)
    for (rx, ry), (cx, cy) in zip(ref_seq, col_seq, strict=True):
        assert torch.allclose(rx, cx)
        assert torch.equal(ry, cy)

    # Spec without batched_source_fn or batched_fn is refused (no auto-vectorization)
    no_batch_spec = DatasetPipelineSpec(
        name="no_batch",
        source_fn=src.single,
        stages=(
            PipelineStage(
                name="s",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
            ),
        ),
    )
    with pytest.raises(ConfigurationError):
        BatchedPipelineDataset(no_batch_spec, length=64)


# --- 6. Pipeline analyzer, economics, optimizer & negative controls ---


def test_analyze_and_optimize_pipeline_caching_and_negative_controls(tmp_path: Path) -> None:
    base = _DeterministicBaseDataset(size=48, dim=16)
    expensive_spec = DatasetPipelineSpec(
        name="expensive_det",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="heavy_decode",
                kind="decode",
                fn=_expensive_det_stage,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
        ),
    )
    staged_ds = StagedDataset(expensive_spec, base_dataset=base)
    loader = DataLoader(staged_ds, batch_size=16, num_workers=0)

    # 1. Analyze identifies expensive decode & cache reuse opportunity
    analysis = analyze_pipeline(loader, device="cpu", max_batches=3, planned_epochs=30)
    assert analysis.schema_version == PIPELINE_SCHEMA_VERSION
    finding_kinds = {f.kind for f in analysis.findings}
    assert "repeated_deterministic_work" in finding_kinds
    assert "cache_reuse_opportunity" in finding_kinds

    # 2. Optimize adopts memory_cache with validated warm gain when planned_epochs is sufficient
    plan = optimize_pipeline(
        loader,
        pipeline=expensive_spec,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=16 * 1024 * 1024,
        planned_epochs=120,
        max_batches=3,
        validation_rounds=3,
    )
    assert plan.recommended_strategy == "memory_cache"
    assert plan.validated is True
    assert plan.validation.equivalence_verified is True
    assert (
        plan.validation.warm_relative_gain is not None and plan.validation.warm_relative_gain > 0.30
    )
    assert plan.economics.profitable is True
    assert plan.cached_stages == ("heavy_decode",)

    # Export JSON & offline XSS-escaped HTML
    json_path = plan.to_json(tmp_path / "plan.json")
    html_path = plan.to_html(tmp_path / "plan.html")
    loaded = load_pipeline_report_json(json_path)
    assert loaded["schema_version"] == "1.0"
    assert loaded["recommended_strategy"] == "memory_cache"
    html_text = html_path.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "http://" not in html_text and "https://" not in html_text

    # 3. Negative control: 1 planned epoch -> caching is rejected (no reuse)
    short_plan = optimize_pipeline(
        loader,
        pipeline=expensive_spec,
        device="cpu",
        allow_cache=True,
        planned_epochs=1,
        max_batches=3,
    )
    assert short_plan.recommended_strategy == "none"

    # 4. Negative control: allow_cache=False -> never caches implicitly
    opt_out_plan = optimize_pipeline(
        loader,
        pipeline=expensive_spec,
        device="cpu",
        allow_cache=False,
        planned_epochs=40,
        max_batches=3,
    )
    assert opt_out_plan.recommended_strategy == "none"

    # 5. Negative control: compute-bound economics reject caching
    cb_econ = evaluate_pipeline_economics(
        strategy="memory_cache",
        dataset_size=1000,
        planned_epochs=50,
        baseline_epoch_processing_s=5.0,
        cacheable_prefix_epoch_s=4.5,
        estimated_sample_bytes=1024,
        loader_config=LoaderConfig(num_workers=0),
        max_cache_bytes=64 * 1024 * 1024,
        data_wait_fraction=0.02,
    )
    assert cb_econ.profitable is False
    assert cb_econ.status == "compute_bound_unprofitable"

    # 6. Non-persistent multi-worker hit rate is explicitly 0%
    hr, _, note = estimate_cache_hit_rate(
        dataset_size=1000,
        sample_bytes=1024,
        max_cache_bytes=64 * 1024 * 1024,
        loader_config=LoaderConfig(num_workers=2, persistent_workers=False),
        planned_epochs=20,
    )
    assert hr == 0.0
    assert "persistent_workers=False" in note


# --- 7. Integration with ConfigCache & WorkloadFingerprint ---


def test_pipeline_signature_invalidates_config_cache_and_predictive_signature(
    tmp_path: Path,
) -> None:
    from apdo.benchmark import BatchPlan
    from apdo.config import BenchmarkSettings
    from apdo.loader import LoaderSource, LoaderTemplate
    from apdo.optimizer import _build_cache_identity
    from apdo.predictive.fingerprint import _assemble_fingerprint
    from apdo.resources import collect_environment

    base = _DeterministicBaseDataset(size=64, dim=8)
    spec = DatasetPipelineSpec(
        name="cache_inv_pipe",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="s1",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    ds_staged = StagedDataset(spec, base_dataset=base)
    ds_cached = CachedPipelineDataset(spec, base_dataset=base, max_cache_bytes=4 * 1024 * 1024)

    env = collect_environment()
    settings = BenchmarkSettings(
        device="cpu",
        requested_device="cpu",
        batch_size=16,
        dataset_size=64,
        expected_batches=4,
        warmup_runs=1,
        repetitions=2,
        rounds=2,
        max_batches=4,
        validation_rounds=8,
        min_improvement=0.05,
        max_workers=2,
        max_ram_gb=None,
        cpu_count=env.cpu_count,
        seed=42,
        initial_config=LoaderConfig(),
    )
    plan = BatchPlan(batches=4, expected_batches=4, full_epoch=True, steady_samples=48)
    src_staged = LoaderSource.from_template(
        LoaderTemplate.from_dataset(ds_staged, batch_size=16), "dataset"
    )
    src_cached = LoaderSource.from_template(
        LoaderTemplate.from_dataset(ds_cached, batch_size=16), "dataset"
    )

    id_staged = _build_cache_identity(
        source=src_staged, environment=env, settings=settings, plan=plan, resolved_max_workers=2
    )
    id_cached = _build_cache_identity(
        source=src_cached, environment=env, settings=settings, plan=plan, resolved_max_workers=2
    )
    assert id_staged != id_cached

    # Predictive workload_signature also changes with apdo_pipeline_signature
    base_vals = {
        "cpu_architecture": "x86_64",
        "cpu_count": 4,
        "effective_cpu_count": 4,
        "total_memory_bytes": 16 * 1024**3,
        "available_memory_bytes": 8 * 1024**3,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
        "device_type": "cpu",
        "os_name": "linux",
        "multiprocessing_start_method": "spawn",
        "python_version_minor": "3.14",
        "torch_version_minor": "2.14",
        "apdo_version": apdo.__version__,
        "benchmark_protocol_version": "6.0",
        "input_kind": "dataset",
        "dataset_size": 64,
        "batch_size": 16,
        "expected_batches": 4,
        "measured_batches": 4,
        "full_epoch": True,
        "coverage_ratio": 1.0,
        "sampler_type": "SequentialSampler",
        "drop_last": False,
        "has_custom_collate": False,
        "observed_batch_bytes": 1024,
        "benchmark_mode": "loader",
        "epochs": 1,
        "planned_epochs": 10,
        "planned_sessions": 1,
        "baseline_sustained_throughput": 100.0,
        "baseline_amortized_throughput": 90.0,
        "baseline_median_batch_latency_s": 0.01,
        "baseline_p95_batch_latency_s": 0.02,
        "baseline_p99_batch_latency_s": 0.02,
        "baseline_latency_cv": 0.1,
        "baseline_tail_p95_p50_ratio": 2.0,
        "worker_startup_s": 0.0,
        "worker_shutdown_s": 0.0,
        "startup_and_teardown_fraction": 0.0,
        "first_epoch_wall_s": 0.05,
        "subsequent_epoch_wall_s": None,
        "worker_pids_persisted": None,
        "persistent_workers_observed": None,
        "stages_instrumented": False,
        "storage_share": None,
        "decode_share": None,
        "transform_share": None,
        "collate_share": None,
        "cpu_preprocessing_ms_per_batch": 10.0,
        "data_wait_fraction": None,
        "transfer_fraction": None,
        "step_wall_ms": None,
        "cuda_execution_ms": None,
        "sampled_gpu_utilization_percent": None,
        "bottleneck_classification": "data_loading_bound",
        "bottleneck_confidence": "high",
        "memory_pressure_fraction": 0.4,
    }
    fp_none = _assemble_fingerprint(values=base_vals, baseline_config=LoaderConfig())
    fp_staged = _assemble_fingerprint(
        values=base_vals,
        baseline_config=LoaderConfig(),
        pipeline_signature=ds_staged.apdo_pipeline_signature,
    )
    fp_cached = _assemble_fingerprint(
        values=base_vals,
        baseline_config=LoaderConfig(),
        pipeline_signature=ds_cached.apdo_pipeline_signature,
    )
    assert fp_staged.workload_signature != fp_cached.workload_signature
    assert fp_none.workload_signature != fp_cached.workload_signature

    # RuntimeOptimizer works cleanly over a pipeline-optimized DataLoader without mid-epoch mutation
    opt_loader = DataLoader(ds_cached, batch_size=16, num_workers=0)
    with apdo.RuntimeOptimizer(
        dataloader=opt_loader, mode="observe", device="cpu", planned_epochs=2
    ) as ctrl:
        for ep in range(2):
            with ctrl.epoch(ep) as ep_loader:
                for x, _ in ep_loader:
                    with ctrl.step():
                        _ = x.sum()
        rep = ctrl.report()
    assert rep.total_samples_processed == 128

    # Legacy plain TensorDataset without pipeline signature still works cleanly
    plain = TensorDataset(torch.randn(64, 8), torch.randint(0, 2, (64,)))
    src_plain = LoaderSource.from_template(
        LoaderTemplate.from_dataset(plain, batch_size=16), "dataset"
    )
    id_plain = _build_cache_identity(
        source=src_plain, environment=env, settings=settings, plan=plan, resolved_max_workers=2
    )
    assert len(id_plain) == 64


# --- 8. Spawn multiprocessing, worker exceptions, persistent workers, early exit ---


def test_cached_and_batched_multiprocessing_spawn_and_exceptions() -> None:
    base = _DeterministicBaseDataset(size=32, dim=8)
    spec = DatasetPipelineSpec(
        name="mp_pipe",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="scale",
                kind="deterministic_preprocess",
                fn=_fast_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    cached_ds = CachedPipelineDataset(spec, base_dataset=base, max_cache_bytes=2 * 1024 * 1024)
    loader = DataLoader(cached_ds, batch_size=8, num_workers=2, persistent_workers=True)
    try:
        ep1 = list(loader)
        ep2 = list(loader)
        assert len(ep1) == 4 and len(ep2) == 4
        # Early training termination cleans up without hang
        it = iter(loader)
        _ = next(it)
        del it
    finally:
        from apdo.runtime.transitions import shutdown_loader_workers

        shutdown_loader_workers(loader)

    # Worker exception propagates cleanly
    fail_spec = DatasetPipelineSpec(
        name="mp_fail",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="boom",
                kind="deterministic_preprocess",
                fn=_failing_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    fail_ds = CachedPipelineDataset(fail_spec, base_dataset=base, max_cache_bytes=2 * 1024 * 1024)
    fail_loader = DataLoader(fail_ds, batch_size=8, num_workers=2)
    with pytest.raises(RuntimeError, match="intentional worker stage failure"):
        _ = list(fail_loader)


# --- 9. HTML XSS safety & CLI subcommands ---


def test_pipeline_html_xss_escaping_and_cli(tmp_path: Path) -> None:
    malicious_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "report_kind": "pipeline_analysis",
        "apdo_version": "1.5.0",
        "created_at": "2026-12-21T00:00:00Z",
        "dataset_size": 10,
        "batch_size": 2,
        "primary_bottleneck": "<script>alert(1)</script>",
        "data_wait_fraction": 0.5,
        "estimated_sample_bytes": 64,
        "estimated_dataset_bytes": 640,
        "analysis_cost_s": 0.1,
        "stage_costs": {},
        "findings": [
            {
                "kind": "<img src=x onerror=alert(1)>",
                "severity": "high",
                "confidence": "high",
                "summary": "<b>unsafe</b>",
            }
        ],
        "recommendations": [],
        "limitations": ["<script>bad()</script>"],
    }
    html_out = render_pipeline_html(malicious_payload)
    assert "<script>" not in html_out
    assert "<img src=x" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out

    # CLI pipeline-analyze and pipeline-report
    from apdo.cli import main as cli_main

    json_out = tmp_path / "cli_analysis.json"
    html_file = tmp_path / "cli_analysis.html"
    rc1 = cli_main(
        [
            "pipeline-analyze",
            "--dataset",
            "tests.test_pipeline:_cli_sample_dataset",
            "--device",
            "cpu",
            "--max-batches",
            "4",
            "--json",
            str(json_out),
            "--html",
            str(html_file),
        ]
    )
    assert rc1 == 0
    assert json_out.is_file()
    assert html_file.is_file()

    html_file2 = tmp_path / "cli_report.html"
    rc2 = cli_main(["pipeline-report", str(json_out), "--html", str(html_file2)])
    assert rc2 == 0
    assert html_file2.is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_pipeline_optimization_single_gpu_cuda() -> None:
    base = _DeterministicBaseDataset(size=48, dim=16)
    spec = DatasetPipelineSpec(
        name="cuda_pipe",
        dataset_version="1.0",
        stages=(
            PipelineStage(
                name="heavy",
                kind="deterministic_preprocess",
                fn=_expensive_det_stage,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    loader = DataLoader(StagedDataset(spec, base_dataset=base), batch_size=16, num_workers=0)
    plan = optimize_pipeline(
        loader,
        pipeline=spec,
        device="cuda",
        allow_cache=True,
        max_cache_bytes=16 * 1024 * 1024,
        planned_epochs=30,
        max_batches=3,
        validation_rounds=3,
    )
    assert plan.recommended_strategy == "memory_cache"
    assert plan.validated is True
    opt_loader = plan.create_dataloader()
    model = torch.nn.Linear(16, 4).cuda()
    steps = 0
    samples = 0
    for _ in range(2):
        for x, y in opt_loader:
            out = model(x.cuda())
            loss = torch.nn.functional.cross_entropy(out, y.cuda())
            loss.backward()
            steps += 1
            samples += int(x.shape[0])
    assert samples == 96
    assert steps == 6
