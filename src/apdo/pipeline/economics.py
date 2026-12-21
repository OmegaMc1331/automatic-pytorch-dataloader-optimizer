from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig

COMPUTE_BOUND_DATA_WAIT_THRESHOLD = 0.08
DEFAULT_CACHE_HIT_READ_S_PER_SAMPLE = 0.000015  # ~15 us clone+lookup baseline estimate
DEFAULT_CACHE_WRITE_OVERHEAD_S_PER_SAMPLE = 0.000025  # ~25 us clone+store overhead estimate
DEFAULT_DISK_READ_S_PER_SAMPLE = 0.00025
DEFAULT_DISK_WRITE_S_PER_SAMPLE = 0.00050


@dataclass(frozen=True, slots=True)
class PipelineEconomics:
    """Comprehensive economic model for dataset pipeline optimizations.

    Separates gross dataset processing savings from Amdahl-gated end-to-end training
    savings and deducts all analysis, validation, cache population/retrieval/eviction,
    and DataLoader re-optimization costs.
    """

    strategy: str
    dataset_size: int
    planned_epochs: int
    remaining_epochs: int
    estimated_cache_hit_rate: float
    cache_capacity_samples: int
    worker_replication_factor: int
    extra_memory_bytes: int
    disk_usage_bytes: int
    analysis_cost_s: float
    validation_cost_s: float
    cache_population_cost_s: float
    cache_miss_overhead_s: float
    cache_hit_retrieval_cost_s: float
    eviction_overhead_s: float
    invalidation_cost_s: float
    dataloader_reoptimization_cost_s: float
    baseline_epoch_processing_s: float
    optimized_warm_epoch_processing_s: float
    gross_processing_savings_s: float
    data_wait_fraction: float | None
    expected_end_to_end_savings_s: float
    total_overhead_s: float
    net_savings_s: float
    break_even_epochs: float | None
    profitable: bool
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "dataset_size": self.dataset_size,
            "planned_epochs": self.planned_epochs,
            "remaining_epochs": self.remaining_epochs,
            "estimated_cache_hit_rate": self.estimated_cache_hit_rate,
            "cache_capacity_samples": self.cache_capacity_samples,
            "worker_replication_factor": self.worker_replication_factor,
            "extra_memory_bytes": self.extra_memory_bytes,
            "disk_usage_bytes": self.disk_usage_bytes,
            "analysis_cost_s": self.analysis_cost_s,
            "validation_cost_s": self.validation_cost_s,
            "cache_population_cost_s": self.cache_population_cost_s,
            "cache_miss_overhead_s": self.cache_miss_overhead_s,
            "cache_hit_retrieval_cost_s": self.cache_hit_retrieval_cost_s,
            "eviction_overhead_s": self.eviction_overhead_s,
            "invalidation_cost_s": self.invalidation_cost_s,
            "dataloader_reoptimization_cost_s": self.dataloader_reoptimization_cost_s,
            "baseline_epoch_processing_s": self.baseline_epoch_processing_s,
            "optimized_warm_epoch_processing_s": self.optimized_warm_epoch_processing_s,
            "gross_processing_savings_s": self.gross_processing_savings_s,
            "data_wait_fraction": self.data_wait_fraction,
            "expected_end_to_end_savings_s": self.expected_end_to_end_savings_s,
            "total_overhead_s": self.total_overhead_s,
            "net_savings_s": self.net_savings_s,
            "break_even_epochs": self.break_even_epochs,
            "profitable": self.profitable,
            "status": self.status,
            "reason": self.reason,
        }


def estimate_cache_hit_rate(
    *,
    dataset_size: int,
    sample_bytes: int,
    max_cache_bytes: int,
    loader_config: LoaderConfig,
    use_disk_cache: bool = False,
    max_disk_bytes: int = 0,
    planned_epochs: int = 1,
) -> tuple[float, int, str]:
    """Estimate steady-state warm-epoch cache hit rate accounting for worker lifecycle."""
    if dataset_size <= 0 or planned_epochs <= 1:
        return 0.0, 0, "Single-epoch horizon provides no cross-epoch sample reuse."

    safe_sample_bytes = max(1, sample_bytes)
    if use_disk_cache:
        disk_cap = max(0, max_disk_bytes // safe_sample_bytes)
        hit_rate = min(1.0, disk_cap / dataset_size)
        if hit_rate <= 0.0:
            return 0.0, 0, "Estimated sample payload exceeds max_disk_bytes."
        return (
            hit_rate,
            disk_cap,
            f"Disk cache fits approximately {min(disk_cap, dataset_size)}/{dataset_size} samples.",
        )

    # In-memory cache with multi-worker non-persistent DataLoader resets every epoch!
    if loader_config.num_workers > 0 and not loader_config.persistent_workers:
        return (
            0.0,
            0,
            "In-memory per-worker cache resets every epoch when num_workers > 0 and "
            "persistent_workers=False; enable persistent_workers=True, use num_workers=0, "
            "or opt into disk caching for cross-epoch reuse.",
        )

    mem_cap = max(0, max_cache_bytes // safe_sample_bytes)
    if mem_cap == 0:
        return 0.0, 0, "Estimated sample payload exceeds max_cache_bytes."

    # With persistent_workers > 1, each worker sees ~1/num_workers of the dataset per epoch,
    # unless shuffled across workers across epochs (converges to full capacity over epochs).
    hit_rate = min(1.0, mem_cap / dataset_size)
    return (
        hit_rate,
        mem_cap,
        f"In-memory cache fits approximately {min(mem_cap, dataset_size)}/{dataset_size} samples "
        f"per process (replication factor {max(1, loader_config.num_workers)}).",
    )


def evaluate_pipeline_economics(
    *,
    strategy: str,
    dataset_size: int,
    planned_epochs: int,
    remaining_epochs: int | None = None,
    baseline_epoch_processing_s: float,
    cacheable_prefix_epoch_s: float,
    estimated_sample_bytes: int,
    loader_config: LoaderConfig,
    max_cache_bytes: int,
    max_disk_bytes: int = 0,
    use_disk_cache: bool = False,
    batched_speedup_fraction: float = 0.0,
    analysis_cost_s: float = 0.0,
    validation_cost_s: float = 0.0,
    dataloader_reoptimization_cost_s: float = 0.0,
    data_wait_fraction: float | None = None,
    min_net_savings_s: float = 0.0,
    invalidation_cost_s: float = 0.0,
) -> PipelineEconomics:
    """Evaluate net profitability of a candidate dataset pipeline optimization."""
    rem_epochs = max(1, remaining_epochs if remaining_epochs is not None else planned_epochs)
    worker_rep = max(1, loader_config.num_workers)
    effective_sample_bytes = max(64, int(estimated_sample_bytes))

    if strategy == "none":
        total_none_overhead = analysis_cost_s + validation_cost_s + dataloader_reoptimization_cost_s
        return PipelineEconomics(
            strategy="none",
            dataset_size=dataset_size,
            planned_epochs=planned_epochs,
            remaining_epochs=rem_epochs,
            estimated_cache_hit_rate=0.0,
            cache_capacity_samples=0,
            worker_replication_factor=worker_rep,
            extra_memory_bytes=0,
            disk_usage_bytes=0,
            analysis_cost_s=analysis_cost_s,
            validation_cost_s=validation_cost_s,
            cache_population_cost_s=0.0,
            cache_miss_overhead_s=0.0,
            cache_hit_retrieval_cost_s=0.0,
            eviction_overhead_s=0.0,
            invalidation_cost_s=0.0,
            dataloader_reoptimization_cost_s=dataloader_reoptimization_cost_s,
            baseline_epoch_processing_s=baseline_epoch_processing_s,
            optimized_warm_epoch_processing_s=baseline_epoch_processing_s,
            gross_processing_savings_s=0.0,
            data_wait_fraction=data_wait_fraction,
            expected_end_to_end_savings_s=0.0,
            total_overhead_s=total_none_overhead,
            net_savings_s=-total_none_overhead,
            break_even_epochs=None,
            profitable=False,
            status="no_optimization",
            reason="Original dataset pipeline retained.",
        )

    uses_cache = strategy in {"memory_cache", "disk_cache", "cached_batched"}
    uses_batch = strategy in {"batched_retrieval", "cached_batched"}
    is_disk = strategy == "disk_cache" or (uses_cache and use_disk_cache)

    hit_rate = 0.0
    cap_samples = 0
    hit_reason = ""
    extra_mem = 0
    disk_bytes = 0
    pop_cost_s = 0.0
    miss_overhead_s = 0.0
    hit_read_cost_s = 0.0
    eviction_overhead_s = 0.0

    if uses_cache:
        hit_rate, cap_samples, hit_reason = estimate_cache_hit_rate(
            dataset_size=dataset_size,
            sample_bytes=effective_sample_bytes,
            max_cache_bytes=max_cache_bytes,
            loader_config=loader_config,
            use_disk_cache=is_disk,
            max_disk_bytes=max_disk_bytes,
            planned_epochs=rem_epochs,
        )
        stored_samples = min(dataset_size, cap_samples)
        if is_disk:
            disk_bytes = min(max_disk_bytes, stored_samples * effective_sample_bytes)
            extra_mem = min(max_cache_bytes, stored_samples * effective_sample_bytes) * worker_rep
            pop_cost_s = stored_samples * DEFAULT_DISK_WRITE_S_PER_SAMPLE
            hit_read_per_epoch = dataset_size * hit_rate * DEFAULT_DISK_READ_S_PER_SAMPLE
        else:
            extra_mem = min(max_cache_bytes, stored_samples * effective_sample_bytes) * worker_rep
            pop_cost_s = stored_samples * DEFAULT_CACHE_WRITE_OVERHEAD_S_PER_SAMPLE
            hit_read_per_epoch = dataset_size * hit_rate * DEFAULT_CACHE_HIT_READ_S_PER_SAMPLE

        warm_epochs = max(0, rem_epochs - 1)
        hit_read_cost_s = hit_read_per_epoch * warm_epochs
        miss_samples_per_warm_epoch = dataset_size * max(0.0, 1.0 - hit_rate)
        miss_overhead_s = (
            miss_samples_per_warm_epoch * DEFAULT_CACHE_WRITE_OVERHEAD_S_PER_SAMPLE * warm_epochs
        )
        if hit_rate < 1.0 and cap_samples > 0:
            eviction_overhead_s = miss_samples_per_warm_epoch * 0.000005 * warm_epochs

    # Compute per-epoch savings
    warm_epochs = max(0, rem_epochs - 1) if uses_cache else rem_epochs
    cache_saved_per_warm_epoch = (
        max(0.0, cacheable_prefix_epoch_s * hit_rate - (hit_read_cost_s / max(1, warm_epochs)))
        if uses_cache and warm_epochs > 0
        else 0.0
    )

    remaining_after_cache = max(0.0, baseline_epoch_processing_s - cache_saved_per_warm_epoch)
    batch_saved_per_epoch = (
        max(0.0, remaining_after_cache * min(0.85, max(0.0, batched_speedup_fraction)))
        if uses_batch
        else 0.0
    )

    if uses_cache:
        # Cold epoch gets only batched savings (if any); warm epochs get cache + batched savings
        gross_processing_savings_s = batch_saved_per_epoch + warm_epochs * (
            cache_saved_per_warm_epoch + batch_saved_per_epoch
        )
        warm_epoch_proc_s = max(
            0.0,
            baseline_epoch_processing_s - cache_saved_per_warm_epoch - batch_saved_per_epoch,
        )
        per_warm_epoch_gain_s = cache_saved_per_warm_epoch + batch_saved_per_epoch
    else:
        gross_processing_savings_s = rem_epochs * batch_saved_per_epoch
        warm_epoch_proc_s = max(0.0, baseline_epoch_processing_s - batch_saved_per_epoch)
        per_warm_epoch_gain_s = batch_saved_per_epoch

    # Amdahl's-law gating when training data_wait_fraction is observed
    if data_wait_fraction is not None and math.isfinite(data_wait_fraction):
        clamped_dwf = min(1.0, max(0.0, float(data_wait_fraction)))
        if clamped_dwf < COMPUTE_BOUND_DATA_WAIT_THRESHOLD:
            # Compute-bound training hides data loading behind GPU execution
            expected_e2e_savings_s = gross_processing_savings_s * clamped_dwf
            per_warm_e2e_gain_s = per_warm_epoch_gain_s * clamped_dwf
        else:
            expected_e2e_savings_s = gross_processing_savings_s * clamped_dwf
            per_warm_e2e_gain_s = per_warm_epoch_gain_s * clamped_dwf
    else:
        # Loader-only mode: end-to-end training wait fraction is unobserved
        expected_e2e_savings_s = gross_processing_savings_s
        per_warm_e2e_gain_s = per_warm_epoch_gain_s

    total_overhead_s = (
        analysis_cost_s
        + validation_cost_s
        + pop_cost_s
        + miss_overhead_s
        + eviction_overhead_s
        + invalidation_cost_s
        + dataloader_reoptimization_cost_s
    )
    net_savings_s = expected_e2e_savings_s - total_overhead_s

    fixed_upfront_cost = (
        analysis_cost_s
        + validation_cost_s
        + pop_cost_s
        + invalidation_cost_s
        + dataloader_reoptimization_cost_s
    )
    if per_warm_e2e_gain_s > 1e-9:
        break_even = (1.0 if uses_cache else 0.0) + (fixed_upfront_cost / per_warm_e2e_gain_s)
    else:
        break_even = None

    if data_wait_fraction is not None and data_wait_fraction < COMPUTE_BOUND_DATA_WAIT_THRESHOLD:
        profitable = False
        status = "compute_bound_unprofitable"
        reason = (
            f"Workload is compute-bound (data_wait_fraction={data_wait_fraction * 100:.1f}%); "
            "dataset pipeline optimization is unlikely to improve end-to-end training time."
        )
    elif uses_cache and not uses_batch and hit_rate <= 0.0:
        profitable = False
        status = "no_cache_reuse"
        reason = hit_reason or "Estimated cache hit rate is 0%; caching provides no benefit."
    elif net_savings_s > min_net_savings_s:
        profitable = True
        status = "profitable"
        be_text = f"{break_even:.1f} epochs" if break_even is not None else "n/a"
        reason = (
            f"Estimated net savings of {net_savings_s:.2f}s over {rem_epochs} epoch(s) "
            f"(break-even ~{be_text})."
        )
    else:
        profitable = False
        status = "not_profitable"
        be_text = f"{break_even:.1f} epochs" if break_even is not None else "unreachable"
        reason = (
            f"Estimated net savings ({net_savings_s:.2f}s) do not justify optimization and "
            f"cache overhead ({total_overhead_s:.2f}s) over {rem_epochs} epoch(s) "
            f"(break-even: {be_text})."
        )

    return PipelineEconomics(
        strategy=strategy,
        dataset_size=dataset_size,
        planned_epochs=planned_epochs,
        remaining_epochs=rem_epochs,
        estimated_cache_hit_rate=hit_rate,
        cache_capacity_samples=cap_samples,
        worker_replication_factor=worker_rep,
        extra_memory_bytes=extra_mem,
        disk_usage_bytes=disk_bytes,
        analysis_cost_s=analysis_cost_s,
        validation_cost_s=validation_cost_s,
        cache_population_cost_s=pop_cost_s,
        cache_miss_overhead_s=miss_overhead_s,
        cache_hit_retrieval_cost_s=hit_read_cost_s,
        eviction_overhead_s=eviction_overhead_s,
        invalidation_cost_s=invalidation_cost_s,
        dataloader_reoptimization_cost_s=dataloader_reoptimization_cost_s,
        baseline_epoch_processing_s=baseline_epoch_processing_s,
        optimized_warm_epoch_processing_s=warm_epoch_proc_s,
        gross_processing_savings_s=gross_processing_savings_s,
        data_wait_fraction=data_wait_fraction,
        expected_end_to_end_savings_s=expected_e2e_savings_s,
        total_overhead_s=total_overhead_s,
        net_savings_s=net_savings_s,
        break_even_epochs=break_even,
        profitable=profitable,
        status=status,
        reason=reason,
    )
