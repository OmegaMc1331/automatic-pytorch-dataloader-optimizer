from __future__ import annotations

import ctypes
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from apdo._version import __version__
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.loader import LoaderTemplate, initial_loader_config, map_dataset_length
from apdo.metrics import median
from apdo.optimizer import optimize as optimize_dataloader
from apdo.pipeline.analyzer import PipelineAnalysis, analyze_pipeline
from apdo.pipeline.batched import BatchedPipelineDataset, unwrap_precollated_batch
from apdo.pipeline.cache import CachedPipelineDataset, CacheStats
from apdo.pipeline.economics import PipelineEconomics, evaluate_pipeline_economics
from apdo.pipeline.report import render_pipeline_html, summarize_pipeline_report_dict
from apdo.pipeline.spec import PIPELINE_SCHEMA_VERSION, DatasetPipelineSpec, StagedDataset
from apdo.report import OptimizationResult
from apdo.runtime.transitions import shutdown_loader_workers
from apdo.training import TrainingStepFactory

_clock = time.perf_counter

PIPELINE_STRATEGIES = (
    "none",
    "memory_cache",
    "disk_cache",
    "batched_retrieval",
    "cached_batched",
)


@dataclass(frozen=True, slots=True)
class RejectedOptimization:
    strategy: str
    reason: str
    evidence: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class PipelineValidationSummary:
    status: str
    pairs_completed: int
    baseline_median_epoch_s: float | None
    candidate_cold_epoch_s: float | None
    candidate_warm_median_epoch_s: float | None
    warm_relative_gain: float | None
    equivalence_verified: bool
    equivalence_note: str
    validation_cost_s: float
    cache_stats: CacheStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "pairs_completed": self.pairs_completed,
            "baseline_median_epoch_s": self.baseline_median_epoch_s,
            "candidate_cold_epoch_s": self.candidate_cold_epoch_s,
            "candidate_warm_median_epoch_s": self.candidate_warm_median_epoch_s,
            "warm_relative_gain": self.warm_relative_gain,
            "equivalence_verified": self.equivalence_verified,
            "equivalence_note": self.equivalence_note,
            "validation_cost_s": self.validation_cost_s,
            "cache_stats": self.cache_stats.to_dict() if self.cache_stats is not None else None,
        }


def _batch_fingerprint(value: Any) -> str:
    hasher = hashlib.sha256()

    def _feed(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu().contiguous()
            hasher.update(f"T:{t.dtype}:{tuple(t.shape)}:".encode())
            if t.numel() > 0:
                raw = ctypes.string_at(t.data_ptr(), t.numel() * t.element_size())
                hasher.update(raw)
        elif isinstance(obj, (tuple, list)):
            hasher.update(b"SEQ[")
            for item in obj:
                _feed(item)
            hasher.update(b"]")
        elif isinstance(obj, Mapping):
            hasher.update(b"MAP{")
            for k in sorted(obj.keys(), key=str):
                hasher.update(str(k).encode("utf-8"))
                _feed(obj[k])
            hasher.update(b"}")
        else:
            hasher.update(repr(obj).encode("utf-8"))

    _feed(value)
    return hasher.hexdigest()


def _measure_loader_epochs(
    loader: DataLoader,
    *,
    num_epochs: int,
    max_batches: int | None,
    capture_fingerprints: bool = False,
) -> tuple[list[float], list[str], int]:
    epoch_times: list[float] = []
    fingerprints: list[str] = []
    total_batches = 0
    for ep in range(num_epochs):
        t0 = _clock()
        batches_seen = 0
        for batch in loader:
            if capture_fingerprints and ep == 0 and batches_seen < 4:
                fingerprints.append(_batch_fingerprint(batch))
            batches_seen += 1
            if max_batches is not None and batches_seen >= max_batches:
                break
        epoch_times.append(max(0.0, _clock() - t0))
        total_batches += batches_seen
    return epoch_times, fingerprints, total_batches


class PipelineOptimizationPlan:
    """Explicit, inspectable plan returned by ``apdo.optimize_pipeline()``.

    Does not silently replace or mutate the caller's original DataLoader. Call
    ``plan.create_dataloader()`` to construct an optimized standard PyTorch
    ``DataLoader`` reflecting the validated plan.
    """

    def __init__(
        self,
        *,
        recommended_strategy: str,
        applied_optimizations: tuple[str, ...],
        cached_stages: tuple[str, ...],
        rejected_optimizations: tuple[RejectedOptimization, ...],
        validated: bool,
        validation: PipelineValidationSummary,
        economics: PipelineEconomics,
        analysis: PipelineAnalysis,
        semantic_limitations: tuple[str, ...],
        total_optimization_cost_s: float,
        template: LoaderTemplate,
        loader_config: LoaderConfig,
        pipeline_spec: DatasetPipelineSpec | None,
        max_cache_bytes: int,
        eviction_policy: str,
        admission_policy: str,
        disk_cache_dir: Path | None,
        max_disk_bytes: int,
        dataloader_optimization: OptimizationResult | None = None,
    ) -> None:
        self.schema_version = PIPELINE_SCHEMA_VERSION
        self.apdo_version = __version__
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.recommended_strategy = recommended_strategy
        self.applied_optimizations = applied_optimizations
        self.cached_stages = cached_stages
        self.rejected_optimizations = rejected_optimizations
        self.validated = validated
        self.validation = validation
        self.economics = economics
        self.analysis = analysis
        self.semantic_limitations = semantic_limitations
        self.total_optimization_cost_s = total_optimization_cost_s
        self._template = template
        self._loader_config = loader_config
        self._pipeline_spec = pipeline_spec
        self._max_cache_bytes = max_cache_bytes
        self._eviction_policy = eviction_policy
        self._admission_policy = admission_policy
        self._disk_cache_dir = disk_cache_dir
        self._max_disk_bytes = max_disk_bytes
        self.dataloader_optimization = dataloader_optimization
        self._created_datasets: list[Any] = []

    @property
    def loader_config(self) -> LoaderConfig:
        if self.dataloader_optimization is not None:
            return self.dataloader_optimization.best_config
        return self._loader_config

    def build_dataset(self) -> Dataset:
        """Construct the dataset corresponding to the recommended strategy."""
        strategy = self.recommended_strategy
        base_ds = self._template.dataset
        spec = self._pipeline_spec
        worker_rep = max(1, self.loader_config.num_workers)

        if strategy == "none" or spec is None:
            return base_ds

        raw_base = base_ds.base_dataset if isinstance(base_ds, StagedDataset) else base_ds
        length = map_dataset_length(base_ds)
        use_base = None if (raw_base is None or spec.source_fn is not None) else raw_base

        if strategy in {"memory_cache", "disk_cache"}:
            ds: Dataset = CachedPipelineDataset(
                spec,
                base_dataset=use_base,
                length=length,
                max_cache_bytes=self._max_cache_bytes,
                eviction_policy=self._eviction_policy,
                admission_policy=self._admission_policy,
                worker_replication_factor=worker_rep,
                disk_cache_dir=self._disk_cache_dir if strategy == "disk_cache" else None,
                max_disk_bytes=self._max_disk_bytes,
            )
        elif strategy in {"batched_retrieval", "cached_batched"}:
            ds = BatchedPipelineDataset(
                spec,
                base_dataset=use_base,
                length=length,
                enable_cache=(strategy == "cached_batched"),
                max_cache_bytes=self._max_cache_bytes,
                eviction_policy=self._eviction_policy,
                worker_replication_factor=worker_rep,
                disk_cache_dir=(
                    self._disk_cache_dir
                    if (strategy == "cached_batched" and self._disk_cache_dir is not None)
                    else None
                ),
                max_disk_bytes=self._max_disk_bytes,
            )
        else:
            ds = base_ds
        self._created_datasets.append(ds)
        return ds

    def create_dataloader(
        self,
        *,
        config: LoaderConfig | None = None,
        isolate: bool = False,
    ) -> DataLoader:
        """Build a standard PyTorch DataLoader using the planned pipeline optimization."""
        cfg = config if config is not None else self.loader_config
        dataset = self.build_dataset()
        collate = self._template.collate_fn
        if (
            self.recommended_strategy in {"batched_retrieval", "cached_batched"}
            and self._pipeline_spec is not None
            and self._pipeline_spec.batched_returns_collated
        ):
            collate = unwrap_precollated_batch

        tpl = LoaderTemplate(
            dataset=dataset,
            batch_size=self._template.batch_size,
            sampler=self._template.sampler,
            batch_sampler=self._template.batch_sampler,
            collate_fn=collate,
            drop_last=self._template.drop_last,
            timeout=self._template.timeout,
            worker_init_fn=self._template.worker_init_fn,
            generator=self._template.generator,
            multiprocessing_context=self._template.multiprocessing_context,
            in_order=self._template.in_order,
            pin_memory_device=self._template.pin_memory_device,
            sample_count_fn=self._template.sample_count_fn,
        )
        return tpl.build(cfg, isolate=isolate)

    def invalidate_cache(self, *, clear_disk: bool = True) -> int:
        total = 0
        for ds in self._created_datasets:
            fn = getattr(ds, "invalidate_cache", None)
            if callable(fn):
                total += int(fn(clear_disk=clear_disk))
        return total

    def disable_cache(self) -> None:
        for ds in self._created_datasets:
            fn = getattr(ds, "disable_cache", None)
            if callable(fn):
                fn()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_kind": "pipeline_optimization_plan",
            "apdo_version": self.apdo_version,
            "created_at": self.created_at,
            "recommended_strategy": self.recommended_strategy,
            "applied_optimizations": list(self.applied_optimizations),
            "cached_stages": list(self.cached_stages),
            "rejected_optimizations": [r.to_dict() for r in self.rejected_optimizations],
            "validated": self.validated,
            "validation": self.validation.to_dict(),
            "validation_cache_stats": (
                self.validation.cache_stats.to_dict()
                if self.validation.cache_stats is not None
                else None
            ),
            "economics": self.economics.to_dict(),
            "loader_config": self.loader_config.to_dict(),
            "dataloader_reoptimized": self.dataloader_optimization is not None,
            "total_optimization_cost_s": self.total_optimization_cost_s,
            "semantic_limitations": list(self.semantic_limitations),
            "analysis": self.analysis.to_dict(),
        }

    def summary(self) -> str:
        return summarize_pipeline_report_dict(self.to_dict())

    def to_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return target

    def to_html(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_pipeline_html(self.to_dict()), encoding="utf-8")
        return target


def _build_candidate_loader(
    *,
    strategy: str,
    template: LoaderTemplate,
    loader_config: LoaderConfig,
    spec: DatasetPipelineSpec,
    max_cache_bytes: int,
    eviction_policy: str,
    admission_policy: str,
    disk_cache_dir: Path | None,
    max_disk_bytes: int,
) -> tuple[DataLoader, Dataset]:
    base_ds = template.dataset
    raw_base = base_ds.base_dataset if isinstance(base_ds, StagedDataset) else base_ds
    length = map_dataset_length(base_ds)
    use_base = None if (raw_base is None or spec.source_fn is not None) else raw_base
    worker_rep = max(1, loader_config.num_workers)
    collate = template.collate_fn

    if strategy in {"memory_cache", "disk_cache"}:
        ds: Dataset = CachedPipelineDataset(
            spec,
            base_dataset=use_base,
            length=length,
            max_cache_bytes=max_cache_bytes,
            eviction_policy=eviction_policy,
            admission_policy=admission_policy,
            worker_replication_factor=worker_rep,
            disk_cache_dir=disk_cache_dir if strategy == "disk_cache" else None,
            max_disk_bytes=max_disk_bytes,
        )
    elif strategy in {"batched_retrieval", "cached_batched"}:
        ds = BatchedPipelineDataset(
            spec,
            base_dataset=use_base,
            length=length,
            enable_cache=(strategy == "cached_batched"),
            max_cache_bytes=max_cache_bytes,
            eviction_policy=eviction_policy,
            worker_replication_factor=worker_rep,
            disk_cache_dir=(
                disk_cache_dir if (strategy == "cached_batched" and disk_cache_dir) else None
            ),
            max_disk_bytes=max_disk_bytes,
        )
        if spec.batched_returns_collated:
            collate = unwrap_precollated_batch
    else:
        ds = base_ds

    tpl = LoaderTemplate(
        dataset=ds,
        batch_size=template.batch_size,
        sampler=template.sampler,
        batch_sampler=template.batch_sampler,
        collate_fn=collate,
        drop_last=template.drop_last,
        timeout=template.timeout,
        worker_init_fn=template.worker_init_fn,
        generator=template.generator,
        multiprocessing_context=template.multiprocessing_context,
        in_order=template.in_order,
        pin_memory_device=template.pin_memory_device,
        sample_count_fn=template.sample_count_fn,
    )
    return tpl.build(loader_config, isolate=True), ds


def _validate_candidate_strategy(
    *,
    strategy: str,
    template: LoaderTemplate,
    loader_config: LoaderConfig,
    spec: DatasetPipelineSpec,
    max_cache_bytes: int,
    eviction_policy: str,
    admission_policy: str,
    disk_cache_dir: Path | None,
    max_disk_bytes: int,
    max_batches: int | None,
    validation_rounds: int,
    min_improvement: float,
) -> PipelineValidationSummary:
    t0 = _clock()
    base_times: list[float] = []
    cand_warm_times: list[float] = []
    cand_cold_s: float | None = None
    equiv_ok = True
    equiv_note = "Deterministic batch fingerprints matched baseline."
    stats: CacheStats | None = None
    uses_cache = strategy in {"memory_cache", "disk_cache", "cached_batched"}

    base_loader = template.build(loader_config, isolate=True)
    cand_loader, cand_ds = _build_candidate_loader(
        strategy=strategy,
        template=template,
        loader_config=loader_config,
        spec=spec,
        max_cache_bytes=max_cache_bytes,
        eviction_policy=eviction_policy,
        admission_policy=admission_policy,
        disk_cache_dir=disk_cache_dir,
        max_disk_bytes=max_disk_bytes,
    )

    try:
        # Check equivalence on first epoch when pipeline has no stochastic stages
        check_equiv = not spec.has_stochastic_stages()
        b_ep0, b_fps, _ = _measure_loader_epochs(
            base_loader, num_epochs=1, max_batches=max_batches, capture_fingerprints=check_equiv
        )
        c_ep0, c_fps, _ = _measure_loader_epochs(
            cand_loader, num_epochs=1, max_batches=max_batches, capture_fingerprints=check_equiv
        )
        cand_cold_s = c_ep0[0] if c_ep0 else None
        if check_equiv:
            if b_fps != c_fps:
                equiv_ok = False
                equiv_note = (
                    "Candidate batch outputs differed from baseline on deterministic equivalence "
                    "verification; rejecting automatic optimization."
                )
        else:
            equiv_note = (
                "Pipeline declares stochastic post-cache stages; bitwise batch equality across "
                "independent runs is not expected (deterministic prefix remains exact)."
            )

        if not uses_cache:
            base_times.extend(b_ep0)
            cand_warm_times.extend(c_ep0)

        # Run alternating paired measurements (warm epochs for cache strategies)
        pairs = max(2, validation_rounds)
        for pair_idx in range(pairs):
            if pair_idx % 2 == 0:
                bt, _, _ = _measure_loader_epochs(
                    base_loader, num_epochs=1, max_batches=max_batches
                )
                ct, _, _ = _measure_loader_epochs(
                    cand_loader, num_epochs=1, max_batches=max_batches
                )
            else:
                ct, _, _ = _measure_loader_epochs(
                    cand_loader, num_epochs=1, max_batches=max_batches
                )
                bt, _, _ = _measure_loader_epochs(
                    base_loader, num_epochs=1, max_batches=max_batches
                )
            base_times.extend(bt)
            cand_warm_times.extend(ct)

        stats_fn = getattr(cand_ds, "cache_stats", None)
        if callable(stats_fn):
            stats = stats_fn()
    finally:
        shutdown_loader_workers(base_loader)
        shutdown_loader_workers(cand_loader)

    val_cost_s = max(0.0, _clock() - t0)
    if not equiv_ok:
        return PipelineValidationSummary(
            status="rejected_equivalence_mismatch",
            pairs_completed=len(cand_warm_times),
            baseline_median_epoch_s=median(base_times) if base_times else None,
            candidate_cold_epoch_s=cand_cold_s,
            candidate_warm_median_epoch_s=median(cand_warm_times) if cand_warm_times else None,
            warm_relative_gain=None,
            equivalence_verified=False,
            equivalence_note=equiv_note,
            validation_cost_s=val_cost_s,
            cache_stats=stats,
        )

    b_med = median(base_times)
    c_med = median(cand_warm_times)
    rel_gain = (
        ((b_med - c_med) / b_med)
        if (b_med is not None and b_med > 1e-9 and c_med is not None)
        else 0.0
    )
    wins = sum(1 for b, c in zip(base_times, cand_warm_times, strict=False) if c < b)
    n_pairs = min(len(base_times), len(cand_warm_times))

    confirmed = (
        n_pairs >= 2
        and rel_gain >= min_improvement
        and wins >= max(2, int(math.ceil(0.75 * n_pairs)))
    )
    status = "confirmed" if confirmed else "rejected_no_confirmed_gain"
    return PipelineValidationSummary(
        status=status,
        pairs_completed=n_pairs,
        baseline_median_epoch_s=b_med,
        candidate_cold_epoch_s=cand_cold_s,
        candidate_warm_median_epoch_s=c_med,
        warm_relative_gain=rel_gain,
        equivalence_verified=equiv_ok,
        equivalence_note=equiv_note,
        validation_cost_s=val_cost_s,
        cache_stats=stats,
    )


def optimize_pipeline(
    dataloader: DataLoader | None = None,
    *,
    dataset: Dataset | None = None,
    batch_size: int | None = None,
    pipeline: DatasetPipelineSpec | None = None,
    device: str | torch.device = "auto",
    mode: str = "loader",
    training_step_factory: TrainingStepFactory | None = None,
    allow_cache: bool = False,
    allow_disk_cache: bool = False,
    allow_batched_retrieval: bool = True,
    max_cache_bytes: int = 256 * 1024 * 1024,
    eviction_policy: str = "lru",
    admission_policy: str = "always",
    disk_cache_dir: str | Path | None = None,
    max_disk_bytes: int = 512 * 1024 * 1024,
    planned_epochs: int = 10,
    max_batches: int | None = 64,
    validate: bool = True,
    validation_rounds: int = 4,
    min_improvement: float = 0.05,
    min_net_savings_s: float = 0.0,
    reoptimize_dataloader: bool = False,
    dataloader_search_strategy: str = "efficient",
    max_workers: int | None = None,
    sample_count_fn: Callable[[Any], int] | None = None,
    seed: int = 42,
) -> PipelineOptimizationPlan:
    """Analyze, economically evaluate, and validate dataset pipeline optimizations.

    Explicitly opt-in:
    - ``allow_cache=False`` by default (never caches arbitrary datasets implicitly).
    - ``allow_disk_cache=False`` by default (requires explicit ``disk_cache_dir`` too).
    - Never silently mutates the caller's DataLoader; call ``plan.create_dataloader()``
      to materialize the optimized pipeline.
    """
    t_start = _clock()
    if dataloader is None and dataset is None:
        raise ConfigurationError("provide either dataloader or dataset to optimize_pipeline()")
    if dataloader is not None and dataset is not None:
        raise ConfigurationError("provide only one of dataloader or dataset, not both")
    if not isinstance(allow_cache, bool):
        raise ConfigurationError("allow_cache must be a boolean")
    if not isinstance(allow_disk_cache, bool):
        raise ConfigurationError("allow_disk_cache must be a boolean")
    if not isinstance(allow_batched_retrieval, bool):
        raise ConfigurationError("allow_batched_retrieval must be a boolean")
    if allow_disk_cache and disk_cache_dir is None:
        raise ConfigurationError("allow_disk_cache=True requires an explicit disk_cache_dir")
    if (
        isinstance(planned_epochs, bool)
        or not isinstance(planned_epochs, int)
        or planned_epochs < 1
    ):
        raise ConfigurationError("planned_epochs must be a positive integer")
    if (
        isinstance(validation_rounds, bool)
        or not isinstance(validation_rounds, int)
        or validation_rounds < 2
    ):
        raise ConfigurationError("validation_rounds must be an integer >= 2")

    resolved_disk_dir = Path(disk_cache_dir).expanduser().resolve() if disk_cache_dir else None

    if dataloader is not None:
        template = LoaderTemplate.from_dataloader(dataloader, sample_count_fn=sample_count_fn)
        loader_config = initial_loader_config(dataloader)
        active_dataset = dataloader.dataset
    else:
        assert dataset is not None
        bs = 32 if batch_size is None else batch_size
        template = LoaderTemplate.from_dataset(
            dataset, batch_size=bs, sample_count_fn=sample_count_fn
        )
        loader_config = LoaderConfig()
        active_dataset = dataset

    effective_spec = pipeline
    if effective_spec is None and isinstance(active_dataset, StagedDataset):
        effective_spec = active_dataset.spec

    analysis = analyze_pipeline(
        dataloader=dataloader,
        dataset=dataset,
        batch_size=batch_size,
        pipeline=effective_spec,
        device=device,
        mode=mode,
        training_step_factory=training_step_factory,
        max_batches=max_batches,
        planned_epochs=planned_epochs,
        max_cache_bytes=max_cache_bytes,
        sample_count_fn=sample_count_fn,
        seed=seed,
    )

    rejected: list[RejectedOptimization] = []
    limitations: list[str] = list(analysis.limitations)

    if effective_spec is None:
        rejected.append(
            RejectedOptimization(
                strategy="all",
                reason=(
                    "No DatasetPipelineSpec provided; APDO cannot safely optimize opaque datasets."
                ),
                evidence={},
            )
        )
        econ_none = evaluate_pipeline_economics(
            strategy="none",
            dataset_size=analysis.dataset_size,
            planned_epochs=planned_epochs,
            baseline_epoch_processing_s=analysis.baseline_epoch_processing_s,
            cacheable_prefix_epoch_s=0.0,
            estimated_sample_bytes=analysis.estimated_sample_bytes or 1024,
            loader_config=loader_config,
            max_cache_bytes=max_cache_bytes,
            analysis_cost_s=analysis.analysis_cost_s,
            data_wait_fraction=analysis.data_wait_fraction,
        )
        return PipelineOptimizationPlan(
            recommended_strategy="none",
            applied_optimizations=(),
            cached_stages=(),
            rejected_optimizations=tuple(rejected),
            validated=False,
            validation=PipelineValidationSummary(
                status="not_applicable",
                pairs_completed=0,
                baseline_median_epoch_s=None,
                candidate_cold_epoch_s=None,
                candidate_warm_median_epoch_s=None,
                warm_relative_gain=None,
                equivalence_verified=True,
                equivalence_note="Original pipeline retained.",
                validation_cost_s=0.0,
            ),
            economics=econ_none,
            analysis=analysis,
            semantic_limitations=tuple(limitations),
            total_optimization_cost_s=max(0.0, _clock() - t_start),
            template=template,
            loader_config=loader_config,
            pipeline_spec=None,
            max_cache_bytes=max_cache_bytes,
            eviction_policy=eviction_policy,
            admission_policy=admission_policy,
            disk_cache_dir=resolved_disk_dir,
            max_disk_bytes=max_disk_bytes,
        )

    cache_ok, cache_reason = effective_spec.supports_caching()
    batch_ok, batch_reason = effective_spec.supports_batched_retrieval()

    if effective_spec.has_stochastic_stages():
        limitations.append(
            "Pipeline includes stochastic post-cache stage(s): cached deterministic prefix outputs "
            "are exact, while stochastic augmentations continue executing freshly every epoch."
        )
    if effective_spec.has_unknown_stages():
        limitations.append(
            "Pipeline includes stage(s) with determinism='unknown': those stages and all "
            "downstream stages are excluded from caching."
        )
    if allow_disk_cache and resolved_disk_dir is not None:
        limitations.append(
            f"Opt-in persistent disk cache stores actual deterministic dataset outputs locally "
            f"under {resolved_disk_dir}. No data is uploaded."
        )

    # Determine candidate strategies to evaluate economically
    candidates: list[str] = []
    if allow_cache:
        if cache_ok:
            candidates.append("memory_cache")
            if allow_disk_cache and resolved_disk_dir is not None:
                candidates.append("disk_cache")
        else:
            rejected.append(
                RejectedOptimization(
                    strategy="memory_cache",
                    reason=cache_reason,
                    evidence={"cache_eligible": False},
                )
            )
    else:
        rejected.append(
            RejectedOptimization(
                strategy="memory_cache",
                reason="Caching disabled by caller (allow_cache=False).",
                evidence={"allow_cache": False},
            )
        )

    if allow_batched_retrieval:
        if batch_ok:
            candidates.append("batched_retrieval")
            if allow_cache and cache_ok and not effective_spec.batched_returns_collated:
                candidates.append("cached_batched")
        else:
            rejected.append(
                RejectedOptimization(
                    strategy="batched_retrieval",
                    reason=batch_reason,
                    evidence={"batched_eligible": False},
                )
            )
    else:
        rejected.append(
            RejectedOptimization(
                strategy="batched_retrieval",
                reason="Batched retrieval disabled by caller (allow_batched_retrieval=False).",
                evidence={"allow_batched_retrieval": False},
            )
        )

    # Economic pre-screening of candidate strategies
    est_sample_bytes = analysis.estimated_sample_bytes or 1024
    # If dataset cannot fit in memory cache and disk cache is not enabled, note clearly
    scored_candidates: list[tuple[str, PipelineEconomics]] = []
    for strat in candidates:
        econ = evaluate_pipeline_economics(
            strategy=strat,
            dataset_size=analysis.dataset_size,
            planned_epochs=planned_epochs,
            baseline_epoch_processing_s=analysis.baseline_epoch_processing_s,
            cacheable_prefix_epoch_s=analysis.cacheable_prefix_epoch_s,
            estimated_sample_bytes=est_sample_bytes,
            loader_config=loader_config,
            max_cache_bytes=max_cache_bytes,
            max_disk_bytes=max_disk_bytes if allow_disk_cache else 0,
            use_disk_cache=(strat == "disk_cache"),
            batched_speedup_fraction=0.20
            if strat in {"batched_retrieval", "cached_batched"}
            else 0.0,
            analysis_cost_s=analysis.analysis_cost_s,
            data_wait_fraction=analysis.data_wait_fraction,
            min_net_savings_s=min_net_savings_s,
        )
        if econ.profitable:
            scored_candidates.append((strat, econ))
        else:
            rejected.append(
                RejectedOptimization(
                    strategy=strat,
                    reason=econ.reason,
                    evidence=econ.to_dict(),
                )
            )

    # Sort profitable candidates by expected net savings descending
    scored_candidates.sort(key=lambda pair: pair[1].net_savings_s, reverse=True)

    chosen_strategy = "none"
    chosen_validation = PipelineValidationSummary(
        status="not_needed" if not scored_candidates else "not_run",
        pairs_completed=0,
        baseline_median_epoch_s=None,
        candidate_cold_epoch_s=None,
        candidate_warm_median_epoch_s=None,
        warm_relative_gain=None,
        equivalence_verified=True,
        equivalence_note="Original pipeline retained.",
        validation_cost_s=0.0,
    )
    chosen_econ = evaluate_pipeline_economics(
        strategy="none",
        dataset_size=analysis.dataset_size,
        planned_epochs=planned_epochs,
        baseline_epoch_processing_s=analysis.baseline_epoch_processing_s,
        cacheable_prefix_epoch_s=analysis.cacheable_prefix_epoch_s,
        estimated_sample_bytes=est_sample_bytes,
        loader_config=loader_config,
        max_cache_bytes=max_cache_bytes,
        analysis_cost_s=analysis.analysis_cost_s,
        data_wait_fraction=analysis.data_wait_fraction,
    )

    total_val_cost_s = 0.0
    for strat, prelim_econ in scored_candidates:
        if validate:
            # Bound validation batch window on expensive per-batch pipelines so
            # independent paired validation stays lightweight without losing statistical pairs.
            eff_max_b = max_batches if max_batches is not None else analysis.expected_batches
            if analysis.baseline_epoch_processing_s > 0.5 and eff_max_b > 3:
                val_max_batches = min(eff_max_b, 3)
            elif eff_max_b > 16:
                val_max_batches = 16
            else:
                val_max_batches = eff_max_b
            val_res = _validate_candidate_strategy(
                strategy=strat,
                template=template,
                loader_config=loader_config,
                spec=effective_spec,
                max_cache_bytes=max_cache_bytes,
                eviction_policy=eviction_policy,
                admission_policy=admission_policy,
                disk_cache_dir=resolved_disk_dir,
                max_disk_bytes=max_disk_bytes,
                max_batches=val_max_batches,
                validation_rounds=validation_rounds,
                min_improvement=min_improvement,
            )
            total_val_cost_s += val_res.validation_cost_s
            if val_res.status != "confirmed":
                rejected.append(
                    RejectedOptimization(
                        strategy=strat,
                        reason=(
                            "Independent paired validation did not confirm gain "
                            f"({val_res.status})."
                        ),
                        evidence=val_res.to_dict(),
                    )
                )
                continue

            # Recompute economics with actual observed warm-epoch speedup & validation cost!
            scale_to_epoch = analysis.expected_batches / max(
                1, min(analysis.expected_batches, val_max_batches)
            )
            obs_base_ep_s = (
                (val_res.baseline_median_epoch_s or 0.0) * scale_to_epoch
                if val_res.baseline_median_epoch_s
                else analysis.baseline_epoch_processing_s
            )
            obs_gain = max(0.0, val_res.warm_relative_gain or 0.0)
            obs_prefix_ep_s = (
                obs_base_ep_s * obs_gain
                if strat in {"memory_cache", "disk_cache", "cached_batched"}
                else analysis.cacheable_prefix_epoch_s
            )
            obs_batch_frac = obs_gain if strat == "batched_retrieval" else 0.0
            final_econ = evaluate_pipeline_economics(
                strategy=strat,
                dataset_size=analysis.dataset_size,
                planned_epochs=planned_epochs,
                baseline_epoch_processing_s=obs_base_ep_s,
                cacheable_prefix_epoch_s=obs_prefix_ep_s,
                estimated_sample_bytes=est_sample_bytes,
                loader_config=loader_config,
                max_cache_bytes=max_cache_bytes,
                max_disk_bytes=max_disk_bytes if allow_disk_cache else 0,
                use_disk_cache=(strat == "disk_cache"),
                batched_speedup_fraction=obs_batch_frac,
                analysis_cost_s=analysis.analysis_cost_s,
                validation_cost_s=total_val_cost_s,
                data_wait_fraction=analysis.data_wait_fraction,
                min_net_savings_s=min_net_savings_s,
            )
            if not final_econ.profitable:
                rejected.append(
                    RejectedOptimization(
                        strategy=strat,
                        reason=(
                            "Confirmed speedup was not net-profitable after validation cost: "
                            f"{final_econ.reason}"
                        ),
                        evidence=final_econ.to_dict(),
                    )
                )
                continue
            chosen_strategy = strat
            chosen_validation = val_res
            chosen_econ = final_econ
            break
        else:
            chosen_strategy = strat
            chosen_econ = prelim_econ
            chosen_validation = PipelineValidationSummary(
                status="skipped_by_caller",
                pairs_completed=0,
                baseline_median_epoch_s=None,
                candidate_cold_epoch_s=None,
                candidate_warm_median_epoch_s=None,
                warm_relative_gain=None,
                equivalence_verified=False,
                equivalence_note="Validation was explicitly skipped by caller (validate=False).",
                validation_cost_s=0.0,
            )
            break

    # Optional DataLoader re-optimization on the optimized pipeline
    dl_opt_result: OptimizationResult | None = None
    reopt_cost_s = 0.0
    if reoptimize_dataloader and chosen_strategy != "none":
        t_reopt = _clock()
        temp_plan = PipelineOptimizationPlan(
            recommended_strategy=chosen_strategy,
            applied_optimizations=(chosen_strategy,),
            cached_stages=(
                tuple(s.name for s in effective_spec.deterministic_prefix())
                if chosen_strategy in {"memory_cache", "disk_cache", "cached_batched"}
                else ()
            ),
            rejected_optimizations=tuple(rejected),
            validated=(chosen_validation.status == "confirmed"),
            validation=chosen_validation,
            economics=chosen_econ,
            analysis=analysis,
            semantic_limitations=tuple(limitations),
            total_optimization_cost_s=0.0,
            template=template,
            loader_config=loader_config,
            pipeline_spec=effective_spec,
            max_cache_bytes=max_cache_bytes,
            eviction_policy=eviction_policy,
            admission_policy=admission_policy,
            disk_cache_dir=resolved_disk_dir,
            max_disk_bytes=max_disk_bytes,
        )
        opt_loader = temp_plan.create_dataloader(isolate=True)
        try:
            dl_opt_result = optimize_dataloader(
                dataloader=opt_loader,
                device=device,
                mode=mode,
                training_step_factory=training_step_factory,
                search_strategy=dataloader_search_strategy,
                max_batches=max_batches,
                max_workers=max_workers,
                planned_epochs=planned_epochs,
                sample_count_fn=sample_count_fn,
                seed=seed,
            )
        finally:
            shutdown_loader_workers(opt_loader)
        reopt_cost_s = max(0.0, _clock() - t_reopt)
        chosen_econ = evaluate_pipeline_economics(
            strategy=chosen_strategy,
            dataset_size=analysis.dataset_size,
            planned_epochs=planned_epochs,
            baseline_epoch_processing_s=chosen_econ.baseline_epoch_processing_s,
            cacheable_prefix_epoch_s=chosen_econ.baseline_epoch_processing_s
            * max(0.0, chosen_validation.warm_relative_gain or 0.0),
            estimated_sample_bytes=est_sample_bytes,
            loader_config=dl_opt_result.best_config,
            max_cache_bytes=max_cache_bytes,
            max_disk_bytes=max_disk_bytes if allow_disk_cache else 0,
            use_disk_cache=(chosen_strategy == "disk_cache"),
            batched_speedup_fraction=(
                max(0.0, chosen_validation.warm_relative_gain or 0.0)
                if chosen_strategy == "batched_retrieval"
                else 0.0
            ),
            analysis_cost_s=analysis.analysis_cost_s,
            validation_cost_s=total_val_cost_s,
            dataloader_reoptimization_cost_s=reopt_cost_s,
            data_wait_fraction=analysis.data_wait_fraction,
            min_net_savings_s=min_net_savings_s,
        )

    applied: tuple[str, ...]
    cached_stages: tuple[str, ...]
    if chosen_strategy == "none":
        applied = ()
        cached_stages = ()
    elif chosen_strategy == "cached_batched":
        applied = ("deterministic_cache", "batched_retrieval")
        cached_stages = tuple(s.name for s in effective_spec.deterministic_prefix())
    elif chosen_strategy in {"memory_cache", "disk_cache"}:
        applied = (chosen_strategy,)
        cached_stages = tuple(s.name for s in effective_spec.deterministic_prefix())
    else:
        applied = ("batched_retrieval",)
        cached_stages = ()

    total_cost_s = max(0.0, _clock() - t_start)
    return PipelineOptimizationPlan(
        recommended_strategy=chosen_strategy,
        applied_optimizations=applied,
        cached_stages=cached_stages,
        rejected_optimizations=tuple(rejected),
        validated=(chosen_validation.status == "confirmed"),
        validation=chosen_validation,
        economics=chosen_econ,
        analysis=analysis,
        semantic_limitations=tuple(limitations),
        total_optimization_cost_s=total_cost_s,
        template=template,
        loader_config=loader_config,
        pipeline_spec=effective_spec,
        max_cache_bytes=max_cache_bytes,
        eviction_policy=eviction_policy,
        admission_policy=admission_policy,
        disk_cache_dir=resolved_disk_dir,
        max_disk_bytes=max_disk_bytes,
        dataloader_optimization=dl_opt_result,
    )
