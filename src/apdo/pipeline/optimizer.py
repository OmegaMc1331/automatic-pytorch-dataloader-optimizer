from __future__ import annotations

import ctypes
import hashlib
import json
import math
import time
import weakref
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
from apdo.pipeline.cache import (
    CachedPipelineDataset,
    CacheStats,
    _check_or_shutdown_loaders,
    _validate_namespace,
)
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

EQUIVALENCE_STATUSES = (
    "verified_deterministic",
    "verified_deterministic_prefix_with_stochastic_execution",
    "unverified_stochastic",
    "skipped",
    "mismatch",
)


def _two_sided_sign_test_p(wins: int, n_pairs: int) -> float | None:
    if n_pairs <= 0:
        return None
    one_sided = sum(math.comb(n_pairs, k) for k in range(wins, n_pairs + 1)) / (2**n_pairs)
    return min(1.0, 2.0 * one_sided)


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
    equivalence_status: str = "skipped"
    deterministic_prefix_verified: bool = False
    stochastic_execution_verified: bool | None = None
    validated_batches: int = 0
    expected_batches: int = 0
    validation_coverage_ratio: float = 0.0
    full_dataset_equivalence_verified: bool = False
    validation_evidence_level: str = "none"
    statistically_confirmed: bool = False
    sign_test_p_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "pairs_completed": self.pairs_completed,
            "baseline_median_epoch_s": self.baseline_median_epoch_s,
            "candidate_cold_epoch_s": self.candidate_cold_epoch_s,
            "candidate_warm_median_epoch_s": self.candidate_warm_median_epoch_s,
            "warm_relative_gain": self.warm_relative_gain,
            "equivalence_verified": self.equivalence_verified,
            "equivalence_status": self.equivalence_status,
            "deterministic_prefix_verified": self.deterministic_prefix_verified,
            "stochastic_execution_verified": self.stochastic_execution_verified,
            "validated_batches": self.validated_batches,
            "expected_batches": self.expected_batches,
            "validation_coverage_ratio": self.validation_coverage_ratio,
            "full_dataset_equivalence_verified": self.full_dataset_equivalence_verified,
            "validation_evidence_level": self.validation_evidence_level,
            "statistically_confirmed": self.statistically_confirmed,
            "sign_test_p_value": self.sign_test_p_value,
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
    capture_all_batches: bool = False,
) -> tuple[list[float], list[str], int]:
    epoch_times: list[float] = []
    fingerprints: list[str] = []
    total_batches = 0
    for ep in range(num_epochs):
        t0 = _clock()
        batches_seen = 0
        for batch in loader:
            if capture_fingerprints and ep == 0 and (capture_all_batches or batches_seen < 4):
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
        allow_disk_cache: bool = False,
        disk_cache_dir: Path | None,
        max_disk_bytes: int,
        dataset_namespace: str | None = None,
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
        self._allow_disk_cache = bool(allow_disk_cache)
        # Never retain or forward a disk_cache_dir unless disk caching was explicitly authorized
        self._disk_cache_dir = disk_cache_dir if self._allow_disk_cache else None
        self._max_disk_bytes = max_disk_bytes
        self._dataset_namespace = dataset_namespace
        self.dataloader_optimization = dataloader_optimization
        self._created_datasets: list[Any] = []
        self._created_loaders: list[weakref.ref[DataLoader]] = []

    @property
    def loader_config(self) -> LoaderConfig:
        if self.recommended_strategy != "none" and self.dataloader_optimization is not None:
            return self.dataloader_optimization.best_config
        return self._loader_config

    def build_dataset(self) -> Dataset:
        """Construct the dataset corresponding to the recommended strategy."""
        strategy = self.recommended_strategy
        base_ds = self._template.dataset
        spec = self._pipeline_spec
        worker_rep = max(1, self.loader_config.num_workers)
        authorized_disk_dir = self._disk_cache_dir if self._allow_disk_cache else None

        if strategy == "none" or spec is None:
            return base_ds

        raw_base = base_ds.base_dataset if isinstance(base_ds, StagedDataset) else base_ds
        length = map_dataset_length(base_ds)
        use_base = None if (raw_base is None or spec.source_fn is not None) else raw_base

        if strategy in {"memory_cache", "disk_cache"}:
            if strategy == "disk_cache" and authorized_disk_dir is None:
                raise ConfigurationError(
                    "disk_cache strategy requires explicit allow_disk_cache=True and disk_cache_dir"
                )
            ds: Dataset = CachedPipelineDataset(
                spec,
                base_dataset=use_base,
                length=length,
                max_cache_bytes=self._max_cache_bytes,
                eviction_policy=self._eviction_policy,
                admission_policy=self._admission_policy,
                worker_replication_factor=worker_rep,
                disk_cache_dir=authorized_disk_dir if strategy == "disk_cache" else None,
                max_disk_bytes=self._max_disk_bytes,
                dataset_namespace=self._dataset_namespace,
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
                    authorized_disk_dir
                    if (strategy == "cached_batched" and authorized_disk_dir is not None)
                    else None
                ),
                max_disk_bytes=self._max_disk_bytes,
                dataset_namespace=self._dataset_namespace,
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
        loader = tpl.build(cfg, isolate=isolate)
        self._created_loaders = [ref for ref in self._created_loaders if ref() is not None]
        self._created_loaders.append(weakref.ref(loader))
        reg = getattr(dataset, "register_dataloader", None)
        if callable(reg):
            reg(loader)
        return loader

    def _active_created_loaders(self) -> list[DataLoader]:
        loaders: list[DataLoader] = []
        kept: list[weakref.ref[DataLoader]] = []
        for ref in self._created_loaders:
            ld = ref()
            if ld is not None:
                kept.append(ref)
                loaders.append(ld)
        self._created_loaders = kept
        return loaders

    def invalidate_cache(self, *, clear_disk: bool = True, shutdown_workers: bool = False) -> int:
        _check_or_shutdown_loaders(
            self._active_created_loaders(),
            operation="cache invalidation",
            shutdown_workers=shutdown_workers,
        )
        total = 0
        for ds in self._created_datasets:
            fn = getattr(ds, "invalidate_cache", None)
            if callable(fn):
                total += int(fn(clear_disk=clear_disk, shutdown_workers=shutdown_workers))
        return total

    def disable_cache(self, *, shutdown_workers: bool = False) -> None:
        _check_or_shutdown_loaders(
            self._active_created_loaders(),
            operation="cache disabling",
            shutdown_workers=shutdown_workers,
        )
        for ds in self._created_datasets:
            fn = getattr(ds, "disable_cache", None)
            if callable(fn):
                fn(shutdown_workers=shutdown_workers)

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
    allow_disk_cache: bool,
    disk_cache_dir: Path | None,
    max_disk_bytes: int,
    dataset_namespace: str | None = None,
) -> tuple[DataLoader, Dataset]:
    base_ds = template.dataset
    raw_base = base_ds.base_dataset if isinstance(base_ds, StagedDataset) else base_ds
    length = map_dataset_length(base_ds)
    use_base = None if (raw_base is None or spec.source_fn is not None) else raw_base
    worker_rep = max(1, loader_config.num_workers)
    collate = template.collate_fn
    authorized_disk_dir = disk_cache_dir if allow_disk_cache else None

    if strategy in {"memory_cache", "disk_cache"}:
        if strategy == "disk_cache" and authorized_disk_dir is None:
            raise ConfigurationError(
                "disk_cache strategy requires explicit allow_disk_cache=True and disk_cache_dir"
            )
        ds: Dataset = CachedPipelineDataset(
            spec,
            base_dataset=use_base,
            length=length,
            max_cache_bytes=max_cache_bytes,
            eviction_policy=eviction_policy,
            admission_policy=admission_policy,
            worker_replication_factor=worker_rep,
            disk_cache_dir=authorized_disk_dir if strategy == "disk_cache" else None,
            max_disk_bytes=max_disk_bytes,
            dataset_namespace=dataset_namespace,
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
                authorized_disk_dir
                if (strategy == "cached_batched" and authorized_disk_dir is not None)
                else None
            ),
            max_disk_bytes=max_disk_bytes,
            dataset_namespace=dataset_namespace,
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


def _verify_deterministic_prefix(
    *,
    strategy: str,
    template: LoaderTemplate,
    loader_config: LoaderConfig,
    spec: DatasetPipelineSpec,
    max_cache_bytes: int,
    eviction_policy: str,
    admission_policy: str,
    allow_disk_cache: bool,
    disk_cache_dir: Path | None,
    max_disk_bytes: int,
    dataset_namespace: str | None,
    max_batches: int | None,
) -> tuple[bool, str, int]:
    """Verify deterministic-prefix equivalence on a stochastic pipeline.

    Returns (verified, status_code, batches_checked).
    status_code is one of "verified", "mismatch", "unverified".
    """
    prefix_spec = spec.prefix_only_spec()
    if prefix_spec is None:
        return False, "unverified", 0
    if strategy in {"batched_retrieval", "cached_batched"}:
        if not prefix_spec.supports_batched_retrieval()[0]:
            return False, "unverified", 0
    elif strategy in {"memory_cache", "disk_cache"} and not prefix_spec.supports_caching()[0]:
        return False, "unverified", 0

    base_ds = template.dataset
    raw_base = base_ds.base_dataset if isinstance(base_ds, StagedDataset) else base_ds
    length = map_dataset_length(base_ds)
    use_base = None if (raw_base is None or prefix_spec.source_fn is not None) else raw_base
    prefix_base_ds = StagedDataset(prefix_spec, base_dataset=use_base, length=length)
    prefix_template = LoaderTemplate(
        dataset=prefix_base_ds,
        batch_size=template.batch_size,
        sampler=template.sampler,
        batch_sampler=template.batch_sampler,
        collate_fn=template.collate_fn,
        drop_last=template.drop_last,
        timeout=template.timeout,
        worker_init_fn=template.worker_init_fn,
        generator=template.generator,
        multiprocessing_context=template.multiprocessing_context,
        in_order=template.in_order,
        pin_memory_device=template.pin_memory_device,
        sample_count_fn=template.sample_count_fn,
    )
    prefix_base_loader = prefix_template.build(loader_config, isolate=True)
    # Never write unauthorized disk cache files during prefix equivalence check
    use_disk_for_prefix = bool(allow_disk_cache and strategy == "disk_cache")
    prefix_cand_loader, _ = _build_candidate_loader(
        strategy=strategy,
        template=prefix_template,
        loader_config=loader_config,
        spec=prefix_spec,
        max_cache_bytes=max_cache_bytes,
        eviction_policy=eviction_policy,
        admission_policy=admission_policy,
        allow_disk_cache=use_disk_for_prefix,
        disk_cache_dir=disk_cache_dir if use_disk_for_prefix else None,
        max_disk_bytes=max_disk_bytes,
        dataset_namespace=dataset_namespace,
    )
    try:
        _, b_fps, b_count = _measure_loader_epochs(
            prefix_base_loader,
            num_epochs=1,
            max_batches=max_batches,
            capture_fingerprints=True,
            capture_all_batches=True,
        )
        _, c_fps, c_count = _measure_loader_epochs(
            prefix_cand_loader,
            num_epochs=1,
            max_batches=max_batches,
            capture_fingerprints=True,
            capture_all_batches=True,
        )
    finally:
        shutdown_loader_workers(prefix_base_loader)
        shutdown_loader_workers(prefix_cand_loader)

    if b_count == 0 or b_count != c_count or b_fps != c_fps:
        return False, "mismatch", b_count
    return True, "verified", b_count


def _validate_candidate_strategy(
    *,
    strategy: str,
    template: LoaderTemplate,
    loader_config: LoaderConfig,
    spec: DatasetPipelineSpec,
    max_cache_bytes: int,
    eviction_policy: str,
    admission_policy: str,
    allow_disk_cache: bool,
    disk_cache_dir: Path | None,
    max_disk_bytes: int,
    dataset_namespace: str | None,
    max_batches: int | None,
    validation_rounds: int,
    min_improvement: float,
) -> PipelineValidationSummary:
    t0 = _clock()
    base_times: list[float] = []
    cand_warm_times: list[float] = []
    cand_cold_s: float | None = None
    expected_batches = template.expected_batches()
    validated_batches = 0
    equiv_ok = False
    equivalence_status = "skipped"
    deterministic_prefix_verified = False
    stochastic_execution_verified: bool | None = None
    equiv_note = "Equivalence verification did not complete."
    stats: CacheStats | None = None
    has_stochastic = spec.has_stochastic_stages()

    base_loader = template.build(loader_config, isolate=True)
    cand_loader, cand_ds = _build_candidate_loader(
        strategy=strategy,
        template=template,
        loader_config=loader_config,
        spec=spec,
        max_cache_bytes=max_cache_bytes,
        eviction_policy=eviction_policy,
        admission_policy=admission_policy,
        allow_disk_cache=allow_disk_cache,
        disk_cache_dir=disk_cache_dir,
        max_disk_bytes=max_disk_bytes,
        dataset_namespace=dataset_namespace,
    )

    try:
        if not has_stochastic:
            b_ep0, b_fps, b_count = _measure_loader_epochs(
                base_loader,
                num_epochs=1,
                max_batches=max_batches,
                capture_fingerprints=True,
                capture_all_batches=True,
            )
            c_ep0, c_fps, c_count = _measure_loader_epochs(
                cand_loader,
                num_epochs=1,
                max_batches=max_batches,
                capture_fingerprints=True,
                capture_all_batches=True,
            )
            cand_cold_s = c_ep0[0] if c_ep0 else None
            validated_batches = b_count
            if b_count > 0 and b_count == c_count and b_fps == c_fps:
                equiv_ok = True
                equivalence_status = "verified_deterministic"
                deterministic_prefix_verified = True
                equiv_note = (
                    f"Deterministic batch fingerprints matched baseline across "
                    f"{validated_batches}/{expected_batches} batch(es)."
                )
            else:
                equiv_ok = False
                equivalence_status = "mismatch"
                deterministic_prefix_verified = False
                equiv_note = (
                    "Candidate batch outputs differed from baseline on deterministic equivalence "
                    "verification; rejecting automatic optimization."
                )
        else:
            # Stochastic pipeline: explicitly verify deterministic prefix AND live stochastic exec
            prefix_ok, prefix_code, prefix_batches = _verify_deterministic_prefix(
                strategy=strategy,
                template=template,
                loader_config=loader_config,
                spec=spec,
                max_cache_bytes=max_cache_bytes,
                eviction_policy=eviction_policy,
                admission_policy=admission_policy,
                allow_disk_cache=allow_disk_cache,
                disk_cache_dir=disk_cache_dir,
                max_disk_bytes=max_disk_bytes,
                dataset_namespace=dataset_namespace,
                max_batches=max_batches,
            )
            validated_batches = prefix_batches
            if not prefix_ok:
                if prefix_code == "mismatch":
                    equiv_ok = False
                    equivalence_status = "mismatch"
                    deterministic_prefix_verified = False
                    equiv_note = (
                        "Deterministic prefix outputs differed from baseline before stochastic "
                        "post-cache stage(s); rejecting automatic optimization."
                    )
                else:
                    equiv_ok = False
                    equivalence_status = "unverified_stochastic"
                    deterministic_prefix_verified = False
                    equiv_note = (
                        "Stochastic pipeline has no independently verifiable deterministic prefix "
                        "for this strategy; refusing to claim verified equivalence."
                    )
                val_cost_s = max(0.0, _clock() - t0)
                coverage = min(1.0, validated_batches / max(1, expected_batches))
                return PipelineValidationSummary(
                    status=(
                        "rejected_equivalence_mismatch"
                        if equivalence_status == "mismatch"
                        else "rejected_unverified_stochastic_equivalence"
                    ),
                    pairs_completed=0,
                    baseline_median_epoch_s=None,
                    candidate_cold_epoch_s=None,
                    candidate_warm_median_epoch_s=None,
                    warm_relative_gain=None,
                    equivalence_verified=False,
                    equivalence_status=equivalence_status,
                    deterministic_prefix_verified=False,
                    stochastic_execution_verified=None,
                    validated_batches=validated_batches,
                    expected_batches=expected_batches,
                    validation_coverage_ratio=coverage,
                    full_dataset_equivalence_verified=False,
                    validation_evidence_level="none",
                    statistically_confirmed=False,
                    sign_test_p_value=None,
                    equivalence_note=equiv_note,
                    validation_cost_s=val_cost_s,
                    cache_stats=None,
                )

            deterministic_prefix_verified = True
            # Measure cold epoch 0 (capturing batch 0 fingerprint to verify stochastic variation)
            b_ep0, _, b_count0 = _measure_loader_epochs(
                base_loader, num_epochs=1, max_batches=max_batches
            )
            c_ep0, c_ep0_fps, c_count0 = _measure_loader_epochs(
                cand_loader,
                num_epochs=1,
                max_batches=max_batches,
                capture_fingerprints=True,
                capture_all_batches=False,
            )
            cand_cold_s = c_ep0[0] if c_ep0 else None
            if b_count0 != c_count0:
                equiv_ok = False
                equivalence_status = "mismatch"
                stochastic_execution_verified = False
                equiv_note = (
                    f"Batch count mismatch on stochastic pipeline ({c_count0} vs {b_count0})."
                )
            else:
                equiv_ok = True  # Pending warm-epoch stochastic-variation check below

        if not equiv_ok:
            val_cost_s = max(0.0, _clock() - t0)
            coverage = min(1.0, validated_batches / max(1, expected_batches))
            return PipelineValidationSummary(
                status="rejected_equivalence_mismatch",
                pairs_completed=0,
                baseline_median_epoch_s=median(base_times) if base_times else None,
                candidate_cold_epoch_s=cand_cold_s,
                candidate_warm_median_epoch_s=None,
                warm_relative_gain=None,
                equivalence_verified=False,
                equivalence_status=equivalence_status,
                deterministic_prefix_verified=deterministic_prefix_verified,
                stochastic_execution_verified=stochastic_execution_verified,
                validated_batches=validated_batches,
                expected_batches=expected_batches,
                validation_coverage_ratio=coverage,
                full_dataset_equivalence_verified=False,
                validation_evidence_level="none",
                statistically_confirmed=False,
                sign_test_p_value=None,
                equivalence_note=equiv_note,
                validation_cost_s=val_cost_s,
                cache_stats=None,
            )

        # Do not include fingerprint-hashing epoch 0 in paired timing comparisons;
        # run clean alternating pairs for both cached and non-cached strategies.
        pairs = max(2, validation_rounds)
        warm_first_fps: list[str] = []
        for pair_idx in range(pairs):
            capture_stoch_check = bool(has_stochastic and pair_idx == 0)
            if pair_idx % 2 == 0:
                bt, _, _ = _measure_loader_epochs(
                    base_loader, num_epochs=1, max_batches=max_batches
                )
                ct, c_w_fps, _ = _measure_loader_epochs(
                    cand_loader,
                    num_epochs=1,
                    max_batches=max_batches,
                    capture_fingerprints=capture_stoch_check,
                    capture_all_batches=False,
                )
            else:
                ct, c_w_fps, _ = _measure_loader_epochs(
                    cand_loader,
                    num_epochs=1,
                    max_batches=max_batches,
                    capture_fingerprints=capture_stoch_check,
                    capture_all_batches=False,
                )
                bt, _, _ = _measure_loader_epochs(
                    base_loader, num_epochs=1, max_batches=max_batches
                )
            if capture_stoch_check:
                warm_first_fps = c_w_fps
            base_times.extend(bt)
            cand_warm_times.extend(ct)

        if has_stochastic:
            if c_ep0_fps and warm_first_fps and c_ep0_fps[0] != warm_first_fps[0]:
                stochastic_execution_verified = True
                equivalence_status = "verified_deterministic_prefix_with_stochastic_execution"
                equiv_ok = True
                equiv_note = (
                    f"Deterministic prefix matched baseline across "
                    f"{validated_batches}/{expected_batches} batch(es), and post-cache "
                    "stochastic augmentation executed freshly across epochs."
                )
            else:
                stochastic_execution_verified = False
                equivalence_status = "mismatch"
                equiv_ok = False
                equiv_note = (
                    "Stochastic post-cache stage produced identical outputs across epochs "
                    "(possible frozen augmentation); rejecting automatic optimization."
                )

        stats_fn = getattr(cand_ds, "cache_stats", None)
        if callable(stats_fn):
            stats = stats_fn()
    finally:
        shutdown_loader_workers(base_loader)
        shutdown_loader_workers(cand_loader)

    val_cost_s = max(0.0, _clock() - t0)
    coverage = min(1.0, validated_batches / max(1, expected_batches))
    full_ds_verified = bool(
        equiv_ok and validated_batches >= expected_batches and expected_batches > 0
    )
    if equiv_ok and not full_ds_verified:
        equiv_note = (
            f"{equiv_note} Capped window ({validated_batches}/{expected_batches} batches, "
            f"{coverage * 100.0:.1f}% coverage): does not establish full-dataset equivalence."
        )

    if not equiv_ok:
        return PipelineValidationSummary(
            status="rejected_equivalence_mismatch",
            pairs_completed=len(cand_warm_times),
            baseline_median_epoch_s=median(base_times) if base_times else None,
            candidate_cold_epoch_s=cand_cold_s,
            candidate_warm_median_epoch_s=median(cand_warm_times) if cand_warm_times else None,
            warm_relative_gain=None,
            equivalence_verified=False,
            equivalence_status=equivalence_status,
            deterministic_prefix_verified=deterministic_prefix_verified,
            stochastic_execution_verified=stochastic_execution_verified,
            validated_batches=validated_batches,
            expected_batches=expected_batches,
            validation_coverage_ratio=coverage,
            full_dataset_equivalence_verified=False,
            validation_evidence_level="none",
            statistically_confirmed=False,
            sign_test_p_value=None,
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
    p_val = _two_sided_sign_test_p(wins, n_pairs)

    statistically_confirmed = bool(
        n_pairs >= 6 and p_val is not None and p_val <= 0.05 and rel_gain >= min_improvement
    )
    screening_confirmed = bool(
        n_pairs >= 2
        and rel_gain >= min_improvement
        and wins >= max(2, int(math.ceil(0.75 * n_pairs)))
    )
    confirmed = statistically_confirmed or screening_confirmed
    evidence_level = (
        "statistical_paired_sign_test"
        if statistically_confirmed
        else ("paired_screening_only" if n_pairs >= 2 else "none")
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
        equivalence_status=equivalence_status,
        deterministic_prefix_verified=deterministic_prefix_verified,
        stochastic_execution_verified=stochastic_execution_verified,
        validated_batches=validated_batches,
        expected_batches=expected_batches,
        validation_coverage_ratio=coverage,
        full_dataset_equivalence_verified=full_ds_verified,
        validation_evidence_level=evidence_level,
        statistically_confirmed=statistically_confirmed,
        sign_test_p_value=p_val,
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
    dataset_namespace: str | None = None,
    planned_epochs: int = 10,
    max_batches: int | None = 64,
    validate: bool = True,
    validation_rounds: int = 6,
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
    - ``allow_disk_cache=False`` by default (requires explicit ``disk_cache_dir`` AND
      explicit ``dataset_namespace``).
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

    # Strictly gate disk cache authorization: never forward disk_cache_dir when unauthorized
    authorized_disk_dir = (
        Path(disk_cache_dir).expanduser().resolve()
        if (allow_disk_cache and disk_cache_dir is not None)
        else None
    )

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

    resolved_namespace = (
        _validate_namespace(dataset_namespace)
        if dataset_namespace is not None
        else (effective_spec.dataset_namespace if effective_spec is not None else None)
    )
    if allow_disk_cache and resolved_namespace is None:
        raise ConfigurationError(
            "allow_disk_cache=True requires an explicit, stable dataset_namespace on "
            "DatasetPipelineSpec (or dataset_namespace=...) to isolate cached samples across "
            "datasets."
        )

    # Reduce avoidable analysis cost when no optimization strategy is structurally eligible
    cache_structurally_possible = bool(
        effective_spec is not None
        and allow_cache
        and effective_spec.supports_caching()[0]
        and planned_epochs > 1
        and (allow_disk_cache or loader_config.num_workers == 0 or loader_config.persistent_workers)
    )
    batch_structurally_possible = bool(
        effective_spec is not None
        and allow_batched_retrieval
        and effective_spec.supports_batched_retrieval()[0]
    )
    if cache_structurally_possible or batch_structurally_possible:
        analysis_max_batches = max_batches
    else:
        analysis_max_batches = min(max_batches, 2) if max_batches is not None else 2

    analysis = analyze_pipeline(
        dataloader=dataloader,
        dataset=dataset,
        batch_size=batch_size,
        pipeline=effective_spec,
        device=device,
        mode=mode,
        training_step_factory=training_step_factory,
        max_batches=analysis_max_batches,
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
                equivalence_verified=False,
                equivalence_status="skipped",
                deterministic_prefix_verified=False,
                stochastic_execution_verified=None,
                validated_batches=0,
                expected_batches=analysis.expected_batches,
                validation_coverage_ratio=0.0,
                full_dataset_equivalence_verified=False,
                validation_evidence_level="none",
                statistically_confirmed=False,
                sign_test_p_value=None,
                equivalence_note="Original pipeline retained; no candidate validation performed.",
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
            allow_disk_cache=False,
            disk_cache_dir=None,
            max_disk_bytes=max_disk_bytes,
            dataset_namespace=resolved_namespace,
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
    if allow_disk_cache and authorized_disk_dir is not None:
        limitations.append(
            f"Opt-in persistent disk cache stores actual deterministic dataset outputs locally "
            f"under {authorized_disk_dir} (namespace={resolved_namespace!r}). No data is uploaded."
        )

    # Determine candidate strategies to evaluate economically
    candidates: list[str] = []
    if allow_cache:
        if cache_ok:
            candidates.append("memory_cache")
            if allow_disk_cache and authorized_disk_dir is not None:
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
    scored_candidates: list[tuple[str, PipelineEconomics]] = []
    for strat in candidates:
        strat_uses_disk = strat == "disk_cache" or (
            strat == "cached_batched" and allow_disk_cache and authorized_disk_dir is not None
        )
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
            use_disk_cache=strat_uses_disk,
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
        equivalence_verified=False,
        equivalence_status="skipped",
        deterministic_prefix_verified=False,
        stochastic_execution_verified=None,
        validated_batches=0,
        expected_batches=analysis.expected_batches,
        validation_coverage_ratio=0.0,
        full_dataset_equivalence_verified=False,
        validation_evidence_level="none",
        statistically_confirmed=False,
        sign_test_p_value=None,
        equivalence_note="Original pipeline retained; no candidate validation performed.",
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
            # Bound validation batch window based on observed per-batch latency so
            # slow per-batch pipelines stay lightweight while fast pipelines retain
            # clean signal-to-noise and higher equivalence coverage.
            eff_max_b = max_batches if max_batches is not None else analysis.expected_batches
            est_batch_s = analysis.baseline_epoch_processing_s / max(1, analysis.expected_batches)
            if est_batch_s > 0.05 and eff_max_b > 3:
                val_max_batches = min(eff_max_b, 3)
            elif est_batch_s > 0.01 and eff_max_b > 16:
                val_max_batches = min(eff_max_b, 16)
            elif eff_max_b > 64:
                val_max_batches = 64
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
                allow_disk_cache=allow_disk_cache,
                disk_cache_dir=authorized_disk_dir,
                max_disk_bytes=max_disk_bytes,
                dataset_namespace=resolved_namespace,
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
                            "Paired pipeline validation did not confirm optimization "
                            f"({val_res.status})."
                        ),
                        evidence=val_res.to_dict(),
                    )
                )
                continue

            # Recompute economics with actual observed warm-epoch speedup & validation cost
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
            strat_uses_disk = strat == "disk_cache" or (
                strat == "cached_batched" and allow_disk_cache and authorized_disk_dir is not None
            )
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
                use_disk_cache=strat_uses_disk,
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
            if not val_res.full_dataset_equivalence_verified:
                limitations.append(
                    f"Pipeline equivalence was checked on a capped window "
                    f"({val_res.validated_batches}/{val_res.expected_batches} batches, "
                    f"{val_res.validation_coverage_ratio * 100.0:.1f}% coverage) and does not "
                    "establish full-dataset equivalence."
                )
            if not val_res.statistically_confirmed:
                limitations.append(
                    f"Pipeline paired validation completed {val_res.pairs_completed} pair(s) "
                    f"(evidence_level={val_res.validation_evidence_level}, "
                    f"two-sided sign-test p={val_res.sign_test_p_value}); this is directional "
                    "paired screening and weaker than APDO's independent statistical sign test "
                    "(>= 6 pairs, p <= 0.05)."
                )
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
                equivalence_status="skipped",
                deterministic_prefix_verified=False,
                stochastic_execution_verified=None,
                validated_batches=0,
                expected_batches=analysis.expected_batches,
                validation_coverage_ratio=0.0,
                full_dataset_equivalence_verified=False,
                validation_evidence_level="none",
                statistically_confirmed=False,
                sign_test_p_value=None,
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
            allow_disk_cache=allow_disk_cache,
            disk_cache_dir=authorized_disk_dir,
            max_disk_bytes=max_disk_bytes,
            dataset_namespace=resolved_namespace,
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
        strat_uses_disk = chosen_strategy == "disk_cache" or (
            chosen_strategy == "cached_batched"
            and allow_disk_cache
            and authorized_disk_dir is not None
        )
        reopt_econ = evaluate_pipeline_economics(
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
            use_disk_cache=strat_uses_disk,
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
        if not reopt_econ.profitable:
            rejected.append(
                RejectedOptimization(
                    strategy=chosen_strategy,
                    reason=(
                        "Combined pipeline and DataLoader reoptimization configuration is not "
                        f"net-profitable; refusing adoption ({reopt_econ.reason})."
                    ),
                    evidence=reopt_econ.to_dict(),
                )
            )
            chosen_strategy = "none"
            dl_opt_result = None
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
                validation_cost_s=total_val_cost_s,
                dataloader_reoptimization_cost_s=reopt_cost_s,
                data_wait_fraction=analysis.data_wait_fraction,
            )
        else:
            chosen_econ = reopt_econ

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
        validated=(chosen_strategy != "none" and chosen_validation.status == "confirmed"),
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
        allow_disk_cache=allow_disk_cache,
        disk_cache_dir=authorized_disk_dir,
        max_disk_bytes=max_disk_bytes,
        dataset_namespace=resolved_namespace,
        dataloader_optimization=dl_opt_result,
    )
