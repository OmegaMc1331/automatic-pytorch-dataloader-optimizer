from __future__ import annotations

import json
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
from apdo.pipeline.cache import UnsupportedCacheValueError, estimate_payload_bytes
from apdo.pipeline.economics import COMPUTE_BOUND_DATA_WAIT_THRESHOLD, estimate_cache_hit_rate
from apdo.pipeline.report import render_pipeline_html, summarize_pipeline_report_dict
from apdo.pipeline.spec import (
    PIPELINE_SCHEMA_VERSION,
    DatasetPipelineSpec,
    StagedDataset,
)
from apdo.profiler.engine import profile as run_profile
from apdo.profiler.report import ProfileResult
from apdo.resources import system_memory_bytes
from apdo.training import TrainingStepFactory

_clock = time.perf_counter


@dataclass(frozen=True, slots=True)
class PipelineFinding:
    kind: str
    severity: str
    confidence: str
    summary: str
    evidence: Mapping[str, Any]
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "confidence": self.confidence,
            "summary": self.summary,
            "evidence": dict(self.evidence),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class PipelineRecommendation:
    strategy: str
    reason: str
    evidence: Mapping[str, Any]
    estimated_cost_note: str
    caveats: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "reason": self.reason,
            "evidence": dict(self.evidence),
            "estimated_cost_note": self.estimated_cost_note,
            "caveats": list(self.caveats),
        }


@dataclass(frozen=True, slots=True)
class PipelineAnalysis:
    schema_version: str
    apdo_version: str
    created_at: str
    mode: str
    dataset_size: int
    batch_size: int | None
    expected_batches: int
    loader_config: LoaderConfig
    pipeline_spec: DatasetPipelineSpec | None
    primary_bottleneck: str
    data_wait_fraction: float | None
    estimated_sample_bytes: int | None
    estimated_dataset_bytes: int | None
    baseline_epoch_processing_s: float
    cacheable_prefix_epoch_s: float
    stage_costs: Mapping[str, Mapping[str, Any]]
    findings: tuple[PipelineFinding, ...]
    recommendations: tuple[PipelineRecommendation, ...]
    limitations: tuple[str, ...]
    analysis_cost_s: float
    profile_result: ProfileResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "report_kind": "pipeline_analysis",
            "apdo_version": self.apdo_version,
            "created_at": self.created_at,
            "mode": self.mode,
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "expected_batches": self.expected_batches,
            "loader_config": self.loader_config.to_dict(),
            "pipeline_spec": self.pipeline_spec.to_dict() if self.pipeline_spec else None,
            "primary_bottleneck": self.primary_bottleneck,
            "data_wait_fraction": self.data_wait_fraction,
            "estimated_sample_bytes": self.estimated_sample_bytes,
            "estimated_dataset_bytes": self.estimated_dataset_bytes,
            "baseline_epoch_processing_s": self.baseline_epoch_processing_s,
            "cacheable_prefix_epoch_s": self.cacheable_prefix_epoch_s,
            "stage_costs": {k: dict(v) for k, v in self.stage_costs.items()},
            "findings": [f.to_dict() for f in self.findings],
            "recommendations": [r.to_dict() for r in self.recommendations],
            "limitations": list(self.limitations),
            "analysis_cost_s": self.analysis_cost_s,
            "profile_summary": {
                "schema_version": self.profile_result.schema_version,
                "sustained_samples_per_s": (
                    self.profile_result.metrics.sustained_throughput_samples_per_s
                ),
                "amortized_samples_per_s": (
                    self.profile_result.metrics.amortized_throughput_samples_per_s
                ),
                "median_batch_latency_s": self.profile_result.metrics.batch_latency.median_s,
                "p95_batch_latency_s": self.profile_result.metrics.batch_latency.p95_s,
                "full_epoch": self.profile_result.metrics.full_epoch,
                "measured_batches": self.profile_result.metrics.total_batches,
                "primary_bottleneck": self.profile_result.bottlenecks.primary.classification,
            },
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


def _estimate_sample_bytes_from_dataset(
    dataset: Dataset,
    *,
    spec: DatasetPipelineSpec | None,
    probe_samples: int = 4,
) -> int | None:
    """Measure payload bytes of a small number of deterministic prefix outputs."""
    n = min(probe_samples, len(dataset))
    if n <= 0:
        return None
    sizes: list[int] = []
    prefix_stages = spec.deterministic_prefix() if spec is not None else ()
    for idx in range(n):
        try:
            if spec is not None and prefix_stages and not isinstance(dataset, StagedDataset):
                val = spec.source_fn(idx) if spec.source_fn is not None else dataset[idx]
                for stage in prefix_stages:
                    if stage.fn is not None:
                        val = stage.fn(val)
            elif isinstance(dataset, StagedDataset) and prefix_stages:
                val = dataset._fetch_raw(idx)
                for stage in prefix_stages:
                    if stage.fn is not None:
                        val = stage.fn(val)
            else:
                val = dataset[idx]
            sizes.append(estimate_payload_bytes(val))
        except (UnsupportedCacheValueError, Exception):
            return None
    if not sizes:
        return None
    return int(round(sum(sizes) / len(sizes)))


def analyze_pipeline(
    dataloader: DataLoader | None = None,
    *,
    dataset: Dataset | None = None,
    batch_size: int | None = None,
    pipeline: DatasetPipelineSpec | None = None,
    device: str | torch.device = "auto",
    mode: str = "loader",
    training_step_factory: TrainingStepFactory | None = None,
    max_batches: int | None = 64,
    epochs: int = 1,
    planned_epochs: int = 10,
    max_cache_bytes: int = 256 * 1024 * 1024,
    sample_count_fn: Callable[[Any], int] | None = None,
    seed: int = 42,
) -> PipelineAnalysis:
    """Analyze dataset pipeline stage costs and optimization opportunities using APDO's profiler.

    Never silently rewrites the caller's DataLoader or dataset.
    """
    t0 = _clock()
    if dataloader is None and dataset is None:
        raise ConfigurationError("provide either dataloader or dataset to analyze_pipeline()")
    if dataloader is not None and dataset is not None:
        raise ConfigurationError("provide only one of dataloader or dataset, not both")
    if (
        isinstance(planned_epochs, bool)
        or not isinstance(planned_epochs, int)
        or planned_epochs < 1
    ):
        raise ConfigurationError("planned_epochs must be a positive integer")
    if (
        isinstance(max_cache_bytes, bool)
        or not isinstance(max_cache_bytes, int)
        or max_cache_bytes <= 0
    ):
        raise ConfigurationError("max_cache_bytes must be a positive integer")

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

    # Build a profiling loader emitting stage timings without mutating the caller loader
    profile_loader: DataLoader
    if isinstance(active_dataset, StagedDataset):
        instrumented_ds = StagedDataset(
            active_dataset.spec,
            base_dataset=active_dataset.base_dataset,
            length=len(active_dataset),
            emit_stage_timings=True,
        )
        profile_template = LoaderTemplate(
            dataset=instrumented_ds,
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
        profile_loader = profile_template.build(loader_config, isolate=True)
    elif (
        effective_spec is not None
        and all(
            s.fn is not None for s in effective_spec.stages if s.kind not in {"collate", "transfer"}
        )
        and effective_spec.source_fn is not None
    ):
        instrumented_ds = StagedDataset(
            effective_spec,
            length=map_dataset_length(active_dataset),
            emit_stage_timings=True,
        )
        profile_template = LoaderTemplate(
            dataset=instrumented_ds,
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
        profile_loader = profile_template.build(loader_config, isolate=True)
    else:
        profile_loader = template.build(loader_config, isolate=True)

    profile_result = run_profile(
        dataloader=profile_loader,
        device=device,
        mode=mode,
        epochs=epochs,
        training_step_factory=training_step_factory,
        max_batches=max_batches,
        instrument_stages=True,
        planned_epochs=planned_epochs,
        seed=seed,
        sample_count_fn=sample_count_fn,
    )

    dataset_size = map_dataset_length(active_dataset)
    expected_batches = template.expected_batches()
    batch_sz = template.batch_size

    # Extract stage costs and project full-epoch processing time
    stage_breakdown = profile_result.stages
    stage_costs_dict: dict[str, dict[str, Any]] = {
        name: metrics.to_dict() for name, metrics in stage_breakdown.stages.items()
    }

    measured_epochs = max(1, profile_result.metrics.measured_epochs)
    measured_batches = max(1, profile_result.metrics.total_batches)
    batches_per_epoch_measured = max(1.0, measured_batches / measured_epochs)
    scale_to_epoch = expected_batches / batches_per_epoch_measured

    # Baseline epoch data-loading wall time projected from steady-state fetch latency
    med_fetch_s = profile_result.metrics.fetch_latency.median_s
    if med_fetch_s is not None and med_fetch_s > 0.0:
        baseline_epoch_proc_s = med_fetch_s * expected_batches
    else:
        steady_s = profile_result.metrics.lifecycle.total_steady_elapsed_s / measured_epochs
        baseline_epoch_proc_s = steady_s * scale_to_epoch

    # Estimate cacheable prefix cost per epoch
    cacheable_prefix_epoch_s = 0.0
    if effective_spec is not None and effective_spec.deterministic_prefix():
        prefix_names = {f"pipeline:{s.name}" for s in effective_spec.deterministic_prefix()}
        measured_prefix_s = 0.0
        for pname in prefix_names:
            entry = stage_breakdown.stages.get(pname)
            if entry is not None:
                measured_prefix_s += entry.cumulative_worker_time_s
        # Include storage read time if first deterministic stage consumes raw source
        storage_entry = stage_breakdown.stages.get("storage")
        if storage_entry is not None:
            measured_prefix_s += storage_entry.cumulative_worker_time_s
        worker_div = max(1, loader_config.num_workers)
        if measured_prefix_s > 0.0:
            per_ep_prefix_s = (measured_prefix_s / measured_epochs) / worker_div
            cacheable_prefix_epoch_s = min(
                baseline_epoch_proc_s,
                per_ep_prefix_s * scale_to_epoch,
            )
        else:
            # Fallback if stage timings were unavailable: conservative 0.0 (never fabricate!)
            cacheable_prefix_epoch_s = 0.0

    # Estimate sample footprint only with minimal probing (avoid redundant expensive stage work)
    est_sample_bytes = (
        _estimate_sample_bytes_from_dataset(active_dataset, spec=effective_spec, probe_samples=2)
        if planned_epochs > 1 or effective_spec is None
        else None
    )
    est_dataset_bytes = (est_sample_bytes * dataset_size) if est_sample_bytes is not None else None

    dwf = profile_result.metrics.data_wait_fraction
    primary_bn = profile_result.bottlenecks.primary.classification

    findings: list[PipelineFinding] = []
    recommendations: list[PipelineRecommendation] = []
    limitations: list[str] = list(profile_result.bottlenecks.limitations)

    if not profile_result.metrics.full_epoch:
        limitations.append(
            f"Analysis measured {measured_batches}/{expected_batches} batches; full-epoch "
            "processing costs are linear projections subject to representativeness limits."
        )
    if mode == "loader":
        limitations.append(
            "Loader-only mode does not measure model compute or GPU overlap; verify with "
            "mode='training' before assuming faster data loading reduces end-to-end training time."
        )
    if effective_spec is None:
        limitations.append(
            "No DatasetPipelineSpec was provided; stage determinism and cache eligibility are "
            "unknown, so APDO will not recommend automatic sample caching."
        )

    # 1. Compute-bound negative finding
    is_compute_bound = dwf is not None and dwf < COMPUTE_BOUND_DATA_WAIT_THRESHOLD
    if is_compute_bound:
        findings.append(
            PipelineFinding(
                kind="compute_bound_pipeline",
                severity="info",
                confidence="high",
                summary=(
                    f"Training is compute-bound (data_wait_fraction={dwf * 100:.1f}%); "
                    "dataset pipeline optimization is unlikely to speed up training."
                ),
                evidence={"data_wait_fraction": dwf, "primary_bottleneck": primary_bn},
            )
        )
        recommendations.append(
            PipelineRecommendation(
                strategy="none",
                reason="Retain current dataset pipeline; GPU/model compute dominates wall time.",
                evidence={"data_wait_fraction": dwf},
                estimated_cost_note=(
                    "Avoids unnecessary RAM/disk usage and cache population overhead."
                ),
            )
        )

    # 2. Dominant pipeline stage findings (storage, decode, transform, collate)
    for stage_key, finding_kind, label in (
        ("storage", "storage_bottleneck", "Storage read"),
        ("decode", "expensive_decode", "File/media decoding"),
        ("transform", "excessive_preprocessing", "CPU preprocessing"),
    ):
        entry = stage_breakdown.stages.get(stage_key)
        if entry is not None and (entry.share_of_instrumented_work or 0.0) >= 0.35:
            share_pct = (entry.share_of_instrumented_work or 0.0) * 100.0
            obs_ms = entry.cumulative_worker_time_s * 1000.0
            findings.append(
                PipelineFinding(
                    kind=finding_kind,
                    severity="high"
                    if (entry.share_of_instrumented_work or 0.0) >= 0.55
                    else "medium",
                    confidence="high",
                    summary=(
                        f"{label} accounts for {share_pct:.1f}% of instrumented pipeline work "
                        f"({obs_ms:.1f} ms observed)."
                    ),
                    evidence=entry.to_dict(),
                )
            )

    # 3. Repeated deterministic work & cache reuse opportunity
    if effective_spec is not None:
        cache_ok, cache_reason = effective_spec.supports_caching()
        prefix_share = (
            (cacheable_prefix_epoch_s / baseline_epoch_proc_s)
            if baseline_epoch_proc_s > 1e-9
            else 0.0
        )
        if cache_ok and cacheable_prefix_epoch_s > 0.0 and prefix_share >= 0.25:
            prefix_names_str = ", ".join(s.name for s in effective_spec.deterministic_prefix())
            findings.append(
                PipelineFinding(
                    kind="repeated_deterministic_work",
                    severity="high" if prefix_share >= 0.50 else "medium",
                    confidence="high",
                    summary=(
                        f"Declared deterministic prefix ({prefix_names_str}) accounts for "
                        f"~{prefix_share * 100:.1f}% of epoch loading time "
                        f"(~{cacheable_prefix_epoch_s:.3f}s/epoch)."
                    ),
                    evidence={
                        "deterministic_prefix": [
                            s.name for s in effective_spec.deterministic_prefix()
                        ],
                        "cacheable_prefix_epoch_s": cacheable_prefix_epoch_s,
                        "prefix_share": prefix_share,
                    },
                )
            )
            if not is_compute_bound and est_sample_bytes is not None:
                hit_rate, cap_samples, hit_note = estimate_cache_hit_rate(
                    dataset_size=dataset_size,
                    sample_bytes=est_sample_bytes,
                    max_cache_bytes=max_cache_bytes,
                    loader_config=loader_config,
                    planned_epochs=planned_epochs,
                )
                if hit_rate >= 0.25 and planned_epochs > 1:
                    findings.append(
                        PipelineFinding(
                            kind="cache_reuse_opportunity",
                            severity="high" if hit_rate >= 0.80 else "medium",
                            confidence="medium"
                            if not profile_result.metrics.full_epoch
                            else "high",
                            summary=(
                                f"Bounded deterministic caching can achieve ~{hit_rate * 100:.1f}% "
                                f"warm-epoch hit rate across {planned_epochs} planned epochs "
                                f"({hit_note})."
                            ),
                            evidence={
                                "estimated_hit_rate": hit_rate,
                                "capacity_samples": cap_samples,
                                "dataset_size": dataset_size,
                                "estimated_dataset_bytes": est_dataset_bytes,
                            },
                        )
                    )
                    max_mib = max_cache_bytes / (1024**2)
                    ds_mib = (est_dataset_bytes or 0) / (1024**2)
                    recommendations.append(
                        PipelineRecommendation(
                            strategy="memory_cache",
                            reason=(
                                f"Cache deterministic prefix ({prefix_names_str}) "
                                f"in bounded RAM (<= {max_mib:.1f} MiB/process)."
                            ),
                            evidence={
                                "estimated_hit_rate": hit_rate,
                                "cacheable_prefix_epoch_s": cacheable_prefix_epoch_s,
                                "planned_epochs": planned_epochs,
                            },
                            estimated_cost_note=(
                                f"Estimated dataset cache footprint: {ds_mib:.1f} MiB "
                                f"(x{max(1, loader_config.num_workers)} worker replication)."
                            ),
                            caveats=(
                                "Post-cache stages remain uncached and run freshly each epoch.",
                                (
                                    "Requires persistent_workers=True or num_workers=0 for "
                                    "multi-epoch in-memory reuse."
                                ),
                            ),
                        )
                    )
                else:
                    findings.append(
                        PipelineFinding(
                            kind="memory_constraint",
                            severity="medium",
                            confidence="medium",
                            summary=f"In-memory deterministic caching is constrained: {hit_note}",
                            evidence={
                                "estimated_hit_rate": hit_rate,
                                "max_cache_bytes": max_cache_bytes,
                                "estimated_dataset_bytes": est_dataset_bytes,
                            },
                        )
                    )
        elif not cache_ok:
            limitations.append(f"Deterministic caching ineligible: {cache_reason}")

        # 4. Batched retrieval opportunity
        batched_ok, _ = effective_spec.supports_batched_retrieval()
        if batched_ok and not is_compute_bound:
            findings.append(
                PipelineFinding(
                    kind="batched_retrieval_opportunity",
                    severity="medium",
                    confidence="medium",
                    summary=(
                        "Pipeline declares explicit batch-aware retrieval (batched_source_fn / "
                        "stage batched_fn), which can reduce per-sample Python call overhead."
                    ),
                    evidence={
                        "has_batched_source_fn": effective_spec.batched_source_fn is not None,
                        "batched_stages": [
                            s.name for s in effective_spec.stages if s.batched_fn is not None
                        ],
                    },
                )
            )
            recommendations.append(
                PipelineRecommendation(
                    strategy="batched_retrieval",
                    reason=(
                        "Evaluate explicit __getitems__ batched retrieval via optimize_pipeline()."
                    ),
                    evidence={"batch_size": batch_sz},
                    estimated_cost_note=(
                        "Minimal memory overhead; requires paired validation to confirm gain."
                    ),
                )
            )

    # 5. High per-sample Python call overhead signal (even without spec)
    getitem_entry = stage_breakdown.stages.get("dataset_getitem")
    collate_entry = stage_breakdown.stages.get("collate")
    if (
        getitem_entry is not None
        and getitem_entry.call_count >= 128
        and (getitem_entry.mean_per_call_s or 0.0) < 0.0005
        and collate_entry is not None
        and (collate_entry.share_of_instrumented_work or 0.0) >= 0.25
    ):
        gi_us = (getitem_entry.mean_per_call_s or 0.0) * 1e6
        col_pct = (collate_entry.share_of_instrumented_work or 0.0) * 100.0
        findings.append(
            PipelineFinding(
                kind="high_per_sample_overhead",
                severity="medium",
                confidence="medium",
                summary=(
                    f"Per-sample __getitem__ is very fast ({gi_us:.1f} us/sample) while "
                    f"collation takes {col_pct:.1f}% of work; explicit batched retrieval "
                    "may reduce Python call and collation overhead."
                ),
                evidence={
                    "getitem_mean_us": gi_us,
                    "collate_share": collate_entry.share_of_instrumented_work,
                },
            )
        )

    # 6. Host memory pressure check
    _, avail_mem = system_memory_bytes()
    if est_dataset_bytes is not None and avail_mem is not None:
        n_procs = max(1, loader_config.num_workers)
        replicated_bytes = est_dataset_bytes * n_procs
        if replicated_bytes > int(avail_mem * 0.50):
            rep_mib = replicated_bytes / (1024**2)
            avail_mib = avail_mem / (1024**2)
            findings.append(
                PipelineFinding(
                    kind="memory_constraint",
                    severity="high",
                    confidence="medium",
                    summary=(
                        f"Full dataset cache replicated across {n_procs} process(es) "
                        f"(~{rep_mib:.1f} MiB) exceeds 50% of currently available host RAM "
                        f"(~{avail_mib:.1f} MiB)."
                    ),
                    evidence={
                        "estimated_dataset_bytes": est_dataset_bytes,
                        "replicated_bytes": replicated_bytes,
                        "available_host_memory_bytes": avail_mem,
                    },
                )
            )

    if not recommendations:
        recommendations.append(
            PipelineRecommendation(
                strategy="none",
                reason="No dataset pipeline optimization is clearly justified by current evidence.",
                evidence={"primary_bottleneck": primary_bn},
                estimated_cost_note="Zero cache memory or pipeline reconstruction overhead.",
            )
        )

    analysis_cost_s = max(0.0, _clock() - t0)
    return PipelineAnalysis(
        schema_version=PIPELINE_SCHEMA_VERSION,
        apdo_version=__version__,
        created_at=datetime.now(timezone.utc).isoformat(),
        mode=mode,
        dataset_size=dataset_size,
        batch_size=batch_sz,
        expected_batches=expected_batches,
        loader_config=loader_config,
        pipeline_spec=effective_spec,
        primary_bottleneck=primary_bn,
        data_wait_fraction=dwf,
        estimated_sample_bytes=est_sample_bytes,
        estimated_dataset_bytes=est_dataset_bytes,
        baseline_epoch_processing_s=baseline_epoch_proc_s,
        cacheable_prefix_epoch_s=cacheable_prefix_epoch_s,
        stage_costs=stage_costs_dict,
        findings=tuple(findings),
        recommendations=tuple(recommendations),
        limitations=tuple(limitations),
        analysis_cost_s=analysis_cost_s,
        profile_result=profile_result,
    )
