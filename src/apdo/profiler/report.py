from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from apdo._version import __version__
from apdo.config import LoaderConfig
from apdo.lifecycle import FullEpochProjection
from apdo.profiler.diagnostics import BottleneckReport, ProfileRecommendation
from apdo.profiler.instrumentation import StageBreakdown
from apdo.profiler.resources import ResourceSummary
from apdo.profiler.stats import BatchLatencyStats
from apdo.resources import EnvironmentInfo

PROFILER_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class LifecycleSpan:
    name: str
    epoch_index: int | None
    start_offset_s: float
    duration_s: float
    category: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "epoch_index": self.epoch_index,
            "start_offset_s": self.start_offset_s,
            "duration_s": self.duration_s,
            "category": self.category,
        }


@dataclass(frozen=True, slots=True)
class TimelineEvent:
    epoch_index: int
    batch_index: int
    samples: int
    start_offset_s: float
    fetch_s: float
    transfer_s: float | None
    step_s: float | None
    total_s: float
    transfer_device_s: float | None = None
    step_device_s: float | None = None
    worker_id: int | None = None
    worker_pid: int | None = None
    slow: bool = False
    stages: Mapping[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_index": self.epoch_index,
            "batch_index": self.batch_index,
            "samples": self.samples,
            "start_offset_s": self.start_offset_s,
            "fetch_s": self.fetch_s,
            "transfer_s": self.transfer_s,
            "step_s": self.step_s,
            "total_s": self.total_s,
            "transfer_device_s": self.transfer_device_s,
            "step_device_s": self.step_device_s,
            "worker_id": self.worker_id,
            "worker_pid": self.worker_pid,
            "slow": self.slow,
            "stages": dict(self.stages) if self.stages is not None else None,
        }


@dataclass(frozen=True, slots=True)
class PipelineTimeline:
    clock_domain: str
    clock_units: str
    total_batches_observed: int
    stored_batches: int
    truncated: bool
    max_timeline_batches: int
    lifecycle_spans: tuple[LifecycleSpan, ...]
    batch_events: tuple[TimelineEvent, ...]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clock_domain": self.clock_domain,
            "clock_units": self.clock_units,
            "total_batches_observed": self.total_batches_observed,
            "stored_batches": self.stored_batches,
            "truncated": self.truncated,
            "max_timeline_batches": self.max_timeline_batches,
            "lifecycle_spans": [span.to_dict() for span in self.lifecycle_spans],
            "batch_events": [event.to_dict() for event in self.batch_events],
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class EpochProfile:
    epoch_index: int
    iterator_init_s: float
    first_batch_s: float
    startup_s: float
    steady_elapsed_s: float
    cycle_wall_s: float
    shutdown_s: float
    batches: int
    samples: int
    steady_samples: int
    sustained_throughput_samples_per_s: float | None
    amortized_throughput_samples_per_s: float | None
    full_epoch: bool
    worker_pids: tuple[int, ...]
    worker_pids_persisted: bool | None
    data_wait_s: float
    transfer_s: float | None
    transfer_device_s: float | None
    transfer_bytes: int | None
    cuda_execution_s: float | None
    step_wall_s: float | None
    end_rss_bytes: int | None
    batch_latency: BatchLatencyStats
    fetch_latency: BatchLatencyStats

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_index": self.epoch_index,
            "iterator_init_s": self.iterator_init_s,
            "first_batch_s": self.first_batch_s,
            "startup_s": self.startup_s,
            "steady_elapsed_s": self.steady_elapsed_s,
            "cycle_wall_s": self.cycle_wall_s,
            "shutdown_s": self.shutdown_s,
            "batches": self.batches,
            "samples": self.samples,
            "steady_samples": self.steady_samples,
            "sustained_throughput_samples_per_s": self.sustained_throughput_samples_per_s,
            "amortized_throughput_samples_per_s": self.amortized_throughput_samples_per_s,
            "full_epoch": self.full_epoch,
            "worker_pids": list(self.worker_pids),
            "worker_pids_persisted": self.worker_pids_persisted,
            "data_wait_s": self.data_wait_s,
            "transfer_s": self.transfer_s,
            "transfer_device_s": self.transfer_device_s,
            "transfer_bytes": self.transfer_bytes,
            "cuda_execution_s": self.cuda_execution_s,
            "step_wall_s": self.step_wall_s,
            "end_rss_bytes": self.end_rss_bytes,
            "batch_latency": self.batch_latency.to_dict(),
            "fetch_latency": self.fetch_latency.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class LifecycleBreakdown:
    construction_s: float | None
    training_setup_s: float | None
    first_epoch_iterator_init_s: float
    first_epoch_first_batch_s: float
    first_epoch_startup_s: float
    first_epoch_wall_s: float
    subsequent_epoch_mean_wall_s: float | None
    subsequent_epoch_transition_mean_s: float | None
    first_vs_subsequent_delta_s: float | None
    total_iterator_init_s: float
    total_first_batch_s: float
    total_steady_elapsed_s: float
    total_worker_shutdown_s: float
    loader_cleanup_s: float | None
    total_trial_wall_s: float
    startup_and_teardown_fraction: float | None
    worker_pids_persisted: bool | None
    persistent_workers_configured: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "construction_s": self.construction_s,
            "training_setup_s": self.training_setup_s,
            "first_epoch_iterator_init_s": self.first_epoch_iterator_init_s,
            "first_epoch_first_batch_s": self.first_epoch_first_batch_s,
            "first_epoch_startup_s": self.first_epoch_startup_s,
            "first_epoch_wall_s": self.first_epoch_wall_s,
            "subsequent_epoch_mean_wall_s": self.subsequent_epoch_mean_wall_s,
            "subsequent_epoch_transition_mean_s": self.subsequent_epoch_transition_mean_s,
            "first_vs_subsequent_delta_s": self.first_vs_subsequent_delta_s,
            "total_iterator_init_s": self.total_iterator_init_s,
            "total_first_batch_s": self.total_first_batch_s,
            "total_steady_elapsed_s": self.total_steady_elapsed_s,
            "total_worker_shutdown_s": self.total_worker_shutdown_s,
            "loader_cleanup_s": self.loader_cleanup_s,
            "total_trial_wall_s": self.total_trial_wall_s,
            "startup_and_teardown_fraction": self.startup_and_teardown_fraction,
            "worker_pids_persisted": self.worker_pids_persisted,
            "persistent_workers_configured": self.persistent_workers_configured,
        }


@dataclass(frozen=True, slots=True)
class ProfileMetrics:
    total_batches: int
    total_samples: int
    steady_samples: int
    measured_epochs: int
    expected_batches: int | None
    full_epoch: bool
    coverage_ratio: float | None
    sustained_throughput_samples_per_s: float | None
    amortized_throughput_samples_per_s: float | None
    batch_latency: BatchLatencyStats
    fetch_latency: BatchLatencyStats
    transfer_latency: BatchLatencyStats | None
    step_latency: BatchLatencyStats | None
    step_device_latency: BatchLatencyStats | None
    data_wait_s: float | None
    data_wait_fraction: float | None
    transfer_s: float | None
    transfer_fraction: float | None
    transfer_device_s: float | None
    transfer_bytes: int | None
    transfer_active: bool
    cuda_execution_s: float | None
    step_wall_s: float | None
    trial_elapsed_s: float
    profiling_duration_s: float
    epochs: tuple[EpochProfile, ...]
    lifecycle: LifecycleBreakdown
    lifecycle_projection: FullEpochProjection | None
    representativeness: Mapping[str, Any]
    torch_profiler_summary: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_batches": self.total_batches,
            "total_samples": self.total_samples,
            "steady_samples": self.steady_samples,
            "measured_epochs": self.measured_epochs,
            "expected_batches": self.expected_batches,
            "full_epoch": self.full_epoch,
            "coverage_ratio": self.coverage_ratio,
            "sustained_throughput_samples_per_s": self.sustained_throughput_samples_per_s,
            "amortized_throughput_samples_per_s": self.amortized_throughput_samples_per_s,
            "batch_latency": self.batch_latency.to_dict(),
            "fetch_latency": self.fetch_latency.to_dict(),
            "transfer_latency": (
                self.transfer_latency.to_dict() if self.transfer_latency is not None else None
            ),
            "step_latency": (
                self.step_latency.to_dict() if self.step_latency is not None else None
            ),
            "step_device_latency": (
                self.step_device_latency.to_dict() if self.step_device_latency is not None else None
            ),
            "data_wait_s": self.data_wait_s,
            "data_wait_fraction": self.data_wait_fraction,
            "transfer_s": self.transfer_s,
            "transfer_fraction": self.transfer_fraction,
            "transfer_device_s": self.transfer_device_s,
            "transfer_bytes": self.transfer_bytes,
            "transfer_active": self.transfer_active,
            "cuda_execution_s": self.cuda_execution_s,
            "step_wall_s": self.step_wall_s,
            "trial_elapsed_s": self.trial_elapsed_s,
            "profiling_duration_s": self.profiling_duration_s,
            "epochs": [item.to_dict() for item in self.epochs],
            "lifecycle": self.lifecycle.to_dict(),
            "lifecycle_projection": (
                self.lifecycle_projection.to_dict()
                if self.lifecycle_projection is not None
                else None
            ),
            "representativeness": dict(self.representativeness),
            "torch_profiler_summary": (
                dict(self.torch_profiler_summary)
                if self.torch_profiler_summary is not None
                else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ProfileComparison:
    comparable: bool
    incompatibility_reasons: tuple[str, ...]
    before_config: LoaderConfig
    after_config: LoaderConfig
    mode: str
    scope: str
    sustained_throughput_delta_percent: float | None
    amortized_throughput_delta_percent: float | None
    median_batch_latency_delta_percent: float | None
    p95_batch_latency_delta_percent: float | None
    first_batch_latency_delta_percent: float | None
    trial_duration_delta_s: float | None
    trial_duration_delta_percent: float | None
    parent_peak_rss_delta_bytes: int | None
    aggregate_rss_delta_bytes: int | None
    before_primary_bottleneck: str
    after_primary_bottleneck: str
    bottleneck_changed: bool
    statistically_validated: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparable": self.comparable,
            "incompatibility_reasons": list(self.incompatibility_reasons),
            "before_config": self.before_config.to_dict(),
            "after_config": self.after_config.to_dict(),
            "mode": self.mode,
            "scope": self.scope,
            "sustained_throughput_delta_percent": self.sustained_throughput_delta_percent,
            "amortized_throughput_delta_percent": self.amortized_throughput_delta_percent,
            "median_batch_latency_delta_percent": self.median_batch_latency_delta_percent,
            "p95_batch_latency_delta_percent": self.p95_batch_latency_delta_percent,
            "first_batch_latency_delta_percent": self.first_batch_latency_delta_percent,
            "trial_duration_delta_s": self.trial_duration_delta_s,
            "trial_duration_delta_percent": self.trial_duration_delta_percent,
            "parent_peak_rss_delta_bytes": self.parent_peak_rss_delta_bytes,
            "aggregate_rss_delta_bytes": self.aggregate_rss_delta_bytes,
            "before_primary_bottleneck": self.before_primary_bottleneck,
            "after_primary_bottleneck": self.after_primary_bottleneck,
            "bottleneck_changed": self.bottleneck_changed,
            "statistically_validated": self.statistically_validated,
            "note": self.note,
        }

    def summary(self) -> str:
        lines = [
            f"APDO Profile Comparison ({'comparable' if self.comparable else 'NOT comparable'})",
            f"  before: {self.before_config.describe()}",
            f"  after:  {self.after_config.describe()}",
        ]
        if not self.comparable:
            lines.append("  incompatibility:")
            for reason in self.incompatibility_reasons:
                lines.append(f"    - {reason}")
            lines.append(f"  note: {self.note}")
            return "\n".join(lines)
        if self.sustained_throughput_delta_percent is not None:
            lines.append(f"  sustained throughput: {self.sustained_throughput_delta_percent:+.1f}%")
        if self.amortized_throughput_delta_percent is not None:
            lines.append(f"  amortized throughput: {self.amortized_throughput_delta_percent:+.1f}%")
        if self.median_batch_latency_delta_percent is not None:
            lines.append(f"  median batch latency: {self.median_batch_latency_delta_percent:+.1f}%")
        if self.p95_batch_latency_delta_percent is not None:
            lines.append(f"  p95 batch latency:    {self.p95_batch_latency_delta_percent:+.1f}%")
        if self.first_batch_latency_delta_percent is not None:
            lines.append(f"  first-batch latency:  {self.first_batch_latency_delta_percent:+.1f}%")
        if self.trial_duration_delta_s is not None:
            pct = (
                f" ({self.trial_duration_delta_percent:+.1f}%)"
                if self.trial_duration_delta_percent is not None
                else ""
            )
            lines.append(f"  trial duration delta: {self.trial_duration_delta_s:+.4f} s{pct}")
        if self.aggregate_rss_delta_bytes is not None:
            lines.append(
                f"  aggregate RSS delta:  {self.aggregate_rss_delta_bytes / (1024 * 1024):+.1f} MiB"
            )
        lines.append(
            f"  bottleneck: {self.before_primary_bottleneck} -> {self.after_primary_bottleneck}"
        )
        lines.append(f"  note: {self.note}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ProfileResult:
    config: LoaderConfig
    mode: str
    scope: str
    device: str
    timing_profile: str
    batch_size: int | None
    dataset_size: int
    metrics: ProfileMetrics
    bottlenecks: BottleneckReport
    recommendations: tuple[ProfileRecommendation, ...]
    resource_usage: ResourceSummary
    timeline: PipelineTimeline
    stages: StageBreakdown
    environment: EnvironmentInfo
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    started_at: datetime
    duration_s: float
    integration: Mapping[str, Any] | None = None
    schema_version: str = PROFILER_SCHEMA_VERSION
    version: str = __version__

    def suggest_optimize_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "device": self.device,
            "mode": self.mode,
            "search_strategy": "efficient",
        }
        if self.metrics.measured_epochs > 1:
            kwargs["epochs"] = self.metrics.measured_epochs
        if self.metrics.full_epoch:
            kwargs["max_batches"] = None
        else:
            kwargs["max_batches"] = self.metrics.epochs[0].batches if self.metrics.epochs else 100
        if self.bottlenecks.classification == "worker_startup_bound":
            kwargs["selection_metric"] = "amortized"
        if "memory_constrained" in self.bottlenecks.all_classifications():
            kwargs["max_workers"] = max(1, min(self.config.num_workers, 2))
        return kwargs

    def summary(self) -> str:
        m = self.metrics
        b = m.batch_latency
        lc = m.lifecycle
        cov = f"{m.coverage_ratio * 100.0:.1f}%" if m.coverage_ratio is not None else "unknown"
        lines = [
            f"APDO Profile Summary (v{self.version}, schema {self.schema_version})",
            f"  mode: {self.mode} (scope: {self.scope}); device: {self.device}; "
            f"timing: {self.timing_profile}",
            f"  config: {self.config.describe()}",
            f"  work: {m.total_batches} batch(es), {m.total_samples} sample(s) "
            f"across {m.measured_epochs} epoch(s) (full_epoch={m.full_epoch}, coverage={cov})",
        ]
        if m.sustained_throughput_samples_per_s is not None:
            lines.append(
                f"  sustained throughput: {m.sustained_throughput_samples_per_s:,.1f} samples/s"
            )
        if m.amortized_throughput_samples_per_s is not None:
            lines.append(
                f"  amortized throughput: {m.amortized_throughput_samples_per_s:,.1f} samples/s"
            )
        if b.median_s is not None and b.p95_s is not None:
            p99_str = f", p99={b.p99_s * 1000.0:.2f} ms" if b.p99_s is not None else ""
            lines.append(
                f"  batch latency: median={b.median_s * 1000.0:.2f} ms, "
                f"p90={(b.p90_s or 0.0) * 1000.0:.2f} ms, "
                f"p95={b.p95_s * 1000.0:.2f} ms{p99_str}, "
                f"slow={b.slow_batch_count}/{b.count}"
            )
        lines.extend(
            [
                f"  lifecycle: first_batch={lc.first_epoch_first_batch_s * 1000.0:.2f} ms, "
                f"startup={lc.first_epoch_startup_s * 1000.0:.2f} ms, "
                f"shutdown={lc.total_worker_shutdown_s * 1000.0:.2f} ms, "
                f"trial_wall={lc.total_trial_wall_s:.4f} s",
                f"  profiling cost: {self.duration_s:.4f} s",
            ]
        )
        if m.data_wait_fraction is not None:
            lines.append(f"  data wait share: {m.data_wait_fraction * 100.0:.1f}%")
        if m.transfer_fraction is not None:
            lines.append(f"  H2D transfer share: {m.transfer_fraction * 100.0:.1f}%")
        if self.stages.instrumented and self.stages.stages:
            stage_parts = [
                f"{name}={item.cumulative_worker_time_s * 1000.0:.1f} ms "
                f"({(item.share_of_instrumented_work or 0.0) * 100.0:.0f}%)"
                for name, item in self.stages.stages.items()
            ]
            lines.append(f"  instrumented stages (cumulative): {', '.join(stage_parts)}")

        res = self.resource_usage
        mem_parts: list[str] = []
        if res.parent_peak_rss_bytes is not None:
            mem_parts.append(f"parent_rss={res.parent_peak_rss_bytes / (1024 * 1024):.1f} MiB")
        if res.worker_peak_rss_sum_bytes is not None:
            mem_parts.append(
                f"workers_rss_sum={res.worker_peak_rss_sum_bytes / (1024 * 1024):.1f} MiB "
                f"({res.worker_count_observed} worker(s))"
            )
        if (
            res.cuda_memory is not None
            and res.cuda_memory.available
            and res.cuda_memory.peak_allocated_observed_bytes is not None
        ):
            cuda_mib = res.cuda_memory.peak_allocated_observed_bytes / (1024 * 1024)
            mem_parts.append(f"cuda_alloc={cuda_mib:.1f} MiB")
        if mem_parts:
            lines.append(f"  resources: {', '.join(mem_parts)}")

        primary = self.bottlenecks.primary
        lines.extend(
            [
                "",
                "Bottleneck diagnosis",
                f"  primary: {primary.classification} "
                f"(confidence: {primary.confidence}, scope: {primary.scope})",
            ]
        )
        for sec in self.bottlenecks.secondary:
            lines.append(f"  secondary: {sec.classification} (confidence: {sec.confidence})")
        if self.bottlenecks.unobserved_phases:
            lines.append(f"  unobserved phases: {', '.join(self.bottlenecks.unobserved_phases)}")

        if self.recommendations:
            lines.append("")
            lines.append("Recommendations")
            for rec in self.recommendations:
                lines.append(f"  - [{rec.confidence}] {rec.action}: {rec.reason}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_type": "apdo_profile",
            "schema_version": self.schema_version,
            "apdo_version": self.version,
            "started_at_utc": self.started_at.isoformat(),
            "duration_s": self.duration_s,
            "mode": self.mode,
            "scope": self.scope,
            "device": self.device,
            "timing_profile": self.timing_profile,
            "batch_size": self.batch_size,
            "dataset_size": self.dataset_size,
            "config": self.config.to_dict(),
            "environment": self.environment.to_dict(),
            "metrics": self.metrics.to_dict(),
            "stages": self.stages.to_dict(),
            "resource_usage": self.resource_usage.to_dict(),
            "bottlenecks": self.bottlenecks.to_dict(),
            "recommendations": [item.to_dict() for item in self.recommendations],
            "timeline": self.timeline.to_dict(),
            "integration": dict(self.integration) if self.integration is not None else None,
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps(
            self.to_dict(),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_chrome_trace(self, path: str | Path | None = None) -> str:
        pid = self.resource_usage.parent_pid
        events: list[dict[str, Any]] = [
            {
                "name": "process_name",
                "ph": "M",
                "pid": pid,
                "tid": 0,
                "args": {"name": f"apdo-profile ({self.mode}, {self.device})"},
            },
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": 1,
                "args": {"name": "lifecycle"},
            },
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": 2,
                "args": {"name": "dataloader_fetch"},
            },
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": 3,
                "args": {"name": "host_to_device_transfer"},
            },
            {
                "name": "thread_name",
                "ph": "M",
                "pid": pid,
                "tid": 4,
                "args": {"name": "training_step_wall"},
            },
        ]
        for span in self.timeline.lifecycle_spans:
            events.append(
                {
                    "name": span.name,
                    "cat": span.category,
                    "ph": "X",
                    "ts": round(span.start_offset_s * 1_000_000.0, 3),
                    "dur": round(max(0.0, span.duration_s) * 1_000_000.0, 3),
                    "pid": pid,
                    "tid": 1,
                    "args": {"epoch_index": span.epoch_index},
                }
            )
        for ev in self.timeline.batch_events:
            base_us = ev.start_offset_s * 1_000_000.0
            fetch_us = max(0.0, ev.fetch_s) * 1_000_000.0
            events.append(
                {
                    "name": f"fetch_e{ev.epoch_index}_b{ev.batch_index}",
                    "cat": "fetch",
                    "ph": "X",
                    "ts": round(base_us, 3),
                    "dur": round(fetch_us, 3),
                    "pid": pid,
                    "tid": 2,
                    "args": {
                        "epoch_index": ev.epoch_index,
                        "batch_index": ev.batch_index,
                        "samples": ev.samples,
                        "worker_id": ev.worker_id,
                        "worker_pid": ev.worker_pid,
                        "slow": ev.slow,
                    },
                }
            )
            cursor_us = base_us + fetch_us
            if ev.transfer_s is not None and ev.transfer_s > 0.0:
                transfer_us = ev.transfer_s * 1_000_000.0
                events.append(
                    {
                        "name": f"transfer_e{ev.epoch_index}_b{ev.batch_index}",
                        "cat": "transfer",
                        "ph": "X",
                        "ts": round(cursor_us, 3),
                        "dur": round(transfer_us, 3),
                        "pid": pid,
                        "tid": 3,
                        "args": {
                            "epoch_index": ev.epoch_index,
                            "batch_index": ev.batch_index,
                            "transfer_device_s": ev.transfer_device_s,
                        },
                    }
                )
                cursor_us += transfer_us
            if ev.step_s is not None and ev.step_s > 0.0:
                step_us = ev.step_s * 1_000_000.0
                events.append(
                    {
                        "name": f"step_e{ev.epoch_index}_b{ev.batch_index}",
                        "cat": "training_step",
                        "ph": "X",
                        "ts": round(cursor_us, 3),
                        "dur": round(step_us, 3),
                        "pid": pid,
                        "tid": 4,
                        "args": {
                            "epoch_index": ev.epoch_index,
                            "batch_index": ev.batch_index,
                            "step_device_s": ev.step_device_s,
                        },
                    }
                )
        trace_obj = {
            "traceEvents": events,
            "displayTimeUnit": "ms",
            "otherData": {
                "generator": f"apdo {self.version}",
                "schema_version": self.schema_version,
                "clock_domain": self.timeline.clock_domain,
                "clock_units": "microseconds_relative_to_trial_start",
                "truncated": self.timeline.truncated,
                "note": (
                    "Contains only host-observed perf_counter spans from the parent process. "
                    "CUDA device event durations are stored in event args and are not merged "
                    "onto the host clock timeline."
                ),
            },
        }
        payload = json.dumps(trace_obj, indent=2, ensure_ascii=False, allow_nan=False)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_html(
        self,
        path: str | Path | None = None,
        *,
        comparison: ProfileComparison | None = None,
    ) -> str:
        rendered = _render_profile_html(self, comparison=comparison)
        if path is not None:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(rendered, encoding="utf-8")
        return rendered


def compare_profiles(
    before: ProfileResult,
    after: ProfileResult,
) -> ProfileComparison:
    reasons: list[str] = []
    if before.mode != after.mode:
        reasons.append(f"mode mismatch: before={before.mode!r}, after={after.mode!r}")
    if before.scope != after.scope:
        reasons.append(f"scope mismatch: before={before.scope!r}, after={after.scope!r}")
    if before.device != after.device:
        reasons.append(f"device mismatch: before={before.device!r}, after={after.device!r}")
    if before.dataset_size != after.dataset_size:
        reasons.append(
            f"dataset size mismatch: before={before.dataset_size}, after={after.dataset_size}"
        )
    if before.batch_size != after.batch_size:
        reasons.append(f"batch_size mismatch: before={before.batch_size}, after={after.batch_size}")
    if before.metrics.measured_epochs != after.metrics.measured_epochs:
        reasons.append(
            f"measured_epochs mismatch: before={before.metrics.measured_epochs}, "
            f"after={after.metrics.measured_epochs}"
        )
    if before.metrics.total_batches != after.metrics.total_batches:
        reasons.append(
            f"total_batches mismatch: before={before.metrics.total_batches}, "
            f"after={after.metrics.total_batches}"
        )
    if before.metrics.total_samples != after.metrics.total_samples:
        reasons.append(
            f"total_samples mismatch: before={before.metrics.total_samples}, "
            f"after={after.metrics.total_samples}"
        )

    comparable = not reasons
    if not comparable:
        return ProfileComparison(
            comparable=False,
            incompatibility_reasons=tuple(reasons),
            before_config=before.config,
            after_config=after.config,
            mode=before.mode,
            scope=before.scope,
            sustained_throughput_delta_percent=None,
            amortized_throughput_delta_percent=None,
            median_batch_latency_delta_percent=None,
            p95_batch_latency_delta_percent=None,
            first_batch_latency_delta_percent=None,
            trial_duration_delta_s=None,
            trial_duration_delta_percent=None,
            parent_peak_rss_delta_bytes=None,
            aggregate_rss_delta_bytes=None,
            before_primary_bottleneck=before.bottlenecks.classification,
            after_primary_bottleneck=after.bottlenecks.classification,
            bottleneck_changed=(
                before.bottlenecks.classification != after.bottlenecks.classification
            ),
            statistically_validated=False,
            note=(
                "Profiles are not directly comparable because their mode, device, or workload "
                "volume differed. Re-profile equivalent workloads before comparing."
            ),
        )

    def _pct_delta(old: float | None, new: float | None) -> float | None:
        if (
            old is None
            or new is None
            or not math.isfinite(old)
            or not math.isfinite(new)
            or old <= 0.0
        ):
            return None
        return ((new - old) / old) * 100.0

    dur_delta = after.metrics.trial_elapsed_s - before.metrics.trial_elapsed_s
    dur_pct = _pct_delta(before.metrics.trial_elapsed_s, after.metrics.trial_elapsed_s)
    parent_rss_delta = (
        after.resource_usage.parent_peak_rss_bytes - before.resource_usage.parent_peak_rss_bytes
        if (
            before.resource_usage.parent_peak_rss_bytes is not None
            and after.resource_usage.parent_peak_rss_bytes is not None
        )
        else None
    )
    agg_rss_delta = (
        after.resource_usage.aggregate_rss_upper_bound_bytes
        - before.resource_usage.aggregate_rss_upper_bound_bytes
        if (
            before.resource_usage.aggregate_rss_upper_bound_bytes is not None
            and after.resource_usage.aggregate_rss_upper_bound_bytes is not None
        )
        else None
    )

    return ProfileComparison(
        comparable=True,
        incompatibility_reasons=(),
        before_config=before.config,
        after_config=after.config,
        mode=before.mode,
        scope=before.scope,
        sustained_throughput_delta_percent=_pct_delta(
            before.metrics.sustained_throughput_samples_per_s,
            after.metrics.sustained_throughput_samples_per_s,
        ),
        amortized_throughput_delta_percent=_pct_delta(
            before.metrics.amortized_throughput_samples_per_s,
            after.metrics.amortized_throughput_samples_per_s,
        ),
        median_batch_latency_delta_percent=_pct_delta(
            before.metrics.batch_latency.median_s,
            after.metrics.batch_latency.median_s,
        ),
        p95_batch_latency_delta_percent=_pct_delta(
            before.metrics.batch_latency.p95_s,
            after.metrics.batch_latency.p95_s,
        ),
        first_batch_latency_delta_percent=_pct_delta(
            before.metrics.lifecycle.first_epoch_first_batch_s,
            after.metrics.lifecycle.first_epoch_first_batch_s,
        ),
        trial_duration_delta_s=dur_delta,
        trial_duration_delta_percent=dur_pct,
        parent_peak_rss_delta_bytes=parent_rss_delta,
        aggregate_rss_delta_bytes=agg_rss_delta,
        before_primary_bottleneck=before.bottlenecks.classification,
        after_primary_bottleneck=after.bottlenecks.classification,
        bottleneck_changed=(before.bottlenecks.classification != after.bottlenecks.classification),
        statistically_validated=False,
        note=(
            "Descriptive single-profile comparison only; not a statistically confirmed "
            "improvement. Use apdo.optimize() paired validation or repeated alternating runs "
            "to confirm gains."
        ),
    )


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_ms(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "n/a"
    return f"{seconds * 1000.0:.2f} ms"


def _fmt_s(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "n/a"
    return f"{seconds:.4f} s"


def _fmt_mib(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "n/a"
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def _fmt_pct(fraction: float | None) -> str:
    if fraction is None or not math.isfinite(fraction):
        return "n/a"
    return f"{fraction * 100.0:.1f}%"


def _safe_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _render_profile_html(
    result: ProfileResult,
    *,
    comparison: ProfileComparison | None = None,
) -> str:
    m = result.metrics
    b = m.batch_latency
    lc = m.lifecycle
    res = result.resource_usage
    env = result.environment
    primary = result.bottlenecks.primary

    # Compact interactive payload with strictly observed data
    interactive_data = {
        "schema_version": result.schema_version,
        "apdo_version": result.version,
        "mode": result.mode,
        "device": result.device,
        "config": result.config.to_dict(),
        "epochs": [ep.epoch_index for ep in m.epochs],
        "slow_threshold_ms": (
            round(b.slow_batch_threshold_s * 1000.0, 4)
            if b.slow_batch_threshold_s is not None
            else None
        ),
        "events": [
            {
                "e": ev.epoch_index,
                "b": ev.batch_index,
                "n": ev.samples,
                "total": round(ev.total_s * 1000.0, 4),
                "fetch": round(ev.fetch_s * 1000.0, 4),
                "transfer": round(ev.transfer_s * 1000.0, 4) if ev.transfer_s is not None else None,
                "step": round(ev.step_s * 1000.0, 4) if ev.step_s is not None else None,
                "slow": ev.slow,
                "wid": ev.worker_id,
                "wpid": ev.worker_pid,
            }
            for ev in result.timeline.batch_events
        ],
        "summary_export": {
            "config": result.config.to_dict(),
            "metrics": {
                "sustained_throughput_samples_per_s": m.sustained_throughput_samples_per_s,
                "amortized_throughput_samples_per_s": m.amortized_throughput_samples_per_s,
                "batch_latency": b.to_dict(),
                "lifecycle": lc.to_dict(),
            },
            "bottlenecks": result.bottlenecks.to_dict(),
            "recommendations": [r.to_dict() for r in result.recommendations],
        },
    }

    epoch_rows = []
    for ep in m.epochs:
        epoch_rows.append(
            "<tr>"
            f"<td>{ep.epoch_index}</td>"
            f"<td>{ep.batches}</td>"
            f"<td>{ep.samples}</td>"
            f"<td>{_fmt_ms(ep.iterator_init_s)}</td>"
            f"<td>{_fmt_ms(ep.first_batch_s)}</td>"
            f"<td>{_fmt_s(ep.steady_elapsed_s)}</td>"
            f"<td>{_fmt_ms(ep.shutdown_s)}</td>"
            f"<td>{_fmt_s(ep.cycle_wall_s)}</td>"
            f"<td>{ep.sustained_throughput_samples_per_s:,.1f}</td>"
            if ep.sustained_throughput_samples_per_s is not None
            else (
                "<tr>"
                f"<td>{ep.epoch_index}</td>"
                f"<td>{ep.batches}</td>"
                f"<td>{ep.samples}</td>"
                f"<td>{_fmt_ms(ep.iterator_init_s)}</td>"
                f"<td>{_fmt_ms(ep.first_batch_s)}</td>"
                f"<td>{_fmt_s(ep.steady_elapsed_s)}</td>"
                f"<td>{_fmt_ms(ep.shutdown_s)}</td>"
                f"<td>{_fmt_s(ep.cycle_wall_s)}</td>"
                "<td>n/a</td>"
            )
        )
        persisted_txt = ep.worker_pids_persisted if ep.worker_pids_persisted is not None else "n/a"
        epoch_rows[-1] += (
            f"<td>{'yes' if ep.full_epoch else 'capped'}</td><td>{_esc(persisted_txt)}</td></tr>"
        )

    stage_section = ""
    if result.stages.instrumented and result.stages.stages:
        stage_rows = []
        for name, st in result.stages.stages.items():
            stage_rows.append(
                "<tr>"
                f"<td><code>{_esc(name)}</code></td>"
                f"<td>{st.call_count}</td>"
                f"<td>{_fmt_ms(st.cumulative_worker_time_s)}</td>"
                f"<td>{_fmt_ms(st.mean_per_call_s)}</td>"
                f"<td>{_fmt_ms(st.median_per_batch_s)}</td>"
                f"<td>{_fmt_ms(st.p95_per_batch_s)}</td>"
                f"<td>{_fmt_pct(st.share_of_instrumented_work)}</td>"
                "</tr>"
            )
        stage_section = (
            '<section class="card">'
            "<h2>Pipeline Stages (Explicit Instrumentation)</h2>"
            f'<p class="note">{_esc(result.stages.note)}</p>'
            "<table><thead><tr>"
            "<th>Stage</th><th>Calls</th><th>Cumulative CPU Time</th>"
            "<th>Mean / Call</th><th>Median / Batch</th><th>P95 / Batch</th><th>Share</th>"
            f"</tr></thead><tbody>{''.join(stage_rows)}</tbody></table></section>"
        )

    findings_html = []
    for finding in (
        primary,
        *result.bottlenecks.secondary,
        *result.bottlenecks.uncertain_contributors,
    ):
        ev_json = json.dumps(dict(finding.evidence), indent=2, ensure_ascii=False)
        contra_html = (
            "<ul>"
            + "".join(f"<li>{_esc(c)}</li>" for c in finding.contradictory_observations)
            + "</ul>"
            if finding.contradictory_observations
            else "<p class='muted'>None observed.</p>"
        )
        alt_html = (
            "<ul>"
            + "".join(f"<li>{_esc(a)}</li>" for a in finding.alternative_explanations)
            + "</ul>"
            if finding.alternative_explanations
            else "<p class='muted'>None listed.</p>"
        )
        lim_html = (
            "<ul>" + "".join(f"<li>{_esc(lim)}</li>" for lim in finding.limitations) + "</ul>"
            if finding.limitations
            else "<p class='muted'>None listed.</p>"
        )
        open_attr = "open" if finding.role == "primary" else ""
        findings_html.append(
            f'<details class="finding" {open_attr}><summary>'
            f'<span class="badge role-{_esc(finding.role)}">{_esc(finding.role)}</span>'
            f"<strong><code>{_esc(finding.classification)}</code></strong>"
            f'<span class="badge conf-{_esc(finding.confidence)}">'
            f"confidence: {_esc(finding.confidence)}</span>"
            f'<span class="muted">scope: {_esc(finding.scope)}</span>'
            "</summary><div class='finding-body'>"
            f"<h4>Supporting Evidence</h4><pre>{_esc(ev_json)}</pre>"
            f"<h4>Contradictory Observations</h4>{contra_html}"
            f"<h4>Alternative Explanations</h4>{alt_html}"
            f"<h4>Limitations</h4>{lim_html}"
            "</div></details>"
        )

    rec_items = []
    for rec in result.recommendations:
        tradeoffs_li = "".join(f"<li>{_esc(t)}</li>" for t in rec.tradeoffs)
        rec_ev = json.dumps(dict(rec.evidence), indent=2, ensure_ascii=False)
        rec_items.append(
            '<div class="rec-card"><div class="rec-header">'
            f"<strong><code>{_esc(rec.action)}</code></strong>"
            f'<span class="badge conf-{_esc(rec.confidence)}">{_esc(rec.confidence)}</span>'
            f'<span class="muted">{_esc(rec.expected_benefit_category)}</span>'
            f"</div><p>{_esc(rec.reason)}</p>"
            '<p class="small"><strong>Validation requirement:</strong> '
            f"{_esc(rec.validation_requirement)}</p>"
            '<details><summary class="small">Trade-offs &amp; Evidence</summary>'
            f"<ul>{tradeoffs_li}</ul><pre>{_esc(rec_ev)}</pre></details></div>"
        )

    comparison_section = ""
    if comparison is not None:
        if comparison.comparable:

            def _fmt_delta(v: float | None) -> str:
                return f"{v:+.1f}%" if v is not None else "n/a"

            comp_rows = [
                "<tr><td>Before config</td>"
                f"<td><code>{_esc(comparison.before_config.describe())}</code></td></tr>",
                "<tr><td>After config</td>"
                f"<td><code>{_esc(comparison.after_config.describe())}</code></td></tr>",
                "<tr><td>Sustained throughput</td>"
                f"<td>{_esc(_fmt_delta(comparison.sustained_throughput_delta_percent))}</td></tr>",
                "<tr><td>Amortized throughput</td>"
                f"<td>{_esc(_fmt_delta(comparison.amortized_throughput_delta_percent))}</td></tr>",
                "<tr><td>Median batch latency</td>"
                f"<td>{_esc(_fmt_delta(comparison.median_batch_latency_delta_percent))}</td></tr>",
                "<tr><td>P95 batch latency</td>"
                f"<td>{_esc(_fmt_delta(comparison.p95_batch_latency_delta_percent))}</td></tr>",
                "<tr><td>First-batch latency</td>"
                f"<td>{_esc(_fmt_delta(comparison.first_batch_latency_delta_percent))}</td></tr>",
                "<tr><td>Trial duration</td>"
                f"<td>{_esc(_fmt_s(comparison.trial_duration_delta_s))} "
                f"({_esc(_fmt_delta(comparison.trial_duration_delta_percent))})</td></tr>",
                "<tr><td>Primary bottleneck</td>"
                f"<td><code>{_esc(comparison.before_primary_bottleneck)}</code> &rarr; "
                f"<code>{_esc(comparison.after_primary_bottleneck)}</code></td></tr>",
            ]
            comparison_section = (
                '<section class="card">'
                "<h2>Before / After Comparison (Descriptive)</h2>"
                f'<p class="note">{_esc(comparison.note)}</p>'
                "<table><thead><tr><th>Metric</th><th>Delta</th></tr></thead>"
                f"<tbody>{''.join(comp_rows)}</tbody></table></section>"
            )
        else:
            inc_li = "".join(f"<li>{_esc(r)}</li>" for r in comparison.incompatibility_reasons)
            comparison_section = (
                '<section class="card">'
                "<h2>Before / After Comparison — Not Comparable</h2>"
                f'<p class="note">{_esc(comparison.note)}</p>'
                f"<ul>{inc_li}</ul></section>"
            )

    cuda_html = "<p class='muted'>CUDA was not active for this profile.</p>"
    if res.cuda_memory is not None:
        cm = res.cuda_memory
        if cm.available:
            util_str = (
                f"{res.sampled_gpu_utilization_percent:.1f}% "
                f"({res.gpu_utilization_sample_count} samples)"
                if res.sampled_gpu_utilization_percent is not None
                else "unavailable"
            )
            alloc_str = (
                f"{_fmt_mib(cm.start_allocated_bytes)} / "
                f"{_fmt_mib(cm.end_allocated_bytes)} / "
                f"{_fmt_mib(cm.peak_allocated_observed_bytes)}"
            )
            res_str = (
                f"{_fmt_mib(cm.start_reserved_bytes)} / "
                f"{_fmt_mib(cm.end_reserved_bytes)} / "
                f"{_fmt_mib(cm.peak_reserved_observed_bytes)}"
            )
            cuda_html = (
                "<table><tbody>"
                f"<tr><th>Device</th><td>{_esc(cm.device_name)}</td></tr>"
                f"<tr><th>Capacity</th><td>{_fmt_mib(cm.device_total_bytes)}</td></tr>"
                f"<tr><th>Allocated (start / end / peak)</th><td>{alloc_str}</td></tr>"
                f"<tr><th>Reserved (start / end / peak)</th><td>{res_str}</td></tr>"
                f"<tr><th>Sampled GPU utilization</th><td>{_esc(util_str)}</td></tr>"
                "</tbody></table>"
                f'<p class="note">{_esc(cm.note)} {_esc(res.gpu_utilization_note)}</p>'
            )
        else:
            cuda_html = f"<p class='muted'>{_esc(cm.note)}</p>"

    warnings_html = ""
    if result.warnings:
        warnings_html = (
            "<section class='card'><h2>Warnings</h2><ul>"
            + "".join(f"<li>{_esc(w)}</li>" for w in result.warnings)
            + "</ul></section>"
        )

    limitations_li = "".join(f"<li>{_esc(lim)}</li>" for lim in result.limitations)
    unobserved_str = ", ".join(result.bottlenecks.unobserved_phases) or "none"

    epoch_options = '<option value="all">All epochs</option>' + "".join(
        f'<option value="{ep.epoch_index}">Epoch {ep.epoch_index}</option>' for ep in m.epochs
    )
    sus_tp_txt = (
        f"{m.sustained_throughput_samples_per_s:,.1f}"
        if m.sustained_throughput_samples_per_s is not None
        else "n/a"
    )
    amo_tp_txt = (
        f"{m.amortized_throughput_samples_per_s:,.1f}"
        if m.amortized_throughput_samples_per_s is not None
        else "n/a"
    )
    b_cv_txt = f"{b.cv:.3f}" if b.cv is not None else "n/a"
    f_cv_txt = f"{m.fetch_latency.cv:.3f}" if m.fetch_latency.cv is not None else "n/a"
    cpu_ratio_txt = (
        f"{res.process_cpu_utilization_ratio:.2f}x wall"
        if res.process_cpu_utilization_ratio is not None
        else "n/a"
    )
    persisted_all_txt = (
        str(lc.worker_pids_persisted) if lc.worker_pids_persisted is not None else "n/a"
    )
    script_payload = _safe_json_for_script(interactive_data)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>APDO DataLoader Profile Report</title>
<style>
  :root {{
    --bg: #f7f8fa; --card: #ffffff; --border: #dce1e8; --text: #1c2430;
    --muted: #5a6678; --accent: #1d4ed8; --danger: #b91c1c;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: var(--sans); line-height: 1.5;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  header {{
    margin-bottom: 20px; border-bottom: 2px solid var(--border); padding-bottom: 12px;
    display: flex; justify-content: space-between; align-items: baseline;
    flex-wrap: wrap; gap: 12px;
  }}
  h1 {{ margin: 0; font-size: 1.5rem; }}
  h2 {{
    margin: 0 0 12px 0; font-size: 1.15rem;
    border-bottom: 1px solid var(--border); padding-bottom: 6px;
  }}
  h4 {{ margin: 10px 0 4px 0; font-size: 0.9rem; color: var(--muted); }}
  .meta {{ font-size: 0.85rem; color: var(--muted); }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 6px; padding: 12px 14px;
  }}
  .kpi-label {{
    font-size: 0.78rem; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--muted);
  }}
  .kpi-value {{ font-size: 1.25rem; font-weight: 600; margin-top: 4px; font-family: var(--mono); }}
  .kpi-sub {{ font-size: 0.8rem; color: var(--muted); margin-top: 2px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 6px; padding: 16px 18px; margin-bottom: 16px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-top: 8px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ background: #f1f4f8; font-weight: 600; color: var(--text); }}
  code, pre {{ font-family: var(--mono); font-size: 0.84rem; }}
  pre {{
    background: #f3f5f8; padding: 10px; border-radius: 4px;
    overflow-x: auto; border: 1px solid var(--border);
  }}
  .note, .muted {{ color: var(--muted); font-size: 0.86rem; }}
  .small {{ font-size: 0.86rem; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.76rem;
    font-weight: 600; margin-right: 6px; border: 1px solid var(--border); background: #eef2f7;
  }}
  .role-primary {{ background: #dbeafe; color: #1e3a8a; border-color: #bfdbfe; }}
  .role-secondary {{ background: #fef3c7; color: #92400e; border-color: #fde68a; }}
  .conf-high {{ background: #dcfce7; color: #166534; }}
  .conf-medium {{ background: #fef9c3; color: #854d0e; }}
  .conf-low, .conf-unavailable {{ background: #f3f4f6; color: #4b5563; }}
  .finding {{
    border: 1px solid var(--border); border-radius: 5px;
    padding: 10px 12px; margin-bottom: 10px;
  }}
  .finding summary {{ cursor: pointer; }}
  .rec-card {{
    border-left: 3px solid var(--accent); padding: 8px 12px; margin-bottom: 10px;
    background: #fafbfd; border-radius: 0 4px 4px 0;
  }}
  .rec-header {{
    display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 4px;
  }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    margin-bottom: 10px; font-size: 0.86rem;
  }}
  .controls select, .controls button, .controls input {{
    padding: 4px 8px; border: 1px solid var(--border);
    border-radius: 4px; background: #fff; font-size: 0.84rem;
  }}
  .controls button {{ cursor: pointer; }}
  .controls button:hover {{ background: #f1f4f8; }}
  .chart-wrap {{
    width: 100%; overflow-x: auto; border: 1px solid var(--border);
    border-radius: 4px; background: #fcfcfd; padding: 8px;
  }}
  #batch-detail {{
    margin-top: 8px; padding: 8px 10px; background: #f3f5f8;
    border-radius: 4px; font-family: var(--mono); font-size: 0.82rem;
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>APDO DataLoader Profile Report</h1>
      <div class="meta">
        APDO v{_esc(result.version)} &middot; Schema v{_esc(result.schema_version)}
        &middot; {_esc(result.started_at.isoformat())}
      </div>
    </div>
    <div><button id="export-json-btn" type="button">Export Summary JSON</button></div>
  </header>

  <div class="grid">
    <div class="kpi">
      <div class="kpi-label">Primary Diagnostic</div>
      <div class="kpi-value">{_esc(primary.classification)}</div>
      <div class="kpi-sub">
        confidence: {_esc(primary.confidence)} &middot; scope: {_esc(primary.scope)}
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Sustained Throughput</div>
      <div class="kpi-value">{_esc(sus_tp_txt)}</div>
      <div class="kpi-sub">samples/s (amortized: {_esc(amo_tp_txt)})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Batch Latency (P50 / P95)</div>
      <div class="kpi-value">{_fmt_ms(b.p50_s)} / {_fmt_ms(b.p95_s)}</div>
      <div class="kpi-sub">
        P99: {_fmt_ms(b.p99_s)} &middot; slow: {b.slow_batch_count}/{b.count}
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Profiling Duration</div>
      <div class="kpi-value">{_fmt_s(result.duration_s)}</div>
      <div class="kpi-sub">
        trial wall: {_fmt_s(lc.total_trial_wall_s)} &middot; {m.total_batches} batches
      </div>
    </div>
  </div>

  <section class="card">
    <h2>Overview</h2>
    <table><tbody>
      <tr><th>Configuration</th><td><code>{_esc(result.config.describe())}</code></td></tr>
      <tr><th>Mode &amp; Timing</th><td>
        {_esc(result.mode)} ({_esc(result.scope)}) &middot;
        device={_esc(result.device)} &middot; timing={_esc(result.timing_profile)}
      </td></tr>
      <tr><th>Dataset &amp; Scope</th><td>
        dataset_size={result.dataset_size}, batch_size={_esc(result.batch_size)},
        epochs={m.measured_epochs}, batches={m.total_batches},
        full_epoch={m.full_epoch}, coverage={_fmt_pct(m.coverage_ratio)}
      </td></tr>
      <tr><th>Hardware</th><td>
        {_esc(env.platform)} &middot; Python {_esc(env.python_version)} &middot;
        PyTorch {_esc(env.torch_version)} &middot;
        CPUs={env.effective_cpu_count} (total {env.cpu_count}) &middot;
        start_method={_esc(env.multiprocessing_start_method)}
      </td></tr>
    </tbody></table>
  </section>

  {comparison_section}

  <section class="card">
    <h2>Batch Latency Distribution &amp; Timeline</h2>
    <div class="controls">
      <label>Metric:
        <select id="metric-select">
          <option value="total">Total batch wall (ms)</option>
          <option value="fetch">DataLoader fetch (ms)</option>
          <option value="transfer">H2D transfer (ms)</option>
          <option value="step">Training step wall (ms)</option>
        </select>
      </label>
      <label>Epoch: <select id="epoch-select">{epoch_options}</select></label>
      <label>Zoom:
        <input id="zoom-range" type="range" min="1" max="8" step="1" value="1">
        <span id="zoom-label">1x</span>
      </label>
      <button id="reset-zoom" type="button">Reset</button>
    </div>
    <div class="chart-wrap">
      <svg id="timeline-svg" width="1040" height="220" role="img"
           aria-label="Observed batch latency timeline"></svg>
    </div>
    <div id="batch-detail">
      Click any bar in the timeline to inspect observed batch timing details.
    </div>
    <div class="chart-wrap" style="margin-top:10px;">
      <svg id="hist-svg" width="1040" height="160" role="img"
           aria-label="Observed batch latency histogram"></svg>
    </div>
    <table>
      <thead><tr>
        <th>Window</th><th>Count</th><th>Mean</th><th>Min</th><th>P50</th>
        <th>P90</th><th>P95</th><th>P99</th><th>Max</th><th>CV</th><th>Slow</th>
      </tr></thead>
      <tbody>
        <tr>
          <td>Total batch</td><td>{b.count}</td><td>{_fmt_ms(b.mean_s)}</td>
          <td>{_fmt_ms(b.min_s)}</td><td>{_fmt_ms(b.p50_s)}</td>
          <td>{_fmt_ms(b.p90_s)}</td><td>{_fmt_ms(b.p95_s)}</td>
          <td>{_fmt_ms(b.p99_s)}</td><td>{_fmt_ms(b.max_s)}</td>
          <td>{_esc(b_cv_txt)}</td><td>{b.slow_batch_count}</td>
        </tr>
        <tr>
          <td>Fetch (next)</td><td>{m.fetch_latency.count}</td>
          <td>{_fmt_ms(m.fetch_latency.mean_s)}</td><td>{_fmt_ms(m.fetch_latency.min_s)}</td>
          <td>{_fmt_ms(m.fetch_latency.p50_s)}</td><td>{_fmt_ms(m.fetch_latency.p90_s)}</td>
          <td>{_fmt_ms(m.fetch_latency.p95_s)}</td><td>{_fmt_ms(m.fetch_latency.p99_s)}</td>
          <td>{_fmt_ms(m.fetch_latency.max_s)}</td><td>{_esc(f_cv_txt)}</td>
          <td>{m.fetch_latency.slow_batch_count}</td>
        </tr>
      </tbody>
    </table>
    <p class="note">{_esc(b.small_sample_caveat or result.timeline.note)}</p>
  </section>

  <section class="card">
    <h2>Lifecycle &amp; Epoch Analysis</h2>
    <table><tbody>
      <tr>
        <th>Loader construction</th><td>{_fmt_ms(lc.construction_s)}</td>
        <th>Training setup</th><td>{_fmt_ms(lc.training_setup_s)}</td>
      </tr>
      <tr>
        <th>First epoch startup (init + batch 0)</th>
        <td>{_fmt_ms(lc.first_epoch_startup_s)}
          ({_fmt_ms(lc.first_epoch_iterator_init_s)} + {_fmt_ms(lc.first_epoch_first_batch_s)})
        </td>
        <th>Startup + teardown share</th>
        <td>{_fmt_pct(lc.startup_and_teardown_fraction)}</td>
      </tr>
      <tr>
        <th>Subsequent epoch mean wall</th><td>{_fmt_s(lc.subsequent_epoch_mean_wall_s)}</td>
        <th>First vs subsequent delta</th><td>{_fmt_s(lc.first_vs_subsequent_delta_s)}</td>
      </tr>
      <tr>
        <th>Worker shutdown / cleanup</th>
        <td>{_fmt_ms(lc.total_worker_shutdown_s)} / {_fmt_ms(lc.loader_cleanup_s)}</td>
        <th>Worker PIDs persisted</th><td>{_esc(persisted_all_txt)}</td>
      </tr>
    </tbody></table>
    <table>
      <thead><tr>
        <th>Epoch</th><th>Batches</th><th>Samples</th><th>Iter Init</th>
        <th>First Batch</th><th>Steady</th><th>Shutdown</th><th>Epoch Wall</th>
        <th>Throughput</th><th>Coverage</th><th>PIDs Persisted</th>
      </tr></thead>
      <tbody>{"".join(epoch_rows)}</tbody>
    </table>
  </section>

  {stage_section}

  <section class="card">
    <h2>Resources</h2>
    <table><tbody>
      <tr>
        <th>Parent RSS (start / peak / end)</th>
        <td>{_fmt_mib(res.parent_start_rss_bytes)} /
          {_fmt_mib(res.parent_peak_rss_bytes)} / {_fmt_mib(res.parent_end_rss_bytes)}</td>
      </tr>
      <tr>
        <th>Owned workers ({res.worker_count_observed} obs / {res.worker_count_configured} cfg)</th>
        <td>sum RSS: {_fmt_mib(res.worker_peak_rss_sum_bytes)} &middot;
          aggregate upper bound: {_fmt_mib(res.aggregate_rss_upper_bound_bytes)} &middot;
          Linux PSS: {_fmt_mib(res.aggregate_pss_bytes)}</td>
      </tr>
      <tr>
        <th>Memory retained across epochs</th>
        <td>{_fmt_mib(res.memory_retained_between_epochs_bytes)}</td>
      </tr>
      <tr>
        <th>System memory (min avail / total)</th>
        <td>{_fmt_mib(res.system_min_available_bytes)} / {_fmt_mib(res.system_total_bytes)}
          (pressure: {_fmt_pct(res.system_memory_pressure_fraction)})</td>
      </tr>
      <tr>
        <th>Process CPU time / ratio</th>
        <td>{_fmt_s(res.process_cpu_time_s)} ({_esc(cpu_ratio_txt)})</td>
      </tr>
      <tr>
        <th>Pressure signals</th>
        <td>{_esc(", ".join(res.pressure_signals) or "none")}</td>
      </tr>
    </tbody></table>
    <p class="note">{_esc(res.rss_shared_pages_caveat)}</p>
    <h4>CUDA Memory &amp; Utilization</h4>
    {cuda_html}
  </section>

  <section class="card">
    <h2>Bottleneck Diagnosis</h2>
    <p class="note">{_esc(result.bottlenecks.confidence_note)}</p>
    <p class="small"><strong>Unobserved phases:</strong> <code>{_esc(unobserved_str)}</code></p>
    {"".join(findings_html)}
  </section>

  <section class="card">
    <h2>Recommendations</h2>
    {"".join(rec_items)}
  </section>

  {warnings_html}

  <section class="card">
    <h2>Methodology Limitations</h2>
    <ul>{limitations_li}</ul>
  </section>
</div>

<script id="apdo-profile-data" type="application/json">{script_payload}</script>
<script>
(function() {{
  const data = JSON.parse(document.getElementById("apdo-profile-data").textContent);
  const metricSel = document.getElementById("metric-select");
  const epochSel = document.getElementById("epoch-select");
  const zoomRange = document.getElementById("zoom-range");
  const zoomLabel = document.getElementById("zoom-label");
  const resetBtn = document.getElementById("reset-zoom");
  const svg = document.getElementById("timeline-svg");
  const histSvg = document.getElementById("hist-svg");
  const detail = document.getElementById("batch-detail");
  const exportBtn = document.getElementById("export-json-btn");

  function filteredEvents() {{
    const ep = epochSel.value;
    const key = metricSel.value;
    return data.events.filter(ev =>
      (ep === "all" || String(ev.e) === ep) && ev[key] !== null && ev[key] !== undefined
    );
  }}

  function render() {{
    const key = metricSel.value;
    const zoom = Number(zoomRange.value) || 1;
    zoomLabel.textContent = zoom + "x";
    const items = filteredEvents();
    const baseW = 1040;
    const width = Math.max(baseW, Math.round(baseW * zoom));
    const height = 220;
    svg.setAttribute("width", String(width));
    svg.innerHTML = "";
    histSvg.innerHTML = "";

    if (!items.length) {{
      svg.innerHTML =
        '<text x="20" y="110" fill="#5a6678" font-size="13">' +
        'No observed events for selected metric/epoch.</text>';
      histSvg.innerHTML =
        '<text x="20" y="80" fill="#5a6678" font-size="13">' +
        'No distribution data for selected metric/epoch.</text>';
      return;
    }}

    const padL = 54, padR = 16, padT = 16, padB = 28;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const vals = items.map(ev => ev[key]);
    const maxVal = Math.max(...vals, 0.001);
    const barW = Math.max(1.5, plotW / items.length);

    let out =
      `<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{padT+plotH}}" ` +
      'stroke="#94a3b8"/>' +
      `<line x1="${{padL}}" y1="${{padT+plotH}}" x2="${{padL+plotW}}" ` +
      `y2="${{padT+plotH}}" stroke="#94a3b8"/>` +
      `<text x="4" y="${{padT+10}}" fill="#5a6678" font-size="11">` +
      `${{maxVal.toFixed(2)}} ms</text>` +
      `<text x="4" y="${{padT+plotH}}" fill="#5a6678" font-size="11">0 ms</text>`;

    items.forEach((ev, idx) => {{
      const h = Math.max(1, (ev[key] / maxVal) * plotH);
      const x = padL + idx * barW;
      const y = padT + plotH - h;
      const fill = ev.slow ? "#b91c1c" : "#1d4ed8";
      const rw = Math.max(1, barW - 0.6).toFixed(2);
      out += `<rect class="tbar" data-idx="${{idx}}" x="${{x.toFixed(2)}}" ` +
        `y="${{y.toFixed(2)}}" width="${{rw}}" height="${{h.toFixed(2)}}" ` +
        `fill="${{fill}}" opacity="0.82"/>`;
    }});
    svg.innerHTML = out;
    svg.querySelectorAll(".tbar").forEach(el => {{
      el.style.cursor = "pointer";
      el.addEventListener("click", () => {{
        const ev = items[Number(el.getAttribute("data-idx"))];
        detail.textContent =
          `epoch=${{ev.e}} batch=${{ev.b}} samples=${{ev.n}} ` +
          `total=${{ev.total}}ms fetch=${{ev.fetch}}ms ` +
          `transfer=${{ev.transfer ?? "n/a"}}ms step=${{ev.step ?? "n/a"}}ms ` +
          `worker_id=${{ev.wid ?? "main"}} slow=${{ev.slow}}`;
      }});
    }});

    const bins = 20;
    const minVal = Math.min(...vals);
    const span = Math.max(maxVal - minVal, 1e-6);
    const counts = new Array(bins).fill(0);
    vals.forEach(v => {{
      const bi = Math.min(bins - 1, Math.floor(((v - minVal) / span) * bins));
      counts[bi] += 1;
    }});
    const maxC = Math.max(...counts, 1);
    const hW = 1040 - padL - padR;
    const hH = 160 - padT - padB;
    const bw = hW / bins;
    let hout =
      `<line x1="${{padL}}" y1="${{padT+hH}}" x2="${{padL+hW}}" ` +
      `y2="${{padT+hH}}" stroke="#94a3b8"/>` +
      `<text x="${{padL}}" y="154" fill="#5a6678" font-size="11">` +
      `${{minVal.toFixed(2)}} ms</text>` +
      `<text x="${{padL+hW-60}}" y="154" fill="#5a6678" font-size="11">` +
      `${{maxVal.toFixed(2)}} ms</text>`;
    counts.forEach((c, i) => {{
      const bh = (c / maxC) * hH;
      const bx = padL + i * bw;
      const by = padT + hH - bh;
      const hw = Math.max(2, bw - 2).toFixed(2);
      hout += `<rect x="${{(bx+1).toFixed(2)}}" y="${{by.toFixed(2)}}" ` +
        `width="${{hw}}" height="${{bh.toFixed(2)}}" fill="#3b82f6" opacity="0.8"/>`;
    }});
    histSvg.innerHTML = hout;
  }}

  metricSel.addEventListener("change", render);
  epochSel.addEventListener("change", render);
  zoomRange.addEventListener("input", render);
  resetBtn.addEventListener("click", () => {{
    zoomRange.value = "1"; epochSel.value = "all"; render();
  }});
  exportBtn.addEventListener("click", () => {{
    const blob = new Blob(
      [JSON.stringify(data.summary_export, null, 2)],
      {{ type: "application/json" }}
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "apdo-profile-summary.json";
    a.click();
    URL.revokeObjectURL(a.href);
  }});
  render();
}})();
</script>
</body>
</html>
"""
