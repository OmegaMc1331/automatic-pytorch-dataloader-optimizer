from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from apdo.config import LoaderConfig
from apdo.profiler.instrumentation import StageBreakdown
from apdo.profiler.resources import ResourceSummary
from apdo.profiler.stats import BatchLatencyStats
from apdo.workload import (
    COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION,
    COMPUTE_BOUND_MAX_STARTUP_FRACTION,
    COMPUTE_BOUND_MAX_TAIL_STALL_RATIO,
    COMPUTE_BOUND_MAX_TRANSFER_FRACTION,
    DATA_BOUND_MIN_WAIT_FRACTION,
    STARTUP_BOUND_MIN_FRACTION,
)

BOTTLENECK_CLASSES = (
    "data_loading_bound",
    "storage_bound",
    "decode_bound",
    "transform_bound",
    "collate_bound",
    "worker_startup_bound",
    "transfer_bound",
    "compute_bound",
    "memory_constrained",
    "latency_instability",
    "mixed",
    "unknown",
)

STAGE_TO_BOTTLENECK = {
    "storage": "storage_bound",
    "decode": "decode_bound",
    "transform": "transform_bound",
    "augment": "transform_bound",
    "tokenize": "transform_bound",
    "collate": "collate_bound",
}

STAGE_DOMINANCE_MIN_SHARE = 0.45
TRANSFER_BOUND_MIN_FRACTION = 0.20
INSTABILITY_MIN_TAIL_P95_P50 = 3.0
INSTABILITY_MIN_TAIL_P99_P50 = 5.0
INSTABILITY_MIN_CV = 0.75
INSTABILITY_MIN_SLOW_FRACTION = 0.05


@dataclass(frozen=True, slots=True)
class BottleneckFinding:
    classification: str
    role: str
    confidence: str
    scope: str
    evidence: Mapping[str, Any]
    contradictory_observations: tuple[str, ...] = ()
    alternative_explanations: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.classification,
            "role": self.role,
            "confidence": self.confidence,
            "scope": self.scope,
            "evidence": dict(self.evidence),
            "contradictory_observations": list(self.contradictory_observations),
            "alternative_explanations": list(self.alternative_explanations),
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True, slots=True)
class BottleneckReport:
    primary: BottleneckFinding
    secondary: tuple[BottleneckFinding, ...]
    uncertain_contributors: tuple[BottleneckFinding, ...]
    unobserved_phases: tuple[str, ...]
    limitations: tuple[str, ...]
    confidence_note: str

    @property
    def classification(self) -> str:
        return self.primary.classification

    @property
    def confidence(self) -> str:
        return self.primary.confidence

    def all_classifications(self) -> tuple[str, ...]:
        seen: list[str] = [self.primary.classification]
        for finding in self.secondary:
            if finding.classification not in seen:
                seen.append(finding.classification)
        return tuple(seen)

    def to_dict(self) -> dict[str, Any]:
        return {
            "classification": self.primary.classification,
            "confidence": self.primary.confidence,
            "primary": self.primary.to_dict(),
            "secondary": [item.to_dict() for item in self.secondary],
            "uncertain_contributors": [item.to_dict() for item in self.uncertain_contributors],
            "unobserved_phases": list(self.unobserved_phases),
            "limitations": list(self.limitations),
            "confidence_note": self.confidence_note,
        }


@dataclass(frozen=True, slots=True)
class ProfileRecommendation:
    action: str
    reason: str
    evidence: Mapping[str, Any]
    expected_benefit_category: str
    tradeoffs: tuple[str, ...]
    confidence: str
    validation_requirement: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "evidence": dict(self.evidence),
            "expected_benefit_category": self.expected_benefit_category,
            "tradeoffs": list(self.tradeoffs),
            "confidence": self.confidence,
            "validation_requirement": self.validation_requirement,
        }


def analyze_bottlenecks(
    *,
    mode: str,
    config: LoaderConfig,
    device_type: str,
    batch_stats: BatchLatencyStats,
    fetch_stats: BatchLatencyStats,
    startup_fraction: float | None,
    data_wait_fraction: float | None,
    transfer_fraction: float | None,
    transfer_active: bool,
    measured_epochs: int,
    full_epoch: bool,
    coverage_ratio: float | None,
    stages: StageBreakdown,
    resources: ResourceSummary,
    worker_pids_persisted: bool | None,
    cuda_sync_per_batch: bool = False,
) -> BottleneckReport:
    scope = "end_to_end_training" if mode == "training" else "loader"
    unobserved: list[str] = []
    global_limitations: list[str] = []

    if mode != "training":
        unobserved.extend(
            ("model_forward_compute", "model_backward_compute", "optimizer_step", "cpu_gpu_overlap")
        )
        global_limitations.append(
            "Loader-only profiling does not execute model compute or observe end-to-end "
            "GPU saturation; compute-bound diagnosis is unavailable in this mode."
        )
    elif not cuda_sync_per_batch and device_type == "cuda":
        global_limitations.append(
            "Standard CUDA profiling avoids per-batch synchronization to preserve async "
            "CPU/GPU overlap; host-side step timings include queued kernel launch latency."
        )

    if not stages.instrumented:
        unobserved.extend(("storage_read", "image_or_audio_decode", "cpu_transforms", "collate_fn"))
        global_limitations.append(
            "Internal dataset stages (storage, decoding, transforms, collation) were not "
            "explicitly instrumented and cannot be isolated from next(iterator) latency."
        )
    else:
        for stage_label, obs_key in (
            ("storage_read", "storage"),
            ("image_or_audio_decode", "decode"),
            ("cpu_transforms", "transform"),
            ("collate_fn", "collate"),
        ):
            if obs_key not in stages.stages:
                unobserved.append(stage_label)

    if device_type != "cuda":
        unobserved.extend(("cuda_execution", "host_to_device_transfer"))
    elif resources.sampled_gpu_utilization_percent is None:
        unobserved.append("sampled_gpu_utilization")

    if not full_epoch:
        cov_str = (
            f"{coverage_ratio * 100.0:.1f}%" if coverage_ratio is not None else "unknown fraction"
        )
        global_limitations.append(
            f"Profiling covered a capped window ({cov_str} of an epoch); startup fractions "
            "and steady-state latency can differ over complete epochs."
        )

    candidates: list[tuple[float, BottleneckFinding]] = []
    uncertain: list[BottleneckFinding] = []

    # 1. Memory / Resource constraint finding
    memory_signals = [
        sig
        for sig in resources.pressure_signals
        if sig in {"memory_pressure", "cuda_memory_pressure"}
    ]
    if "host_memory_pressure_external" in resources.pressure_signals and not memory_signals:
        uncertain.append(
            BottleneckFinding(
                classification="memory_constrained",
                role="uncertain",
                confidence="low",
                scope=scope,
                evidence={
                    "system_memory_pressure_fraction": resources.system_memory_pressure_fraction,
                    "peak_system_used_delta_bytes": resources.peak_system_used_delta_bytes,
                    "aggregate_rss_upper_bound_bytes": resources.aggregate_rss_upper_bound_bytes,
                },
                alternative_explanations=(
                    "Host RAM utilization exceeded 85%, but APDO-owned process memory growth was "
                    "small; external host processes are likely responsible.",
                ),
            )
        )
    if resources.limit_exceeded or memory_signals:
        mem_evidence: dict[str, Any] = {
            "pressure_signals": list(resources.pressure_signals),
            "limit_exceeded": resources.limit_exceeded,
            "parent_peak_rss_bytes": resources.parent_peak_rss_bytes,
            "aggregate_rss_upper_bound_bytes": resources.aggregate_rss_upper_bound_bytes,
            "system_memory_pressure_fraction": resources.system_memory_pressure_fraction,
        }
        if resources.cuda_memory is not None and resources.cuda_memory.available:
            mem_evidence["cuda_peak_reserved_bytes"] = (
                resources.cuda_memory.peak_reserved_observed_bytes
            )
            mem_evidence["cuda_device_total_bytes"] = resources.cuda_memory.device_total_bytes
        conf = "high" if resources.limit_exceeded else "medium"
        candidates.append(
            (
                0.95 if resources.limit_exceeded else 0.70,
                BottleneckFinding(
                    classification="memory_constrained",
                    role="candidate",
                    confidence=conf,
                    scope=scope,
                    evidence=mem_evidence,
                    alternative_explanations=(
                        "External host processes may have contributed to system-wide "
                        "memory pressure.",
                    ),
                    limitations=(
                        "Sampled RSS/memory pressure cannot guarantee absence or certainty of OOM.",
                    ),
                ),
            )
        )

    # 2. Worker startup bound
    if (
        startup_fraction is not None
        and math.isfinite(startup_fraction)
        and startup_fraction >= STARTUP_BOUND_MIN_FRACTION
        and config.num_workers > 0
    ):
        contra: list[str] = []
        if not full_epoch:
            contra.append(
                "Measured window is shorter than a full epoch, which amplifies fixed startup share."
            )
        if config.persistent_workers and measured_epochs >= 2 and worker_pids_persisted is True:
            contra.append(
                "Persistent workers were reused across epochs; startup is amortized over "
                "longer runs."
            )
        conf = "high" if (full_epoch and startup_fraction >= 0.60) else "medium"
        if not full_epoch:
            conf = "medium" if startup_fraction >= 0.60 else "low"
        candidates.append(
            (
                min(0.95, startup_fraction),
                BottleneckFinding(
                    classification="worker_startup_bound",
                    role="candidate",
                    confidence=conf,
                    scope=scope,
                    evidence={
                        "startup_fraction": round(startup_fraction, 4),
                        "num_workers": config.num_workers,
                        "persistent_workers": config.persistent_workers,
                        "measured_epochs": measured_epochs,
                        "full_epoch": full_epoch,
                        "coverage_ratio": coverage_ratio,
                    },
                    contradictory_observations=tuple(contra),
                    alternative_explanations=(
                        "Cold OS filesystem or library import caches on the first epoch can "
                        "inflate initial startup.",
                    ),
                    limitations=(
                        (
                            "Startup share measured on a capped window overstates full-epoch "
                            "startup overhead."
                        )
                        if not full_epoch
                        else (),
                    )
                    if not full_epoch
                    else (),
                ),
            )
        )

    # 3. Direct instrumented pipeline stage bottlenecks (NEVER inferred without instrumentation)
    if stages.instrumented and stages.stages:
        dominant_stage_candidates: list[tuple[float, str, Any]] = []
        for stage_name, metrics in stages.stages.items():
            cls_name = STAGE_TO_BOTTLENECK.get(stage_name)
            if cls_name is None:
                continue
            share = metrics.share_of_instrumented_work
            if share is not None and share >= STAGE_DOMINANCE_MIN_SHARE:
                dominant_stage_candidates.append((share, cls_name, metrics))
        dominant_stage_candidates.sort(key=lambda item: item[0], reverse=True)
        for share, cls_name, metrics in dominant_stage_candidates:
            stage_contra: list[str] = []
            severity = share * (0.90 if mode == "loader" else max(0.35, data_wait_fraction or 0.35))
            if mode == "training" and data_wait_fraction is not None and data_wait_fraction < 0.15:
                stage_contra.append(
                    f"Although '{metrics.stage}' dominates instrumented worker CPU time "
                    f"({share * 100.0:.1f}%), exposed training data wait is low "
                    f"({data_wait_fraction * 100.0:.1f}%), indicating effective prefetch overlap."
                )
                severity = 0.30
            conf = "high" if (share >= 0.60 and metrics.call_count >= 16) else "medium"
            finding = BottleneckFinding(
                classification=cls_name,
                role="candidate",
                confidence=conf,
                scope=scope,
                evidence={
                    "stage": metrics.stage,
                    "share_of_instrumented_work": round(share, 4),
                    "cumulative_worker_time_s": round(metrics.cumulative_worker_time_s, 6),
                    "mean_per_call_s": (
                        round(metrics.mean_per_call_s, 6)
                        if metrics.mean_per_call_s is not None
                        else None
                    ),
                    "median_per_batch_s": (
                        round(metrics.median_per_batch_s, 6)
                        if metrics.median_per_batch_s is not None
                        else None
                    ),
                    "call_count": metrics.call_count,
                },
                contradictory_observations=tuple(stage_contra),
                alternative_explanations=(
                    "Instrumented stage time reflects cumulative CPU work across workers rather "
                    "than exclusive critical-path wall time.",
                ),
                limitations=(
                    "Uninstrumented operations outside the wrapped callable are excluded "
                    "from stage shares.",
                ),
            )
            if stage_contra and mode == "training":
                uncertain.append(
                    BottleneckFinding(
                        classification=cls_name,
                        role="uncertain",
                        confidence="low",
                        scope=scope,
                        evidence=finding.evidence,
                        contradictory_observations=finding.contradictory_observations,
                        alternative_explanations=finding.alternative_explanations,
                        limitations=finding.limitations,
                    )
                )
            else:
                candidates.append((severity, finding))

    # 4. Transfer bound (CUDA H2D)
    if (
        transfer_active
        and transfer_fraction is not None
        and math.isfinite(transfer_fraction)
        and transfer_fraction >= TRANSFER_BOUND_MIN_FRACTION
    ):
        conf = "high" if transfer_fraction >= 0.35 else "medium"
        candidates.append(
            (
                min(0.92, transfer_fraction + 0.25),
                BottleneckFinding(
                    classification="transfer_bound",
                    role="candidate",
                    confidence=conf,
                    scope=scope,
                    evidence={
                        "transfer_fraction": round(transfer_fraction, 4),
                        "pin_memory": config.pin_memory,
                        "device_type": device_type,
                    },
                    alternative_explanations=(
                        "In standard async CUDA mode, host-side .to(device) timing can include "
                        "backpressure from queued GPU kernels if the device is busy.",
                    ),
                    limitations=(
                        "Use timing_profile='detailed' to observe stream CUDA event durations "
                        "for transfers.",
                    ),
                ),
            )
        )

    # 5. Latency instability (intermittent stalls / high tail variance)
    tail_stats = fetch_stats if (mode == "loader" and fetch_stats.count > 0) else batch_stats
    tail_p95 = tail_stats.tail_ratio_p95_p50
    tail_p99 = tail_stats.tail_ratio_p99_p50
    cv_val = tail_stats.cv
    slow_frac = tail_stats.slow_batch_fraction
    instability_triggers: list[str] = []
    if tail_p95 is not None and tail_p95 >= INSTABILITY_MIN_TAIL_P95_P50:
        instability_triggers.append(f"p95/p50={tail_p95:.2f}x")
    if tail_p99 is not None and tail_p99 >= INSTABILITY_MIN_TAIL_P99_P50:
        instability_triggers.append(f"p99/p50={tail_p99:.2f}x")
    if cv_val is not None and cv_val >= INSTABILITY_MIN_CV:
        instability_triggers.append(f"cv={cv_val:.2f}")
    if (
        slow_frac is not None
        and slow_frac >= INSTABILITY_MIN_SLOW_FRACTION
        and tail_stats.slow_batch_count >= 2
    ):
        instability_triggers.append(
            f"slow_batches={tail_stats.slow_batch_count}/{tail_stats.count}"
        )

    if instability_triggers and tail_stats.count >= 5:
        conf = (
            "high"
            if (len(instability_triggers) >= 2 and tail_stats.count >= 20)
            else ("medium" if tail_stats.count >= 10 else "low")
        )
        candidates.append(
            (
                0.68 if len(instability_triggers) >= 2 else 0.52,
                BottleneckFinding(
                    classification="latency_instability",
                    role="candidate",
                    confidence=conf,
                    scope=scope,
                    evidence={
                        "triggers": instability_triggers,
                        "measured_batches": tail_stats.count,
                        "median_s": tail_stats.median_s,
                        "p95_s": tail_stats.p95_s,
                        "p99_s": tail_stats.p99_s,
                        "cv": tail_stats.cv,
                        "tail_ratio_p95_p50": tail_p95,
                        "tail_ratio_p99_p50": tail_p99,
                        "slow_batch_count": tail_stats.slow_batch_count,
                    },
                    alternative_explanations=(
                        "Variable sample sizes (e.g., dynamic padding or image resolutions), "
                        "host contention, GC pauses, or cache misses can cause tail spikes.",
                    ),
                    limitations=(
                        (tail_stats.small_sample_caveat,) if tail_stats.small_sample_caveat else ()
                    ),
                ),
            )
        )

    # 6. Training-mode data_loading_bound vs compute_bound
    if mode == "training":
        missing_training: list[str] = []
        if data_wait_fraction is None or not math.isfinite(data_wait_fraction):
            missing_training.append("data_wait_fraction")
        if startup_fraction is None or not math.isfinite(startup_fraction):
            missing_training.append("startup_fraction")
        if batch_stats.tail_ratio_p95_p50 is None:
            missing_training.append("tail_ratio_p95_p50")
        if transfer_active and (transfer_fraction is None or not math.isfinite(transfer_fraction)):
            missing_training.append("transfer_fraction")

        if (
            data_wait_fraction is not None
            and math.isfinite(data_wait_fraction)
            and data_wait_fraction >= DATA_BOUND_MIN_WAIT_FRACTION
        ):
            has_specific_stage = any(
                cls in {"storage_bound", "decode_bound", "transform_bound", "collate_bound"}
                for _, finding in candidates
                for cls in (finding.classification,)
            )
            severity = min(0.92, data_wait_fraction + 0.15)
            if has_specific_stage:
                severity -= 0.12
            candidates.append(
                (
                    severity,
                    BottleneckFinding(
                        classification="data_loading_bound",
                        role="candidate",
                        confidence="high" if batch_stats.count >= 10 else "medium",
                        scope=scope,
                        evidence={
                            "data_wait_fraction": round(data_wait_fraction, 4),
                            "measured_batches": batch_stats.count,
                            "num_workers": config.num_workers,
                        },
                        alternative_explanations=(
                            "Without stage instrumentation, data_loading_bound aggregates storage, "
                            "decoding, transforms, collation, and IPC transport.",
                        ),
                        limitations=(
                            (
                                "Internal loader stages were not instrumented; enable "
                                "instrument_stages=True or wrap transforms to localize the cause."
                            )
                            if not stages.instrumented
                            else ()
                        ),
                    ),
                )
            )
        elif not missing_training and data_wait_fraction is not None:
            transfer_low = (not transfer_active) or (
                transfer_fraction is not None
                and transfer_fraction <= COMPUTE_BOUND_MAX_TRANSFER_FRACTION
            )
            stalls_low = (
                batch_stats.tail_ratio_p95_p50 is not None
                and batch_stats.tail_ratio_p95_p50 < COMPUTE_BOUND_MAX_TAIL_STALL_RATIO
                and not instability_triggers
            )
            startup_low = (
                startup_fraction is not None
                and startup_fraction <= COMPUTE_BOUND_MAX_STARTUP_FRACTION
            )
            if (
                data_wait_fraction <= COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION
                and transfer_low
                and stalls_low
                and startup_low
            ):
                compute_ev: dict[str, Any] = {
                    "data_wait_fraction": round(data_wait_fraction, 4),
                    "transfer_fraction": (
                        round(transfer_fraction, 4) if transfer_fraction is not None else None
                    ),
                    "startup_fraction": round(startup_fraction or 0.0, 4),
                    "tail_ratio_p95_p50": batch_stats.tail_ratio_p95_p50,
                    "measured_batches": batch_stats.count,
                }
                if resources.sampled_gpu_utilization_percent is not None:
                    compute_ev["sampled_gpu_utilization_percent"] = round(
                        resources.sampled_gpu_utilization_percent, 2
                    )
                candidates.append(
                    (
                        0.85,
                        BottleneckFinding(
                            classification="compute_bound",
                            role="candidate",
                            confidence="high" if batch_stats.count >= 10 else "medium",
                            scope=scope,
                            evidence=compute_ev,
                            alternative_explanations=(
                                "Model compute dominates observed step time on this setup; "
                                "changing batch size or model architecture can shift the "
                                "bottleneck.",
                            ),
                            limitations=(
                                "Heuristic training-step diagnostic; not a formal upper bound on "
                                "possible optimization gain.",
                            ),
                        ),
                    )
                )
            elif (
                data_wait_fraction <= COMPUTE_BOUND_MAX_DATA_WAIT_FRACTION
                and (not transfer_low or not stalls_low or not startup_low)
                and not candidates
            ):
                mixed_ev: dict[str, Any] = {
                    "data_wait_fraction": round(data_wait_fraction, 4),
                    "transfer_fraction": transfer_fraction,
                    "startup_fraction": startup_fraction,
                    "tail_ratio_p95_p50": batch_stats.tail_ratio_p95_p50,
                }
                candidates.append(
                    (
                        0.50,
                        BottleneckFinding(
                            classification="mixed",
                            role="candidate",
                            confidence="medium" if batch_stats.count >= 10 else "low",
                            scope=scope,
                            evidence=mixed_ev,
                            alternative_explanations=(
                                "Low median data wait coexists with non-trivial transfer, startup, "
                                "or tail stall overhead; workload is not purely compute-bound.",
                            ),
                        ),
                    )
                )
        elif missing_training:
            global_limitations.append(
                f"Missing required training diagnostic signal(s): {', '.join(missing_training)}; "
                "cannot classify as compute_bound."
            )

    # Assemble primary / secondary / mixed / unknown
    if not candidates:
        if mode == "training" and data_wait_fraction is not None:
            primary = BottleneckFinding(
                classification="mixed",
                role="primary",
                confidence="low",
                scope=scope,
                evidence={
                    "data_wait_fraction": round(data_wait_fraction, 4),
                    "transfer_fraction": transfer_fraction,
                    "startup_fraction": startup_fraction,
                    "measured_batches": batch_stats.count,
                },
                limitations=(
                    "Neither data loading nor compute clearly dominated the measured window.",
                ),
            )
        else:
            primary = BottleneckFinding(
                classification="unknown",
                role="primary",
                confidence="low" if batch_stats.count > 0 else "unavailable",
                scope=scope,
                evidence={
                    "measured_batches": batch_stats.count,
                    "startup_fraction": startup_fraction,
                    "transfer_fraction": transfer_fraction,
                    "instrumented_stages": list(stages.stages.keys()),
                },
                limitations=(
                    (
                        "Loader-only timing without explicit stage instrumentation or dominant "
                        "startup/transfer/instability signals cannot isolate an internal "
                        "bottleneck."
                    )
                    if mode == "loader"
                    else (
                        "Insufficient training diagnostic signals were observed to classify the "
                        "bottleneck reliably."
                    ),
                ),
            )
        secondary: tuple[BottleneckFinding, ...] = ()
    else:
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_score, top_finding = candidates[0]
        second_score = candidates[1][0] if len(candidates) >= 2 else 0.0

        # If two distinct non-overlapping bottleneck classes have nearly identical high severity,
        # surface primary as mixed and place both as secondary contributors when contradictory.
        if (
            len(candidates) >= 2
            and abs(top_score - second_score) <= 0.08
            and top_finding.classification not in {"memory_constrained", "compute_bound"}
            and candidates[1][1].classification not in {"memory_constrained", "compute_bound"}
            and {top_finding.classification, candidates[1][1].classification}
            not in (
                {"data_loading_bound", "transform_bound"},
                {"data_loading_bound", "storage_bound"},
                {"data_loading_bound", "decode_bound"},
                {"data_loading_bound", "collate_bound"},
            )
        ):
            primary = BottleneckFinding(
                classification="mixed",
                role="primary",
                confidence="medium",
                scope=scope,
                evidence={
                    "co_dominant_bottlenecks": [
                        top_finding.classification,
                        candidates[1][1].classification,
                    ],
                    "measured_batches": batch_stats.count,
                },
                limitations=(
                    "Multiple distinct bottlenecks contributed comparably; inspect secondary "
                    "findings and address each with targeted validation.",
                ),
            )
            secondary = tuple(
                BottleneckFinding(
                    classification=item.classification,
                    role="secondary",
                    confidence=item.confidence,
                    scope=item.scope,
                    evidence=item.evidence,
                    contradictory_observations=item.contradictory_observations,
                    alternative_explanations=item.alternative_explanations,
                    limitations=item.limitations,
                )
                for _, item in candidates
            )
        else:
            primary = BottleneckFinding(
                classification=top_finding.classification,
                role="primary",
                confidence=top_finding.confidence,
                scope=top_finding.scope,
                evidence=top_finding.evidence,
                contradictory_observations=top_finding.contradictory_observations,
                alternative_explanations=top_finding.alternative_explanations,
                limitations=top_finding.limitations,
            )
            secondary = tuple(
                BottleneckFinding(
                    classification=item.classification,
                    role="secondary",
                    confidence=item.confidence,
                    scope=item.scope,
                    evidence=item.evidence,
                    contradictory_observations=item.contradictory_observations,
                    alternative_explanations=item.alternative_explanations,
                    limitations=item.limitations,
                )
                for _, item in candidates[1:]
                if item.classification != primary.classification
            )

    return BottleneckReport(
        primary=primary,
        secondary=secondary,
        uncertain_contributors=tuple(uncertain),
        unobserved_phases=tuple(dict.fromkeys(unobserved)),
        limitations=tuple(dict.fromkeys(global_limitations)),
        confidence_note=(
            "Confidence levels ('high', 'medium', 'low', 'unavailable') reflect heuristic "
            "evidence strength within the measured scope, not statistically calibrated "
            "probabilities."
        ),
    )


def generate_recommendations(
    *,
    bottlenecks: BottleneckReport,
    config: LoaderConfig,
    mode: str,
    device_type: str,
    measured_epochs: int,
    full_epoch: bool,
    resources: ResourceSummary,
    stages: StageBreakdown,
) -> tuple[ProfileRecommendation, ...]:
    recs: list[ProfileRecommendation] = []
    seen_actions: set[str] = set()
    classes = set(bottlenecks.all_classifications())
    primary_cls = bottlenecks.primary.classification

    def add(rec: ProfileRecommendation) -> None:
        if rec.action not in seen_actions:
            seen_actions.add(rec.action)
            recs.append(rec)

    if primary_cls == "compute_bound":
        if config.num_workers == 0:
            add(
                ProfileRecommendation(
                    action="retain_current_configuration",
                    reason=(
                        "Training-aware diagnostics indicate the workload is compute-bound "
                        "with num_workers=0; additional DataLoader tuning is unlikely to "
                        "produce meaningful end-to-end speedups."
                    ),
                    evidence=bottlenecks.primary.evidence,
                    expected_benefit_category="avoid_unnecessary_optimization_cost",
                    tradeoffs=(
                        "If model compute becomes faster (e.g., mixed precision, compilation, "
                        "or faster GPU), re-profile because data loading could become exposed.",
                    ),
                    confidence=bottlenecks.primary.confidence,
                    validation_requirement=(
                        "No configuration change proposed; re-profile after model or "
                        "hardware changes."
                    ),
                )
            )
        else:
            add(
                ProfileRecommendation(
                    action="evaluate_fewer_workers",
                    reason=(
                        "Training is compute-bound while running multi-worker DataLoader "
                        f"processes (num_workers={config.num_workers}); fewer workers may "
                        "reduce CPU memory and startup overhead without slowing training."
                    ),
                    evidence={
                        **dict(bottlenecks.primary.evidence),
                        "num_workers": config.num_workers,
                    },
                    expected_benefit_category="memory_and_startup_reduction",
                    tradeoffs=(
                        "Reducing workers too aggressively could expose data waiting on later "
                        "epochs or slower samples.",
                    ),
                    confidence="medium",
                    validation_requirement=(
                        "Run apdo.optimize(..., mode='training') to verify end-to-end training "
                        "throughput does not regress."
                    ),
                )
            )

    if "worker_startup_bound" in classes and config.num_workers > 0:
        if not config.persistent_workers:
            add(
                ProfileRecommendation(
                    action="evaluate_persistent_workers",
                    reason=(
                        "Multi-worker startup and teardown represent a large share of elapsed "
                        "time; persistent_workers=True avoids respawning workers between epochs."
                    ),
                    evidence={
                        "startup_fraction": bottlenecks.primary.evidence.get("startup_fraction"),
                        "num_workers": config.num_workers,
                        "persistent_workers": config.persistent_workers,
                    },
                    expected_benefit_category="multi_epoch_startup_amortization",
                    tradeoffs=(
                        "Worker processes remain resident in RAM across epochs and between "
                        "training/validation phases; no benefit for single-epoch runs.",
                    ),
                    confidence="medium" if full_epoch else "low",
                    validation_requirement=(
                        "Validate across at least 2 full epochs with apdo.optimize(..., epochs>=2) "
                        "and verify memory retention."
                    ),
                )
            )
        add(
            ProfileRecommendation(
                action="evaluate_fewer_workers",
                reason=(
                    f"Worker startup overhead is high with num_workers={config.num_workers}; "
                    "evaluating fewer workers (including num_workers=0 for fast in-memory "
                    "datasets) can eliminate process spawn and IPC costs."
                ),
                evidence={
                    "num_workers": config.num_workers,
                    "full_epoch": full_epoch,
                },
                expected_benefit_category="lifecycle_and_memory_efficiency",
                tradeoffs=(
                    "Fewer workers can reduce steady-state throughput on CPU-heavy datasets "
                    "over long epochs.",
                ),
                confidence="medium",
                validation_requirement=(
                    "Run apdo.optimize() on a representative full-epoch or training-aware window "
                    "with independent paired validation."
                ),
            )
        )

    if "memory_constrained" in classes or "excessive_worker_count" in resources.pressure_signals:
        if config.num_workers > 0:
            add(
                ProfileRecommendation(
                    action="evaluate_fewer_workers",
                    reason=(
                        "Observed memory pressure or worker count relative to effective CPUs "
                        "suggests reducing num_workers to lower aggregate process memory."
                    ),
                    evidence={
                        "num_workers": config.num_workers,
                        "effective_cpu_count": resources.effective_cpu_count,
                        "pressure_signals": list(resources.pressure_signals),
                    },
                    expected_benefit_category="memory_stability",
                    tradeoffs=("Lower worker concurrency may reduce data loading throughput.",),
                    confidence="medium",
                    validation_requirement=(
                        "Verify both throughput and peak memory with "
                        "apdo.optimize(..., max_ram_gb=...)."
                    ),
                )
            )
        if (
            config.num_workers > 0
            and config.prefetch_factor is not None
            and config.prefetch_factor > 2
        ):
            add(
                ProfileRecommendation(
                    action="evaluate_prefetch_factor",
                    reason=(
                        f"prefetch_factor={config.prefetch_factor} queues extra batches per "
                        "worker, increasing in-flight host memory under memory pressure."
                    ),
                    evidence={
                        "prefetch_factor": config.prefetch_factor,
                        "num_workers": config.num_workers,
                    },
                    expected_benefit_category="memory_reduction",
                    tradeoffs=(
                        "Lower prefetch_factor can reduce buffering against uneven batch times.",
                    ),
                    confidence="medium",
                    validation_requirement=(
                        "Validate throughput and memory with lower prefetch_factor."
                    ),
                )
            )

    if "transfer_bound" in classes and device_type == "cuda":
        if not config.pin_memory:
            add(
                ProfileRecommendation(
                    action="evaluate_pin_memory",
                    reason=(
                        "Host-to-device transfer accounts for a significant fraction of batch "
                        "time while pin_memory=False."
                    ),
                    evidence={
                        "pin_memory": config.pin_memory,
                        "device_type": device_type,
                    },
                    expected_benefit_category="transfer_throughput",
                    tradeoffs=(
                        "Pinned host memory consumes page-locked RAM and can add allocation "
                        "overhead on small batches or memory-constrained hosts.",
                    ),
                    confidence="medium",
                    validation_requirement=(
                        "Run paired validation on CUDA (with non_blocking=True transfers in "
                        "training code if applicable) to confirm net gain."
                    ),
                )
            )
        add(
            ProfileRecommendation(
                action="investigate_host_to_device_transfer",
                reason=(
                    "Host-to-device copy overhead is elevated; inspect batch tensor dtype, "
                    "size, pin_memory, and non-blocking transfer overlap."
                ),
                evidence={"pin_memory": config.pin_memory, "device_type": device_type},
                expected_benefit_category="transfer_and_overlap_efficiency",
                tradeoffs=(
                    "Async non-blocking copies require pinned tensors and careful synchronization.",
                ),
                confidence="medium",
                validation_requirement=(
                    "Re-profile with timing_profile='detailed' after transfer changes."
                ),
            )
        )

    if "transform_bound" in classes:
        add(
            ProfileRecommendation(
                action="investigate_expensive_transforms",
                reason=(
                    "Explicit stage instrumentation shows CPU transforms dominate pipeline work."
                ),
                evidence={
                    k: v.to_dict()
                    for k, v in stages.stages.items()
                    if k in {"transform", "augment", "tokenize"}
                },
                expected_benefit_category="cpu_preprocessing_efficiency",
                tradeoffs=(
                    "Moving transforms to GPU or vectorizing batches changes execution semantics "
                    "and must preserve training equivalence.",
                ),
                confidence="high",
                validation_requirement=(
                    "Verify sample/training equivalence and re-profile or run apdo.optimize()."
                ),
            )
        )
        if config.num_workers < min(4, resources.effective_cpu_count) and (
            "memory_constrained" not in classes
        ):
            add(
                ProfileRecommendation(
                    action="evaluate_additional_workers",
                    reason=(
                        "CPU transforms dominate instrumented work and current num_workers is "
                        "below available CPU cores; parallel workers may overlap transform work."
                    ),
                    evidence={
                        "num_workers": config.num_workers,
                        "effective_cpu_count": resources.effective_cpu_count,
                    },
                    expected_benefit_category="cpu_parallelism",
                    tradeoffs=(
                        "Additional workers increase process spawn cost, RAM usage, "
                        "and IPC overhead.",
                    ),
                    confidence="medium",
                    validation_requirement=(
                        "Run apdo.optimize() over full epochs or training mode to validate "
                        "net speedup."
                    ),
                )
            )

    if "decode_bound" in classes:
        add(
            ProfileRecommendation(
                action="investigate_decoding_pipeline",
                reason=(
                    "Explicit stage instrumentation shows sample decoding dominates pipeline work."
                ),
                evidence={"decode": stages.stages["decode"].to_dict()}
                if "decode" in stages.stages
                else {},
                expected_benefit_category="decode_efficiency",
                tradeoffs=(
                    "Pre-decoding or faster codecs trade storage space or library dependencies.",
                ),
                confidence="high",
                validation_requirement="Re-profile after decoder changes to measure actual impact.",
            )
        )

    if "storage_bound" in classes:
        add(
            ProfileRecommendation(
                action="investigate_storage_latency",
                reason="Explicit stage instrumentation shows storage reads dominate pipeline work.",
                evidence={"storage": stages.stages["storage"].to_dict()}
                if "storage" in stages.stages
                else {},
                expected_benefit_category="io_latency_reduction",
                tradeoffs=("Increasing workers on random-I/O storage can worsen disk contention.",),
                confidence="high",
                validation_requirement=(
                    "Test sharded/sequential formats, local caching, or modest worker counts "
                    "with validation."
                ),
            )
        )

    if "collate_bound" in classes:
        add(
            ProfileRecommendation(
                action="investigate_collation",
                reason="Explicit stage instrumentation shows collate_fn dominates pipeline work.",
                evidence={"collate": stages.stages["collate"].to_dict()}
                if "collate" in stages.stages
                else {},
                expected_benefit_category="batch_assembly_efficiency",
                tradeoffs=(
                    "Optimizing padding or tensor stacking requires verifying batch output "
                    "equivalence.",
                ),
                confidence="high",
                validation_requirement=(
                    "Re-profile after optimizing collate_fn and verify identical outputs."
                ),
            )
        )

    if "data_loading_bound" in classes:
        if (
            config.num_workers == 0
            and resources.effective_cpu_count > 1
            and ("memory_constrained" not in classes)
        ):
            add(
                ProfileRecommendation(
                    action="evaluate_additional_workers",
                    reason=(
                        "Data loading accounts for a large share of training step time with "
                        "num_workers=0; worker processes may hide loading behind compute."
                    ),
                    evidence=bottlenecks.primary.evidence,
                    expected_benefit_category="data_loading_throughput",
                    tradeoffs=(
                        "Worker startup cost and RAM usage can outweigh steady-state gains on "
                        "short epochs or small datasets.",
                    ),
                    confidence="medium",
                    validation_requirement=(
                        "Run apdo.optimize(..., mode='training', search_strategy='efficient') to "
                        "validate end-to-end speedup."
                    ),
                )
            )
        if not stages.instrumented:
            add(
                ProfileRecommendation(
                    action="enable_stage_instrumentation",
                    reason=(
                        "Data loading dominates wait time, but internal stages were not observed; "
                        "instrumenting dataset/transforms/collate isolates the exact bottleneck."
                    ),
                    evidence={"instrumented": False},
                    expected_benefit_category="diagnostic_clarity",
                    tradeoffs=("Explicit stage wrappers add small per-sample timing overhead.",),
                    confidence="high",
                    validation_requirement=(
                        "Re-run apdo.profile(..., instrument_stages=True) or wrap transforms with "
                        "apdo.instrument_transform()."
                    ),
                )
            )

    if "latency_instability" in classes:
        if config.num_workers > 0:
            add(
                ProfileRecommendation(
                    action="evaluate_prefetch_factor",
                    reason=(
                        "High batch latency tail or variability was observed; tuning "
                        "prefetch_factor can help buffer intermittent slow batches."
                    ),
                    evidence={
                        "prefetch_factor": config.prefetch_factor,
                        "num_workers": config.num_workers,
                    },
                    expected_benefit_category="tail_latency_smoothing",
                    tradeoffs=("Higher prefetch_factor increases host RAM usage.",),
                    confidence="low",
                    validation_requirement=(
                        "Validate both P95 latency and memory with apdo.optimize() or "
                        "paired profiling."
                    ),
                )
            )
        add(
            ProfileRecommendation(
                action="investigate_slow_batches",
                reason=(
                    "Intermittent slow batches create significant tail latency; inspect sample "
                    "length variance, dynamic padding, storage stalls, or host contention."
                ),
                evidence={"unobserved_phases": list(bottlenecks.unobserved_phases)},
                expected_benefit_category="tail_latency_reduction",
                tradeoffs=(
                    "Requires inspecting sample-level variance or running stage instrumentation.",
                ),
                confidence="medium",
                validation_requirement=(
                    "Inspect timeline outliers and re-profile with stage instrumentation."
                ),
            )
        )

    if primary_cls == "unknown" and mode == "loader":
        add(
            ProfileRecommendation(
                action="profile_in_training_mode_or_instrument_stages",
                reason=(
                    "Loader-only profiling without stage instrumentation cannot determine whether "
                    "data loading bottlenecks training or which internal stage dominates."
                ),
                evidence={
                    "mode": mode,
                    "instrumented": stages.instrumented,
                },
                expected_benefit_category="diagnostic_clarity",
                tradeoffs=("Training-aware profiling requires an isolated training_step_factory.",),
                confidence="high",
                validation_requirement=(
                    "Re-profile with mode='training' and training_step_factory or "
                    "instrument_stages=True, or run apdo.optimize() for paired validation."
                ),
            )
        )

    if not recs:
        add(
            ProfileRecommendation(
                action="run_validated_optimization_if_tuning_desired",
                reason=(
                    "Measurements did not isolate a single dominant configuration fix; use "
                    "statistically validated benchmarking before changing DataLoader settings."
                ),
                evidence={"primary_classification": primary_cls},
                expected_benefit_category="evidence_based_tuning",
                tradeoffs=("Optimization incurs search and validation wall-clock cost.",),
                confidence="low",
                validation_requirement="Run apdo.optimize(..., search_strategy='efficient').",
            )
        )

    return tuple(recs)
