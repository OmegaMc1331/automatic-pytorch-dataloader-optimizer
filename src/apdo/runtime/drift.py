from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from apdo.metrics import median
from apdo.runtime.config import DRIFT_DETECTORS

DRIFT_EVENT_TYPES = (
    "batch_latency_increase",
    "throughput_degradation",
    "cpu_contention_increase",
    "cpu_contention_decrease",
    "memory_pressure_increase",
    "latency_variability_increase",
    "data_bound_shift",
    "compute_bound_shift",
    "workload_improvement",
)


@dataclass(frozen=True, slots=True)
class DriftObservation:
    epoch: int
    median_batch_latency_s: float | None
    sample_throughput: float | None
    data_wait_fraction: float | None
    batch_cv: float | None
    host_memory_pressure_fraction: float | None
    cpu_utilization_ratio: float | None
    epoch_wall_s: float


@dataclass(frozen=True, slots=True)
class DriftEvent:
    epoch: int
    detector: str
    event_type: str
    metric_name: str
    baseline_value: float
    observed_value: float
    relative_change: float
    score: float
    sustained_observations: int
    direction: str
    note: str
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "detector": self.detector,
            "event_type": self.event_type,
            "metric_name": self.metric_name,
            "baseline_value": self.baseline_value,
            "observed_value": self.observed_value,
            "relative_change": self.relative_change,
            "score": self.score,
            "sustained_observations": self.sustained_observations,
            "direction": self.direction,
            "note": self.note,
            "timestamp": self.timestamp,
        }


def _mad(values: Sequence[float], med: float) -> float:
    deviations = [abs(v - med) for v in values]
    raw = median(deviations)
    if raw is None:
        return 0.0
    return max(0.0, float(raw) * 1.4826)


def _safe_rel_change(observed: float, baseline: float) -> float:
    denom = max(abs(baseline), 1e-9)
    return (observed - baseline) / denom


class _ScalarEWMATracker:
    def __init__(
        self,
        *,
        alpha: float = 0.35,
        min_baseline: int = 2,
        z_threshold: float = 2.5,
        min_rel_change: float = 0.15,
    ) -> None:
        self._alpha = alpha
        self._min_baseline = min_baseline
        self._z_threshold = z_threshold
        self._min_rel_change = min_rel_change
        self._baseline_samples: list[float] = []
        self._ref_mean: float | None = None
        self._ref_std: float = 0.0
        self._ewma: float | None = None
        self._count = 0

    def reset(self) -> None:
        self._baseline_samples.clear()
        self._ref_mean = None
        self._ref_std = 0.0
        self._ewma = None
        self._count = 0

    def update(self, value: float) -> tuple[str | None, float, float, float]:
        self._count += 1
        if len(self._baseline_samples) < self._min_baseline:
            self._baseline_samples.append(value)
            self._ref_mean = sum(self._baseline_samples) / len(self._baseline_samples)
            if len(self._baseline_samples) >= 2:
                var = sum((v - self._ref_mean) ** 2 for v in self._baseline_samples) / (
                    len(self._baseline_samples) - 1
                )
                self._ref_std = math.sqrt(max(var, 0.0))
            self._ewma = self._ref_mean
            return None, self._ref_mean, 0.0, 0.0

        assert self._ref_mean is not None
        assert self._ewma is not None
        self._ewma = self._alpha * value + (1.0 - self._alpha) * self._ewma
        scale = max(self._ref_std, abs(self._ref_mean) * 0.05, 1e-9)
        rel = _safe_rel_change(self._ewma, self._ref_mean)
        z = (self._ewma - self._ref_mean) / scale
        if abs(rel) >= self._min_rel_change and abs(z) >= self._z_threshold:
            return ("increase" if rel > 0 else "decrease"), self._ref_mean, rel, abs(z)
        # Slowly adapt baseline when stable to prevent slow numerical drift
        if abs(rel) < self._min_rel_change * 0.5:
            self._baseline_samples.append(value)
            if len(self._baseline_samples) > 12:
                self._baseline_samples.pop(0)
            self._ref_mean = sum(self._baseline_samples) / len(self._baseline_samples)
            if len(self._baseline_samples) >= 2:
                var = sum((v - self._ref_mean) ** 2 for v in self._baseline_samples) / (
                    len(self._baseline_samples) - 1
                )
                self._ref_std = math.sqrt(max(var, 0.0))
        return None, self._ref_mean, rel, abs(z)


class _ScalarRollingRobustTracker:
    def __init__(
        self,
        *,
        window: int = 3,
        min_rel_change: float = 0.15,
        robust_z_threshold: float = 2.5,
    ) -> None:
        self._window = max(2, window)
        self._min_rel_change = min_rel_change
        self._z_threshold = robust_z_threshold
        self._ref: list[float] = []
        self._recent: deque[float] = deque(maxlen=self._window)

    def reset(self) -> None:
        self._ref.clear()
        self._recent.clear()

    def update(self, value: float) -> tuple[str | None, float, float, float]:
        if len(self._ref) < self._window:
            self._ref.append(value)
            ref_med = float(median(self._ref) or value)
            return None, ref_med, 0.0, 0.0

        self._recent.append(value)
        ref_med = float(median(self._ref) or value)
        if len(self._recent) < 2:
            return None, ref_med, 0.0, 0.0

        recent_med = float(median(list(self._recent)) or value)
        mad = _mad(self._ref, ref_med)
        scale = max(mad, abs(ref_med) * 0.05, 1e-9)
        rel = _safe_rel_change(recent_med, ref_med)
        z = (recent_med - ref_med) / scale
        if abs(rel) >= self._min_rel_change and abs(z) >= self._z_threshold:
            return ("increase" if rel > 0 else "decrease"), ref_med, rel, abs(z)
        if abs(rel) < self._min_rel_change * 0.5 and len(self._ref) < self._window * 3:
            self._ref.append(value)
        return None, ref_med, rel, abs(z)


class _ScalarPageHinkleyTracker:
    def __init__(
        self,
        *,
        min_baseline: int = 2,
        min_rel_change: float = 0.15,
        delta_fraction: float = 0.05,
        threshold_multiplier: float = 0.30,
    ) -> None:
        self._min_baseline = min_baseline
        self._min_rel_change = min_rel_change
        self._delta_fraction = delta_fraction
        self._threshold_multiplier = threshold_multiplier
        self._baseline_values: list[float] = []
        self._ref_mean: float | None = None
        self._pos_cum = 0.0
        self._pos_min = 0.0
        self._neg_cum = 0.0
        self._neg_max = 0.0

    def reset(self) -> None:
        self._baseline_values.clear()
        self._ref_mean = None
        self._pos_cum = 0.0
        self._pos_min = 0.0
        self._neg_cum = 0.0
        self._neg_max = 0.0

    def update(self, value: float) -> tuple[str | None, float, float, float]:
        if len(self._baseline_values) < self._min_baseline:
            self._baseline_values.append(value)
            self._ref_mean = sum(self._baseline_values) / len(self._baseline_values)
            return None, self._ref_mean, 0.0, 0.0

        assert self._ref_mean is not None
        scale = max(abs(self._ref_mean), 1e-9)
        rel = _safe_rel_change(value, self._ref_mean)
        delta = self._delta_fraction * scale
        lam = self._threshold_multiplier * scale

        self._pos_cum += (value - self._ref_mean) - delta
        if self._pos_cum < self._pos_min:
            self._pos_min = self._pos_cum
        pos_stat = self._pos_cum - self._pos_min

        self._neg_cum += (value - self._ref_mean) + delta
        if self._neg_cum > self._neg_max:
            self._neg_max = self._neg_cum
        neg_stat = self._neg_max - self._neg_cum

        score = max(pos_stat, neg_stat) / max(lam, 1e-9)
        if pos_stat > lam and rel >= self._min_rel_change:
            return "increase", self._ref_mean, rel, score
        if neg_stat > lam and rel <= -self._min_rel_change:
            return "decrease", self._ref_mean, rel, score
        return None, self._ref_mean, rel, score


class WorkloadDriftDetector:
    """Conservative multi-signal workload drift detector with hysteresis and cooldown."""

    def __init__(
        self,
        *,
        method: str = "hybrid",
        window: int = 3,
        hysteresis: int = 2,
        cooldown_epochs: int = 2,
        sensitivity: float = 0.15,
        memory_pressure_threshold: float = 0.85,
    ) -> None:
        if method not in DRIFT_DETECTORS:
            raise ValueError(f"unsupported drift detector: {method!r}")
        self.method = method
        self.window = max(2, window)
        self.hysteresis = max(1, hysteresis)
        self.cooldown_epochs = max(0, cooldown_epochs)
        self.sensitivity = max(0.02, sensitivity)
        self.memory_pressure_threshold = memory_pressure_threshold

        self._metrics = (
            "median_batch_latency_s",
            "sample_throughput",
            "data_wait_fraction",
            "batch_cv",
            "cpu_utilization_ratio",
            "host_memory_pressure_fraction",
        )
        self._ewma: dict[str, _ScalarEWMATracker] = {}
        self._rolling: dict[str, _ScalarRollingRobustTracker] = {}
        self._ph: dict[str, _ScalarPageHinkleyTracker] = {}
        self._streaks: dict[tuple[str, str], int] = {}
        self._last_trigger_epoch: int | None = None
        self._history: list[DriftObservation] = []
        self._init_trackers()

    def _init_trackers(self) -> None:
        min_base = max(2, self.window - 1)
        for name in self._metrics:
            rel_min = self.sensitivity
            if name == "batch_cv":
                rel_min = max(0.40, self.sensitivity * 2.5)
            elif name == "host_memory_pressure_fraction":
                rel_min = max(0.10, self.sensitivity * 0.75)
            elif name == "data_wait_fraction":
                rel_min = max(0.25, self.sensitivity * 1.5)
            self._ewma[name] = _ScalarEWMATracker(
                min_baseline=min_base,
                min_rel_change=rel_min,
            )
            self._rolling[name] = _ScalarRollingRobustTracker(
                window=self.window,
                min_rel_change=rel_min,
            )
            self._ph[name] = _ScalarPageHinkleyTracker(
                min_baseline=min_base,
                min_rel_change=rel_min,
                delta_fraction=max(0.03, rel_min * 0.30),
                threshold_multiplier=max(0.20, rel_min * 1.4),
            )
        self._streaks.clear()

    def reset_for_new_config(self, *, epoch: int | None = None) -> None:
        """Reset reference baselines after an explicit configuration change."""
        self._init_trackers()
        if epoch is not None:
            self._last_trigger_epoch = epoch

    def _extract_values(self, obs: DriftObservation) -> dict[str, float]:
        raw = {
            "median_batch_latency_s": obs.median_batch_latency_s,
            "sample_throughput": obs.sample_throughput,
            "data_wait_fraction": obs.data_wait_fraction,
            "batch_cv": obs.batch_cv,
            "cpu_utilization_ratio": obs.cpu_utilization_ratio,
            "host_memory_pressure_fraction": obs.host_memory_pressure_fraction,
        }
        return {
            k: float(v)
            for k, v in raw.items()
            if v is not None and math.isfinite(float(v)) and float(v) >= 0.0
        }

    def _classify_event(
        self,
        metric_name: str,
        direction: str,
        baseline: float,
        observed: float,
    ) -> str | None:
        if metric_name == "median_batch_latency_s":
            return "batch_latency_increase" if direction == "increase" else "workload_improvement"
        if metric_name == "sample_throughput":
            return "throughput_degradation" if direction == "decrease" else "workload_improvement"
        if metric_name == "data_wait_fraction":
            if direction == "increase" and observed >= 0.15:
                return "data_bound_shift"
            if direction == "decrease" and baseline >= 0.15 and observed < 0.12:
                return "compute_bound_shift"
            return None
        if metric_name == "batch_cv":
            return "latency_variability_increase" if direction == "increase" else None
        if metric_name == "cpu_utilization_ratio":
            return (
                "cpu_contention_increase" if direction == "increase" else "cpu_contention_decrease"
            )
        if metric_name == "host_memory_pressure_fraction":
            if direction == "increase" and observed >= self.memory_pressure_threshold * 0.9:
                return "memory_pressure_increase"
            return None
        return None

    def update(self, obs: DriftObservation) -> list[DriftEvent]:
        self._history.append(obs)
        values = self._extract_values(obs)
        now_iso = datetime.now(timezone.utc).isoformat()
        in_cooldown = (
            self._last_trigger_epoch is not None
            and (obs.epoch - self._last_trigger_epoch) <= self.cooldown_epochs
        )

        # Always check hard memory pressure threshold regardless of baseline drift
        hard_events: list[DriftEvent] = []
        mem_p = values.get("host_memory_pressure_fraction")
        if mem_p is not None and mem_p >= self.memory_pressure_threshold:
            key = ("host_memory_pressure_fraction", "hard")
            self._streaks[key] = self._streaks.get(key, 0) + 1
            if self._streaks[key] >= 1 and not in_cooldown:
                hard_events.append(
                    DriftEvent(
                        epoch=obs.epoch,
                        detector=self.method,
                        event_type="memory_pressure_increase",
                        metric_name="host_memory_pressure_fraction",
                        baseline_value=self.memory_pressure_threshold,
                        observed_value=mem_p,
                        relative_change=_safe_rel_change(mem_p, self.memory_pressure_threshold),
                        score=mem_p / max(self.memory_pressure_threshold, 1e-6),
                        sustained_observations=self._streaks[key],
                        direction="increase",
                        note=(
                            f"Host memory pressure {mem_p * 100:.1f}% reached threshold "
                            f"{self.memory_pressure_threshold * 100:.1f}%."
                        ),
                        timestamp=now_iso,
                    )
                )
        else:
            self._streaks[("host_memory_pressure_fraction", "hard")] = 0

        detected: list[DriftEvent] = list(hard_events)
        for name, val in values.items():
            e_dir, e_ref, e_rel, e_score = self._ewma[name].update(val)
            r_dir, r_ref, r_rel, r_score = self._rolling[name].update(val)
            p_dir, p_ref, p_rel, p_score = self._ph[name].update(val)

            chosen_dir: str | None = None
            ref_val = e_ref
            rel_val = e_rel
            score = e_score
            if self.method == "ewma":
                chosen_dir, ref_val, rel_val, score = e_dir, e_ref, e_rel, e_score
            elif self.method == "rolling_robust":
                chosen_dir, ref_val, rel_val, score = r_dir, r_ref, r_rel, r_score
            elif self.method == "page_hinkley":
                chosen_dir, ref_val, rel_val, score = p_dir, p_ref, p_rel, p_score
            else:
                # Hybrid: require agreement between at least 2 detectors OR strong EWMA + PH
                votes = [d for d in (e_dir, r_dir, p_dir) if d is not None]
                if len(votes) >= 2 and votes.count(votes[0]) >= 2:
                    chosen_dir = votes[0]
                    ref_val = r_ref if r_dir == chosen_dir else e_ref
                    rel_val = r_rel if r_dir == chosen_dir else e_rel
                    score = max(e_score, r_score, p_score)
                elif p_dir is not None and abs(p_rel) >= self.sensitivity * 2.0 and p_score >= 2.0:
                    chosen_dir, ref_val, rel_val, score = p_dir, p_ref, p_rel, p_score

            # Update streaks with hysteresis
            for d_opt in ("increase", "decrease"):
                key = (name, d_opt)
                if chosen_dir == d_opt:
                    self._streaks[key] = self._streaks.get(key, 0) + 1
                else:
                    self._streaks[key] = 0

            if chosen_dir is None:
                continue
            streak = self._streaks[(name, chosen_dir)]
            # Strong sudden shift (>3x sensitivity) may trigger on hysteresis-1 (min 1)
            required_streak = (
                1
                if abs(rel_val) >= self.sensitivity * 3.0 and self.hysteresis <= 2
                else self.hysteresis
            )
            if streak < required_streak or in_cooldown:
                continue

            event_type = self._classify_event(name, chosen_dir, ref_val, val)
            if event_type is None:
                continue
            detected.append(
                DriftEvent(
                    epoch=obs.epoch,
                    detector=self.method,
                    event_type=event_type,
                    metric_name=name,
                    baseline_value=ref_val,
                    observed_value=val,
                    relative_change=rel_val,
                    score=score,
                    sustained_observations=streak,
                    direction=chosen_dir,
                    note=(
                        f"{name} shifted {rel_val * 100:+.1f}% "
                        f"(baseline {ref_val:.4g} -> observed {val:.4g}) "
                        f"over {streak} observation(s) via {self.method}."
                    ),
                    timestamp=now_iso,
                )
            )

        if detected:
            self._last_trigger_epoch = obs.epoch
        return detected
