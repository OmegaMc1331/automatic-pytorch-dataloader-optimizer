from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from apdo.metrics import percentile

DEFAULT_MAX_LATENCY_SAMPLES = 50_000
SMALL_SAMPLE_PERCENTILE_THRESHOLD = 20
SLOW_BATCH_MEDIAN_MULTIPLIER = 3.0


@dataclass(frozen=True, slots=True)
class BatchLatencyStats:
    count: int
    samples_processed: int
    mean_s: float | None
    median_s: float | None
    min_s: float | None
    max_s: float | None
    stdev_s: float | None
    cv: float | None
    p50_s: float | None
    p90_s: float | None
    p95_s: float | None
    p99_s: float | None
    throughput_samples_per_s: float | None
    tail_ratio_p95_p50: float | None
    tail_ratio_p99_p50: float | None
    slow_batch_threshold_s: float | None
    slow_batch_count: int
    slow_batch_fraction: float | None
    exact_percentiles: bool
    stored_sample_count: int
    non_finite_excluded: int = 0
    small_sample_caveat: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "samples_processed": self.samples_processed,
            "mean_s": self.mean_s,
            "median_s": self.median_s,
            "min_s": self.min_s,
            "max_s": self.max_s,
            "stdev_s": self.stdev_s,
            "cv": self.cv,
            "p50_s": self.p50_s,
            "p90_s": self.p90_s,
            "p95_s": self.p95_s,
            "p99_s": self.p99_s,
            "throughput_samples_per_s": self.throughput_samples_per_s,
            "tail_ratio_p95_p50": self.tail_ratio_p95_p50,
            "tail_ratio_p99_p50": self.tail_ratio_p99_p50,
            "slow_batch_threshold_s": self.slow_batch_threshold_s,
            "slow_batch_count": self.slow_batch_count,
            "slow_batch_fraction": self.slow_batch_fraction,
            "exact_percentiles": self.exact_percentiles,
            "stored_sample_count": self.stored_sample_count,
            "non_finite_excluded": self.non_finite_excluded,
            "small_sample_caveat": self.small_sample_caveat,
        }


class BoundedLatencyCollector:
    def __init__(
        self,
        *,
        max_samples: int = DEFAULT_MAX_LATENCY_SAMPLES,
        seed: int = 42,
    ) -> None:
        if max_samples < 1:
            raise ValueError("max_samples must be at least 1")
        self._max_samples = max_samples
        self._rng = random.Random(seed)
        self._samples: list[float] = []
        self._count = 0
        self._non_finite = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._min: float | None = None
        self._max: float | None = None
        self._total = 0.0

    @property
    def count(self) -> int:
        return self._count

    @property
    def exact_percentiles(self) -> bool:
        return self._count <= self._max_samples

    @property
    def stored_samples(self) -> tuple[float, ...]:
        return tuple(self._samples)

    def add(self, value: float) -> None:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0.0
        ):
            self._non_finite += 1
            return
        val = float(value)
        self._count += 1
        self._total += val
        delta = val - self._mean
        self._mean += delta / self._count
        delta2 = val - self._mean
        self._m2 += delta * delta2
        if self._min is None or val < self._min:
            self._min = val
        if self._max is None or val > self._max:
            self._max = val

        if len(self._samples) < self._max_samples:
            self._samples.append(val)
        else:
            slot = self._rng.randrange(self._count)
            if slot < self._max_samples:
                self._samples[slot] = val

    def extend(self, values: list[float] | tuple[float, ...]) -> None:
        for value in values:
            self.add(value)

    def summarize(
        self,
        *,
        samples_processed: int = 0,
        elapsed_s: float | None = None,
    ) -> BatchLatencyStats:
        if self._count == 0 or not self._samples:
            return BatchLatencyStats(
                count=0,
                samples_processed=samples_processed,
                mean_s=None,
                median_s=None,
                min_s=None,
                max_s=None,
                stdev_s=None,
                cv=None,
                p50_s=None,
                p90_s=None,
                p95_s=None,
                p99_s=None,
                throughput_samples_per_s=None,
                tail_ratio_p95_p50=None,
                tail_ratio_p99_p50=None,
                slow_batch_threshold_s=None,
                slow_batch_count=0,
                slow_batch_fraction=None,
                exact_percentiles=True,
                stored_sample_count=0,
                non_finite_excluded=self._non_finite,
                small_sample_caveat="No finite batch latency observations were recorded.",
            )

        stdev_val = math.sqrt(self._m2 / (self._count - 1)) if self._count >= 2 else 0.0
        cv_val = stdev_val / self._mean if self._mean > 0.0 else 0.0
        p50 = percentile(self._samples, 0.50)
        p90 = percentile(self._samples, 0.90)
        p95 = percentile(self._samples, 0.95)
        p99 = percentile(self._samples, 0.99)
        tail_95 = p95 / p50 if p50 > 0.0 else None
        tail_99 = p99 / p50 if p50 > 0.0 else None

        threshold = max(p50 * SLOW_BATCH_MEDIAN_MULTIPLIER, self._mean + 2.0 * stdev_val)
        if threshold <= 0.0:
            threshold = None
            slow_count = 0
            slow_fraction = 0.0
        else:
            slow_in_stored = sum(1 for item in self._samples if item > threshold)
            if self.exact_percentiles:
                slow_count = slow_in_stored
                slow_fraction = slow_count / self._count
            else:
                slow_fraction = slow_in_stored / len(self._samples)
                slow_count = round(slow_fraction * self._count)

        denom = elapsed_s if (elapsed_s is not None and elapsed_s > 0.0) else self._total
        throughput = samples_processed / denom if samples_processed > 0 and denom > 0.0 else None

        caveat: str | None = None
        if self._count < SMALL_SAMPLE_PERCENTILE_THRESHOLD:
            caveat = (
                f"Only {self._count} batch observation(s) recorded; upper percentiles "
                f"(P90/P95/P99) have high discretization uncertainty on samples under "
                f"{SMALL_SAMPLE_PERCENTILE_THRESHOLD} batches."
            )
        elif not self.exact_percentiles:
            caveat = (
                f"Percentiles were estimated from a bounded reservoir sample of "
                f"{len(self._samples)} out of {self._count} observations; mean, min, max, "
                "and stdev are exact."
            )

        return BatchLatencyStats(
            count=self._count,
            samples_processed=samples_processed,
            mean_s=self._mean,
            median_s=p50,
            min_s=self._min,
            max_s=self._max,
            stdev_s=stdev_val,
            cv=cv_val,
            p50_s=p50,
            p90_s=p90,
            p95_s=p95,
            p99_s=p99,
            throughput_samples_per_s=throughput,
            tail_ratio_p95_p50=tail_95,
            tail_ratio_p99_p50=tail_99,
            slow_batch_threshold_s=threshold,
            slow_batch_count=slow_count,
            slow_batch_fraction=slow_fraction,
            exact_percentiles=self.exact_percentiles,
            stored_sample_count=len(self._samples),
            non_finite_excluded=self._non_finite,
            small_sample_caveat=caveat,
        )
