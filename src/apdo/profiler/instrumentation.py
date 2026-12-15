from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from torch.utils.data import Dataset, get_worker_info

from apdo.errors import ConfigurationError
from apdo.profiler.stats import BoundedLatencyCollector

_clock = time.perf_counter

KNOWN_STAGE_NAMES = (
    "dataset_getitem",
    "storage",
    "decode",
    "tokenize",
    "transform",
    "augment",
    "collate",
)

MAX_BUFFERED_RECORDS_PER_BATCH = 4096

_LOCAL = threading.local()


def _stage_buffer() -> list[tuple[str, float]]:
    buf = getattr(_LOCAL, "stage_records", None)
    if buf is None:
        buf = []
        _LOCAL.stage_records = buf
    return buf


def record_stage_timing(stage: str, duration_s: float) -> None:
    buf = _stage_buffer()
    if len(buf) < MAX_BUFFERED_RECORDS_PER_BATCH:
        buf.append((stage, duration_s))


def drain_stage_timings() -> dict[str, dict[str, float | int]]:
    buf = _stage_buffer()
    if not buf:
        return {}
    records = list(buf)
    buf.clear()
    grouped: dict[str, dict[str, float | int]] = {}
    for stage, duration_s in records:
        entry = grouped.get(stage)
        if entry is None:
            grouped[stage] = {
                "count": 1,
                "sum_s": duration_s,
                "max_s": duration_s,
                "min_s": duration_s,
            }
        else:
            entry["count"] = int(entry["count"]) + 1
            entry["sum_s"] = float(entry["sum_s"]) + duration_s
            if duration_s > float(entry["max_s"]):
                entry["max_s"] = duration_s
            if duration_s < float(entry["min_s"]):
                entry["min_s"] = duration_s
    return grouped


def clear_stage_timings() -> None:
    _stage_buffer().clear()


@dataclass(frozen=True, slots=True)
class _TelemetryEnvelope:
    payload: Any
    worker_id: int | None
    worker_pid: int
    stages: dict[str, dict[str, float | int]]


def unwrap_telemetry(batch: Any) -> tuple[Any, dict[str, Any] | None]:
    if isinstance(batch, _TelemetryEnvelope):
        return batch.payload, {
            "worker_id": batch.worker_id,
            "worker_pid": batch.worker_pid,
            "stages": batch.stages,
        }
    return batch, None


class InstrumentingTransform:
    def __init__(self, transform: Callable[..., Any], stage: str = "transform") -> None:
        if not callable(transform):
            raise ConfigurationError("transform must be callable")
        if not isinstance(stage, str) or not stage.strip():
            raise ConfigurationError("stage must be a non-empty string")
        self.transform = transform
        self.stage = stage.strip()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        start = _clock()
        try:
            return self.transform(*args, **kwargs)
        finally:
            record_stage_timing(self.stage, max(0.0, _clock() - start))


class InstrumentingDataset(Dataset):
    def __init__(
        self,
        dataset: Dataset,
        *,
        stage: str = "dataset_getitem",
    ) -> None:
        if not hasattr(dataset, "__getitem__") or not hasattr(dataset, "__len__"):
            raise ConfigurationError(
                "dataset must be a map-style dataset with __len__ and __getitem__"
            )
        if not isinstance(stage, str) or not stage.strip():
            raise ConfigurationError("stage must be a non-empty string")
        self.dataset = dataset
        self.stage = stage.strip()

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: Any) -> Any:
        start = _clock()
        try:
            return self.dataset[index]
        finally:
            record_stage_timing(self.stage, max(0.0, _clock() - start))


class InstrumentingCollate:
    def __init__(
        self,
        collate_fn: Callable[..., Any],
        *,
        emit_envelope: bool = True,
    ) -> None:
        if not callable(collate_fn):
            raise ConfigurationError("collate_fn must be callable")
        self.collate_fn = collate_fn
        self.emit_envelope = bool(emit_envelope)

    def __call__(self, batch: Any) -> Any:
        stages = drain_stage_timings()
        start = _clock()
        result = self.collate_fn(batch)
        collate_s = max(0.0, _clock() - start)
        if not self.emit_envelope:
            record_stage_timing("collate", collate_s)
            return result
        existing = stages.get("collate")
        if existing is None:
            stages["collate"] = {
                "count": 1,
                "sum_s": collate_s,
                "max_s": collate_s,
                "min_s": collate_s,
            }
        else:
            existing["count"] = int(existing["count"]) + 1
            existing["sum_s"] = float(existing["sum_s"]) + collate_s
            existing["max_s"] = max(float(existing["max_s"]), collate_s)
            existing["min_s"] = min(float(existing["min_s"]), collate_s)
        info = get_worker_info()
        worker_id = info.id if info is not None else None
        return _TelemetryEnvelope(
            payload=result,
            worker_id=worker_id,
            worker_pid=os.getpid(),
            stages=stages,
        )


def instrument_transform(
    transform: Callable[..., Any],
    *,
    stage: str = "transform",
) -> InstrumentingTransform:
    return InstrumentingTransform(transform, stage=stage)


def instrument_dataset(
    dataset: Dataset,
    *,
    stage: str = "dataset_getitem",
) -> InstrumentingDataset:
    return InstrumentingDataset(dataset, stage=stage)


def instrument_collate(
    collate_fn: Callable[..., Any],
    *,
    emit_envelope: bool = True,
) -> InstrumentingCollate:
    return InstrumentingCollate(collate_fn, emit_envelope=emit_envelope)


@dataclass(frozen=True, slots=True)
class StageMetrics:
    stage: str
    call_count: int
    batch_count: int
    cumulative_worker_time_s: float
    mean_per_call_s: float | None
    median_per_batch_s: float | None
    p95_per_batch_s: float | None
    max_per_call_s: float | None
    share_of_instrumented_work: float | None
    worker_ids: tuple[int, ...]
    worker_pids: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "call_count": self.call_count,
            "batch_count": self.batch_count,
            "cumulative_worker_time_s": self.cumulative_worker_time_s,
            "mean_per_call_s": self.mean_per_call_s,
            "median_per_batch_s": self.median_per_batch_s,
            "p95_per_batch_s": self.p95_per_batch_s,
            "max_per_call_s": self.max_per_call_s,
            "share_of_instrumented_work": self.share_of_instrumented_work,
            "worker_ids": list(self.worker_ids),
            "worker_pids": list(self.worker_pids),
        }


@dataclass(frozen=True, slots=True)
class StageBreakdown:
    instrumented: bool
    stages: Mapping[str, StageMetrics]
    total_cumulative_worker_time_s: float
    worker_ids_observed: tuple[int, ...]
    worker_pids_observed: tuple[int, ...]
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrumented": self.instrumented,
            "stages": {name: item.to_dict() for name, item in self.stages.items()},
            "total_cumulative_worker_time_s": self.total_cumulative_worker_time_s,
            "worker_ids_observed": list(self.worker_ids_observed),
            "worker_pids_observed": list(self.worker_pids_observed),
            "note": self.note,
        }


class StageAccumulator:
    def __init__(self, *, max_samples: int = 10_000, seed: int = 42) -> None:
        self._max_samples = max_samples
        self._seed = seed
        self._calls: dict[str, int] = {}
        self._batches: dict[str, int] = {}
        self._sum_s: dict[str, float] = {}
        self._max_call_s: dict[str, float] = {}
        self._batch_collectors: dict[str, BoundedLatencyCollector] = {}
        self._worker_ids: dict[str, set[int]] = {}
        self._worker_pids: dict[str, set[int]] = {}
        self._all_worker_ids: set[int] = set()
        self._all_worker_pids: set[int] = set()

    def record(
        self,
        stages: Mapping[str, Mapping[str, float | int]],
        *,
        worker_id: int | None = None,
        worker_pid: int | None = None,
    ) -> None:
        if worker_id is not None:
            self._all_worker_ids.add(worker_id)
        if worker_pid is not None:
            self._all_worker_pids.add(worker_pid)
        for name, entry in stages.items():
            count = int(entry.get("count", 0))
            sum_s = float(entry.get("sum_s", 0.0))
            max_s = float(entry.get("max_s", 0.0))
            if count <= 0:
                continue
            self._calls[name] = self._calls.get(name, 0) + count
            self._batches[name] = self._batches.get(name, 0) + 1
            self._sum_s[name] = self._sum_s.get(name, 0.0) + sum_s
            self._max_call_s[name] = max(self._max_call_s.get(name, 0.0), max_s)
            collector = self._batch_collectors.get(name)
            if collector is None:
                collector = BoundedLatencyCollector(
                    max_samples=self._max_samples,
                    seed=self._seed,
                )
                self._batch_collectors[name] = collector
            collector.add(sum_s)
            if worker_id is not None:
                self._worker_ids.setdefault(name, set()).add(worker_id)
            if worker_pid is not None:
                self._worker_pids.setdefault(name, set()).add(worker_pid)

    def summarize(self) -> StageBreakdown:
        if not self._calls:
            return StageBreakdown(
                instrumented=False,
                stages={},
                total_cumulative_worker_time_s=0.0,
                worker_ids_observed=(),
                worker_pids_observed=(),
                note=(
                    "No explicit pipeline stage instrumentation was active; internal "
                    "dataset, decode, transform, and collate phases were not separated."
                ),
            )

        substage_names = [name for name in self._sum_s if name not in {"dataset_getitem"}]
        specific_getitem_substages = [name for name in substage_names if name != "collate"]
        if "dataset_getitem" in self._sum_s and specific_getitem_substages:
            denom = self._sum_s["dataset_getitem"] + self._sum_s.get("collate", 0.0)
        else:
            denom = sum(self._sum_s.values())

        stages_out: dict[str, StageMetrics] = {}
        for name in sorted(self._calls):
            calls = self._calls[name]
            total_s = self._sum_s[name]
            batch_stats = self._batch_collectors[name].summarize()
            share = min(1.0, total_s / denom) if denom > 0.0 else None
            stages_out[name] = StageMetrics(
                stage=name,
                call_count=calls,
                batch_count=self._batches[name],
                cumulative_worker_time_s=total_s,
                mean_per_call_s=total_s / calls if calls > 0 else None,
                median_per_batch_s=batch_stats.median_s,
                p95_per_batch_s=batch_stats.p95_s,
                max_per_call_s=self._max_call_s.get(name),
                share_of_instrumented_work=share,
                worker_ids=tuple(sorted(self._worker_ids.get(name, ()))),
                worker_pids=tuple(sorted(self._worker_pids.get(name, ()))),
            )

        return StageBreakdown(
            instrumented=True,
            stages=stages_out,
            total_cumulative_worker_time_s=denom,
            worker_ids_observed=tuple(sorted(self._all_worker_ids)),
            worker_pids_observed=tuple(sorted(self._all_worker_pids)),
            note=(
                "Stage timings represent cumulative CPU work executed inside instrumented "
                "functions across main/worker processes, not critical-path wall clock time. "
                "When multiple workers run concurrently, cumulative worker time can exceed "
                "elapsed wall time."
            ),
        )
