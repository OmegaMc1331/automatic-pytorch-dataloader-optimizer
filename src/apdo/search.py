from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from apdo.benchmark import ConfigMeasurement, StageResult
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError

SEARCH_STRATEGIES = ("grid", "adaptive")
SEARCH_STATUSES = (
    "pending",
    "screened",
    "promoted",
    "not_promoted",
    "eliminated",
    "failed",
    "budget_skipped",
    "finalist",
    "validated",
)


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    config: LoaderConfig
    status: str
    phase: str
    measured_rounds: int
    selection_value: float | None = None
    reason: str | None = None
    selection_metric: str = "sustained"
    sustained_throughput: float | None = None
    amortized_throughput: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "status": self.status,
            "phase": self.phase,
            "measured_rounds": self.measured_rounds,
            "selection_metric": self.selection_metric,
            "selection_value": self.selection_value,
            "sustained_throughput": self.sustained_throughput,
            "amortized_throughput": self.amortized_throughput,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class SearchStage:
    name: str
    candidates: tuple[SearchCandidate, ...]
    planned_rounds: int
    budget_exhausted: bool = False
    actual_rounds: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "planned_rounds": self.planned_rounds,
            "actual_rounds": self.actual_rounds,
            "budget_exhausted": self.budget_exhausted,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


@dataclass(frozen=True, slots=True)
class SearchTrace:
    strategy: str
    stages: tuple[SearchStage, ...]
    selected_config: LoaderConfig | None = None
    fastest_config: LoaderConfig | None = None
    cache_hit: bool = False
    selection_metric: str = "sustained"
    planned_rounds: int = 0

    @property
    def candidates(self) -> tuple[SearchCandidate, ...]:
        return tuple(candidate for stage in self.stages for candidate in stage.candidates)

    @property
    def candidate_count(self) -> int:
        return len({candidate.config for candidate in self.candidates})

    @property
    def measured_count(self) -> int:
        return sum(
            1
            for candidate in self.candidates
            if candidate.status in {"screened", "promoted", "not_promoted", "finalist", "validated"}
        )

    @property
    def skipped_count(self) -> int:
        return sum(1 for candidate in self.candidates if candidate.status == "budget_skipped")

    @property
    def total_trials(self) -> int:
        return sum(candidate.measured_rounds for candidate in self.candidates)

    @property
    def unique_candidates(self) -> int:
        return self.candidate_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "selection_metric": self.selection_metric,
            "planned_rounds": self.planned_rounds,
            "selected_config": (
                self.selected_config.to_dict() if self.selected_config is not None else None
            ),
            "fastest_config": (
                self.fastest_config.to_dict() if self.fastest_config is not None else None
            ),
            "cache_hit": self.cache_hit,
            "candidate_count": self.candidate_count,
            "unique_candidates": self.unique_candidates,
            "total_trials": self.total_trials,
            "measured_count": self.measured_count,
            "skipped_count": self.skipped_count,
            "stages": [stage.to_dict() for stage in self.stages],
        }

    def summary(self) -> str:
        parts = [
            f"Search strategy: {self.strategy}",
            f"selection metric: {self.selection_metric}",
            f"{self.candidate_count} candidates",
            f"{self.measured_count} measured",
            f"{self.total_trials} trials",
        ]
        if self.skipped_count:
            parts.append(f"{self.skipped_count} budget-skipped")
        if self.cache_hit:
            parts.append("cached recommendation used")
        return "; ".join(parts) + "."


def adaptive_worker_counts(worker_counts: Sequence[int]) -> tuple[int, ...]:
    if not worker_counts:
        raise ConfigurationError("at least one worker count is required")
    maximum = max(worker_counts)
    selected = {0, 1, 2, maximum}
    return tuple(sorted(value for value in selected if value in set(worker_counts)))


def build_search_trace(
    *,
    strategy: str,
    stages: Sequence[tuple[str, StageResult]],
    planned_rounds: int,
    selected_config: LoaderConfig | None = None,
    fastest_config: LoaderConfig | None = None,
    cache_hit: bool = False,
    cache_config: LoaderConfig | None = None,
    selection_metric: str = "sustained",
    stage_planned_rounds: Sequence[int] | None = None,
) -> SearchTrace:
    if strategy not in SEARCH_STRATEGIES:
        raise ConfigurationError(f"search strategy must be one of {SEARCH_STRATEGIES}")
    if selection_metric not in {"sustained", "amortized"}:
        raise ConfigurationError("selection_metric must be 'sustained' or 'amortized'")
    planned_by_stage = list(stage_planned_rounds or ())
    search_stages: list[SearchStage] = []
    for index, (name, result) in enumerate(stages):
        stage_planned = planned_by_stage[index] if index < len(planned_by_stage) else planned_rounds
        candidates = []
        actual_rounds = 0
        for measurement in result.measurements:
            rounds = len(measurement.rounds) or len(measurement.passes)
            actual_rounds = max(actual_rounds, rounds)
            status = _status(
                measurement,
                selected_config,
                fastest_config,
                strategy=strategy,
                stage_name=name,
                cache_config=cache_config if cache_hit else None,
            )
            summary = measurement.summary
            candidates.append(
                SearchCandidate(
                    config=measurement.config,
                    status=status,
                    phase=measurement.phase,
                    measured_rounds=rounds,
                    selection_metric=selection_metric,
                    selection_value=_selection_value(measurement, selection_metric),
                    sustained_throughput=(
                        summary.median_sustained_throughput
                        if summary is not None and summary.median_sustained_throughput is not None
                        else summary.median_throughput
                        if summary is not None
                        else None
                    ),
                    amortized_throughput=(
                        summary.median_amortized_throughput if summary is not None else None
                    ),
                    reason=measurement.error_message if not measurement.succeeded else None,
                )
            )
        search_stages.append(
            SearchStage(
                name=name,
                candidates=tuple(candidates),
                planned_rounds=stage_planned,
                budget_exhausted=result.budget_exhausted,
                actual_rounds=actual_rounds,
            )
        )
    return SearchTrace(
        strategy=strategy,
        stages=tuple(search_stages),
        selected_config=selected_config,
        fastest_config=fastest_config,
        cache_hit=cache_hit,
        selection_metric=selection_metric,
        planned_rounds=planned_rounds,
    )


def _status(
    measurement: ConfigMeasurement,
    selected_config: LoaderConfig | None,
    fastest_config: LoaderConfig | None,
    *,
    strategy: str,
    stage_name: str,
    cache_config: LoaderConfig | None,
) -> str:
    if measurement.status == "skipped":
        return "budget_skipped"
    if not measurement.succeeded:
        return "failed"
    if selected_config is not None and measurement.config == selected_config:
        return "finalist"
    if fastest_config is not None and measurement.config == fastest_config:
        return "finalist"
    if strategy == "adaptive" and stage_name == "screening":
        return "not_promoted"
    if cache_config is not None and measurement.config == cache_config:
        return "promoted"
    if strategy == "adaptive" and stage_name == "flag_sweep":
        return "promoted"
    if measurement.budget_limited:
        return "screened"
    return "screened"


def _selection_value(measurement: ConfigMeasurement, selection_metric: str) -> float | None:
    if measurement.summary is None:
        return None
    if selection_metric == "amortized":
        value = measurement.summary.median_amortized_throughput
    else:
        value = measurement.summary.median_sustained_throughput
    if value is None:
        value = measurement.summary.median_throughput
    return value
