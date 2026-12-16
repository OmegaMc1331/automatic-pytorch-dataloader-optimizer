from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from apdo.benchmark import ConfigMeasurement, StageResult
from apdo.config import SEARCH_STRATEGIES, LoaderConfig
from apdo.errors import ConfigurationError
from apdo.lifecycle import project_measurement_lifecycle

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
PRUNING_REASONS = (
    "dominated_with_margin",
    "insufficient_budget",
    "redundant_configuration",
    "memory_constraint",
    "low_expected_utility",
    "unsupported_configuration",
)
PRUNE_DOMINANCE_RATIO = 2.0
PRUNE_MAX_CV = 0.25
PRUNE_STEADY_UPSIDE_GUARD = 1.25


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
    pruning_reason: str | None = None
    projected_full_epoch_throughput: float | None = None
    estimated_cost_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
        if self.pruning_reason is not None:
            payload["pruning_reason"] = self.pruning_reason
        if self.projected_full_epoch_throughput is not None:
            payload["projected_full_epoch_throughput"] = self.projected_full_epoch_throughput
        if self.estimated_cost_s is not None:
            payload["estimated_cost_s"] = self.estimated_cost_s
        return payload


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
    pruned_candidates: tuple[SearchCandidate, ...] = ()
    early_stop: dict[str, Any] | None = None

    @property
    def candidates(self) -> tuple[SearchCandidate, ...]:
        return tuple(candidate for stage in self.stages for candidate in stage.candidates)

    @property
    def candidate_count(self) -> int:
        return len({candidate.config for candidate in self.candidates})

    @property
    def generated_count(self) -> int:
        return len(
            {candidate.config for candidate in self.candidates}
            | {candidate.config for candidate in self.pruned_candidates}
        )

    @property
    def pruned_count(self) -> int:
        return len(self.pruned_candidates)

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
        payload: dict[str, Any] = {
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
            "generated_count": self.generated_count,
            "unique_candidates": self.unique_candidates,
            "total_trials": self.total_trials,
            "measured_count": self.measured_count,
            "skipped_count": self.skipped_count,
            "pruned_count": self.pruned_count,
            "pruned_candidates": [candidate.to_dict() for candidate in self.pruned_candidates],
            "stages": [stage.to_dict() for stage in self.stages],
        }
        if self.early_stop is not None:
            payload["early_stop"] = self.early_stop
        return payload

    def summary(self) -> str:
        parts = [
            f"Search strategy: {self.strategy}",
            f"selection metric: {self.selection_metric}",
            f"{self.candidate_count} candidates",
            f"{self.measured_count} measured",
            f"{self.total_trials} trials",
        ]
        if self.pruned_count:
            parts.append(f"{self.pruned_count} pruned")
        if self.skipped_count:
            parts.append(f"{self.skipped_count} budget-skipped")
        if self.early_stop and self.early_stop.get("should_stop"):
            parts.append(f"early-stopped ({self.early_stop.get('reason')})")
        if self.cache_hit:
            parts.append("cached recommendation used")
        return "; ".join(parts) + "."


def adaptive_worker_counts(worker_counts: Sequence[int]) -> tuple[int, ...]:
    if not worker_counts:
        raise ConfigurationError("at least one worker count is required")
    maximum = max(worker_counts)
    selected = {0, 1, 2, maximum}
    return tuple(sorted(value for value in selected if value in set(worker_counts)))


def should_prune_multiworker_family(
    measurements: Sequence[ConfigMeasurement],
    *,
    selection_metric: str,
    expected_batches: int | None,
    planned_epochs: int | None,
    planned_sessions: int = 1,
) -> tuple[bool, str]:
    single = [
        item
        for item in measurements
        if item.succeeded and item.summary is not None and item.config.num_workers == 0
    ]
    multi = [
        item
        for item in measurements
        if item.succeeded and item.summary is not None and item.config.num_workers > 0
    ]
    if not single or not multi:
        return (
            False,
            "both single-process and multi-worker measurements are required before pruning",
        )

    best_single = max(single, key=lambda item: _selection_value(item, selection_metric) or 0.0)
    best_multi = max(multi, key=lambda item: _selection_value(item, selection_metric) or 0.0)
    single_val = _selection_value(best_single, selection_metric)
    multi_val = _selection_value(best_multi, selection_metric)
    if not single_val or not multi_val or single_val <= 0.0 or multi_val <= 0.0:
        return False, "selection throughput values are unavailable"

    if single_val < multi_val * PRUNE_DOMINANCE_RATIO:
        return (
            False,
            f"num_workers=0 does not dominate multi-worker by {PRUNE_DOMINANCE_RATIO:.1f}x "
            f"({single_val / multi_val:.2f}x)",
        )

    assert best_single.summary is not None and best_multi.summary is not None
    if best_single.summary.cv_throughput > PRUNE_MAX_CV:
        return False, "baseline num_workers=0 measurements are too noisy to prune safely"

    s_interval = _interval(best_single, selection_metric)
    m_interval = _interval(best_multi, selection_metric)
    if s_interval is not None and m_interval is not None:
        if s_interval[0] <= m_interval[1]:
            return False, "candidate confidence intervals overlap; keeping control exploration"
        if s_interval[0] < m_interval[1] * PRUNE_DOMINANCE_RATIO:
            return (
                False,
                "conservative interval separation is below pruning margin; keeping control "
                "exploration",
            )
    elif best_multi.summary.cv_throughput > PRUNE_MAX_CV:
        return False, "multi-worker measurements are too noisy without interval bounds"

    s_sustained = (
        best_single.summary.median_sustained_throughput or best_single.summary.median_throughput
    )
    m_sustained = (
        best_multi.summary.median_sustained_throughput or best_multi.summary.median_throughput
    )
    if (
        s_sustained > 0.0
        and m_sustained >= s_sustained * PRUNE_STEADY_UPSIDE_GUARD
        and (planned_epochs is None or planned_epochs > 1)
    ):
        return (
            False,
            "multi-worker steady-state throughput exceeds num_workers=0; persistent workers "
            "or full-epoch overlap may reverse short-window rankings",
        )

    s_proj = project_measurement_lifecycle(
        best_single,
        expected_batches=expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    m_proj = project_measurement_lifecycle(
        best_multi,
        expected_batches=expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    if s_proj is not None and m_proj is not None:
        if m_proj.projected_first_epoch_s <= s_proj.projected_first_epoch_s * 1.1:
            return (
                False,
                "multi-worker projected full-epoch duration remains competitive with num_workers=0",
            )
        if (
            planned_epochs is not None
            and planned_epochs > 1
            and m_proj.projected_horizon_duration_s is not None
            and s_proj.projected_horizon_duration_s is not None
            and m_proj.projected_horizon_duration_s <= s_proj.projected_horizon_duration_s * 1.1
        ):
            return (
                False,
                "multi-worker projected multi-epoch horizon duration remains competitive",
            )

    return (
        True,
        f"num_workers=0 dominated multi-worker by {single_val / multi_val:.2f}x on "
        f"{selection_metric} with non-overlapping intervals and faster projected full-epoch "
        "duration",
    )


def make_pruned_candidate(
    config: LoaderConfig,
    *,
    phase: str,
    pruning_reason: str,
    detail: str,
    selection_metric: str = "sustained",
    estimated_cost_s: float | None = None,
) -> SearchCandidate:
    if pruning_reason not in PRUNING_REASONS:
        raise ConfigurationError(f"pruning_reason must be one of {PRUNING_REASONS}")
    return SearchCandidate(
        config=config,
        status="eliminated",
        phase=phase,
        measured_rounds=0,
        selection_value=None,
        reason=detail,
        selection_metric=selection_metric,
        sustained_throughput=None,
        amortized_throughput=None,
        pruning_reason=pruning_reason,
        estimated_cost_s=estimated_cost_s,
    )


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
    pruned_candidates: Sequence[SearchCandidate] = (),
    early_stop: dict[str, Any] | None = None,
    expected_batches: int | None = None,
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
            projection = (
                project_measurement_lifecycle(measurement, expected_batches=expected_batches)
                if expected_batches is not None and measurement.succeeded
                else None
            )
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
                    projected_full_epoch_throughput=(
                        projection.projected_full_epoch_throughput
                        if projection is not None
                        else None
                    ),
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
        pruned_candidates=tuple(pruned_candidates),
        early_stop=early_stop,
    )


def _interval(
    measurement: ConfigMeasurement,
    selection_metric: str,
) -> tuple[float, float] | None:
    summary = measurement.summary
    if summary is None:
        return None
    if selection_metric == "amortized":
        if (
            summary.ci_low_amortized_throughput is None
            or summary.ci_high_amortized_throughput is None
        ):
            return None
        return summary.ci_low_amortized_throughput, summary.ci_high_amortized_throughput
    return summary.ci_low_throughput, summary.ci_high_throughput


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
    if strategy in {"adaptive", "efficient", "predictive"} and stage_name in {
        "screening",
        "predictive_baseline",
        "predictive_probe",
    }:
        return "not_promoted"
    if cache_config is not None and measurement.config == cache_config:
        return "promoted"
    if strategy in {"adaptive", "efficient", "predictive"} and stage_name in {
        "flag_sweep",
        "predictive_refinement",
        "predictive_fallback",
    }:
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
