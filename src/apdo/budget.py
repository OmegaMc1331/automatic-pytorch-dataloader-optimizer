from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from apdo.config import LoaderConfig

BUDGET_CATEGORIES = ("search", "training_finalist", "validation", "cleanup", "overhead")
BUDGET_STATUSES = ("unlimited", "available", "reserved", "exhausted")


@dataclass(slots=True)
class BudgetController:
    budget_s: float | None = None
    clock: Callable[[], float] = time.monotonic
    category_elapsed_s: dict[str, float] = field(default_factory=dict)
    reserved_s: float = 0.0
    reserve_category: str = "validation"
    reserve_requested_s: float = 0.0
    exhausted: bool = False
    blocked: bool = False
    skipped_trials: int = 0
    measured_trials: int = 0
    trial_costs_s: list[float] = field(default_factory=list)
    trial_costs_by_category: dict[str, float] = field(default_factory=dict)
    trial_costs_by_config: dict[str, list[float]] = field(default_factory=dict)
    trial_costs_by_workers: dict[int, list[float]] = field(default_factory=dict)
    cleanup_costs_s: list[float] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    _priority_used: bool = field(default=False, init=False, repr=False)
    _started_at: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.budget_s is not None:
            if isinstance(self.budget_s, bool) or not isinstance(self.budget_s, (int, float)):
                raise ValueError("budget_s must be a positive number or None")
            if not math.isfinite(float(self.budget_s)) or float(self.budget_s) <= 0.0:
                raise ValueError("budget_s must be a positive finite number or None")
            self.budget_s = float(self.budget_s)
        if self.reserve_category not in BUDGET_CATEGORIES:
            raise ValueError(f"reserve_category must be one of {BUDGET_CATEGORIES}")
        self._started_at = self.clock()

    @property
    def elapsed_s(self) -> float:
        return max(0.0, self.clock() - self._started_at)

    @property
    def remaining_s(self) -> float | None:
        if self.budget_s is None:
            return None
        return max(0.0, self.budget_s - self.elapsed_s)

    @property
    def available_s(self) -> float | None:
        remaining = self.remaining_s
        if remaining is None:
            return None
        return max(0.0, remaining - self.reserved_s)

    @property
    def estimated_next_trial_s(self) -> float | None:
        if not self.trial_costs_s:
            return None
        return sum(self.trial_costs_s) / len(self.trial_costs_s)

    @property
    def overrun_s(self) -> float | None:
        if self.budget_s is None:
            return None
        return max(0.0, self.elapsed_s - self.budget_s)

    @property
    def status(self) -> str:
        if self.budget_s is None:
            return "unlimited"
        if self.exhausted or (self.remaining_s or 0.0) <= 0.0:
            return "exhausted"
        if self.reserved_s > 0.0:
            return "reserved"
        return "available"

    def can_start(self, category: str, estimated_s: float = 0.0) -> bool:
        if category not in BUDGET_CATEGORIES:
            raise ValueError(f"category must be one of {BUDGET_CATEGORIES}")
        if self.budget_s is None:
            return True
        if not math.isfinite(estimated_s) or estimated_s < 0.0:
            raise ValueError("estimated_s must be a non-negative finite number")
        remaining = self.remaining_s or 0.0
        if remaining <= 0.0:
            self.exhausted = True
            return False
        available = remaining
        if category != self.reserve_category:
            available = max(0.0, remaining - self.reserved_s)
        if available <= 0.0 or available < estimated_s:
            self.blocked = True
            self._record_event(
                "trial_blocked",
                estimated_s,
                False,
                "the remaining budget cannot cover the estimated trial time",
            )
            return False
        self.blocked = False
        return True

    def expired(self) -> bool:
        if self.budget_s is None:
            return False
        if (self.remaining_s or 0.0) <= 0.0:
            self.exhausted = True
            return True
        return False

    def reserve_validation(self, amount_s: float) -> bool:
        if not math.isfinite(amount_s) or amount_s < 0.0:
            raise ValueError("amount_s must be a non-negative finite number")
        self.reserve_requested_s = amount_s
        if self.budget_s is None:
            self.reserved_s = 0.0
            self._record_event("validation_reserved", amount_s, True, "unlimited budget")
            return True
        if amount_s <= 0.0:
            self.reserved_s = 0.0
            self._record_event(
                "validation_reserved",
                amount_s,
                False,
                "validation cost estimate is unavailable (0.0 s); cannot treat as free validation",
            )
            return False
        remaining = self.remaining_s or 0.0
        sufficient = remaining >= amount_s
        self.reserved_s = amount_s if sufficient else 0.0
        self._record_event(
            "validation_reserved",
            amount_s,
            sufficient,
            "reserved for independent validation"
            if sufficient
            else "insufficient remaining budget for the planned validation",
        )
        return sufficient

    def release_reservation(self) -> None:
        self.reserved_s = 0.0
        self._record_event("validation_released", self.reserve_requested_s, True, "released")

    def validation_available(self, estimated_s: float = 0.0) -> bool:
        if self.budget_s is None:
            return True
        remaining = self.remaining_s or 0.0
        required = max(estimated_s, self.reserve_requested_s)
        if required <= 0.0:
            return False
        return remaining >= required

    def note_trial(
        self,
        duration_s: float,
        category: str = "search",
        *,
        config: LoaderConfig | None = None,
        cleanup_s: float | None = None,
    ) -> None:
        if category not in BUDGET_CATEGORIES:
            raise ValueError(f"category must be one of {BUDGET_CATEGORIES}")
        if not math.isfinite(duration_s) or duration_s < 0.0:
            return
        self.measured_trials += 1
        self.trial_costs_s.append(duration_s)
        self.trial_costs_by_category[category] = (
            self.trial_costs_by_category.get(category, 0.0) + duration_s
        )
        if len(self.trial_costs_s) > 64:
            del self.trial_costs_s[0]
        if config is not None:
            key = config.describe()
            samples = self.trial_costs_by_config.setdefault(key, [])
            samples.append(duration_s)
            if len(samples) > 32:
                del samples[0]
            tier = self.trial_costs_by_workers.setdefault(config.num_workers, [])
            tier.append(duration_s)
            if len(tier) > 32:
                del tier[0]
        if cleanup_s is not None and math.isfinite(cleanup_s) and cleanup_s >= 0.0:
            self.cleanup_costs_s.append(cleanup_s)
            if len(self.cleanup_costs_s) > 32:
                del self.cleanup_costs_s[0]

    def estimate_trial_cost(
        self,
        config: LoaderConfig | None = None,
        *,
        variability_weight: float = 0.5,
    ) -> float | None:
        samples: list[float] | None = None
        if config is not None:
            key = config.describe()
            if key in self.trial_costs_by_config and self.trial_costs_by_config[key]:
                samples = self.trial_costs_by_config[key]
            elif (
                config.num_workers in self.trial_costs_by_workers
                and self.trial_costs_by_workers[config.num_workers]
            ):
                samples = self.trial_costs_by_workers[config.num_workers]
            elif config.num_workers > 0:
                multi = [
                    val
                    for workers, vals in self.trial_costs_by_workers.items()
                    if workers > 0
                    for val in vals
                ]
                if multi:
                    samples = multi
        if not samples:
            return self.estimated_next_trial_s
        avg = sum(samples) / len(samples)
        if len(samples) < 2 or variability_weight <= 0.0:
            return avg
        var = sum((x - avg) ** 2 for x in samples) / (len(samples) - 1)
        return avg + variability_weight * math.sqrt(var)

    def estimate_pair_validation_cost(
        self,
        baseline_config: LoaderConfig,
        candidate_config: LoaderConfig,
        *,
        validation_rounds: int,
        warmup_runs: int,
        overhead_factor: float = 1.15,
    ) -> float:
        base_cost = self.estimate_trial_cost(baseline_config)
        cand_cost = self.estimate_trial_cost(candidate_config)
        if base_cost is not None and cand_cost is not None:
            return estimate_validation_budget(
                None,
                validation_rounds=validation_rounds,
                warmup_runs=warmup_runs,
                overhead_factor=overhead_factor,
                baseline_trial_s=base_cost,
                candidate_trial_s=cand_cost,
                cleanup_s=0.0,
            )
        fallback = base_cost or cand_cost or self.estimated_next_trial_s
        return estimate_validation_budget(
            fallback,
            validation_rounds=validation_rounds,
            warmup_runs=warmup_runs,
            overhead_factor=overhead_factor,
            cleanup_s=0.0,
        )

    def allow_priority_trial(self, category: str, estimated_s: float, reason: str) -> bool:
        if category not in BUDGET_CATEGORIES:
            raise ValueError(f"category must be one of {BUDGET_CATEGORIES}")
        if not math.isfinite(estimated_s) or estimated_s < 0.0:
            raise ValueError("estimated_s must be a non-negative finite number")
        if self._priority_used:
            self._record_event("priority_trial_denied", estimated_s, False, reason)
            return False
        self._priority_used = True
        self._record_event("priority_trial", estimated_s, True, reason)
        return True

    def mark_skipped(self, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be non-negative")
        self.skipped_trials += count

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        if name not in BUDGET_CATEGORIES:
            raise ValueError(f"phase must be one of {BUDGET_CATEGORIES}")
        started = self.clock()
        try:
            yield
        finally:
            elapsed = max(0.0, self.clock() - started)
            self.category_elapsed_s[name] = self.category_elapsed_s.get(name, 0.0) + elapsed

    def to_dict(self) -> dict[str, Any]:
        val_elapsed = self.category_elapsed_s.get("validation", 0.0)
        predicted_val = self.reserve_requested_s if self.reserve_requested_s > 0.0 else None
        actual_val = val_elapsed if val_elapsed > 0.0 else None
        reservation_error = (
            (actual_val - predicted_val)
            if actual_val is not None and predicted_val is not None
            else None
        )
        return {
            "budget_s": self.budget_s,
            "status": self.status,
            "elapsed_s": self.elapsed_s,
            "remaining_s": self.remaining_s,
            "available_s": self.available_s,
            "reserved_validation_s": self.reserved_s,
            "validation_reserve_requested_s": self.reserve_requested_s,
            "predicted_validation_cost_s": predicted_val,
            "actual_validation_cost_s": actual_val,
            "validation_reservation_error_s": reservation_error,
            "search_elapsed_s": self.category_elapsed_s.get("search", 0.0),
            "training_finalist_elapsed_s": self.category_elapsed_s.get("training_finalist", 0.0),
            "validation_elapsed_s": val_elapsed,
            "cleanup_elapsed_s": self.category_elapsed_s.get("cleanup", 0.0),
            "overhead_elapsed_s": self.category_elapsed_s.get("overhead", 0.0),
            "estimated_next_trial_s": self.estimated_next_trial_s,
            "measured_trials": self.measured_trials,
            "skipped_trials": self.skipped_trials,
            "trial_category_elapsed_s": dict(self.trial_costs_by_category),
            "cost_estimates_by_workers": {
                str(workers): sum(vals) / len(vals)
                for workers, vals in sorted(self.trial_costs_by_workers.items())
                if vals
            },
            "validation_reservation_adequate": (
                True
                if self.budget_s is None
                else (
                    self.reserved_s >= self.reserve_requested_s and self.reserve_requested_s > 0.0
                )
                if self.reserve_requested_s > 0.0
                else None
            ),
            "budget_overrun_s": self.overrun_s,
            "exhausted": self.exhausted,
            "blocked": self.blocked,
            "events": list(self.events),
        }

    def summary(self) -> str:
        if self.budget_s is None:
            budget_text = "unlimited"
        else:
            budget_text = f"{self.budget_s:.2f} s total, {self.remaining_s or 0.0:.2f} s remaining"
        parts = [
            f"Budget: {budget_text} ({self.status})",
            f"Search time: {self.category_elapsed_s.get('search', 0.0):.2f} s",
        ]
        if self.category_elapsed_s.get("training_finalist", 0.0):
            parts.append(
                f"Training finalist time: {self.category_elapsed_s['training_finalist']:.2f} s"
            )
        if self.category_elapsed_s.get("validation", 0.0):
            parts.append(f"Validation time: {self.category_elapsed_s['validation']:.2f} s")
        if self.reserved_s:
            parts.append(f"Validation reservation: {self.reserved_s:.2f} s")
        if self.skipped_trials:
            parts.append(f"Skipped trials: {self.skipped_trials}")
        if self.overrun_s:
            parts.append(f"Budget overrun: {self.overrun_s:.2f} s")
        if self.blocked:
            parts.append("Next trial blocked by remaining budget")
        return "; ".join(parts)

    def _record_event(
        self,
        name: str,
        amount_s: float,
        success: bool,
        reason: str,
    ) -> None:
        self.events.append(
            {
                "event": name,
                "amount_s": amount_s,
                "success": success,
                "reason": reason,
                "elapsed_s": self.elapsed_s,
                "remaining_s": self.remaining_s,
            }
        )


def estimate_validation_budget(
    per_trial_s: float | None,
    *,
    validation_rounds: int,
    warmup_runs: int,
    overhead_factor: float = 1.15,
    baseline_trial_s: float | None = None,
    candidate_trial_s: float | None = None,
    variability_margin_s: float = 0.0,
    cleanup_s: float = 0.0,
) -> float:
    if validation_rounds < 1:
        raise ValueError("validation_rounds must be at least 1")
    if warmup_runs < 0:
        raise ValueError("warmup_runs must be non-negative")
    if baseline_trial_s is not None and candidate_trial_s is not None:
        if baseline_trial_s <= 0.0 and candidate_trial_s <= 0.0:
            return 0.0
        pair_cost = max(0.0, float(baseline_trial_s)) + max(0.0, float(candidate_trial_s))
        pair_count = validation_rounds + warmup_runs
        extra = max(0.0, float(variability_margin_s)) + max(0.0, float(cleanup_s)) * 2.0
        return (pair_cost * pair_count + extra) * overhead_factor
    if per_trial_s is None or per_trial_s <= 0.0:
        return 0.0
    trial_count = 2 * validation_rounds + 2 * warmup_runs
    extra = max(0.0, float(variability_margin_s)) + max(0.0, float(cleanup_s)) * 2.0
    return (float(per_trial_s) * trial_count + extra) * overhead_factor
