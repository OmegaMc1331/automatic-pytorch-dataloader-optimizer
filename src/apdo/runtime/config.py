from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from apdo.config import KNOWLEDGE_POLICIES
from apdo.errors import ConfigurationError
from apdo.predictive.models import PREDICTIVE_MODEL_KINDS

RUNTIME_SCHEMA_VERSION = "1.0"
RUNTIME_MODES = ("observe", "recommend", "adaptive")
DRIFT_DETECTORS = ("ewma", "rolling_robust", "page_hinkley", "hybrid")
RUNTIME_STATES = (
    "observing",
    "evaluating",
    "transition_pending",
    "adapted",
    "stabilizing",
    "regression_detected",
    "rollback_pending",
    "safe_fallback",
    "disabled",
)
STOCHASTIC_POLICIES = ("refuse", "warn_and_adapt", "allow")


def _validate_positive_int(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigurationError(f"{name} must be an integer >= {minimum}")


def _validate_finite_float(
    name: str,
    value: float,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ConfigurationError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigurationError(f"{name} must be <= {maximum}")


@dataclass(frozen=True, slots=True)
class RuntimeConstraints:
    max_workers: int | None = None
    max_adaptations: int = 5
    max_cumulative_overhead_s: float | None = None
    max_cumulative_overhead_fraction: float = 0.05
    min_expected_improvement: float = 0.08
    min_expected_net_benefit_s: float = 0.0
    min_stable_epochs: int = 2
    cooldown_epochs: int = 2
    stabilization_epochs: int = 1
    max_ram_gb: float | None = None
    max_memory_pressure_fraction: float = 0.92
    regression_threshold: float = 0.08
    max_oscillation_revisits: int = 1
    max_latency_samples_per_epoch: int = 2048
    resource_sample_interval_s: float = 0.25
    drift_detector: str = "hybrid"
    drift_window: int = 3
    drift_hysteresis: int = 2
    drift_sensitivity: float = 0.15
    allow_stochastic_adaptation: bool = False
    stochastic_policy: str = "refuse"
    knowledge_policy: str = "off"
    knowledge_directory: str | Path | None = None
    predictive_model: str = "hybrid"
    planned_epochs: int | None = None
    enable_resource_monitor: bool = True
    enable_gpu_utilization: bool = False
    evaluate_initial_suboptimality: bool = True
    min_data_wait_fraction_for_adaptation: float = 0.12

    def __post_init__(self) -> None:
        if self.max_workers is not None:
            _validate_positive_int("max_workers", self.max_workers, minimum=0)
        _validate_positive_int("max_adaptations", self.max_adaptations, minimum=0)
        if self.max_cumulative_overhead_s is not None:
            _validate_finite_float(
                "max_cumulative_overhead_s", self.max_cumulative_overhead_s, minimum=0.0
            )
        _validate_finite_float(
            "max_cumulative_overhead_fraction",
            self.max_cumulative_overhead_fraction,
            minimum=0.0,
            maximum=1.0,
        )
        _validate_finite_float(
            "min_expected_improvement", self.min_expected_improvement, minimum=0.0, maximum=10.0
        )
        _validate_finite_float(
            "min_expected_net_benefit_s", self.min_expected_net_benefit_s, minimum=0.0
        )
        _validate_positive_int("min_stable_epochs", self.min_stable_epochs, minimum=1)
        _validate_positive_int("cooldown_epochs", self.cooldown_epochs, minimum=0)
        _validate_positive_int("stabilization_epochs", self.stabilization_epochs, minimum=1)
        if self.max_ram_gb is not None:
            _validate_finite_float("max_ram_gb", self.max_ram_gb, minimum=0.05)
        _validate_finite_float(
            "max_memory_pressure_fraction",
            self.max_memory_pressure_fraction,
            minimum=0.1,
            maximum=0.99,
        )
        _validate_finite_float(
            "regression_threshold", self.regression_threshold, minimum=0.01, maximum=1.0
        )
        _validate_positive_int("max_oscillation_revisits", self.max_oscillation_revisits, minimum=0)
        _validate_positive_int(
            "max_latency_samples_per_epoch", self.max_latency_samples_per_epoch, minimum=16
        )
        _validate_finite_float(
            "resource_sample_interval_s", self.resource_sample_interval_s, minimum=0.02
        )
        if self.drift_detector not in DRIFT_DETECTORS:
            raise ConfigurationError(f"drift_detector must be one of {DRIFT_DETECTORS}")
        _validate_positive_int("drift_window", self.drift_window, minimum=2)
        _validate_positive_int("drift_hysteresis", self.drift_hysteresis, minimum=1)
        _validate_finite_float(
            "drift_sensitivity", self.drift_sensitivity, minimum=0.02, maximum=2.0
        )
        if self.stochastic_policy not in STOCHASTIC_POLICIES:
            raise ConfigurationError(f"stochastic_policy must be one of {STOCHASTIC_POLICIES}")
        if self.knowledge_policy not in KNOWLEDGE_POLICIES:
            raise ConfigurationError(f"knowledge_policy must be one of {KNOWLEDGE_POLICIES}")
        if self.predictive_model not in PREDICTIVE_MODEL_KINDS:
            raise ConfigurationError(f"predictive_model must be one of {PREDICTIVE_MODEL_KINDS}")
        if self.planned_epochs is not None:
            _validate_positive_int("planned_epochs", self.planned_epochs, minimum=1)
        _validate_finite_float(
            "min_data_wait_fraction_for_adaptation",
            self.min_data_wait_fraction_for_adaptation,
            minimum=0.0,
            maximum=1.0,
        )

    @property
    def effective_stochastic_policy(self) -> str:
        if self.allow_stochastic_adaptation and self.stochastic_policy == "refuse":
            return "allow"
        return self.stochastic_policy

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_workers": self.max_workers,
            "max_adaptations": self.max_adaptations,
            "max_cumulative_overhead_s": self.max_cumulative_overhead_s,
            "max_cumulative_overhead_fraction": self.max_cumulative_overhead_fraction,
            "min_expected_improvement": self.min_expected_improvement,
            "min_expected_net_benefit_s": self.min_expected_net_benefit_s,
            "min_stable_epochs": self.min_stable_epochs,
            "cooldown_epochs": self.cooldown_epochs,
            "stabilization_epochs": self.stabilization_epochs,
            "max_ram_gb": self.max_ram_gb,
            "max_memory_pressure_fraction": self.max_memory_pressure_fraction,
            "regression_threshold": self.regression_threshold,
            "max_oscillation_revisits": self.max_oscillation_revisits,
            "max_latency_samples_per_epoch": self.max_latency_samples_per_epoch,
            "resource_sample_interval_s": self.resource_sample_interval_s,
            "drift_detector": self.drift_detector,
            "drift_window": self.drift_window,
            "drift_hysteresis": self.drift_hysteresis,
            "drift_sensitivity": self.drift_sensitivity,
            "allow_stochastic_adaptation": self.allow_stochastic_adaptation,
            "stochastic_policy": self.effective_stochastic_policy,
            "knowledge_policy": self.knowledge_policy,
            "knowledge_directory": (
                str(self.knowledge_directory) if self.knowledge_directory is not None else None
            ),
            "predictive_model": self.predictive_model,
            "planned_epochs": self.planned_epochs,
            "enable_resource_monitor": self.enable_resource_monitor,
            "enable_gpu_utilization": self.enable_gpu_utilization,
            "evaluate_initial_suboptimality": self.evaluate_initial_suboptimality,
            "min_data_wait_fraction_for_adaptation": self.min_data_wait_fraction_for_adaptation,
        }
