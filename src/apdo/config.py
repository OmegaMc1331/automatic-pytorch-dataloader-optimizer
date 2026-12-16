from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apdo.errors import ConfigurationError

BENCHMARK_PROTOCOL_VERSION = "6.0"
BENCHMARK_MODES = ("loader", "training")
VALIDATION_POLICIES = ("minimum", "positive")
TIMING_PROFILES = ("standard", "detailed")
SELECTION_METRICS = ("sustained", "amortized")
COMPARABILITY_POLICIES = ("off", "warn", "strict")
SEARCH_STRATEGIES = ("grid", "adaptive", "efficient", "predictive")
RECOMMENDATION_POLICIES = ("performance", "profitable")
CACHE_POLICIES = ("off", "hint", "revalidate")
KNOWLEDGE_POLICIES = ("off", "read", "write", "read_write")
MAX_BENCHMARK_EPOCHS = 20


@dataclass(frozen=True, slots=True)
class LoaderConfig:
    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: int | None = None
    persistent_workers: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.num_workers, bool) or not isinstance(self.num_workers, int):
            raise ConfigurationError("num_workers must be an integer")
        if self.num_workers < 0:
            raise ConfigurationError("num_workers must be greater than or equal to 0")
        if not isinstance(self.pin_memory, bool):
            raise ConfigurationError("pin_memory must be a boolean")
        if not isinstance(self.persistent_workers, bool):
            raise ConfigurationError("persistent_workers must be a boolean")

        if self.num_workers == 0:
            if self.prefetch_factor is not None:
                raise ConfigurationError("prefetch_factor requires num_workers > 0")
            if self.persistent_workers:
                raise ConfigurationError("persistent_workers requires num_workers > 0")
            return

        if self.prefetch_factor is None:
            object.__setattr__(self, "prefetch_factor", 2)
        elif isinstance(self.prefetch_factor, bool) or not isinstance(self.prefetch_factor, int):
            raise ConfigurationError("prefetch_factor must be an integer")
        elif self.prefetch_factor < 1:
            raise ConfigurationError("prefetch_factor must be at least 1")

    def to_dataloader_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
        }
        if self.num_workers > 0:
            kwargs["prefetch_factor"] = self.prefetch_factor
            kwargs["persistent_workers"] = self.persistent_workers
        return kwargs

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
            "prefetch_factor": self.prefetch_factor,
            "persistent_workers": self.persistent_workers,
        }

    def simplicity_key(self) -> tuple[int, int, int, int]:
        return (
            self.num_workers,
            int(self.pin_memory),
            int(self.persistent_workers),
            self.prefetch_factor or 0,
        )

    def describe(self) -> str:
        base = f"num_workers={self.num_workers}, pin_memory={self.pin_memory}"
        if self.num_workers == 0:
            return base
        return (
            f"{base}, prefetch_factor={self.prefetch_factor}, "
            f"persistent_workers={self.persistent_workers}"
        )


@dataclass(frozen=True, slots=True)
class BenchmarkSettings:
    batch_size: int | None
    requested_device: str
    device: str
    warmup_runs: int
    repetitions: int
    max_batches: int | None
    max_workers: int
    max_ram_gb: float | None
    dataset_size: int
    cpu_count: int
    seed: int = 42
    rounds: int = 3
    validation_rounds: int = 10
    min_improvement: float = 0.05
    validation_enabled: bool = True
    time_budget_s: float | None = None
    initial_config: LoaderConfig = field(default_factory=LoaderConfig)
    input_kind: str = "dataset"
    protocol_version: str = BENCHMARK_PROTOCOL_VERSION
    expected_batches: int | None = None
    benchmark_mode: str = "loader"
    epochs: int = 1
    training_rounds: int = 2
    training_validation_rounds: int = 10
    max_training_candidates: int = 3
    validation_policy: str = "minimum"
    reproducibility_status: str = "verified"
    timing_profile: str = "standard"
    selection_metric: str = "sustained"
    comparability_policy: str = "warn"
    sample_fingerprint: bool = False
    search_strategy: str = "grid"
    planned_epochs: int | None = None
    planned_sessions: int = 1
    cache_policy: str = "off"
    cache_key: str | None = None
    experimental_training: bool = False
    recommendation_policy: str = "performance"
    early_stopping: bool = False
    knowledge_policy: str = "off"
    predictive_model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "requested_device": self.requested_device,
            "device": self.device,
            "warmup_runs": self.warmup_runs,
            "repetitions": self.repetitions,
            "max_batches": self.max_batches,
            "max_workers": self.max_workers,
            "max_ram_gb": self.max_ram_gb,
            "dataset_size": self.dataset_size,
            "cpu_count": self.cpu_count,
            "seed": self.seed,
            "rounds": self.rounds,
            "validation_rounds": self.validation_rounds,
            "min_improvement": self.min_improvement,
            "validation_enabled": self.validation_enabled,
            "time_budget_s": self.time_budget_s,
            "initial_config": self.initial_config.to_dict(),
            "input_kind": self.input_kind,
            "protocol_version": self.protocol_version,
            "expected_batches": self.expected_batches,
            "benchmark_mode": self.benchmark_mode,
            "epochs": self.epochs,
            "training_rounds": self.training_rounds,
            "training_validation_rounds": self.training_validation_rounds,
            "max_training_candidates": self.max_training_candidates,
            "validation_policy": self.validation_policy,
            "reproducibility_status": self.reproducibility_status,
            "timing_profile": self.timing_profile,
            "selection_metric": self.selection_metric,
            "comparability_policy": self.comparability_policy,
            "sample_fingerprint": self.sample_fingerprint,
            "search_strategy": self.search_strategy,
            "planned_epochs": self.planned_epochs,
            "planned_sessions": self.planned_sessions,
            "cache_policy": self.cache_policy,
            "cache_key": self.cache_key,
            "experimental_training": self.experimental_training,
            "recommendation_policy": self.recommendation_policy,
            "early_stopping": self.early_stopping,
            "knowledge_policy": self.knowledge_policy,
            "predictive_model": self.predictive_model,
        }
