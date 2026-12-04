from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import torch
from torch.utils.data import DataLoader

from apdo.benchmark import ConfigMeasurement, StageResult
from apdo.budget import BudgetController, estimate_validation_budget
from apdo.cache import (
    ConfigCache,
    build_cache_entry,
    cache_identity,
    validate_cache_policy,
)
from apdo.config import (
    BENCHMARK_MODES,
    BENCHMARK_PROTOCOL_VERSION,
    CACHE_POLICIES,
    MAX_BENCHMARK_EPOCHS,
    SEARCH_STRATEGIES,
    SELECTION_METRICS,
    TIMING_PROFILES,
    VALIDATION_POLICIES,
    BenchmarkSettings,
    LoaderConfig,
)
from apdo.errors import BenchmarkError, ConfigurationError, DistributedError
from apdo.loader import initial_loader_config
from apdo.metrics import MetricsSummary
from apdo.optimizer import (
    _build_worker_counts,
    _excluded_metric_warnings,
    _finalist_workers,
    _metric_value,
    _pin_options,
    _resolve_max_workers,
    _select_configuration,
    _stage_one_configs,
    _summary,
    _training_candidates,
)
from apdo.order import RoundOrder, balanced_orders, derive_seed
from apdo.profitability import ProfitabilityEstimate, estimate_profitability
from apdo.report import OptimizationResult
from apdo.resources import EnvironmentInfo, available_cpu_count, collect_environment
from apdo.search import SearchTrace, build_search_trace
from apdo.validation import (
    ValidationObservation,
    ValidationResult,
    analyze_validation,
)

from .collectives import all_gather_object, broadcast_object
from .context import DistributedContext, resolve_context
from .measurement import GlobalTrial, aggregate_trial, combine_rounds, run_local_trial
from .sampler import DistributedLoaderTemplate

DISTRIBUTED_PROTOCOL_VERSION = "1.0"

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True, slots=True)
class _CacheState:
    payload: dict[str, Any]
    cache: ConfigCache | None
    identity: str
    config: LoaderConfig | None


def optimize_distributed(
    dataloader: DataLoader,
    *,
    device: str | torch.device = "auto",
    backend: str | None = None,
    process_group: Any = None,
    local_rank: int | None = None,
    max_ram_gb: float | None = None,
    mode: str = "loader",
    epochs: int | None = None,
    training_step_factory: Any = None,
    training_rounds: int | None = None,
    training_validation_rounds: int | None = None,
    max_training_candidates: int = 3,
    validation_policy: str = "minimum",
    timing_profile: str = "standard",
    selection_metric: str = "sustained",
    comparability_policy: str = "warn",
    sample_fingerprint_fn: Any = None,
    warmup_runs: int = 1,
    repetitions: int = 3,
    rounds: int | None = None,
    max_batches: int | None = 100,
    max_workers: int | None = None,
    max_total_workers: int | None = None,
    seed: int = 42,
    validation: bool = True,
    validation_rounds: int = 10,
    min_improvement: float = 0.05,
    time_budget_s: float | None = None,
    search_strategy: str = "grid",
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
    cache_policy: str = "off",
    cache_key: str | None = None,
    cache_identity_context: Mapping[str, Any] | None = None,
    cache_directory: str | None = None,
    sample_count_fn: Callable[[Any], int] | None = None,
    progress: ProgressCallback | None = None,
) -> OptimizationResult:
    _validate_arguments(
        dataloader=dataloader,
        mode=mode,
        epochs=epochs,
        training_step_factory=training_step_factory,
        training_rounds=training_rounds,
        training_validation_rounds=training_validation_rounds,
        max_training_candidates=max_training_candidates,
        validation_policy=validation_policy,
        timing_profile=timing_profile,
        selection_metric=selection_metric,
        comparability_policy=comparability_policy,
        sample_fingerprint_fn=sample_fingerprint_fn,
        warmup_runs=warmup_runs,
        repetitions=repetitions,
        rounds=rounds,
        max_batches=max_batches,
        max_workers=max_workers,
        max_total_workers=max_total_workers,
        seed=seed,
        validation_rounds=validation_rounds,
        min_improvement=min_improvement,
        time_budget_s=time_budget_s,
        search_strategy=search_strategy,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        cache_policy=cache_policy,
        cache_key=cache_key,
        cache_identity_context=cache_identity_context,
        progress=progress,
    )
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    context = resolve_context(
        backend=backend,
        device=device,
        process_group=process_group,
        local_rank=local_rank,
    )
    template = DistributedLoaderTemplate.from_dataloader(
        dataloader,
        context=context,
        sample_count_fn=sample_count_fn,
    )
    initial_config = initial_loader_config(dataloader)
    _preflight(
        context,
        template,
        initial_config=initial_config,
        mode=mode,
    )
    environment = _shared_environment(context)
    cpu_count = available_cpu_count()
    worker_cap = _worker_cap(max_workers, max_total_workers, context.world_size, cpu_count)
    plan = template.plan(max_batches)
    resolved_rounds = repetitions if rounds is None else rounds
    resolved_epochs = (3 if training_step_factory is not None else 1) if epochs is None else epochs
    training_epochs = resolved_epochs if mode == "training" else 1
    search_epochs = 1 if mode == "training" else resolved_epochs
    training_validation = (
        validation_rounds if training_validation_rounds is None else training_validation_rounds
    )
    effective_validation_rounds = training_validation if mode == "training" else validation_rounds
    settings = BenchmarkSettings(
        batch_size=template.batch_size,
        requested_device=str(device),
        device=str(context.device),
        warmup_runs=warmup_runs,
        repetitions=resolved_rounds,
        max_batches=max_batches,
        max_workers=worker_cap,
        max_ram_gb=max_ram_gb,
        dataset_size=template.dataset_size,
        cpu_count=cpu_count,
        seed=seed,
        rounds=resolved_rounds,
        validation_rounds=effective_validation_rounds,
        min_improvement=min_improvement,
        validation_enabled=validation,
        time_budget_s=time_budget_s,
        initial_config=initial_config,
        input_kind="distributed_dataloader",
        protocol_version=BENCHMARK_PROTOCOL_VERSION,
        expected_batches=plan.batches,
        benchmark_mode=mode,
        epochs=resolved_epochs,
        training_rounds=training_rounds or 2,
        training_validation_rounds=training_validation,
        max_training_candidates=max_training_candidates,
        validation_policy=validation_policy,
        reproducibility_status="factory_managed" if mode == "training" else "partial",
        timing_profile=timing_profile,
        selection_metric=selection_metric,
        comparability_policy="off",
        sample_fingerprint=False,
        search_strategy=search_strategy,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        cache_policy=cache_policy,
        cache_key=cache_key,
    )
    budget = BudgetController(time_budget_s) if context.is_coordinator else None
    cache_state = _prepare_cache(
        context,
        template,
        settings,
        initial_config=initial_config,
        cache_policy=cache_policy,
        cache_key=cache_key,
        cache_identity_context=cache_identity_context,
        cache_directory=cache_directory,
    )
    cached_config = cache_state.config
    cache_hit = cached_config is not None

    worker_counts = [0] if worker_cap == 0 else _build_worker_counts(max(1, worker_cap), cpu_count)
    stage_one_configs = _stage_one_configs(
        worker_counts,
        _pin_options(context.device),
        initial_config,
    )
    if cached_config is not None and cached_config not in stage_one_configs:
        stage_one_configs.insert(1, cached_config)
    if cached_config is not None and cache_policy == "revalidate":
        stage_one_configs = _deduplicate((initial_config, cached_config))
    _emit(progress, f"Distributed search stage one: {len(stage_one_configs)} candidates")

    stage_one, diagnostics = _run_search_stage(
        context,
        template,
        plan,
        stage_one_configs,
        phase="search_workers",
        warmup_runs=warmup_runs,
        rounds=resolved_rounds,
        epochs=search_epochs,
        training=False,
        training_step_factory=None,
        max_ram_bytes=_max_ram_bytes(max_ram_gb),
        timing_profile=timing_profile,
        seed=seed,
        budget=budget,
        budget_category="search",
        progress=progress,
    )
    stages: list[tuple[str, StageResult]] = [("worker_scan", stage_one)]
    stage_rounds: list[int] = [resolved_rounds]
    search_measurements = list(stage_one.measurements)

    if cache_policy == "revalidate" and cached_config is not None:
        stage_two = StageResult((), (), False)
        stage_two_diagnostics: dict[LoaderConfig, tuple[dict[str, Any], ...]] = {}
    else:
        finalist_workers = _finalist_workers(
            stage_one.measurements,
            selection_metric,
            limit=1 if search_strategy == "adaptive" else 2,
        )
        stage_two_configs = _flag_configs(finalist_workers, _pin_options(context.device))
        if not stage_two_configs:
            stage_two = StageResult((), (), stage_one.budget_exhausted)
            stage_two_diagnostics = {}
        else:
            _emit(progress, f"Distributed search stage two: {len(stage_two_configs)} candidates")
            stage_two, stage_two_diagnostics = _run_search_stage(
                context,
                template,
                plan,
                stage_two_configs,
                phase="search_flags",
                warmup_runs=warmup_runs,
                rounds=resolved_rounds,
                epochs=search_epochs,
                training=False,
                training_step_factory=None,
                max_ram_bytes=_max_ram_bytes(max_ram_gb),
                timing_profile=timing_profile,
                seed=seed,
                budget=budget,
                budget_category="search",
                progress=progress,
            )
        stages.append(("flag_sweep", stage_two))
        stage_rounds.append(resolved_rounds)
        search_measurements.extend(stage_two.measurements)
        diagnostics.update(stage_two_diagnostics)

    search_selection = _select_configuration(search_measurements, selection_metric)
    search_baseline = _measurement_for(search_measurements, initial_config)
    search_selected = search_selection.selected
    search_improvement = _improvement_percent(
        _metric_value(_summary(search_baseline), selection_metric),
        _metric_value(_summary(search_selected), selection_metric),
    )

    if mode == "training":
        training_configs = _training_candidates(
            baseline=search_baseline,
            selection=search_selection,
            measurements=search_measurements,
            limit=max_training_candidates,
            selection_metric=selection_metric,
        )
        _emit(progress, f"Distributed training finalists: {len(training_configs)} candidates")
        training_stage, training_diagnostics = _run_search_stage(
            context,
            template,
            plan,
            training_configs,
            phase="training_finalists",
            warmup_runs=warmup_runs,
            rounds=training_rounds or 2,
            epochs=training_epochs,
            training=True,
            training_step_factory=training_step_factory,
            max_ram_bytes=_max_ram_bytes(max_ram_gb),
            timing_profile=timing_profile,
            seed=seed,
            budget=budget,
            budget_category="training_finalist",
            progress=progress,
        )
        stages.append(("training_finalists", training_stage))
        stage_rounds.append(training_rounds or 2)
        diagnostics.update(training_diagnostics)
        selection = _select_configuration(training_stage.measurements, selection_metric)
        candidate_measurements = training_stage.measurements
        baseline_measurement = _measurement_for(training_stage.measurements, initial_config)
        validation_epochs = training_epochs
    else:
        candidate_measurements = tuple(search_measurements)
        selection = search_selection
        baseline_measurement = search_baseline
        validation_epochs = resolved_epochs

    validation_reserved, budget_payload = _reserve_validation(
        context,
        budget,
        baseline_measurement,
        validation_rounds=effective_validation_rounds,
        warmup_runs=warmup_runs,
        enabled=validation and selection.selected.config != initial_config,
    )
    validation_result, validation_orders = _run_validation(
        context,
        template,
        plan,
        baseline_config=initial_config,
        candidate_config=selection.selected.config,
        enabled=validation,
        validation_rounds=effective_validation_rounds,
        warmup_runs=warmup_runs,
        min_improvement=min_improvement,
        policy=validation_policy,
        selection_metric=selection_metric,
        timing_profile=timing_profile,
        seed=seed,
        epochs=validation_epochs,
        training=mode == "training",
        training_step_factory=training_step_factory,
        max_ram_bytes=_max_ram_bytes(max_ram_gb),
        budget=budget,
        validation_reserved=validation_reserved,
        progress=progress,
    )
    best_config = (
        selection.selected.config if validation_result.status == "confirmed" else initial_config
    )
    best_measurement = _measurement_for(candidate_measurements, best_config)
    fastest_measurement = _measurement_for(candidate_measurements, selection.fastest.config)
    final_reason = _final_reason(initial_config, selection, validation_result)
    warnings = _warnings(
        initial_config=initial_config,
        selection=selection,
        validation=validation_result,
        selection_metric=selection_metric,
        max_workers=max_workers,
        worker_cap=worker_cap,
        cpu_count=cpu_count,
        plan_batches=plan.batches,
        epochs=resolved_epochs,
        mode=mode,
        comparability_policy=comparability_policy,
        cache_hit=cache_hit,
        cache_policy=cache_policy,
        time_budget_s=time_budget_s,
    )
    search_trace = build_search_trace(
        strategy=search_strategy,
        stages=stages,
        planned_rounds=resolved_rounds,
        selected_config=selection.selected.config,
        fastest_config=selection.fastest.config,
        cache_hit=cache_hit,
        cache_config=cached_config,
        selection_metric=selection_metric,
        stage_planned_rounds=stage_rounds,
    )
    distributed_payload = {
        "protocol_version": DISTRIBUTED_PROTOCOL_VERSION,
        "backend": context.backend,
        "world_size": context.world_size,
        "local_world_size": context.local_world_size,
        "coordinator_rank": 0,
        "this_rank": context.rank,
        "local_rank": context.local_rank,
        "device": str(context.device),
        "single_node": context.local_world_size == context.world_size,
        "sample_accounting": template.sample_accounting(),
        "local_samples": template.local_samples,
        "expected_batches": template.expected_batches,
        "max_total_workers": max_total_workers,
        "workers_per_rank_limit": worker_cap,
        "rank_diagnostics": {
            config.describe(): [dict(item) for item in items]
            for config, items in diagnostics.items()
        },
        "validation_reserved": validation_reserved,
        "validation_global_observations": len(validation_result.observations),
    }
    cache_payload = _store_cache(
        context,
        cache_state,
        initial_config=initial_config,
        best_config=best_config,
        validation=validation_result,
        improvement_percent=_improvement_percent(
            _metric_value(_summary(baseline_measurement), selection_metric),
            _metric_value(_summary(best_measurement), selection_metric),
        ),
        search_improvement_percent=search_improvement,
        selection_metric=selection_metric,
        mode=mode,
        environment=environment,
        template=template,
        search_trace=search_trace,
    )
    budget_state = _budget_state(context, budget, budget_payload)
    global_duration = _global_duration(context, started)
    result = OptimizationResult(
        best_config=best_config,
        fastest_config=fastest_measurement.config,
        measurements=candidate_measurements,
        environment=environment,
        settings=settings,
        warnings=warnings,
        selection_reason=final_reason,
        baseline_throughput=baseline_measurement.summary.median_throughput,
        baseline_amortized_throughput=(baseline_measurement.summary.median_amortized_throughput),
        improvement_percent=_improvement_percent(
            _metric_value(_summary(baseline_measurement), selection_metric),
            _metric_value(_summary(best_measurement), selection_metric),
        ),
        started_at=started_at,
        duration_s=global_duration,
        validation=validation_result,
        round_orders=tuple(validation_orders),
        loader_builder=template.build,
        search_selected_config=selection.selected.config,
        search_improvement_percent=search_improvement,
        search_selection_reason=selection.reason,
        budget_exhausted=bool(budget_state.get("exhausted", False)),
        budget=budget_state,
        search_trace=search_trace,
        profitability=_profitability(
            baseline_measurement.summary,
            best_measurement.summary,
            validation_result,
            optimization_cost_s=global_duration,
            best_is_baseline=best_config == initial_config,
            epochs=resolved_epochs,
            mode=mode,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
        ),
        cache=cache_payload,
        distributed=distributed_payload,
    )
    return result


def _validate_arguments(
    *,
    dataloader: DataLoader,
    mode: str,
    epochs: int | None,
    training_step_factory: Any,
    training_rounds: int | None,
    training_validation_rounds: int | None,
    max_training_candidates: int,
    validation_policy: str,
    timing_profile: str,
    selection_metric: str,
    comparability_policy: str,
    sample_fingerprint_fn: Any,
    warmup_runs: int,
    repetitions: int,
    rounds: int | None,
    max_batches: int | None,
    max_workers: int | None,
    max_total_workers: int | None,
    seed: int,
    validation_rounds: int,
    min_improvement: float,
    time_budget_s: float | None,
    search_strategy: str,
    planned_epochs: int | None,
    planned_sessions: int,
    cache_policy: str,
    cache_key: str | None,
    cache_identity_context: Mapping[str, Any] | None,
    progress: ProgressCallback | None,
) -> None:
    if not isinstance(dataloader, DataLoader):
        raise ConfigurationError("distributed optimization requires a torch DataLoader")
    if mode not in BENCHMARK_MODES:
        raise ConfigurationError(f"mode must be one of {BENCHMARK_MODES}")
    if mode == "training" and not callable(training_step_factory):
        raise ConfigurationError("training mode requires a training_step_factory")
    if mode == "loader" and training_step_factory is not None:
        raise ConfigurationError("training_step_factory is only valid when mode='training'")
    if epochs is not None and (isinstance(epochs, bool) or not 1 <= epochs <= MAX_BENCHMARK_EPOCHS):
        raise ConfigurationError(f"epochs must be between 1 and {MAX_BENCHMARK_EPOCHS}")
    _check_positive(training_rounds, "training_rounds")
    _check_positive(training_validation_rounds, "training_validation_rounds")
    _check_positive(max_training_candidates, "max_training_candidates")
    if validation_policy not in VALIDATION_POLICIES:
        raise ConfigurationError(f"validation_policy must be one of {VALIDATION_POLICIES}")
    if timing_profile not in TIMING_PROFILES:
        raise ConfigurationError(f"timing_profile must be one of {TIMING_PROFILES}")
    if selection_metric not in SELECTION_METRICS:
        raise ConfigurationError(f"selection_metric must be one of {SELECTION_METRICS}")
    if comparability_policy not in {"off", "warn", "strict"}:
        raise ConfigurationError("comparability_policy must be 'off', 'warn', or 'strict'")
    if sample_fingerprint_fn is not None:
        raise ConfigurationError(
            "sample fingerprinting is not supported in distributed mode because each rank "
            "owns only its local shard"
        )
    _check_nonnegative(warmup_runs, "warmup_runs")
    _check_positive(repetitions, "repetitions")
    _check_positive(rounds, "rounds")
    if max_batches is not None:
        _check_positive(max_batches, "max_batches")
    _check_positive(max_workers, "max_workers")
    _check_positive(max_total_workers, "max_total_workers")
    _check_nonnegative(seed, "seed")
    _check_positive(validation_rounds, "validation_rounds")
    if not 0.0 <= min_improvement < 1.0:
        raise ConfigurationError("min_improvement must be in [0, 1)")
    if time_budget_s is not None and (
        not isinstance(time_budget_s, float | int) or time_budget_s <= 0
    ):
        raise ConfigurationError("time_budget_s must be positive or None")
    if search_strategy not in SEARCH_STRATEGIES:
        raise ConfigurationError(f"search_strategy must be one of {SEARCH_STRATEGIES}")
    _check_positive(planned_epochs, "planned_epochs")
    _check_positive(planned_sessions, "planned_sessions")
    validate_cache_policy(cache_policy)
    if cache_policy not in CACHE_POLICIES:
        raise ConfigurationError(f"cache_policy must be one of {CACHE_POLICIES}")
    if cache_key is not None and (not isinstance(cache_key, str) or not cache_key.strip()):
        raise ConfigurationError("cache_key must be a non-empty string or None")
    if cache_identity_context is not None and not isinstance(cache_identity_context, Mapping):
        raise ConfigurationError("cache_identity_context must be a mapping or None")
    if progress is not None and not callable(progress):
        raise ConfigurationError("progress must be callable or None")


def _check_positive(value: Any, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{name} must be a positive integer")


def _check_nonnegative(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigurationError(f"{name} must be a non-negative integer")


def _worker_cap(
    max_workers: int | None,
    max_total_workers: int | None,
    world_size: int,
    cpu_count: int,
) -> int:
    resolved = _resolve_max_workers(max_workers, cpu_count)
    if max_total_workers is None:
        return resolved
    per_rank = max_total_workers // world_size
    if per_rank < 0:
        raise ConfigurationError("max_total_workers is too small for the world size")
    return min(resolved, per_rank)


def _max_ram_bytes(max_ram_gb: float | None) -> int | None:
    if max_ram_gb is None:
        return None
    if not isinstance(max_ram_gb, float | int) or max_ram_gb <= 0:
        raise ConfigurationError("max_ram_gb must be positive or None")
    return int(max_ram_gb * (1024**3))


def _preflight(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    *,
    initial_config: LoaderConfig,
    mode: str,
) -> None:
    local = {
        "backend": context.backend,
        "world_size": context.world_size,
        "local_world_size": context.local_world_size,
        "dataset_class": (
            f"{type(template.dataset).__module__}.{type(template.dataset).__qualname__}"
        ),
        "dataset_size": template.dataset_size,
        "local_samples": template.local_samples,
        "total_samples": template.total_samples,
        "expected_batches": template.expected_batches,
        "batch_size": template.batch_size,
        "sampler_drop_last": template.sampler_drop_last,
        "sampler_shuffle": template.sampler_shuffle,
        "sampler_seed": template.sampler_seed,
        "loader_drop_last": template.loader_drop_last,
        "initial_config": initial_config.to_dict(),
        "mode": mode,
    }
    states = all_gather_object(context, local)
    baseline = states[0]
    for state in states[1:]:
        if state != baseline:
            differences = sorted(key for key in baseline if baseline.get(key) != state.get(key))
            raise DistributedError(
                "distributed ranks do not share the same workload or loader topology: "
                + ", ".join(differences)
            )


def _shared_environment(context: DistributedContext) -> EnvironmentInfo:
    environment = collect_environment() if context.is_coordinator else None
    shared = broadcast_object(context, environment)
    if shared is None:
        raise DistributedError("coordinator did not provide environment information")
    return shared


def _prepare_cache(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    settings: BenchmarkSettings,
    *,
    initial_config: LoaderConfig,
    cache_policy: str,
    cache_key: str | None,
    cache_identity_context: Mapping[str, Any] | None,
    cache_directory: str | None,
) -> _CacheState:
    if cache_policy == "off":
        return _CacheState(
            payload={
                "policy": "off",
                "hit": False,
                "reason": "cache is disabled",
                "key": None,
                "identity": None,
            },
            cache=None,
            identity="",
            config=None,
        )
    if not context.is_coordinator:
        payload = broadcast_object(context, None)
        if not isinstance(payload, dict):
            raise DistributedError("coordinator did not provide cache state")
        config = _cache_config(payload.get("config"))
        return _CacheState(
            payload=payload,
            cache=None,
            identity=str(payload.get("identity") or ""),
            config=config,
        )
    identity_payload = {
        "distributed_protocol": DISTRIBUTED_PROTOCOL_VERSION,
        "protocol": BENCHMARK_PROTOCOL_VERSION,
        "backend": context.backend,
        "world_size": context.world_size,
        "local_world_size": context.local_world_size,
        "device_type": context.device.type,
        "dataset_class": (
            f"{type(template.dataset).__module__}.{type(template.dataset).__qualname__}"
        ),
        "dataset_size": template.dataset_size,
        "local_samples": template.local_samples,
        "total_samples": template.total_samples,
        "expected_batches": template.expected_batches,
        "batch_size": template.batch_size,
        "sampler_shuffle": template.sampler_shuffle,
        "sampler_seed": template.sampler_seed,
        "sampler_drop_last": template.sampler_drop_last,
        "loader_drop_last": template.loader_drop_last,
        "initial_config": initial_config.to_dict(),
        "settings": settings.to_dict(),
        "context": _normalize_context(cache_identity_context),
    }
    identity = cache_identity(identity_payload)
    cache = ConfigCache(cache_directory)
    lookup = cache.lookup(cache_key or identity, identity)
    config = lookup.entry.recommended_config if lookup.hit and lookup.entry else None
    hit = lookup.hit
    reason = lookup.reason
    if config is not None and config.num_workers > settings.max_workers:
        hit = False
        reason = (
            "cached configuration exceeds the current per-rank worker limit; "
            "the cache hint is ignored"
        )
        config = None
    payload = {
        "policy": cache_policy,
        "hit": hit,
        "reason": reason,
        "key": cache_key or identity,
        "identity": identity,
        "config": config.to_dict() if config is not None else None,
    }
    broadcast_object(context, payload)
    return _CacheState(payload=payload, cache=cache, identity=identity, config=config)


def _normalize_context(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        import json

        normalized = json.loads(json.dumps(dict(value), sort_keys=True, default=str))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"cache_identity_context must be JSON-serializable: {exc}"
        ) from exc
    if not isinstance(normalized, dict):
        raise ConfigurationError("cache_identity_context must serialize to an object")
    return normalized


def _cache_config(value: Any) -> LoaderConfig | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise DistributedError("cached configuration must be an object")
    return LoaderConfig(
        num_workers=int(value.get("num_workers", 0)),
        pin_memory=bool(value.get("pin_memory", False)),
        prefetch_factor=value.get("prefetch_factor"),
        persistent_workers=bool(value.get("persistent_workers", False)),
    )


def _deduplicate(configs: Sequence[LoaderConfig]) -> list[LoaderConfig]:
    unique: list[LoaderConfig] = []
    for config in configs:
        if config not in unique:
            unique.append(config)
    return unique


def _flag_configs(workers: Sequence[int], pin_options: Sequence[bool]) -> list[LoaderConfig]:
    configs: list[LoaderConfig] = []
    for worker in workers:
        for pin_memory in pin_options:
            for persistent in (False, True):
                for prefetch in (2, 4):
                    config = LoaderConfig(
                        num_workers=worker,
                        pin_memory=pin_memory,
                        prefetch_factor=prefetch if worker > 0 else None,
                        persistent_workers=persistent if worker > 0 else False,
                    )
                    if config not in configs:
                        configs.append(config)
    return configs


def _run_search_stage(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    plan: Any,
    configs: Sequence[LoaderConfig],
    *,
    phase: str,
    warmup_runs: int,
    rounds: int,
    epochs: int,
    training: bool,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    timing_profile: str,
    seed: int,
    budget: BudgetController | None,
    budget_category: str,
    progress: ProgressCallback | None,
) -> tuple[StageResult, dict[LoaderConfig, tuple[dict[str, Any], ...]]]:
    active = list(configs)
    trials: dict[LoaderConfig, list[GlobalTrial]] = {}
    failures: dict[LoaderConfig, ConfigMeasurement] = {}
    diagnostics: dict[LoaderConfig, tuple[dict[str, Any], ...]] = {}
    orders: list[RoundOrder] = []
    budget_exhausted = False

    for order in balanced_orders(active, warmup_runs, seed=seed, phase=phase, measured=False):
        if not active:
            break
        executed: list[LoaderConfig] = []
        for config in order.configs:
            if config not in active:
                continue
            allowed, exhausted = _budget_allows(
                context,
                budget,
                budget_category,
                progress=progress,
            )
            if not allowed:
                budget_exhausted = True
                active.remove(config)
                failures[config] = _failed_measurement(
                    config,
                    phase,
                    "BudgetExhausted",
                    "the global time budget blocked this trial",
                    epochs,
                    training,
                    budget_limited=True,
                )
                continue
            trial = _run_global_trial(
                context,
                template,
                plan,
                config,
                phase=phase,
                round_index=order.round_index,
                position=len(executed),
                epochs=epochs,
                training=training,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                timing_profile=timing_profile,
                seed=seed,
                budget=budget,
                budget_category=budget_category,
            )
            executed.append(config)
            diagnostics[config] = trial.rank_diagnostics
            if not trial.measurement.succeeded:
                failures[config] = trial.measurement
                active.remove(config)
            budget_exhausted = budget_exhausted or exhausted
        if executed:
            orders.append(
                RoundOrder(
                    phase=phase,
                    round_index=order.round_index,
                    configs=tuple(executed),
                    measured=False,
                )
            )

    for order in balanced_orders(active, rounds, seed=seed, phase=phase, measured=True):
        if not active:
            break
        executed = []
        for config in order.configs:
            if config not in active:
                continue
            allowed, exhausted = _budget_allows(
                context,
                budget,
                budget_category,
                progress=progress,
            )
            if not allowed:
                budget_exhausted = True
                active.remove(config)
                failures[config] = _failed_measurement(
                    config,
                    phase,
                    "BudgetExhausted",
                    "the global time budget blocked this trial",
                    epochs,
                    training,
                    budget_limited=True,
                )
                continue
            trial = _run_global_trial(
                context,
                template,
                plan,
                config,
                phase=phase,
                round_index=order.round_index,
                position=len(executed),
                epochs=epochs,
                training=training,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                timing_profile=timing_profile,
                seed=seed,
                budget=budget,
                budget_category=budget_category,
            )
            executed.append(config)
            diagnostics[config] = trial.rank_diagnostics
            if trial.measurement.succeeded:
                trials.setdefault(config, []).append(trial)
            else:
                failures[config] = trial.measurement
                active.remove(config)
            budget_exhausted = budget_exhausted or exhausted
        if executed:
            orders.append(
                RoundOrder(
                    phase=phase,
                    round_index=order.round_index,
                    configs=tuple(executed),
                    measured=True,
                )
            )

    measurements: list[ConfigMeasurement] = []
    for config in configs:
        completed = trials.get(config, [])
        if completed:
            measurements.append(
                combine_rounds(
                    config,
                    phase,
                    completed,
                    epochs=epochs,
                    training=training,
                    budget_limited=budget_exhausted and not completed,
                )
            )
        elif config in failures:
            measurements.append(failures[config])
        else:
            measurements.append(
                _failed_measurement(
                    config,
                    phase,
                    "BudgetExhausted",
                    "no trial completed for this configuration",
                    epochs,
                    training,
                    budget_limited=True,
                )
            )
    return (
        StageResult(tuple(measurements), tuple(orders), budget_exhausted),
        diagnostics,
    )


def _run_global_trial(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    plan: Any,
    config: LoaderConfig,
    *,
    phase: str,
    round_index: int,
    position: int,
    epochs: int,
    training: bool,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    timing_profile: str,
    seed: int,
    budget: BudgetController | None,
    budget_category: str,
) -> GlobalTrial:
    local_seed = derive_seed(
        seed,
        "distributed-trial",
        phase,
        str(round_index),
        str(position),
        config.describe(),
    )
    local = run_local_trial(
        template,
        config,
        plan=plan,
        device=context.device,
        epochs=epochs,
        epoch_base=derive_seed(seed, phase, str(round_index), config.describe()) % 100000,
        seed=local_seed,
        training_step_factory=training_step_factory if training else None,
        max_ram_bytes=max_ram_bytes,
        timing_profile=timing_profile,
        mode="training" if training else "loader",
    )
    collected = all_gather_object(context, local)
    duration = max((item.duration_s for item in collected), default=0.0)
    if context.is_coordinator and budget is not None:
        budget.note_trial(duration, budget_category)
    return aggregate_trial(
        context,
        tuple(collected),
        config,
        phase=phase,
        round_index=round_index,
        position=position,
        epochs=epochs,
        training=training,
        timing_profile=timing_profile,
    )


def _budget_allows(
    context: DistributedContext,
    budget: BudgetController | None,
    category: str,
    *,
    progress: ProgressCallback | None,
) -> tuple[bool, bool]:
    if not context.is_coordinator:
        payload = broadcast_object(context, None)
        if not isinstance(payload, dict):
            raise DistributedError("coordinator did not provide budget state")
        return bool(payload.get("allowed", False)), bool(payload.get("exhausted", False))
    if budget is None:
        payload = {"allowed": True, "exhausted": False, "state": {}}
    else:
        allowed = budget.can_start(category, budget.estimated_next_trial_s or 0.0)
        if not allowed:
            budget.mark_skipped()
            _emit(progress, "Global time budget blocked the next distributed trial")
        payload = {
            "allowed": allowed,
            "exhausted": budget.expired(),
            "state": budget.to_dict(),
        }
    broadcast_object(context, payload)
    return bool(payload["allowed"]), bool(payload["exhausted"])


def _reserve_validation(
    context: DistributedContext,
    budget: BudgetController | None,
    baseline: ConfigMeasurement,
    *,
    validation_rounds: int,
    warmup_runs: int,
    enabled: bool,
) -> tuple[bool, dict[str, Any]]:
    if not context.is_coordinator:
        payload = broadcast_object(context, None)
        if not isinstance(payload, dict):
            raise DistributedError("coordinator did not provide validation reservation state")
        return bool(payload.get("reserved", False)), dict(payload.get("budget", {}))
    if budget is None:
        payload = {"reserved": True, "budget": {}}
    elif not enabled:
        payload = {"reserved": True, "budget": budget.to_dict()}
    else:
        per_trial = None
        if baseline.summary is not None:
            per_trial = baseline.summary.median_total_elapsed_s
        amount = estimate_validation_budget(
            per_trial,
            validation_rounds=validation_rounds,
            warmup_runs=warmup_runs,
        )
        reserved = budget.reserve_validation(amount)
        payload = {"reserved": reserved, "budget": budget.to_dict()}
    broadcast_object(context, payload)
    return bool(payload["reserved"]), dict(payload["budget"])


def _run_validation(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    plan: Any,
    *,
    baseline_config: LoaderConfig,
    candidate_config: LoaderConfig,
    enabled: bool,
    validation_rounds: int,
    warmup_runs: int,
    min_improvement: float,
    policy: str,
    selection_metric: str,
    timing_profile: str,
    seed: int,
    epochs: int,
    training: bool,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    budget: BudgetController | None,
    validation_reserved: bool,
    progress: ProgressCallback | None,
) -> tuple[ValidationResult, tuple[RoundOrder, ...]]:
    if candidate_config == baseline_config:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=enabled,
            min_improvement=min_improvement,
            seed=seed,
            policy=policy,
            selection_metric=selection_metric,
            comparability_policy="off",
        )
        return result, ()
    if not enabled:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=False,
            min_improvement=min_improvement,
            seed=seed,
            policy=policy,
            selection_metric=selection_metric,
            comparability_policy="off",
        )
        return result, ()
    if not validation_reserved:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=True,
            min_improvement=min_improvement,
            seed=seed,
            failures=(
                "Independent validation was skipped because the global time budget could "
                "not reserve the planned paired rounds.",
            ),
            policy=policy,
            selection_metric=selection_metric,
            comparability_policy="off",
            planned_pairs=validation_rounds,
            validation_incomplete=True,
        )
        return result, ()

    baseline_passes: dict[int, Any] = {}
    candidate_passes: dict[int, Any] = {}
    failures: list[str] = []
    orders: list[RoundOrder] = []
    incomplete = False

    for warmup_index in range(warmup_runs):
        pair = (baseline_config, candidate_config)
        if warmup_index % 2:
            pair = (candidate_config, baseline_config)
        executed: list[LoaderConfig] = []
        for position, config in enumerate(pair):
            allowed, exhausted = _budget_allows(
                context,
                budget,
                "validation",
                progress=progress,
            )
            if not allowed:
                incomplete = True
                break
            trial = _run_global_trial(
                context,
                template,
                plan,
                config,
                phase="validation_warmup",
                round_index=warmup_index,
                position=position,
                epochs=epochs,
                training=training,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                timing_profile=timing_profile,
                seed=seed,
                budget=budget,
                budget_category="validation",
            )
            executed.append(config)
            if not trial.measurement.succeeded:
                failures.append(
                    f"{config.describe()}: {trial.measurement.error_type}: "
                    f"{trial.measurement.error_message}"
                )
            incomplete = incomplete or exhausted
        if executed:
            orders.append(
                RoundOrder(
                    phase="validation_warmup",
                    round_index=warmup_index,
                    configs=tuple(executed),
                    measured=False,
                )
            )
        if incomplete:
            break

    for round_index in range(validation_rounds):
        if incomplete:
            break
        pair = (baseline_config, candidate_config)
        if round_index % 2:
            pair = (candidate_config, baseline_config)
        executed = []
        for position, config in enumerate(pair):
            allowed, exhausted = _budget_allows(
                context,
                budget,
                "validation",
                progress=progress,
            )
            if not allowed:
                incomplete = True
                break
            trial = _run_global_trial(
                context,
                template,
                plan,
                config,
                phase="validation",
                round_index=round_index,
                position=position,
                epochs=epochs,
                training=training,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                timing_profile=timing_profile,
                seed=seed,
                budget=budget,
                budget_category="validation",
            )
            executed.append(config)
            if trial.measurement.succeeded:
                if trial.measurement.passes:
                    target = baseline_passes if config == baseline_config else candidate_passes
                    target[round_index] = trial.measurement.passes[0]
            else:
                failures.append(
                    f"{config.describe()}: {trial.measurement.error_type}: "
                    f"{trial.measurement.error_message}"
                )
            incomplete = incomplete or exhausted
        if executed:
            orders.append(
                RoundOrder(
                    phase="validation",
                    round_index=round_index,
                    configs=tuple(executed),
                    measured=True,
                )
            )
        if incomplete:
            break

    observations = tuple(
        ValidationObservation(
            round_index=index,
            baseline=baseline_passes[index],
            candidate=candidate_passes[index],
        )
        for index in sorted(set(baseline_passes) & set(candidate_passes))
    )
    if incomplete:
        failures.append(
            "The global time budget stopped validation before all planned rounds completed."
        )
    result = analyze_validation(
        baseline_config,
        candidate_config,
        observations,
        enabled=True,
        min_improvement=min_improvement,
        seed=seed,
        failures=failures,
        policy=policy,
        selection_metric=selection_metric,
        comparability_policy="off",
        planned_pairs=validation_rounds,
        validation_incomplete=incomplete,
    )
    return result, tuple(orders)


def _store_cache(
    context: DistributedContext,
    state: _CacheState,
    *,
    initial_config: LoaderConfig,
    best_config: LoaderConfig,
    validation: ValidationResult,
    improvement_percent: float | None,
    search_improvement_percent: float | None,
    selection_metric: str,
    mode: str,
    environment: EnvironmentInfo,
    template: DistributedLoaderTemplate,
    search_trace: SearchTrace,
) -> dict[str, Any]:
    payload = dict(state.payload)
    if not context.is_coordinator:
        shared = broadcast_object(context, None)
        if not isinstance(shared, dict):
            raise DistributedError("coordinator did not provide final cache state")
        payload = shared
    else:
        payload["stored"] = False
        payload["store_error"] = None
        if (
            state.cache is not None
            and validation.status == "confirmed"
            and best_config != initial_config
        ):
            entry = build_cache_entry(
                key=str(state.payload["key"]),
                identity=state.identity,
                config=initial_config,
                recommended_config=best_config,
                validation_status=validation.status,
                improvement_percent=improvement_percent,
                search_improvement_percent=search_improvement_percent,
                selection_metric=selection_metric,
                benchmark_mode=mode,
                environment=environment.to_dict(),
                source={
                    "input_kind": "distributed_dataloader",
                    "distributed_protocol": DISTRIBUTED_PROTOCOL_VERSION,
                    "backend": context.backend,
                    "world_size": context.world_size,
                    "local_world_size": context.local_world_size,
                    "dataset_size": template.dataset_size,
                    "local_samples": template.local_samples,
                    "total_samples": template.total_samples,
                    "batch_size": template.batch_size,
                    "sampler_shuffle": template.sampler_shuffle,
                    "sampler_drop_last": template.sampler_drop_last,
                    "loader_drop_last": template.loader_drop_last,
                },
                evidence={
                    "validation_status": validation.status,
                    "planned_pairs": validation.planned_pairs,
                    "observed_pairs": len(validation.observations),
                    "search_strategy": search_trace.strategy,
                },
            )
            try:
                path = state.cache.store(entry)
                payload["stored"] = True
                payload["path"] = str(path)
            except (OSError, ValueError, TypeError) as exc:
                payload["store_error"] = f"{type(exc).__name__}: {exc}"
        elif state.cache is not None:
            payload["store_error"] = "the recommendation was not confirmed, so it was not cached"
        broadcast_object(context, payload)
    return payload


def _budget_state(
    context: DistributedContext,
    budget: BudgetController | None,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    if not context.is_coordinator:
        shared = broadcast_object(context, None)
        if not isinstance(shared, dict):
            raise DistributedError("coordinator did not provide budget results")
        return shared
    state = budget.to_dict() if budget is not None else dict(fallback)
    broadcast_object(context, state)
    return state


def _global_duration(context: DistributedContext, started: float) -> float:
    local = time.perf_counter() - started
    values = all_gather_object(context, local)
    return max((float(value) for value in values), default=local)


def _measurement_for(
    measurements: Sequence[ConfigMeasurement],
    config: LoaderConfig,
) -> ConfigMeasurement:
    for measurement in measurements:
        if measurement.config == config and measurement.succeeded and measurement.summary:
            return measurement
    raise BenchmarkError(
        f"no successful distributed measurement is available for {config.describe()}"
    )


def _failed_measurement(
    config: LoaderConfig,
    phase: str,
    error_type: str,
    message: str,
    epochs: int,
    training: bool,
    *,
    budget_limited: bool,
) -> ConfigMeasurement:
    return ConfigMeasurement(
        config=config,
        phase=phase,
        status="failed",
        error_type=error_type,
        error_message=message,
        epochs=epochs,
        training=training,
        budget_limited=budget_limited,
    )


def _improvement_percent(baseline: float, candidate: float) -> float | None:
    if baseline <= 0.0:
        return None
    return (candidate / baseline - 1.0) * 100.0


def _final_reason(
    initial_config: LoaderConfig,
    selection: Any,
    validation: ValidationResult,
) -> str:
    if validation.status == "confirmed":
        return f"{validation.reason} The validated candidate is recommended."
    if selection.selected.config == initial_config:
        if validation.status == "not_needed":
            return "The search selected the initial configuration; no change is recommended."
        return f"The search selected the initial configuration. {validation.reason}"
    return (
        f"The search favored {selection.selected.config.describe()} over "
        f"{initial_config.describe()}, but independent validation did not confirm the "
        f"gain. {validation.reason} The initial configuration is recommended."
    )


def _warnings(
    *,
    initial_config: LoaderConfig,
    selection: Any,
    validation: ValidationResult,
    selection_metric: str,
    max_workers: int | None,
    worker_cap: int,
    cpu_count: int,
    plan_batches: int,
    epochs: int,
    mode: str,
    comparability_policy: str,
    cache_hit: bool,
    cache_policy: str,
    time_budget_s: float | None,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if plan_batches < 4:
        warnings.append(
            f"Only {plan_batches} local batches are processed per rank; results may be unstable."
        )
    if max_workers is not None and max_workers > cpu_count:
        warnings.append(
            f"max_workers={max_workers} exceeds the {cpu_count} available CPUs; the search "
            f"is limited to {worker_cap} workers per rank."
        )
    if initial_config.num_workers > worker_cap:
        warnings.append(
            f"The initial configuration uses {initial_config.num_workers} workers per rank, "
            f"above the search limit of {worker_cap}; it is measured as the baseline."
        )
    if epochs > 1:
        warnings.append(
            f"Distributed trials reuse one DataLoader for {epochs} epochs; sustained "
            "throughput excludes the first epoch."
        )
    warnings.append(
        "Distributed metrics use global processed samples divided by the slowest rank's "
        "elapsed time. Local throughputs are never summed."
    )
    warnings.append(
        "Process-group creation, device placement, and DDP state are managed by the caller. "
        "APDO measures loader behavior on the user-owned process group."
    )
    if comparability_policy != "off":
        warnings.append(
            "Distributed validation uses global aggregate metrics and does not claim "
            "per-sample cross-rank comparability."
        )
    if cache_hit:
        warnings.append(
            f"A cache {cache_policy} entry was found, but the recommendation still requires "
            "validation for this distributed workload and environment."
        )
    if time_budget_s is not None:
        warnings.append(
            "The global time budget is cooperative and covers coordinated trials; ranks "
            "already inside a trial are allowed to finish safely."
        )
    warnings.extend(_excluded_metric_warnings(selection.excluded, selection_metric, "selection"))
    if mode == "training":
        warnings.append(
            "Distributed training mode executes the explicit training_step_factory and "
            "assumes every rank and trial receives independent fresh model, optimizer, and "
            "environment state."
        )
    if validation.status not in {"confirmed", "not_needed"}:
        warnings.append(
            f"Independent validation did not confirm the search recommendation: "
            f"{validation.status}."
        )
    return tuple(dict.fromkeys(warnings))


def _profitability(
    baseline: MetricsSummary,
    optimized: MetricsSummary,
    validation: ValidationResult,
    *,
    optimization_cost_s: float,
    best_is_baseline: bool,
    epochs: int,
    mode: str,
    planned_epochs: int | None,
    planned_sessions: int,
) -> ProfitabilityEstimate:
    paired = tuple(
        (item.baseline, item.candidate)
        for item in validation.observations
        if item.validity(validation.selection_metric)[0]
    )
    return estimate_profitability(
        baseline_summary=baseline,
        optimized_summary=optimized,
        optimization_cost_s=optimization_cost_s,
        epochs=epochs,
        validation_status=validation.status,
        confirmed=validation.confirmed,
        candidate_is_baseline=best_is_baseline,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        scope="end_to_end_training" if mode == "training" else "loader",
        paired_observations=paired,
    )


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)
