from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from apdo.benchmark import (
    BatchPlan,
    ConfigMeasurement,
    StageResult,
    benchmark_rounds,
    benchmark_source,
)
from apdo.budget import BudgetController
from apdo.cache import (
    CACHE_POLICIES,
    ConfigCache,
    build_cache_entry,
    cache_identity,
)
from apdo.comparability import compare_measurements, validate_comparability_policy
from apdo.config import (
    BENCHMARK_MODES,
    BENCHMARK_PROTOCOL_VERSION,
    MAX_BENCHMARK_EPOCHS,
    RECOMMENDATION_POLICIES,
    SEARCH_STRATEGIES,
    SELECTION_METRICS,
    TIMING_PROFILES,
    VALIDATION_POLICIES,
    BenchmarkSettings,
    LoaderConfig,
)
from apdo.diagnostics import multiworker_failure_warning
from apdo.errors import BenchmarkError, ConfigurationError, DatasetError
from apdo.lifecycle import (
    assess_representativeness,
    compare_lifecycle_projections,
    project_measurement_lifecycle,
)
from apdo.loader import (
    LoaderFactory,
    LoaderSource,
    LoaderTemplate,
    initial_loader_config,
)
from apdo.metrics import (
    MetricsSummary,
    is_valid_throughput,
    selection_interval,
    selection_metric_label,
    selection_value,
)
from apdo.order import RoundOrder
from apdo.predictive.engine import (
    PredictionResult,
    generate_candidate_space,
    predict_from_fingerprint,
    update_rankings_online,
)
from apdo.predictive.fingerprint import extract_fingerprint_from_measurement
from apdo.predictive.models import PREDICTIVE_MODEL_KINDS
from apdo.predictive.store import (
    KnowledgeStore,
    validate_knowledge_policy,
)
from apdo.profitability import ProfitabilityEstimate, estimate_profitability
from apdo.report import OptimizationResult
from apdo.resources import available_cpu_count, collect_environment
from apdo.search import (
    SearchCandidate,
    adaptive_worker_counts,
    build_search_trace,
    make_pruned_candidate,
    should_prune_multiworker_family,
)
from apdo.training import TrainingStepFactory
from apdo.validation import (
    ValidationObservation,
    ValidationResult,
    analyze_validation,
    final_configuration,
)
from apdo.workload import (
    EarlyStopDecision,
    diagnose_workload,
    evaluate_early_stop,
)

MATERIAL_BAND = 0.95
DEFAULT_MAX_WORKERS = 8
DEFAULT_SEED = 42
DEFAULT_ROUNDS = 3
DEFAULT_VALIDATION_ROUNDS = 10
DEFAULT_MIN_IMPROVEMENT = 0.05
DEFAULT_TRAINING_EPOCHS = 3
DEFAULT_TRAINING_ROUNDS = 2
DEFAULT_MAX_TRAINING_CANDIDATES = 3
FINALIST_WORKERS = 2
TRADEOFF_IMPROVEMENT = 0.05
TRADEOFF_REGRESSION = 0.10
PIN_CANDIDATES = (False, True)
PREFETCH_CANDIDATES = (2, 4)
PERSISTENT_CANDIDATES = (False, True)


@dataclass(frozen=True, slots=True)
class _Selection:
    selected: ConfigMeasurement
    fastest: ConfigMeasurement
    equivalent: tuple[ConfigMeasurement, ...]
    reason: str
    excluded: tuple[ConfigMeasurement, ...] = ()


def optimize(
    dataset: Dataset | DataLoader | None = None,
    batch_size: int | None = None,
    device: str | torch.device = "auto",
    max_ram_gb: float | None = None,
    *,
    dataloader: DataLoader | None = None,
    dataloader_factory: LoaderFactory | None = None,
    mode: str = "loader",
    epochs: int | None = None,
    training_step_factory: TrainingStepFactory | None = None,
    training_rounds: int | None = None,
    training_validation_rounds: int | None = None,
    max_training_candidates: int = DEFAULT_MAX_TRAINING_CANDIDATES,
    validation_policy: str = "minimum",
    timing_profile: str = "standard",
    selection_metric: str = "sustained",
    comparability_policy: str = "warn",
    sample_fingerprint_fn: Callable[[Any], Any] | None = None,
    warmup_runs: int = 1,
    repetitions: int = DEFAULT_ROUNDS,
    rounds: int | None = None,
    max_batches: int | None = 100,
    max_workers: int | None = None,
    seed: int = DEFAULT_SEED,
    validation: bool = True,
    validation_rounds: int = DEFAULT_VALIDATION_ROUNDS,
    min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
    time_budget_s: float | None = None,
    search_strategy: str = "grid",
    planned_epochs: int | None = None,
    planned_sessions: int = 1,
    cache_policy: str = "off",
    cache_key: str | None = None,
    cache_identity_context: Mapping[str, Any] | None = None,
    cache_directory: str | Path | None = None,
    sample_count_fn: Callable[[Any], int] | None = None,
    progress: Callable[[str], None] | None = None,
    recommendation_policy: str = "performance",
    early_stopping: bool | None = None,
    knowledge_policy: str | None = None,
    knowledge_directory: str | Path | None = None,
    predictive_model: str = "hybrid",
) -> OptimizationResult:
    warmup_runs = _positive_int(warmup_runs, "warmup_runs")
    repetitions = _positive_int(repetitions, "repetitions")
    if repetitions < 2:
        raise ConfigurationError("repetitions must be at least 2")
    if rounds is None:
        effective_rounds = repetitions
    else:
        effective_rounds = _positive_int(rounds, "rounds")
        if effective_rounds < 2:
            raise ConfigurationError("rounds must be at least 2")
    _nonnegative_int(seed, "seed")
    if not isinstance(validation, bool):
        raise ConfigurationError("validation must be a boolean")
    validation_rounds = _nonnegative_int(validation_rounds, "validation_rounds")
    if validation and validation_rounds < 2:
        raise ConfigurationError("validation_rounds must be at least 2 when validation is enabled")
    min_improvement = _fraction(min_improvement, "min_improvement")
    time_budget = _positive_float(time_budget_s, "time_budget_s")
    if search_strategy not in SEARCH_STRATEGIES:
        raise ConfigurationError(f"search_strategy must be one of {SEARCH_STRATEGIES}")
    if recommendation_policy not in RECOMMENDATION_POLICIES:
        raise ConfigurationError(f"recommendation_policy must be one of {RECOMMENDATION_POLICIES}")
    if early_stopping is not None and not isinstance(early_stopping, bool):
        raise ConfigurationError("early_stopping must be a boolean or None")
    effective_early_stopping = (
        search_strategy in {"efficient", "predictive"} if early_stopping is None else early_stopping
    )
    effective_knowledge_policy = (
        ("read_write" if search_strategy == "predictive" else "off")
        if knowledge_policy is None
        else knowledge_policy
    )
    validate_knowledge_policy(effective_knowledge_policy)
    if knowledge_directory is not None:
        if not isinstance(knowledge_directory, (str, Path)):
            raise ConfigurationError("knowledge_directory must be a path-like value or None")
        knowledge_directory = Path(knowledge_directory)
    if predictive_model not in PREDICTIVE_MODEL_KINDS:
        raise ConfigurationError(f"predictive_model must be one of {PREDICTIVE_MODEL_KINDS}")
    if cache_policy not in CACHE_POLICIES:
        raise ConfigurationError(f"cache_policy must be one of {CACHE_POLICIES}")
    if cache_key is not None:
        if not isinstance(cache_key, str) or not cache_key.strip():
            raise ConfigurationError("cache_key must be a non-empty string or None")
        cache_key = cache_key.strip()
    if cache_identity_context is not None:
        cache_identity_context = _normalize_cache_identity_context(cache_identity_context)
    if cache_directory is not None:
        if not isinstance(cache_directory, (str, Path)):
            raise ConfigurationError("cache_directory must be a path-like value or None")
        cache_directory = Path(cache_directory)
    planned_epochs = (
        None if planned_epochs is None else _positive_int(planned_epochs, "planned_epochs")
    )
    planned_sessions = _positive_int(planned_sessions, "planned_sessions")
    if max_batches is not None:
        max_batches = _positive_int(max_batches, "max_batches")
        if max_batches < 2:
            raise ConfigurationError("max_batches must be at least 2 or None")
    if max_workers is not None:
        max_workers = _positive_int(max_workers, "max_workers")
    if sample_count_fn is not None and not callable(sample_count_fn):
        raise ConfigurationError("sample_count_fn must be callable or None")
    if progress is not None and not callable(progress):
        raise ConfigurationError("progress must be callable or None")
    max_ram_value = _positive_float(max_ram_gb, "max_ram_gb")
    if mode not in BENCHMARK_MODES:
        raise ConfigurationError(f"mode must be one of {BENCHMARK_MODES}")
    if validation_policy not in VALIDATION_POLICIES:
        raise ConfigurationError(f"validation_policy must be one of {VALIDATION_POLICIES}")
    if timing_profile not in TIMING_PROFILES:
        raise ConfigurationError(f"timing_profile must be one of {TIMING_PROFILES}")
    if selection_metric not in SELECTION_METRICS:
        raise ConfigurationError(f"selection_metric must be one of {SELECTION_METRICS}")
    validate_comparability_policy(comparability_policy)
    if sample_fingerprint_fn is not None and not callable(sample_fingerprint_fn):
        raise ConfigurationError("sample_fingerprint_fn must be callable or None")
    resolved_epochs = (
        (DEFAULT_TRAINING_EPOCHS if mode == "training" else 1)
        if epochs is None
        else _positive_int(epochs, "epochs")
    )
    if resolved_epochs > MAX_BENCHMARK_EPOCHS:
        raise ConfigurationError(f"epochs must be at most {MAX_BENCHMARK_EPOCHS}")
    training_rounds_value = (
        DEFAULT_TRAINING_ROUNDS
        if training_rounds is None
        else _positive_int(training_rounds, "training_rounds")
    )
    if training_rounds_value < 2:
        raise ConfigurationError("training_rounds must be at least 2")
    training_validation_value = (
        validation_rounds
        if training_validation_rounds is None
        else _positive_int(training_validation_rounds, "training_validation_rounds")
    )
    if validation and training_validation_value < 2:
        raise ConfigurationError(
            "training_validation_rounds must be at least 2 when validation is enabled"
        )
    max_training_candidates = _positive_int(
        max_training_candidates,
        "max_training_candidates",
    )
    if mode == "training" and training_step_factory is None:
        raise ConfigurationError(
            "training mode requires training_step_factory; APDO never starts model "
            "training implicitly"
        )
    if mode == "loader" and training_step_factory is not None:
        raise ConfigurationError("training_step_factory requires mode='training'")
    if training_step_factory is not None and not callable(training_step_factory):
        raise ConfigurationError("training_step_factory must be callable")

    source, initial_config, explicit_batch_size = _prepare_source(
        dataset,
        dataloader,
        dataloader_factory,
        batch_size,
        sample_count_fn,
    )
    if mode == "training" and not source.isolation.training_allowed:
        raise ConfigurationError(
            "training mode requires a reproducible training environment; "
            f"reproducibility status is {source.isolation.status}: {source.isolation.reason}"
        )
    plan = _plan_for_source(source, max_batches)
    dataset_size = source.dataset_size
    requested_device = str(device)
    resolved_device = resolve_device(device)

    started_at = datetime.now(timezone.utc)
    start_time = time.perf_counter()
    deadline = start_time + time_budget if time_budget is not None else None
    budget = BudgetController(time_budget)
    _emit(progress, "Collecting environment information")
    environment = collect_environment()
    cpu_count = available_cpu_count()
    resolved_max_workers = _resolve_max_workers(max_workers, cpu_count)
    validation_rounds_used = training_validation_value if mode == "training" else validation_rounds
    settings = BenchmarkSettings(
        batch_size=explicit_batch_size,
        requested_device=requested_device,
        device=str(resolved_device),
        warmup_runs=warmup_runs,
        repetitions=effective_rounds,
        max_batches=max_batches,
        max_workers=resolved_max_workers,
        max_ram_gb=max_ram_value,
        dataset_size=dataset_size,
        cpu_count=cpu_count,
        seed=seed,
        rounds=effective_rounds,
        validation_rounds=validation_rounds_used,
        min_improvement=min_improvement,
        validation_enabled=validation,
        time_budget_s=time_budget,
        initial_config=initial_config,
        input_kind=source.input_kind,
        protocol_version=BENCHMARK_PROTOCOL_VERSION,
        expected_batches=plan.batches,
        benchmark_mode=mode,
        epochs=resolved_epochs,
        training_rounds=training_rounds_value,
        training_validation_rounds=training_validation_value,
        max_training_candidates=max_training_candidates,
        validation_policy=validation_policy,
        reproducibility_status=source.isolation.status,
        timing_profile=timing_profile,
        selection_metric=selection_metric,
        comparability_policy=comparability_policy,
        sample_fingerprint=sample_fingerprint_fn is not None,
        search_strategy=search_strategy,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
        cache_policy=cache_policy,
        cache_key=cache_key,
        recommendation_policy=recommendation_policy,
        early_stopping=effective_early_stopping,
        knowledge_policy=effective_knowledge_policy,
        predictive_model=predictive_model if search_strategy == "predictive" else None,
    )

    cache = ConfigCache(cache_directory) if cache_policy != "off" else None
    cache_identity_value = _build_cache_identity(
        source=source,
        environment=environment,
        settings=settings,
        plan=plan,
        resolved_max_workers=resolved_max_workers,
        context=cache_identity_context,
    )
    cache_lookup = (
        cache.lookup(cache_key or cache_identity_value, cache_identity_value)
        if cache is not None
        else None
    )
    cache_hit = cache_lookup is not None and cache_lookup.hit

    warnings = _initial_warnings(
        plan=plan,
        max_batches=max_batches,
        max_workers=max_workers,
        resolved_max_workers=resolved_max_workers,
        cpu_count=cpu_count,
        max_ram_value=max_ram_value,
        environment_has_memory=environment.available_memory_bytes is not None,
        initial_config=initial_config,
        source=source,
        mode=mode,
        epochs=resolved_epochs,
    )
    if cache_hit and cache_policy == "hint":
        warnings.append(
            "A matching local cache hint supplied a prioritized candidate; search still "
            "explored the configured space and the candidate requires fresh independent "
            "validation."
        )
    if timing_profile == "detailed":
        warnings.append(
            "Detailed timing adds CUDA-event instrumentation around every transfer and "
            "training step; the extra event records can alter very short-step timings."
        )
    if selection_metric == "amortized":
        warnings.append(
            "Selection uses total-trial amortized throughput, including loader construction, "
            "worker startup, epoch transitions, and cleanup."
        )
        if not plan.full_epoch and plan.expected_batches > 0:
            coverage = plan.batches / plan.expected_batches
            if coverage < 0.5:
                warnings.append(
                    f"selection_metric='amortized' is running on a capped window of "
                    f"{plan.batches}/{plan.expected_batches} batches ({coverage * 100.0:.1f}% "
                    "of a full epoch); worker startup cost is over-weighted relative to a "
                    "full epoch. Use max_batches=None or mode='training' when evaluating "
                    "full-epoch GPU-overlapped workloads."
                )
    if comparability_policy == "strict" and sample_fingerprint_fn is None:
        warnings.append(
            "Strict comparability requires a sample_fingerprint_fn; without one, sample "
            "identity cannot be verified and a search candidate will not be confirmed."
        )
    if rounds is not None and repetitions != DEFAULT_ROUNDS:
        warnings.append(
            "Both rounds and repetitions were provided; rounds takes precedence for the "
            "number of measured search rounds."
        )

    max_ram_bytes = int(max_ram_value * 1_000_000_000) if max_ram_value is not None else None
    pin_options = _pin_options(resolved_device)
    full_worker_counts = _build_worker_counts(resolved_max_workers, cpu_count)
    worker_counts = list(full_worker_counts)
    pruned_candidates: list[SearchCandidate] = []
    if search_strategy in {"adaptive", "efficient"}:
        worker_counts = list(adaptive_worker_counts(worker_counts))
        if search_strategy == "efficient":
            for omitted_workers in full_worker_counts:
                if omitted_workers not in worker_counts:
                    for pin_memory in pin_options:
                        pruned_candidates.append(
                            make_pruned_candidate(
                                LoaderConfig(
                                    num_workers=omitted_workers,
                                    pin_memory=pin_memory,
                                    prefetch_factor=2 if omitted_workers > 0 else None,
                                    persistent_workers=False,
                                ),
                                phase="worker_scan",
                                pruning_reason="low_expected_utility",
                                detail="omitted from efficient screening worker grid",
                                selection_metric=selection_metric,
                            )
                        )
    stage_one = _stage_one_configs(worker_counts, pin_options, initial_config)
    cached_config = cache_lookup.entry.recommended_config if cache_hit and cache_lookup else None
    direct_revalidation = cache_policy == "revalidate" and cached_config is not None
    if direct_revalidation:
        stage_one = [initial_config, cached_config]
    elif cached_config is not None and cached_config not in stage_one:
        stage_one.insert(1, cached_config)
    elif cached_config is not None and cached_config in stage_one:
        stage_one = [initial_config, cached_config] + [
            config for config in stage_one if config not in {initial_config, cached_config}
        ]
    stage_total = 3 if mode == "training" else 2
    search_epochs = 1 if mode == "training" else resolved_epochs
    screening_rounds = (
        min(2, effective_rounds)
        if search_strategy in {"adaptive", "efficient", "predictive"}
        else effective_rounds
    )
    if search_strategy == "adaptive":
        warnings.append(
            "Adaptive search screens worker counts with fewer rounds and refines one "
            "worker finalist; the selected candidate still requires fresh independent "
            "validation."
        )
    elif search_strategy == "efficient":
        warnings.append(
            "Efficient search uses baseline diagnostics, conservative multi-worker "
            "pruning, and dynamic validation budget reservation; any non-baseline "
            "recommendation still requires fresh independent validation."
        )
    elif search_strategy == "predictive":
        warnings.append(
            "Predictive search uses baseline workload fingerprinting, optional local historical "
            "observations, online re-ranking, and uncertainty-gated fallback; predictions are "
            "never treated as measured results and any non-baseline recommendation still "
            "requires fresh independent validation."
        )

    knowledge_store = (
        KnowledgeStore(knowledge_directory) if effective_knowledge_policy != "off" else None
    )
    prediction_payload: dict[str, Any] | None = None
    early_stop_decision: EarlyStopDecision | None = None
    diag_elapsed_s = 0.0
    measurements: list[ConfigMeasurement] = []
    orders: list[RoundOrder] = []
    search_stages: list[tuple[str, StageResult]] = []
    budget_exhausted = False
    validation_reserved = True

    if (
        effective_early_stopping
        and mode == "training"
        and not direct_revalidation
        and training_step_factory is not None
    ):
        probe_start = time.perf_counter()
        probe_result = _run_stage(
            source=source,
            configs=(initial_config,),
            phase="baseline_diagnostic",
            progress=progress,
            device=resolved_device,
            plan=plan,
            warmup_rounds=warmup_runs,
            rounds=min(2, training_rounds_value),
            max_ram_bytes=max_ram_bytes,
            seed=seed,
            deadline=deadline,
            stage_number=1,
            stage_total=stage_total,
            epochs=resolved_epochs,
            training_step_factory=training_step_factory,
            timing_profile=timing_profile,
            comparability_policy=comparability_policy,
            fingerprint_fn=sample_fingerprint_fn,
            budget=budget,
            budget_category="search",
        )
        measurements.extend(probe_result.measurements)
        orders.extend(probe_result.orders)
        search_stages.append(("baseline_diagnostic", probe_result))
        budget_exhausted = budget_exhausted or probe_result.budget_exhausted
        probe_baseline = next(
            (
                item
                for item in probe_result.measurements
                if item.succeeded and item.config == initial_config
            ),
            None,
        )
        if probe_baseline is None:
            detail = "\n".join(_failure_lines(probe_result.measurements))
            raise BenchmarkError(
                "The initial configuration did not complete a successful training "
                "measurement, so APDO cannot establish a safe fallback.\n" + detail
            )
        diag_t0 = time.perf_counter()
        probe_diag = diagnose_workload(
            probe_baseline,
            mode=mode,
            all_measurements=measurements,
            max_ram_bytes=max_ram_bytes,
            diagnostic_overhead_s=0.0,
        )
        diag_elapsed_s += time.perf_counter() - diag_t0
        est_trial = budget.estimate_trial_cost(initial_config) or (
            probe_baseline.summary.median_total_elapsed_s
            if probe_baseline.summary is not None and probe_baseline.summary.median_total_elapsed_s
            else 0.0
        )
        est_val = budget.estimate_pair_validation_cost(
            initial_config,
            initial_config,
            validation_rounds=validation_rounds_used,
            warmup_runs=warmup_runs,
        )
        est_remaining = est_val + est_trial * max(1, len(stage_one) - 1) * (
            screening_rounds + warmup_runs
        )
        baseline_epoch_s = (
            probe_baseline.summary.median_total_elapsed_s / max(1, resolved_epochs)
            if probe_baseline.summary is not None and probe_baseline.summary.median_total_elapsed_s
            else None
        )
        decision = evaluate_early_stop(
            diagnostic=probe_diag,
            incurred_cost_s=time.perf_counter() - start_time,
            estimated_remaining_cost_s=est_remaining,
            min_improvement=min_improvement,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            baseline_epoch_s=baseline_epoch_s,
            remaining_budget_s=budget.remaining_s,
            required_validation_s=est_val if validation else None,
            baseline_num_workers=initial_config.num_workers,
        )
        if decision.should_stop:
            early_stop_decision = decision
            prune_tag = (
                "insufficient_budget"
                if decision.reason == "insufficient_validation_budget"
                else "low_expected_utility"
            )
            for cfg in stage_one:
                if cfg != initial_config:
                    pruned_candidates.append(
                        make_pruned_candidate(
                            cfg,
                            phase="worker_scan",
                            pruning_reason=prune_tag,
                            detail=decision.explanation,
                            selection_metric=selection_metric,
                        )
                    )
            warnings.append(f"Early stop ({decision.reason}): {decision.explanation}")
        del probe_start

    stage_one_successes: list[ConfigMeasurement] = []
    stage_two: list[LoaderConfig] = []

    if early_stop_decision is not None and early_stop_decision.should_stop:
        baseline = next(
            item for item in measurements if item.succeeded and item.config == initial_config
        )
        stage_one_successes = [baseline]
        selection = _select_configuration([baseline], selection_metric)
    elif search_strategy == "predictive" and not direct_revalidation:
        (
            baseline,
            selection,
            stage_one_successes,
            prediction_payload,
            validation_reserved,
            pred_budget_exhausted,
        ) = _run_predictive_search(
            source=source,
            initial_config=initial_config,
            environment=environment,
            settings=settings,
            plan=plan,
            resolved_device=resolved_device,
            resolved_max_workers=resolved_max_workers,
            cpu_count=cpu_count,
            max_ram_value=max_ram_value,
            max_ram_bytes=max_ram_bytes,
            mode=mode,
            resolved_epochs=resolved_epochs,
            search_epochs=search_epochs,
            screening_rounds=screening_rounds,
            training_rounds_value=training_rounds_value,
            max_training_candidates=max_training_candidates,
            warmup_runs=warmup_runs,
            validation=validation,
            validation_rounds_used=validation_rounds_used,
            selection_metric=selection_metric,
            timing_profile=timing_profile,
            comparability_policy=comparability_policy,
            sample_fingerprint_fn=sample_fingerprint_fn,
            training_step_factory=training_step_factory,
            seed=seed,
            deadline=deadline,
            budget=budget,
            stage_total=stage_total,
            progress=progress,
            knowledge_store=(
                knowledge_store if effective_knowledge_policy in {"read", "read_write"} else None
            ),
            predictive_model=predictive_model,
            cached_config=cached_config,
            measurements=measurements,
            orders=orders,
            search_stages=search_stages,
            pruned_candidates=pruned_candidates,
            warnings=warnings,
        )
        budget_exhausted = budget_exhausted or pred_budget_exhausted
    else:
        efficient_remaining_stage_one: list[LoaderConfig] = []
        if search_strategy == "efficient" and not direct_revalidation:
            probe_configs = [initial_config]
            if initial_config.num_workers > 0:
                zero_cfg = LoaderConfig(num_workers=0, pin_memory=initial_config.pin_memory)
                if zero_cfg in stage_one and zero_cfg not in probe_configs:
                    probe_configs.append(zero_cfg)
            efficient_remaining_stage_one = [cfg for cfg in stage_one if cfg not in probe_configs]
            stage_one_result = _run_stage(
                source=source,
                configs=probe_configs,
                phase="worker_scan",
                progress=progress,
                device=resolved_device,
                plan=plan,
                warmup_rounds=warmup_runs,
                rounds=screening_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                stage_number=1,
                stage_total=stage_total,
                epochs=search_epochs,
                timing_profile=timing_profile,
                comparability_policy=comparability_policy,
                fingerprint_fn=sample_fingerprint_fn,
                budget=budget,
                budget_category="search",
            )
            measurements.extend(stage_one_result.measurements)
            orders.extend(stage_one_result.orders)
            search_stages.append(("screening", stage_one_result))
            budget_exhausted = budget_exhausted or stage_one_result.budget_exhausted

            stage_one_items = list(stage_one_result.measurements)
            probe_successes = [item for item in stage_one_items if item.succeeded]
            if not probe_successes:
                detail = "\n".join(_failure_lines(stage_one_result.measurements))
                raise BenchmarkError(
                    "No DataLoader configuration completed successfully.\n" + detail
                )
            baseline = next(
                (item for item in probe_successes if item.config == initial_config),
                None,
            )
            if baseline is None:
                failed_baseline = next(
                    (
                        item
                        for item in stage_one_result.measurements
                        if item.config == initial_config
                    ),
                    None,
                )
                detail = ""
                if failed_baseline is not None:
                    detail = f"\n  {failed_baseline.error_type}: {failed_baseline.error_message}"
                raise BenchmarkError(
                    "The initial DataLoader configuration failed, so APDO cannot establish a "
                    "safe fallback baseline." + detail
                )

            tentative_cand = (
                max(
                    probe_successes,
                    key=lambda item: _metric_value(_summary(item), selection_metric),
                ).config
                if len(probe_successes) > 1
                else initial_config
            )
            validation_budget_s = budget.estimate_pair_validation_cost(
                initial_config,
                tentative_cand,
                validation_rounds=validation_rounds_used,
                warmup_runs=warmup_runs,
            )
            if validation and budget.budget_s is not None:
                validation_reserved = budget.reserve_validation(validation_budget_s)
                if not validation_reserved:
                    warnings.append(
                        "The time budget is too small to reserve a complete independent "
                        "validation; validation will be skipped and the initial configuration "
                        "retained."
                    )

            prune_mw, prune_reason_text = should_prune_multiworker_family(
                probe_successes,
                selection_metric=selection_metric,
                expected_batches=plan.expected_batches,
                planned_epochs=planned_epochs,
                planned_sessions=planned_sessions,
            )
            remaining_to_run: list[LoaderConfig] = []
            for cfg in efficient_remaining_stage_one:
                if prune_mw and cfg.num_workers > 0:
                    pruned_candidates.append(
                        make_pruned_candidate(
                            cfg,
                            phase="worker_scan",
                            pruning_reason="dominated_with_margin",
                            detail=prune_reason_text,
                            selection_metric=selection_metric,
                            estimated_cost_s=budget.estimate_trial_cost(cfg),
                        )
                    )
                else:
                    remaining_to_run.append(cfg)

            if remaining_to_run:
                if validation and budget.budget_s is not None and not validation_reserved:
                    for cfg in remaining_to_run:
                        pruned_candidates.append(
                            make_pruned_candidate(
                                cfg,
                                phase="worker_scan",
                                pruning_reason="insufficient_budget",
                                detail="remaining budget cannot cover independent validation",
                                selection_metric=selection_metric,
                                estimated_cost_s=budget.estimate_trial_cost(cfg),
                            )
                        )
                elif budget.budget_s is not None and not budget.can_start(
                    "search",
                    budget.estimate_trial_cost(remaining_to_run[0]) or 0.0,
                ):
                    for cfg in remaining_to_run:
                        pruned_candidates.append(
                            make_pruned_candidate(
                                cfg,
                                phase="worker_scan",
                                pruning_reason="insufficient_budget",
                                detail=(
                                    "remaining unreserved search budget preserved for validation"
                                ),
                                selection_metric=selection_metric,
                                estimated_cost_s=budget.estimate_trial_cost(cfg),
                            )
                        )
                else:
                    extra_stage_one = _run_stage(
                        source=source,
                        configs=remaining_to_run,
                        phase="worker_scan",
                        progress=progress,
                        device=resolved_device,
                        plan=plan,
                        warmup_rounds=warmup_runs,
                        rounds=screening_rounds,
                        max_ram_bytes=max_ram_bytes,
                        seed=seed,
                        deadline=deadline,
                        stage_number=1,
                        stage_total=stage_total,
                        epochs=search_epochs,
                        timing_profile=timing_profile,
                        comparability_policy=comparability_policy,
                        fingerprint_fn=sample_fingerprint_fn,
                        budget=budget,
                        budget_category="search",
                    )
                    measurements.extend(extra_stage_one.measurements)
                    stage_one_items.extend(extra_stage_one.measurements)
                    orders.extend(extra_stage_one.orders)
                    search_stages.append(("screening_extended", extra_stage_one))
                    budget_exhausted = budget_exhausted or extra_stage_one.budget_exhausted

            stage_one_successes = [item for item in stage_one_items if item.succeeded]
        else:
            stage_one_result = _run_stage(
                source=source,
                configs=stage_one,
                phase="worker_scan",
                progress=progress,
                device=resolved_device,
                plan=plan,
                warmup_rounds=warmup_runs,
                rounds=screening_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                stage_number=1,
                stage_total=stage_total,
                epochs=search_epochs,
                timing_profile=timing_profile,
                comparability_policy=comparability_policy,
                fingerprint_fn=sample_fingerprint_fn,
                budget=budget,
                budget_category="search",
            )
            measurements.extend(stage_one_result.measurements)
            orders.extend(stage_one_result.orders)
            if direct_revalidation:
                stage_one_name = "cache_revalidation"
            elif search_strategy == "adaptive":
                stage_one_name = "screening"
            else:
                stage_one_name = "worker_scan"
            search_stages.append((stage_one_name, stage_one_result))
            budget_exhausted = budget_exhausted or stage_one_result.budget_exhausted
            stage_one_successes = [item for item in stage_one_result.measurements if item.succeeded]
            if not stage_one_successes:
                detail = "\n".join(_failure_lines(measurements))
                raise BenchmarkError(
                    "No DataLoader configuration completed successfully.\n" + detail
                )
            baseline = next(
                (item for item in stage_one_successes if item.config == initial_config),
                None,
            )
            if baseline is None:
                failed_baseline = next(
                    (item for item in measurements if item.config == initial_config),
                    None,
                )
                detail = ""
                if failed_baseline is not None:
                    detail = f"\n  {failed_baseline.error_type}: {failed_baseline.error_message}"
                raise BenchmarkError(
                    "The initial DataLoader configuration failed, so APDO cannot establish a "
                    "safe fallback baseline." + detail
                )

        tentative_selection = _select_configuration(stage_one_successes, selection_metric)
        validation_budget_s = budget.estimate_pair_validation_cost(
            initial_config,
            tentative_selection.selected.config,
            validation_rounds=validation_rounds_used,
            warmup_runs=warmup_runs,
        )
        if validation and budget.budget_s is not None:
            validation_reserved = budget.reserve_validation(validation_budget_s)
            if not validation_reserved:
                warnings.append(
                    "The time budget is too small to reserve a complete independent validation; "
                    "validation will be skipped and the initial configuration retained."
                )

        finalist_workers = _finalist_workers(
            stage_one_successes,
            selection_metric,
            limit=1 if search_strategy in {"adaptive", "efficient"} else FINALIST_WORKERS,
        )
        seen = {item.config for item in measurements}
        for workers in finalist_workers:
            for pin_memory in pin_options:
                for prefetch_factor in PREFETCH_CANDIDATES:
                    for persistent_workers in PERSISTENT_CANDIDATES:
                        config = LoaderConfig(
                            num_workers=workers,
                            pin_memory=pin_memory,
                            prefetch_factor=prefetch_factor,
                            persistent_workers=persistent_workers,
                        )
                        if config not in seen:
                            seen.add(config)
                            stage_two.append(config)

        prune_stage_two = False
        prune_stage_two_detail = ""
        if search_strategy == "efficient" and stage_two:
            prune_stage_two, prune_stage_two_detail = should_prune_multiworker_family(
                stage_one_successes,
                selection_metric=selection_metric,
                expected_batches=plan.expected_batches,
                planned_epochs=planned_epochs,
                planned_sessions=planned_sessions,
            )

        if direct_revalidation:
            _emit(progress, "Stage 2: skipped for direct cache revalidation")
            warnings.append(
                "A matching cache entry was revalidated directly against the initial "
                "configuration; no fallback search was run, and the candidate still requires "
                "fresh independent validation."
            )
        elif prune_stage_two:
            _emit(progress, f"Stage 2: pruned ({prune_stage_two_detail})")
            for cfg in stage_two:
                pruned_candidates.append(
                    make_pruned_candidate(
                        cfg,
                        phase="flag_sweep",
                        pruning_reason="dominated_with_margin",
                        detail=prune_stage_two_detail,
                        selection_metric=selection_metric,
                        estimated_cost_s=budget.estimate_trial_cost(cfg),
                    )
                )
        elif _budget_expired(budget, deadline):
            budget_exhausted = True
            _emit(progress, "Stage 2: skipped because the time budget was exhausted")
            warnings.append(
                "The time budget was exhausted before the flag sweep; only stage-one "
                "configurations were considered."
            )
            if search_strategy == "efficient":
                for cfg in stage_two:
                    pruned_candidates.append(
                        make_pruned_candidate(
                            cfg,
                            phase="flag_sweep",
                            pruning_reason="insufficient_budget",
                            detail="time budget exhausted before flag sweep",
                            selection_metric=selection_metric,
                            estimated_cost_s=budget.estimate_trial_cost(cfg),
                        )
                    )
        elif (
            search_strategy == "efficient"
            and stage_two
            and budget.budget_s is not None
            and not budget.can_start("search", budget.estimate_trial_cost(stage_two[0]) or 0.0)
        ):
            _emit(progress, "Stage 2: skipped to preserve reserved validation budget")
            for cfg in stage_two:
                pruned_candidates.append(
                    make_pruned_candidate(
                        cfg,
                        phase="flag_sweep",
                        pruning_reason="insufficient_budget",
                        detail="remaining budget reserved for independent validation",
                        selection_metric=selection_metric,
                        estimated_cost_s=budget.estimate_trial_cost(cfg),
                    )
                )
        elif stage_two:
            stage_two_epochs = search_epochs
            if (
                search_strategy == "efficient"
                and mode == "loader"
                and search_epochs == 1
                and (planned_epochs is None or planned_epochs >= 2)
                and any(cfg.persistent_workers for cfg in stage_two)
            ):
                stage_two_epochs = 2
            stage_two_result = _run_stage(
                source=source,
                configs=stage_two,
                phase="flag_sweep",
                progress=progress,
                device=resolved_device,
                plan=plan,
                warmup_rounds=warmup_runs,
                rounds=effective_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                stage_number=2,
                stage_total=stage_total,
                epochs=stage_two_epochs,
                timing_profile=timing_profile,
                comparability_policy=comparability_policy,
                fingerprint_fn=sample_fingerprint_fn,
                budget=budget,
                budget_category="search",
            )
            measurements.extend(stage_two_result.measurements)
            orders.extend(stage_two_result.orders)
            search_stages.append(("flag_sweep", stage_two_result))
            budget_exhausted = budget_exhausted or stage_two_result.budget_exhausted
            if stage_two_result.budget_exhausted:
                warnings.append(
                    "The time budget stopped the flag sweep before all rounds completed."
                )
        else:
            _emit(progress, "Stage 2: no additional multi-worker configurations to test")

        _emit(progress, "Selecting a loader search recommendation")
        loader_measurements = [item for item in measurements if not item.training]
        loader_selection = _select_configuration(loader_measurements, selection_metric)
        selection = loader_selection
        warnings.extend(
            _excluded_metric_warnings(
                loader_selection.excluded,
                selection_metric,
                "loader search",
            )
        )
        if mode == "training":
            baseline = _measurement_for_config(loader_measurements, initial_config)
            training_candidates = _training_candidates(
                baseline=baseline,
                selection=loader_selection,
                measurements=loader_measurements,
                limit=max_training_candidates,
                selection_metric=selection_metric,
            )
            training_result = _run_stage(
                source=source,
                configs=training_candidates,
                phase="training_finalists",
                progress=progress,
                device=resolved_device,
                plan=plan,
                warmup_rounds=warmup_runs,
                rounds=training_rounds_value,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                stage_number=3,
                stage_total=stage_total,
                epochs=resolved_epochs,
                training_step_factory=training_step_factory,
                timing_profile=timing_profile,
                comparability_policy=comparability_policy,
                fingerprint_fn=sample_fingerprint_fn,
                budget=budget,
                budget_category="training_finalist",
            )
            measurements.extend(training_result.measurements)
            orders.extend(training_result.orders)
            search_stages.append(("training_finalists", training_result))
            budget_exhausted = budget_exhausted or training_result.budget_exhausted
            training_successes = [item for item in training_result.measurements if item.succeeded]
            baseline = next(
                (item for item in training_successes if item.config == initial_config),
                None,
            )
            if baseline is None:
                detail = "\n".join(_failure_lines(training_result.measurements))
                raise BenchmarkError(
                    "The initial configuration did not complete a successful training "
                    "measurement, so APDO cannot establish a safe fallback.\n" + detail
                )
            selection = _select_configuration(training_successes, selection_metric)
            warnings.extend(
                _excluded_metric_warnings(
                    selection.excluded,
                    selection_metric,
                    "training finalist selection",
                )
            )
            if training_result.budget_exhausted:
                warnings.append(
                    "The time budget stopped training finalists before all planned rounds "
                    "completed."
                )
            warnings.append(
                "Training throughput includes the user-supplied forward, backward, and "
                "optimizer step on the resolved device."
            )

    baseline_summary = _summary(baseline)
    selected_summary = _summary(selection.selected)
    baseline_value = _metric_value(baseline_summary, selection_metric)
    selected_value = _metric_value(selected_summary, selection_metric)
    search_improvement = (
        selected_value / baseline_value - 1.0 if baseline_value > 0 else 0.0
    ) * 100.0
    warnings.extend(_tradeoff_warnings(baseline, selection.selected, selection_metric))

    failures = [item for item in measurements if not item.succeeded]
    if failures:
        warnings.append(
            f"{len(failures)} of {len(measurements)} configurations failed; "
            "see the report for details."
        )
        multiworker_note = multiworker_failure_warning(measurements)
        if multiworker_note is not None:
            warnings.append(multiworker_note)
    if len(stage_one_successes) == 1 and not stage_two:
        warnings.append(
            "Only one configuration completed successfully; no comparative search "
            "recommendation could be made."
        )
    if (
        resolved_device.type == "cuda"
        and measurements
        and not any(item.gpu_transfer_active for item in measurements if item.succeeded)
    ):
        warnings.append(
            "Batches contained no tensor values, so host-to-device transfer was not "
            "exercised; pin_memory results may not be representative."
        )

    validation_result, validation_orders, validation_budget = _run_validation(
        template=source.template,
        source=source,
        baseline_config=initial_config,
        candidate_config=selection.selected.config,
        enabled=validation,
        validation_rounds=validation_rounds_used,
        warmup_rounds=warmup_runs,
        min_improvement=min_improvement,
        device=resolved_device,
        plan=plan,
        max_ram_bytes=max_ram_bytes,
        seed=seed,
        deadline=deadline,
        progress=progress,
        epochs=resolved_epochs,
        training_step_factory=training_step_factory,
        validation_policy=validation_policy,
        timing_profile=timing_profile,
        selection_metric=selection_metric,
        comparability_policy=comparability_policy,
        fingerprint_fn=sample_fingerprint_fn,
        planned_pairs=validation_rounds_used,
        budget=budget,
        validation_reserved=validation_reserved,
    )
    orders.extend(validation_orders)
    budget_exhausted = budget_exhausted or validation_budget
    warnings.extend(validation_result.failures)
    if validation_result.comparability is not None:
        comparison = validation_result.comparability
        if comparison.has_observed_problem or (
            comparability_policy == "strict" and not comparison.sufficient_for_strict
        ):
            warnings.append(
                "Comparability diagnostics did not establish sufficient data identity; "
                f"{comparison.summary}"
            )
    if budget_exhausted:
        if budget is not None and budget.exhausted:
            warnings.append(
                "The configured time budget was exhausted; some planned measurements were "
                "skipped and the report marks the validation outcome accordingly."
            )
        else:
            warnings.append(
                "The configured time budget blocked trials that did not fit in the remaining "
                "time; completed measurements were retained and the report records the block."
            )

    if validation_result.status != "confirmed" and selection.selected.config != initial_config:
        warnings.append(
            "Independent validation did not confirm the search candidate; the initial "
            "configuration is retained as the recommendation."
        )
    if validation_result.status == "regression":
        warnings.append("Validation observed a candidate regression.")
    if validation_result.invalid_pairs:
        warnings.append(
            f"{validation_result.invalid_pairs} paired validation observations were rejected "
            "as invalid; see the report for rejection reasons."
        )
    if (
        validation_result.status == "not_possible"
        and validation_result.valid_pairs < validation_result.minimum_required_pairs
    ):
        warnings.append(
            f"Independent validation produced {validation_result.valid_pairs} valid paired "
            f"observations; at least {validation_result.minimum_required_pairs} are required "
            "for confirmation."
        )

    duration_s = time.perf_counter() - start_time
    diag_t0 = time.perf_counter()
    workload_diag = diagnose_workload(
        baseline,
        mode=mode,
        all_measurements=measurements,
        max_ram_bytes=max_ram_bytes,
        diagnostic_overhead_s=diag_elapsed_s,
    )
    diag_elapsed_s += time.perf_counter() - diag_t0
    workload_diag = replace(workload_diag, diagnostic_overhead_s=diag_elapsed_s)

    training = mode == "training"
    candidate_measurement = next(
        (
            item
            for item in measurements
            if item.succeeded
            and item.config == selection.selected.config
            and item.training == training
            and item.summary is not None
        ),
        baseline,
    )
    candidate_summary = _summary(candidate_measurement)
    paired_observations = tuple(
        (observation.baseline, observation.candidate)
        for observation in validation_result.observations
        if observation.validity(validation_result.selection_metric)[0]
    )

    baseline_lifecycle = project_measurement_lifecycle(
        baseline,
        expected_batches=plan.expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    candidate_lifecycle = project_measurement_lifecycle(
        candidate_measurement,
        expected_batches=plan.expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    representativeness = assess_representativeness(
        baseline,
        candidate_measurement,
        expected_batches=plan.expected_batches,
        full_epoch=plan.full_epoch,
        planned_epochs=planned_epochs,
        baseline_projection=baseline_lifecycle,
        candidate_projection=candidate_lifecycle,
    )
    if representativeness["ranking_inversion"]:
        warnings.append(
            "Sustained and amortized metrics rank the baseline and candidate in opposite "
            "directions; inspect full-epoch lifecycle behavior before adopting based on "
            "economic projections."
        )
    if "non_stationary_latency_drift" in representativeness["issues"]:
        warnings.append(
            "Observed batch latency drifted substantially within measured passes "
            f"(second/first half ratio {representativeness['latency_drift_ratio']:.2f}x); "
            "single-window extrapolations may be unreliable."
        )
    if representativeness["worker_reuse_unmeasured"]:
        warnings.append(
            "persistent_workers=True did not have verified multi-epoch worker persistence; "
            "multi-epoch reuse benefits are unverified."
        )

    candidate_profitability: ProfitabilityEstimate | None = None
    if validation_result.confirmed and selection.selected.config != initial_config:
        candidate_profitability = estimate_profitability(
            baseline_summary=baseline_summary if baseline is not None else None,
            optimized_summary=candidate_summary,
            optimization_cost_s=duration_s,
            epochs=resolved_epochs,
            validation_status=validation_result.status,
            confirmed=True,
            candidate_is_baseline=False,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            scope="end_to_end_training" if training else "loader",
            paired_observations=paired_observations,
            expected_batches=plan.expected_batches,
            allow_projected_epoch=False,
        )

    economically_preferred: LoaderConfig | None = None
    if candidate_profitability is not None:
        if (
            candidate_profitability.status == "profitable"
            and representativeness["representative_for_economics"]
        ):
            economically_preferred = selection.selected.config
        elif candidate_profitability.status in {"not_profitable", "uncertain"}:
            economically_preferred = initial_config

    if early_stop_decision is not None and early_stop_decision.should_stop:
        final_config = initial_config
        adoption_decision = "retained_early_stopped"
    elif recommendation_policy == "profitable":
        if not validation_result.confirmed:
            final_config = initial_config
            adoption_decision = (
                "retained_baseline_selected"
                if selection.selected.config == initial_config
                else "retained_not_confirmed"
            )
        elif (
            candidate_profitability is not None
            and candidate_profitability.status == "profitable"
            and representativeness["representative_for_economics"]
        ):
            final_config = selection.selected.config
            adoption_decision = "adopted"
        else:
            final_config = initial_config
            if (
                candidate_profitability is not None
                and candidate_profitability.status == "profitable"
                and not representativeness["representative_for_economics"]
            ):
                adoption_decision = "retained_insufficient_economic_data"
                issue_list = ", ".join(representativeness["issues"]) or "unrepresentative_window"
                warnings.append(
                    "Validation confirmed a performance gain, but "
                    "recommendation_policy='profitable' retained the initial configuration "
                    f"because benchmark representativeness was insufficient ({issue_list})."
                )
            elif candidate_profitability is None or candidate_profitability.status in {
                "not_evaluated",
                "insufficient_data",
            }:
                adoption_decision = "retained_insufficient_economic_data"
                warnings.append(
                    "Validation confirmed a performance gain, but "
                    "recommendation_policy='profitable' retained the initial configuration "
                    "because economic profitability could not be established "
                    "(provide planned_epochs and full-epoch measurements)."
                )
            elif candidate_profitability.status == "uncertain":
                adoption_decision = "retained_economic_uncertain"
                warnings.append(
                    "Validation confirmed a performance gain, but "
                    "recommendation_policy='profitable' retained the initial configuration "
                    "because the conservative net-savings bound was not positive."
                )
            else:
                adoption_decision = "retained_unprofitable"
                warnings.append(
                    "Validation confirmed a performance gain, but "
                    "recommendation_policy='profitable' retained the initial configuration "
                    "because projected net savings over the declared horizon were not positive."
                )
    else:
        final_config = final_configuration(initial_config, validation_result)
        if final_config != initial_config:
            adoption_decision = "adopted"
        elif selection.selected.config == initial_config:
            adoption_decision = "retained_baseline_selected"
        else:
            adoption_decision = "retained_not_confirmed"

    final_improvement = (
        validation_result.improvement_percent
        if validation_result.confirmed and final_config != initial_config
        else 0.0
    )
    if adoption_decision in {
        "retained_unprofitable",
        "retained_economic_uncertain",
        "retained_insufficient_economic_data",
    }:
        selection_reason = (
            f"{validation_result.reason} However, recommendation_policy='profitable' retained "
            f"the initial configuration ({adoption_decision.replace('_', ' ')})."
        )
    elif adoption_decision == "retained_early_stopped" and early_stop_decision is not None:
        selection_reason = (
            f"Optimization stopped early ({early_stop_decision.reason}): "
            f"{early_stop_decision.explanation}"
        )
    else:
        selection_reason = _final_reason(initial_config, selection, validation_result)

    _emit(
        progress,
        f"Validation status: {validation_result.status}; adoption: {adoption_decision}; "
        f"recommended {final_config.describe()}",
    )
    _emit(progress, f"Optimization completed in {duration_s:.2f} s")

    final_measurement = next(
        (
            item
            for item in measurements
            if item.succeeded
            and item.config == final_config
            and item.training == training
            and item.summary is not None
        ),
        None,
    )
    if final_measurement is None:
        final_measurement = baseline
    final_summary = _summary(final_measurement)
    if final_config == selection.selected.config and candidate_profitability is not None:
        profitability = candidate_profitability
    else:
        profitability = estimate_profitability(
            baseline_summary=baseline_summary if baseline is not None else None,
            optimized_summary=final_summary,
            optimization_cost_s=duration_s,
            epochs=resolved_epochs,
            validation_status=validation_result.status,
            confirmed=validation_result.confirmed,
            candidate_is_baseline=final_config == initial_config,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            scope="end_to_end_training" if training else "loader",
            paired_observations=paired_observations,
            expected_batches=plan.expected_batches,
            allow_projected_epoch=False,
        )

    if baseline_lifecycle is not None and candidate_lifecycle is not None:
        lifecycle_projection_payload: dict[str, Any] | None = compare_lifecycle_projections(
            baseline_lifecycle,
            candidate_lifecycle,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
        )
        lifecycle_projection_payload["representativeness"] = representativeness
    else:
        lifecycle_projection_payload = {"representativeness": representativeness}

    stage_planned_rounds = []
    for name, _ in search_stages:
        if name in {
            "screening",
            "screening_extended",
            "predictive_baseline",
            "predictive_probe",
            "predictive_refinement",
            "predictive_fallback",
        }:
            stage_planned_rounds.append(
                training_rounds_value if mode == "training" else screening_rounds
            )
        elif name == "baseline_diagnostic":
            stage_planned_rounds.append(min(2, training_rounds_value))
        elif name == "training_finalists":
            stage_planned_rounds.append(training_rounds_value)
        else:
            stage_planned_rounds.append(effective_rounds)
    search_trace = build_search_trace(
        strategy=search_strategy,
        stages=search_stages,
        planned_rounds=effective_rounds,
        selected_config=selection.selected.config,
        fastest_config=selection.fastest.config,
        cache_hit=cache_hit,
        cache_config=cached_config,
        selection_metric=selection_metric,
        stage_planned_rounds=tuple(stage_planned_rounds),
        pruned_candidates=tuple(pruned_candidates),
        early_stop=early_stop_decision.to_dict() if early_stop_decision is not None else None,
        expected_batches=plan.expected_batches,
    )
    cache_lookup_key = cache_key or cache_identity_value
    cache_payload = {
        "policy": cache_policy,
        "key": cache_key,
        "derived_key": cache_key is None,
        "hit": cache_hit,
        "direct_revalidation": direct_revalidation,
        "reason": cache_lookup.reason if cache_lookup is not None else "cache disabled",
        "identity": cache_identity_value,
        "identity_context": cache_identity_context,
    }
    result = OptimizationResult(
        best_config=final_config,
        fastest_config=selection.fastest.config,
        search_selected_config=selection.selected.config,
        measurements=tuple(measurements),
        environment=environment,
        settings=settings,
        warnings=tuple(dict.fromkeys(warnings)),
        selection_reason=selection_reason,
        baseline_throughput=baseline_summary.median_throughput,
        baseline_amortized_throughput=baseline_summary.median_amortized_throughput,
        improvement_percent=final_improvement,
        started_at=started_at,
        duration_s=duration_s,
        validation=validation_result,
        round_orders=tuple(orders),
        loader_template=source.template if source.factory is None else None,
        loader_source=source,
        search_improvement_percent=search_improvement,
        search_selection_reason=selection.reason,
        budget_exhausted=budget_exhausted,
        budget=budget.to_dict(),
        search_trace=search_trace,
        profitability=profitability,
        cache=cache_payload,
        recommendation_policy=recommendation_policy,
        adoption_decision=adoption_decision,
        economically_preferred_config=economically_preferred,
        candidate_profitability=candidate_profitability,
        workload_diagnostic=workload_diag.to_dict(),
        lifecycle_projection=lifecycle_projection_payload,
        early_stop=early_stop_decision.to_dict() if early_stop_decision is not None else None,
        prediction=prediction_payload,
    )
    if (
        knowledge_store is not None
        and effective_knowledge_policy in {"write", "read_write"}
        and not direct_revalidation
    ):
        try:
            written = knowledge_store.ingest_optimization_result(result)
            if prediction_payload is not None:
                prediction_payload["knowledge_records_written"] = written
                result = replace(result, prediction=dict(prediction_payload))
        except OSError as exc:
            if prediction_payload is not None:
                prediction_payload["knowledge_write_error"] = f"{type(exc).__name__}: {exc}"
                result = replace(result, prediction=dict(prediction_payload))
    if cache is not None and validation_result.confirmed:
        entry = build_cache_entry(
            key=cache_lookup_key,
            identity=cache_identity_value,
            config=selection.selected.config,
            recommended_config=final_config,
            validation_status=validation_result.status,
            improvement_percent=validation_result.improvement_percent,
            search_improvement_percent=search_improvement,
            selection_metric=selection_metric,
            benchmark_mode=mode,
            environment=environment.to_dict(),
            source={
                "input_kind": source.input_kind,
                "dataset_size": source.dataset_size,
                "batch_size": source.batch_size,
                "expected_batches": source.expected_batches,
                "reproducibility_status": source.isolation.status,
            },
            evidence={
                "valid_pairs": validation_result.valid_pairs,
                "planned_pairs": validation_result.planned_pairs,
                "statistical_p_value": validation_result.statistical_p_value,
                "ci_low_percent": validation_result.ci_low_percent,
                "ci_high_percent": validation_result.ci_high_percent,
                "search_strategy": search_strategy,
            },
        )
        try:
            cache.store(entry)
            cache_payload["stored"] = True
        except OSError as exc:
            cache_payload["stored"] = False
            cache_payload["store_error"] = f"{type(exc).__name__}: {exc}"
            result = replace(result, cache=dict(cache_payload))
    return result


def resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, str) and device.strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ConfigurationError(f"invalid device {device!r}: {exc}") from exc
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError("CUDA was requested but torch.cuda.is_available() is False")
        if resolved.index is not None and (
            resolved.index < 0 or resolved.index >= torch.cuda.device_count()
        ):
            raise ConfigurationError(
                f"CUDA device index {resolved.index} is unavailable; "
                f"torch.cuda.device_count() is {torch.cuda.device_count()}"
            )
    elif resolved.type != "cpu":
        raise ConfigurationError(
            f"device type {resolved.type!r} is not supported in this version; "
            "use 'auto', 'cpu', or 'cuda'"
        )
    return resolved


def _prepare_source(
    dataset: Dataset | DataLoader | None,
    dataloader: DataLoader | None,
    dataloader_factory: LoaderFactory | None,
    batch_size: int | None,
    sample_count_fn: Callable[[Any], int] | None,
) -> tuple[LoaderSource, LoaderConfig, int | None]:
    provided = sum(value is not None for value in (dataset, dataloader, dataloader_factory))
    if provided == 0:
        raise ConfigurationError("pass a dataset or a dataloader, or provide a dataloader_factory")
    if provided > 1:
        raise ConfigurationError(
            "pass either dataset or dataloader, not both; dataloader_factory is also "
            "mutually exclusive with dataset and dataloader"
        )
    if dataloader_factory is not None:
        if batch_size is not None:
            raise ConfigurationError(
                "batch_size cannot override a dataloader_factory; the factory owns the "
                "batch size and loader construction"
            )
        source = LoaderSource.from_factory(
            dataloader_factory,
            sample_count_fn=sample_count_fn,
        )
        return source, LoaderConfig(), source.batch_size
    if isinstance(dataset, DataLoader):
        if dataloader is not None:
            raise ConfigurationError("pass either dataset or dataloader, not both")
        dataloader = dataset
        dataset = None
    if dataset is not None and dataloader is not None:
        raise ConfigurationError("pass either dataset or dataloader, not both")

    if dataloader is not None:
        if not isinstance(dataloader, DataLoader):
            raise ConfigurationError("dataloader must be a torch.utils.data.DataLoader")
        if batch_size is not None:
            batch_size = _positive_int(batch_size, "batch_size")
            if dataloader.batch_size is None or dataloader.batch_size != batch_size:
                raise ConfigurationError(
                    "batch_size cannot override an existing DataLoader; pass the dataset "
                    "API or create a DataLoader with the intended batch size"
                )
        template = LoaderTemplate.from_dataloader(
            dataloader,
            sample_count_fn=sample_count_fn,
        )
        initial_config = initial_loader_config(dataloader)
        source = LoaderSource.from_template(template, "dataloader")
        return source, initial_config, dataloader.batch_size

    resolved_batch_size = 32 if batch_size is None else _positive_int(batch_size, "batch_size")
    template = LoaderTemplate.from_dataset(
        dataset,
        resolved_batch_size,
        sample_count_fn=sample_count_fn,
    )
    source = LoaderSource.from_template(template, "dataset")
    return source, LoaderConfig(), resolved_batch_size


def _plan_for_source(source: LoaderSource, max_batches: int | None) -> BatchPlan:
    total_batches = source.expected_batches
    if total_batches < 2:
        raise DatasetError(
            f"the loader produces only {total_batches} batch; at least two batches are required"
        )
    if max_batches is not None and max_batches < 2:
        raise ConfigurationError("max_batches must be at least 2 or None")
    batches = total_batches if max_batches is None else min(total_batches, max_batches)
    return BatchPlan(
        batches=batches,
        steady_samples=0,
        expected_batches=total_batches,
        full_epoch=batches == total_batches,
    )


def _training_candidates(
    *,
    baseline: ConfigMeasurement,
    selection: _Selection,
    measurements: Sequence[ConfigMeasurement],
    limit: int,
    selection_metric: str = "sustained",
) -> list[LoaderConfig]:
    ordered = [baseline.config, selection.selected.config, selection.fastest.config]
    ranked = sorted(
        (
            item
            for item in measurements
            if item.succeeded
            and item.summary is not None
            and _metric_value(_summary(item), selection_metric) > 0.0
        ),
        key=lambda item: _metric_value(_summary(item), selection_metric),
        reverse=True,
    )
    ordered.extend(item.config for item in ranked)
    unique: list[LoaderConfig] = []
    for config in ordered:
        if config not in unique:
            unique.append(config)
        if len(unique) >= limit:
            break
    return unique


def _measurement_for_config(
    measurements: Sequence[ConfigMeasurement],
    config: LoaderConfig,
) -> ConfigMeasurement:
    measurement = next(
        (
            item
            for item in measurements
            if item.succeeded and item.config == config and item.summary is not None
        ),
        None,
    )
    if measurement is None:
        raise BenchmarkError(f"no successful measurement is available for {config.describe()}")
    return measurement


def _initial_warnings(
    *,
    plan: BatchPlan,
    max_batches: int | None,
    max_workers: int | None,
    resolved_max_workers: int,
    cpu_count: int,
    max_ram_value: float | None,
    environment_has_memory: bool,
    initial_config: LoaderConfig,
    source: LoaderSource,
    mode: str,
    epochs: int,
) -> list[str]:
    warnings: list[str] = []
    if plan.batches < 4:
        warnings.append(
            f"Only {plan.batches} batches are processed per pass; results may be unstable."
        )
    elif max_batches is not None and max_batches < 10:
        warnings.append(
            f"Only {max_batches} batches are processed per pass; "
            "increase max_batches for steadier results."
        )
    if max_workers is not None and max_workers > cpu_count:
        warnings.append(
            f"max_workers={max_workers} exceeds the {cpu_count} available CPUs; "
            f"the search is limited to {resolved_max_workers} workers."
        )
    if initial_config.num_workers > resolved_max_workers:
        warnings.append(
            f"The initial configuration uses {initial_config.num_workers} workers, above "
            f"the search limit of {resolved_max_workers}; it is measured as the baseline "
            "but that worker count is not explored further."
        )
    if max_ram_value is not None and not environment_has_memory:
        warnings.append(
            "Available system memory could not be read; max_ram_gb cannot be enforced "
            "on this platform."
        )
    if epochs > 1:
        if mode == "training":
            warnings.append(
                f"Training trials reuse one DataLoader for {epochs} epochs and exclude the "
                "first epoch from sustained throughput; loader screening uses one epoch."
            )
        else:
            warnings.append(
                f"Loader measurements reuse one DataLoader for {epochs} epochs; sustained "
                "throughput excludes the first epoch."
            )
    if source.isolation.status != "verified":
        warnings.append(source.isolation.reason)
    if source.factory is not None:
        warnings.extend(source.compatibility_warnings())
    if mode == "training":
        warnings.append(
            "Training mode executes the explicit training_step_factory. The factory owns "
            "model, optimizer, loss, and environment reset behavior for every trial."
        )
    return warnings


def _run_stage(
    *,
    source: LoaderSource,
    configs: Sequence[LoaderConfig],
    phase: str,
    progress: Callable[[str], None] | None,
    device: torch.device,
    plan: BatchPlan,
    warmup_rounds: int,
    rounds: int,
    max_ram_bytes: int | None,
    seed: int,
    deadline: float | None,
    stage_number: int,
    stage_total: int,
    epochs: int = 1,
    training_step_factory: TrainingStepFactory | None = None,
    timing_profile: str = "standard",
    comparability_policy: str = "warn",
    fingerprint_fn: Callable[[Any], Any] | None = None,
    budget: BudgetController | None = None,
    budget_category: str = "search",
) -> StageResult:
    _emit(
        progress,
        f"Stage {stage_number}/{stage_total}: {phase} with {len(configs)} configurations, "
        f"{rounds} measured rounds, {epochs} epoch(s)",
    )
    phase_context = budget.phase(budget_category) if budget is not None else nullcontext()
    with phase_context:
        result = benchmark_source(
            source,
            configs,
            phase=phase,
            device=device,
            plan=plan,
            warmup_rounds=warmup_rounds,
            rounds=rounds,
            max_ram_bytes=max_ram_bytes,
            seed=seed,
            deadline=deadline,
            progress=progress,
            epochs=epochs,
            training_step_factory=training_step_factory,
            timing_profile=timing_profile,
            fingerprint_fn=fingerprint_fn,
            collect_comparability=comparability_policy != "off",
            budget=budget,
            budget_category=budget_category,
        )
    for measurement in result.measurements:
        if measurement.succeeded:
            summary = _summary(measurement)
            unit = "samples/s" if measurement.training else "loader samples/s"
            amortized = summary.median_amortized_throughput
            amortized_text = f"{amortized:,.1f}" if amortized is not None else "n/a"
            _emit(
                progress,
                f"  {measurement.config.describe()}: "
                f"{summary.median_throughput:,.1f} sustained / {amortized_text} amortized "
                f"{unit} across {len(measurement.passes)} rounds",
            )
        else:
            _emit(
                progress,
                f"  {measurement.config.describe()}: failed with "
                f"{measurement.error_type}: {measurement.error_message}",
            )
    return result


def _run_validation(
    *,
    template: LoaderTemplate | None,
    baseline_config: LoaderConfig,
    candidate_config: LoaderConfig,
    enabled: bool,
    validation_rounds: int,
    warmup_rounds: int,
    min_improvement: float,
    device: torch.device,
    plan: BatchPlan,
    max_ram_bytes: int | None,
    seed: int,
    deadline: float | None,
    progress: Callable[[str], None] | None,
    source: LoaderSource | None = None,
    epochs: int = 1,
    training_step_factory: TrainingStepFactory | None = None,
    validation_policy: str = "minimum",
    timing_profile: str = "standard",
    selection_metric: str = "sustained",
    comparability_policy: str = "warn",
    fingerprint_fn: Callable[[Any], Any] | None = None,
    planned_pairs: int = 0,
    budget: BudgetController | None = None,
    validation_reserved: bool = True,
) -> tuple[ValidationResult, tuple[RoundOrder, ...], bool]:
    if candidate_config == baseline_config:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=enabled,
            min_improvement=min_improvement,
            seed=seed,
            policy=validation_policy,
            selection_metric=selection_metric,
        )
        return result, (), False
    if not enabled:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=False,
            min_improvement=min_improvement,
            seed=seed,
            policy=validation_policy,
            selection_metric=selection_metric,
        )
        return result, (), False
    if not validation_reserved:
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=True,
            min_improvement=min_improvement,
            seed=seed,
            failures=(
                "Independent validation was skipped because the time budget could not "
                "reserve the planned paired rounds.",
            ),
            policy=validation_policy,
            selection_metric=selection_metric,
            planned_pairs=planned_pairs,
            validation_incomplete=True,
        )
        return result, (), True
    if _budget_expired(budget, deadline):
        result = analyze_validation(
            baseline_config,
            candidate_config,
            (),
            enabled=True,
            min_improvement=min_improvement,
            seed=seed,
            failures=("Independent validation was skipped because the time budget expired.",),
            policy=validation_policy,
            selection_metric=selection_metric,
            planned_pairs=planned_pairs,
            validation_incomplete=True,
        )
        return result, (), True
    legacy_template = template if source is None else None
    if source is None:
        if template is None:
            raise ConfigurationError("validation requires a loader source or template")
        source = LoaderSource.from_template(template, "dataloader")

    _emit(
        progress,
        f"Independent validation: alternating {baseline_config.describe()} and "
        f"{candidate_config.describe()} for {validation_rounds} rounds",
    )
    phase_context = budget.phase("validation") if budget is not None else nullcontext()
    with phase_context:
        if training_step_factory is None and legacy_template is not None:
            stage = benchmark_rounds(
                legacy_template,
                (baseline_config, candidate_config),
                phase="validation",
                device=device,
                plan=plan,
                warmup_rounds=warmup_rounds,
                rounds=validation_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                progress=progress,
                epochs=epochs,
                timing_profile=timing_profile,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=comparability_policy != "off",
                budget=budget,
                budget_category="validation",
            )
        else:
            stage = benchmark_source(
                source,
                (baseline_config, candidate_config),
                phase="validation",
                device=device,
                plan=plan,
                warmup_rounds=warmup_rounds,
                rounds=validation_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed,
                deadline=deadline,
                progress=progress,
                epochs=epochs,
                training_step_factory=training_step_factory,
                timing_profile=timing_profile,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=comparability_policy != "off",
                budget=budget,
                budget_category="validation",
            )
    by_config = {item.config: item for item in stage.measurements}
    baseline_measurement = by_config[baseline_config]
    candidate_measurement = by_config[candidate_config]
    failure_messages: list[str] = []
    for measurement in stage.measurements:
        if not measurement.succeeded:
            failure_messages.append(
                f"{measurement.config.describe()}: {measurement.error_type}: "
                f"{measurement.error_message}"
            )
    if stage.budget_exhausted:
        failure_messages.append(
            "The time budget stopped validation before all planned rounds completed; "
            "collected observations were retained but confirmation is refused."
        )

    observations: list[ValidationObservation] = []
    if baseline_measurement.succeeded and candidate_measurement.succeeded:
        baseline_rounds = {item.round_index: item for item in baseline_measurement.rounds}
        candidate_rounds = {item.round_index: item for item in candidate_measurement.rounds}
        for round_index in sorted(set(baseline_rounds) & set(candidate_rounds)):
            observations.append(
                ValidationObservation(
                    round_index=round_index,
                    baseline=baseline_rounds[round_index].pass_metrics,
                    candidate=candidate_rounds[round_index].pass_metrics,
                )
            )

    comparison = (
        compare_measurements(baseline_measurement, candidate_measurement)
        if comparability_policy != "off"
        else None
    )
    result = analyze_validation(
        baseline_config,
        candidate_config,
        observations,
        enabled=True,
        min_improvement=min_improvement,
        seed=seed,
        failures=failure_messages,
        policy=validation_policy,
        selection_metric=selection_metric,
        comparability=comparison,
        comparability_policy=comparability_policy,
        planned_pairs=planned_pairs,
        validation_incomplete=stage.budget_exhausted,
    )
    return result, stage.orders, stage.budget_exhausted


def _build_worker_counts(max_workers: int, cpu_count: int) -> list[int]:
    limit = max(1, min(max_workers, cpu_count))
    counts = {0, 1}
    for candidate in (2, 4, 8, limit):
        if candidate <= limit:
            counts.add(candidate)
    return sorted(counts)


def _stage_one_configs(
    worker_counts: Sequence[int],
    pin_options: Sequence[bool],
    initial_config: LoaderConfig | None = None,
) -> list[LoaderConfig]:
    configs = [initial_config or LoaderConfig()]
    for workers in worker_counts:
        for pin_memory in pin_options:
            config = (
                LoaderConfig(num_workers=0, pin_memory=pin_memory)
                if workers == 0
                else LoaderConfig(
                    num_workers=workers,
                    pin_memory=pin_memory,
                    prefetch_factor=2,
                    persistent_workers=False,
                )
            )
            if config not in configs:
                configs.append(config)
    return configs


def _finalist_workers(
    measurements: Sequence[ConfigMeasurement],
    selection_metric: str = "sustained",
    *,
    limit: int = FINALIST_WORKERS,
) -> list[int]:
    best_by_worker: dict[int, ConfigMeasurement] = {}
    for measurement in measurements:
        workers = measurement.config.num_workers
        if workers == 0 or measurement.summary is None:
            continue
        if _metric_value(_summary(measurement), selection_metric) <= 0.0:
            continue
        current = best_by_worker.get(workers)
        if current is None or (
            _metric_value(_summary(measurement), selection_metric)
            > _metric_value(_summary(current), selection_metric)
        ):
            best_by_worker[workers] = measurement
    ranked = sorted(
        best_by_worker.values(),
        key=lambda item: _metric_value(_summary(item), selection_metric),
        reverse=True,
    )
    return [item.config.num_workers for item in ranked[:limit]]


def _select_configuration(
    measurements: Sequence[ConfigMeasurement],
    selection_metric: str = "sustained",
) -> _Selection:
    successful = [item for item in measurements if item.succeeded and item.summary]
    if not successful:
        raise BenchmarkError("no successful configuration is available for selection")
    if selection_metric not in SELECTION_METRICS:
        raise ConfigurationError(f"selection_metric must be one of {SELECTION_METRICS}")
    label = selection_metric_label(selection_metric)

    eligible = [
        item for item in successful if _metric_value(_summary(item), selection_metric) > 0.0
    ]
    excluded = tuple(item for item in successful if item not in eligible)
    if not eligible:
        raise BenchmarkError(f"no successful configuration reported a positive {label} value")

    fastest = max(
        eligible,
        key=lambda item: _metric_value(_summary(item), selection_metric),
    )
    fastest_summary = _summary(fastest)
    fastest_value = _metric_value(fastest_summary, selection_metric)
    fastest_low, fastest_high = _metric_interval(fastest_summary, selection_metric)
    equivalent = [
        item
        for item in eligible
        if _metric_value(_summary(item), selection_metric) >= fastest_value * MATERIAL_BAND
        and _metric_interval(_summary(item), selection_metric)[0] <= fastest_high
        and fastest_low <= _metric_interval(_summary(item), selection_metric)[1]
    ]
    selected = min(equivalent, key=lambda item: item.config.simplicity_key())

    metric_label = (
        "median total-trial amortized throughput"
        if selection_metric == "amortized"
        else "median sustained throughput"
    )
    if selected.config == fastest.config:
        reason = (
            "The fastest measured search configuration was selected. No simpler "
            f"configuration was both within 5% of its {metric_label} and had a 95% "
            "bootstrap confidence interval that overlapped the fastest interval."
        )
    else:
        reason = (
            f"The fastest measured configuration was {fastest.config.describe()}. "
            f"{selected.config.describe()} was within 5% of its {metric_label} and "
            "had a 95% bootstrap confidence interval that overlapped the fastest "
            "interval, so the simpler configuration was preferred."
        )
    return _Selection(
        selected=selected,
        fastest=fastest,
        equivalent=tuple(equivalent),
        reason=reason,
        excluded=excluded,
    )


def _metric_value(summary: MetricsSummary, selection_metric: str) -> float:
    value = selection_value(summary, selection_metric)
    if value is None or not math.isfinite(value) or value <= 0.0:
        return 0.0
    return value


def _metric_interval(
    summary: MetricsSummary,
    selection_metric: str,
) -> tuple[float, float]:
    interval = selection_interval(summary, selection_metric)
    if interval is None:
        return 0.0, 0.0
    return interval


def _excluded_metric_warnings(
    excluded: Sequence[ConfigMeasurement],
    selection_metric: str,
    context: str,
) -> list[str]:
    if not excluded:
        return []
    label = selection_metric_label(selection_metric)
    configurations = ", ".join(item.config.describe() for item in excluded)
    return [
        f"{len(excluded)} configuration(s) were excluded from {context} because they "
        f"did not report a positive finite {label}: {configurations}."
    ]


def _tradeoff_warnings(
    baseline: ConfigMeasurement,
    candidate: ConfigMeasurement,
    selection_metric: str,
) -> list[str]:
    baseline_summary = baseline.summary
    candidate_summary = candidate.summary
    if baseline_summary is None or candidate_summary is None:
        return []
    baseline_sustained = baseline_summary.median_throughput
    baseline_amortized = baseline_summary.median_amortized_throughput
    candidate_sustained = candidate_summary.median_throughput
    candidate_amortized = candidate_summary.median_amortized_throughput
    if (
        not is_valid_throughput(baseline_sustained)
        or not is_valid_throughput(baseline_amortized)
        or not is_valid_throughput(candidate_sustained)
        or not is_valid_throughput(candidate_amortized)
    ):
        return []
    assert baseline_amortized is not None
    assert candidate_amortized is not None
    sustained_change = candidate_sustained / baseline_sustained - 1.0
    amortized_change = candidate_amortized / baseline_amortized - 1.0
    warnings: list[str] = []
    if (
        selection_metric == "sustained"
        and sustained_change >= TRADEOFF_IMPROVEMENT
        and amortized_change <= -TRADEOFF_REGRESSION
    ):
        warnings.append(
            f"The search-selected candidate improved sustained throughput by "
            f"{sustained_change * 100.0:+.1f}% but reduced amortized throughput by "
            f"{amortized_change * 100.0:+.1f}% versus the initial configuration. "
            "Sustained and total-trial behavior diverge materially; consider "
            "selection_metric='amortized' when startup and cleanup costs matter."
        )
    elif (
        selection_metric == "amortized"
        and amortized_change >= TRADEOFF_IMPROVEMENT
        and sustained_change <= -TRADEOFF_REGRESSION
    ):
        warnings.append(
            f"The search-selected candidate improved amortized throughput by "
            f"{amortized_change * 100.0:+.1f}% but reduced sustained throughput by "
            f"{sustained_change * 100.0:+.1f}% versus the initial configuration. "
            "Sustained and total-trial behavior diverge materially; inspect the "
            "lifecycle timing before accepting the candidate."
        )
    return warnings


def _final_reason(
    initial_config: LoaderConfig,
    selection: _Selection,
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


def _budget_expired(budget: BudgetController | None, deadline: float | None) -> bool:
    if budget is not None and budget.expired():
        return True
    return deadline is not None and time.perf_counter() >= deadline


def _build_cache_identity(
    *,
    source: LoaderSource,
    environment: Any,
    settings: BenchmarkSettings,
    plan: BatchPlan,
    resolved_max_workers: int,
    context: dict[str, Any] | None = None,
) -> str:
    template = source.template
    dataset = template.dataset if template is not None else None
    source_payload = {
        "input_kind": source.input_kind,
        "dataset_size": source.dataset_size,
        "expected_batches": source.expected_batches,
        "batch_size": source.batch_size,
        "unbatched": source.unbatched,
        "dataset_class": (
            f"{type(dataset).__module__}.{type(dataset).__qualname__}"
            if dataset is not None
            else "factory"
        ),
        "sampler_class": (
            f"{type(template.sampler).__module__}.{type(template.sampler).__qualname__}"
            if template is not None
            else None
        ),
        "batch_sampler_class": (
            f"{type(template.batch_sampler).__module__}.{type(template.batch_sampler).__qualname__}"
            if template is not None and template.batch_sampler is not None
            else None
        ),
        "drop_last": template.drop_last if template is not None else None,
        "timeout": template.timeout if template is not None else None,
        "collate_fn": (
            f"{type(template.collate_fn).__module__}.{type(template.collate_fn).__qualname__}"
            if template is not None and template.collate_fn is not None
            else None
        ),
        "reproducibility": source.isolation.status,
    }
    pipeline_sig = (
        getattr(dataset, "apdo_pipeline_signature", None) if dataset is not None else None
    )
    if isinstance(pipeline_sig, str) and pipeline_sig:
        source_payload["pipeline_signature"] = pipeline_sig
    environment_payload = {
        "python_version": environment.python_version,
        "torch_version": environment.torch_version,
        "cuda_available": environment.cuda_available,
        "cuda_version": environment.cuda_version,
        "cuda_devices": [
            {
                "name": device.name,
                "total_memory_bytes": device.total_memory_bytes,
                "capability": list(device.capability),
            }
            for device in environment.cuda_devices
        ],
        "cpu_count": environment.cpu_count,
        "cpu_affinity_count": environment.cpu_affinity_count,
        "effective_cpu_count": environment.effective_cpu_count,
        "multiprocessing_start_method": environment.multiprocessing_start_method,
        "total_memory_bytes": environment.total_memory_bytes,
        "cgroup_memory_limit_bytes": environment.cgroup_memory_limit_bytes,
        "cgroup_cpu_limit": environment.cgroup_cpu_limit,
    }
    settings_payload = {
        "protocol_version": settings.protocol_version,
        "benchmark_mode": settings.benchmark_mode,
        "epochs": settings.epochs,
        "rounds": settings.rounds,
        "warmup_runs": settings.warmup_runs,
        "max_batches": settings.max_batches,
        "max_ram_gb": settings.max_ram_gb,
        "expected_batches": plan.batches,
        "max_workers": resolved_max_workers,
        "device": settings.device,
        "seed": settings.seed,
        "validation_rounds": settings.validation_rounds,
        "min_improvement": settings.min_improvement,
        "validation_policy": settings.validation_policy,
        "selection_metric": settings.selection_metric,
        "timing_profile": settings.timing_profile,
        "comparability_policy": settings.comparability_policy,
        "sample_fingerprint": settings.sample_fingerprint,
        "search_strategy": settings.search_strategy,
        "cache_key": settings.cache_key,
    }
    payload: dict[str, Any] = {
        "source": source_payload,
        "environment": environment_payload,
        "settings": settings_payload,
    }
    if context is not None:
        payload["context"] = context
    return cache_identity(payload)


def _normalize_cache_identity_context(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError("cache_identity_context must be a JSON-serializable mapping")
    try:
        normalized = json.loads(
            json.dumps(dict(value), sort_keys=True, allow_nan=False, default=_reject_context)
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"cache_identity_context must be JSON-serializable: {exc}"
        ) from exc
    if not isinstance(normalized, dict):
        raise ConfigurationError("cache_identity_context must serialize to a JSON object")
    return normalized


def _reject_context(value: Any) -> Any:
    raise TypeError(f"unsupported cache identity context value {type(value).__name__}")


def _resolve_max_workers(requested: int | None, cpu_count: int) -> int:
    if requested is None:
        return max(1, min(DEFAULT_MAX_WORKERS, cpu_count))
    return max(1, min(requested, cpu_count))


def _pin_options(device: torch.device) -> tuple[bool, ...]:
    return PIN_CANDIDATES if device.type == "cuda" else (False,)


def _summary(measurement: ConfigMeasurement | None) -> MetricsSummary:
    if measurement is None or measurement.summary is None:
        raise BenchmarkError("configuration has no completed measurements")
    return measurement.summary


def _failure_lines(measurements: Sequence[ConfigMeasurement]) -> list[str]:
    lines = []
    for measurement in measurements:
        if not measurement.succeeded:
            lines.append(
                f"  {measurement.config.describe()}: "
                f"{measurement.error_type}: {measurement.error_message}"
            )
    return lines


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")
    if value < 1:
        raise ConfigurationError(f"{name} must be at least 1")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{name} must be an integer")
    if value < 0:
        raise ConfigurationError(f"{name} must be greater than or equal to 0")
    return value


def _positive_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a positive number or None")
    converted = float(value)
    if not math.isfinite(converted) or converted <= 0:
        raise ConfigurationError(f"{name} must be a positive finite number or None")
    return converted


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{name} must be a number between 0 and 1")
    converted = float(value)
    if not math.isfinite(converted) or not 0.0 <= converted < 1.0:
        raise ConfigurationError(f"{name} must be a finite number between 0 and 1")
    return converted


def _run_predictive_search(
    *,
    source: LoaderSource,
    initial_config: LoaderConfig,
    environment: Any,
    settings: BenchmarkSettings,
    plan: BatchPlan,
    resolved_device: torch.device,
    resolved_max_workers: int,
    cpu_count: int,
    max_ram_value: float | None,
    max_ram_bytes: int | None,
    mode: str,
    resolved_epochs: int,
    search_epochs: int,
    screening_rounds: int,
    training_rounds_value: int,
    max_training_candidates: int,
    warmup_runs: int,
    validation: bool,
    validation_rounds_used: int,
    selection_metric: str,
    timing_profile: str,
    comparability_policy: str,
    sample_fingerprint_fn: Callable[[Any], Any] | None,
    training_step_factory: TrainingStepFactory | None,
    seed: int,
    deadline: float | None,
    budget: BudgetController,
    stage_total: int,
    progress: Callable[[str], None] | None,
    knowledge_store: KnowledgeStore | None,
    predictive_model: str,
    cached_config: LoaderConfig | None,
    measurements: list[ConfigMeasurement],
    orders: list[RoundOrder],
    search_stages: list[tuple[str, StageResult]],
    pruned_candidates: list[SearchCandidate],
    warnings: list[str],
) -> tuple[
    ConfigMeasurement,
    _Selection,
    list[ConfigMeasurement],
    dict[str, Any],
    bool,
    bool,
]:
    training_mode = mode == "training"
    stage_rounds = training_rounds_value if training_mode else screening_rounds
    stage_epochs = resolved_epochs if training_mode else search_epochs
    stage_step_factory = training_step_factory if training_mode else None
    budget_cat = "training_finalist" if training_mode else "search"
    phase_label = "training_finalists" if training_mode else "worker_scan"
    local_budget_exhausted = False

    # 1. Measure baseline (reuse baseline_diagnostic if already measured in training mode)
    baseline = next(
        (
            item
            for item in measurements
            if item.succeeded
            and item.config == initial_config
            and item.training == training_mode
            and item.summary is not None
        ),
        None,
    )
    if baseline is None:
        _emit(progress, "Predictive search: measuring baseline configuration")
        base_stage = _run_stage(
            source=source,
            configs=(initial_config,),
            phase=phase_label,
            progress=progress,
            device=resolved_device,
            plan=plan,
            warmup_rounds=warmup_runs,
            rounds=stage_rounds,
            max_ram_bytes=max_ram_bytes,
            seed=seed,
            deadline=deadline,
            stage_number=1,
            stage_total=stage_total,
            epochs=stage_epochs,
            training_step_factory=stage_step_factory,
            timing_profile=timing_profile,
            comparability_policy=comparability_policy,
            fingerprint_fn=sample_fingerprint_fn,
            budget=budget,
            budget_category=budget_cat,
        )
        measurements.extend(base_stage.measurements)
        orders.extend(base_stage.orders)
        search_stages.append(("predictive_baseline", base_stage))
        local_budget_exhausted = local_budget_exhausted or base_stage.budget_exhausted
        baseline = next(
            (
                item
                for item in base_stage.measurements
                if item.succeeded and item.config == initial_config
            ),
            None,
        )
        if baseline is None:
            detail = "\n".join(_failure_lines(base_stage.measurements))
            raise BenchmarkError(
                "The initial DataLoader configuration failed, so APDO cannot establish a "
                "safe fallback baseline.\n" + detail
            )

    # 2. Extract workload fingerprint
    ext_t0 = time.perf_counter()
    base_diag = diagnose_workload(
        baseline,
        mode=mode,
        all_measurements=measurements,
        max_ram_bytes=max_ram_bytes,
    )
    fingerprint = extract_fingerprint_from_measurement(
        baseline,
        environment=environment,
        settings=settings,
        source=source,
        diagnostic=base_diag,
        full_epoch=plan.full_epoch,
    )
    feature_extraction_cost_s = max(0.0, time.perf_counter() - ext_t0)

    # 3. Query compatible local historical observations
    history_records: tuple[Any, ...] = ()
    corrupted_records = 0
    incompatible_records = 0
    if knowledge_store is not None:
        history_records, corrupted_records, incompatible_records = knowledge_store.load_all()
        if corrupted_records:
            warnings.append(
                f"Skipped {corrupted_records} corrupted record(s) in local knowledge store."
            )

    # 4. Generate candidate space and predict rankings
    full_candidates = generate_candidate_space(
        max_workers=resolved_max_workers,
        cpu_count=cpu_count,
        device_type=resolved_device.type,
        initial_config=initial_config,
    )
    prediction: PredictionResult = predict_from_fingerprint(
        fingerprint,
        candidates=full_candidates,
        records=history_records,
        selection_metric=selection_metric,
        max_workers=resolved_max_workers,
        max_ram_gb=max_ram_value,
        model_kind=predictive_model,
        feature_extraction_cost_s=feature_extraction_cost_s,
    )

    # 5. Record filtered invalid / high-risk configurations
    for filt in prediction.filtered_candidates:
        cfg_d = filt["config"]
        cfg = LoaderConfig(
            num_workers=cfg_d["num_workers"],
            pin_memory=cfg_d["pin_memory"],
            prefetch_factor=cfg_d["prefetch_factor"],
            persistent_workers=cfg_d["persistent_workers"],
        )
        pruned_candidates.append(
            make_pruned_candidate(
                cfg,
                phase=phase_label,
                pruning_reason=filt["pruning_reason"],
                detail=filt["detail"],
                selection_metric=selection_metric,
            )
        )

    # 6. Reserve validation budget before probing candidates
    top_non_base = next(
        (c for c in prediction.candidates if c.config != initial_config),
        None,
    )
    base_trial_est = budget.estimate_trial_cost(initial_config) or (
        baseline.summary.median_total_elapsed_s
        if baseline.summary is not None and baseline.summary.median_total_elapsed_s
        else 0.0
    )
    cand_trial_est = (
        top_non_base.estimated_trial_cost_s
        if top_non_base is not None and top_non_base.estimated_trial_cost_s is not None
        else base_trial_est
    )
    if base_trial_est and cand_trial_est:
        from apdo.budget import estimate_validation_budget

        validation_budget_s = estimate_validation_budget(
            None,
            validation_rounds=validation_rounds_used,
            warmup_runs=warmup_runs,
            baseline_trial_s=base_trial_est,
            candidate_trial_s=cand_trial_est,
        )
    else:
        validation_budget_s = budget.estimate_pair_validation_cost(
            initial_config,
            top_non_base.config if top_non_base is not None else initial_config,
            validation_rounds=validation_rounds_used,
            warmup_runs=warmup_runs,
        )

    validation_reserved = True
    if validation and budget.budget_s is not None:
        validation_reserved = budget.reserve_validation(validation_budget_s)
        if not validation_reserved:
            warnings.append(
                "The time budget is too small to reserve a complete independent validation; "
                "validation will be skipped and the initial configuration retained."
            )

    # 7. Select top promising candidates to measure
    fallback_triggered = prediction.uncertainty.fallback_recommended
    fallback_reasons = list(prediction.uncertainty.fallback_reasons)
    max_probe = (
        max(1, max_training_candidates - 1) if training_mode else (3 if fallback_triggered else 2)
    )

    probe_candidates: list[LoaderConfig] = []
    seen_workers: set[int] = {initial_config.num_workers}
    if cached_config is not None and cached_config != initial_config:
        probe_candidates.append(cached_config)
        seen_workers.add(cached_config.num_workers)

    # First pass: if baseline is multi-worker and num_workers=0 is predicted #1 by a clear margin,
    # probe num_workers=0 alone first so dominance pruning can avoid spawning extra workers.
    top_pred = next((c for c in prediction.candidates if c.config != initial_config), None)
    best_mw_pred = next(
        (
            c
            for c in prediction.candidates
            if c.config != initial_config and c.config.num_workers > 0
        ),
        None,
    )
    single_zero_probe_only = bool(
        not training_mode
        and initial_config.num_workers > 0
        and top_pred is not None
        and top_pred.config.num_workers == 0
        and (
            best_mw_pred is None
            or top_pred.predicted_relative_throughput
            >= best_mw_pred.predicted_relative_throughput * 1.5
        )
    )
    if single_zero_probe_only and top_pred is not None:
        if top_pred.config not in probe_candidates:
            probe_candidates.append(top_pred.config)
            seen_workers.add(0)
    else:
        for cand in prediction.candidates:
            if len(probe_candidates) >= max_probe:
                break
            if cand.config == initial_config or cand.config in probe_candidates:
                continue
            if cand.config.num_workers not in seen_workers:
                probe_candidates.append(cand.config)
                seen_workers.add(cand.config.num_workers)

        # Second pass: fill remaining probe slots with top predicted configs
        for cand in prediction.candidates:
            if len(probe_candidates) >= max_probe:
                break
            if cand.config == initial_config or cand.config in probe_candidates:
                continue
            probe_candidates.append(cand.config)

    # Safety control on fallback: ensure opposite worker family is represented
    if fallback_triggered and not training_mode:
        if initial_config.num_workers > 0 and all(c.num_workers > 0 for c in probe_candidates):
            zero_cfg = LoaderConfig(num_workers=0, pin_memory=initial_config.pin_memory)
            probe_candidates.append(zero_cfg)
        elif initial_config.num_workers == 0 and all(c.num_workers == 0 for c in probe_candidates):
            mw_cand = next(
                (c.config for c in prediction.candidates if c.config.num_workers > 0), None
            )
            if mw_cand is not None:
                probe_candidates.append(mw_cand)

    measured_configs: set[LoaderConfig] = {initial_config}
    stage_successes: list[ConfigMeasurement] = [baseline]
    pred_by_cfg = {c.config: c for c in prediction.candidates}

    def _fit_within_budget(configs_to_try: Sequence[LoaderConfig]) -> list[LoaderConfig]:
        if budget.budget_s is None:
            return list(configs_to_try)
        if validation and not validation_reserved:
            return []
        allowed: list[LoaderConfig] = []
        avail = budget.available_s or 0.0
        est_sum = 0.0
        trials_per_cfg = stage_rounds + warmup_runs
        for cfg in configs_to_try:
            c_pred = pred_by_cfg.get(cfg)
            per_trial = (
                budget.estimate_trial_cost(cfg)
                or (c_pred.estimated_trial_cost_s if c_pred is not None else None)
                or base_trial_est
                or 0.05
            )
            cfg_cost = per_trial * trials_per_cfg
            if est_sum + cfg_cost <= avail or (
                not allowed and budget.can_start(budget_cat, per_trial)
            ):
                allowed.append(cfg)
                est_sum += cfg_cost
        return allowed

    runnable_probes = _fit_within_budget(probe_candidates)
    if runnable_probes and not _budget_expired(budget, deadline):
        _emit(
            progress,
            f"Predictive search: measuring {len(runnable_probes)} prioritized candidate(s)",
        )
        probe_stage = _run_stage(
            source=source,
            configs=runnable_probes,
            phase=phase_label,
            progress=progress,
            device=resolved_device,
            plan=plan,
            warmup_rounds=warmup_runs,
            rounds=stage_rounds,
            max_ram_bytes=max_ram_bytes,
            seed=seed + 101,
            deadline=deadline,
            stage_number=2,
            stage_total=stage_total,
            epochs=stage_epochs,
            training_step_factory=stage_step_factory,
            timing_profile=timing_profile,
            comparability_policy=comparability_policy,
            fingerprint_fn=sample_fingerprint_fn,
            budget=budget,
            budget_category=budget_cat,
        )
        measurements.extend(probe_stage.measurements)
        orders.extend(probe_stage.orders)
        search_stages.append(("predictive_probe", probe_stage))
        local_budget_exhausted = local_budget_exhausted or probe_stage.budget_exhausted
        for item in probe_stage.measurements:
            measured_configs.add(item.config)
            if item.succeeded:
                stage_successes.append(item)

    # 8. Conservative multi-worker dominance pruning + online ranking update
    prune_mw, prune_mw_detail = should_prune_multiworker_family(
        stage_successes,
        selection_metric=selection_metric,
        expected_batches=plan.expected_batches,
        planned_epochs=settings.planned_epochs,
        planned_sessions=settings.planned_sessions,
    )
    online_update_applied = False
    updated_prediction = prediction
    if len(stage_successes) >= 2:
        updated_prediction, contradictory, contra_reason = update_rankings_online(
            prediction,
            stage_successes,
            selection_metric=selection_metric,
        )
        online_update_applied = True
        if contradictory and contra_reason is not None and not prune_mw:
            fallback_triggered = True
            fallback_reasons.append(contra_reason)
            warnings.append(
                f"Predictive search detected contradictory observations ({contra_reason}); "
                "running safe fallback exploration."
            )

    all_probes_failed = bool(runnable_probes) and len(stage_successes) == 1
    if all_probes_failed:
        fallback_triggered = True
        fallback_reasons.append("all initial predicted candidates failed")

    if prune_mw:
        fallback_triggered = False
    elif fallback_triggered and not _budget_expired(budget, deadline):
        fallback_configs: list[LoaderConfig] = []
        has_zero = any(m.config.num_workers == 0 for m in stage_successes)
        has_mw = any(m.config.num_workers > 0 for m in stage_successes)
        if not has_zero:
            z_cfg = LoaderConfig(num_workers=0, pin_memory=initial_config.pin_memory)
            if z_cfg not in measured_configs:
                fallback_configs.append(z_cfg)
        if not has_mw and resolved_max_workers > 0:
            for nw in (2, min(4, resolved_max_workers), 1):
                if nw <= resolved_max_workers:
                    cand_cfg = LoaderConfig(
                        num_workers=nw,
                        pin_memory=(resolved_device.type == "cuda"),
                        prefetch_factor=2,
                        persistent_workers=False,
                    )
                    if cand_cfg not in measured_configs:
                        fallback_configs.append(cand_cfg)
                        break
        # Add top online-updated unmeasured candidate if room
        if len(fallback_configs) < 2:
            for cand in updated_prediction.candidates:
                if cand.config not in measured_configs and cand.config not in fallback_configs:
                    fallback_configs.append(cand.config)
                    break

        runnable_fb = _fit_within_budget(fallback_configs[:2])
        if runnable_fb:
            _emit(
                progress,
                f"Predictive fallback: measuring {len(runnable_fb)} control candidate(s)",
            )
            fb_stage = _run_stage(
                source=source,
                configs=runnable_fb,
                phase=phase_label,
                progress=progress,
                device=resolved_device,
                plan=plan,
                warmup_rounds=warmup_runs,
                rounds=stage_rounds,
                max_ram_bytes=max_ram_bytes,
                seed=seed + 211,
                deadline=deadline,
                stage_number=2,
                stage_total=stage_total,
                epochs=stage_epochs,
                training_step_factory=stage_step_factory,
                timing_profile=timing_profile,
                comparability_policy=comparability_policy,
                fingerprint_fn=sample_fingerprint_fn,
                budget=budget,
                budget_category=budget_cat,
            )
            measurements.extend(fb_stage.measurements)
            orders.extend(fb_stage.orders)
            search_stages.append(("predictive_fallback", fb_stage))
            local_budget_exhausted = local_budget_exhausted or fb_stage.budget_exhausted
            for item in fb_stage.measurements:
                measured_configs.add(item.config)
                if item.succeeded:
                    stage_successes.append(item)
    elif not _budget_expired(budget, deadline) and len(stage_successes) >= 2:
        # Optional single targeted refinement if top online candidate beats best measured by >= 2%
        base_val = _metric_value(_summary(baseline), selection_metric)
        best_meas = max(
            stage_successes,
            key=lambda item: _metric_value(_summary(item), selection_metric),
        )
        best_rel = (
            _metric_value(_summary(best_meas), selection_metric) / base_val
            if base_val > 0.0
            else 1.0
        )
        refine_cfg: LoaderConfig | None = None
        for cand in updated_prediction.candidates:
            if cand.config in measured_configs:
                continue
            if cand.predicted_relative_throughput >= best_rel * 1.02:
                refine_cfg = cand.config
            break
        if (
            refine_cfg is None
            and not training_mode
            and best_meas.config.num_workers > 0
            and not best_meas.config.persistent_workers
            and (settings.planned_epochs is None or settings.planned_epochs >= 2)
        ):
            pw_cfg = LoaderConfig(
                num_workers=best_meas.config.num_workers,
                pin_memory=best_meas.config.pin_memory,
                prefetch_factor=best_meas.config.prefetch_factor,
                persistent_workers=True,
            )
            if pw_cfg not in measured_configs:
                refine_cfg = pw_cfg

        if refine_cfg is not None:
            runnable_ref = _fit_within_budget([refine_cfg])
            if runnable_ref:
                ref_epochs = (
                    2
                    if (
                        not training_mode
                        and stage_epochs == 1
                        and refine_cfg.persistent_workers
                        and (settings.planned_epochs is None or settings.planned_epochs >= 2)
                    )
                    else stage_epochs
                )
                _emit(progress, f"Predictive refinement: measuring {refine_cfg.describe()}")
                ref_stage = _run_stage(
                    source=source,
                    configs=runnable_ref,
                    phase="flag_sweep" if not training_mode else phase_label,
                    progress=progress,
                    device=resolved_device,
                    plan=plan,
                    warmup_rounds=warmup_runs,
                    rounds=stage_rounds,
                    max_ram_bytes=max_ram_bytes,
                    seed=seed + 307,
                    deadline=deadline,
                    stage_number=2,
                    stage_total=stage_total,
                    epochs=ref_epochs,
                    training_step_factory=stage_step_factory,
                    timing_profile=timing_profile,
                    comparability_policy=comparability_policy,
                    fingerprint_fn=sample_fingerprint_fn,
                    budget=budget,
                    budget_category=budget_cat,
                )
                measurements.extend(ref_stage.measurements)
                orders.extend(ref_stage.orders)
                search_stages.append(("predictive_refinement", ref_stage))
                local_budget_exhausted = local_budget_exhausted or ref_stage.budget_exhausted
                for item in ref_stage.measurements:
                    measured_configs.add(item.config)
                    if item.succeeded:
                        stage_successes.append(item)

    # Record all unmeasured valid candidates as explicitly pruned (no fabricated measurements)
    budget_limited_prune = (
        (validation and budget.budget_s is not None and not validation_reserved)
        or local_budget_exhausted
        or (budget.budget_s is not None and (budget.available_s or 0.0) <= 0.0)
    )
    for cand in updated_prediction.candidates:
        if cand.config in measured_configs:
            continue
        if prune_mw and cand.config.num_workers > 0:
            pruned_candidates.append(
                make_pruned_candidate(
                    cand.config,
                    phase=phase_label,
                    pruning_reason="dominated_with_margin",
                    detail=prune_mw_detail,
                    selection_metric=selection_metric,
                    estimated_cost_s=cand.estimated_trial_cost_s,
                )
            )
            continue
        pruned_candidates.append(
            make_pruned_candidate(
                cand.config,
                phase=phase_label,
                pruning_reason=(
                    "insufficient_budget" if budget_limited_prune else "low_expected_utility"
                ),
                detail=(
                    "skipped to preserve reserved validation budget"
                    if budget_limited_prune
                    else f"ranked #{cand.rank} ({cand.predicted_relative_throughput:.2f}x "
                    "predicted) below measured top candidates"
                ),
                selection_metric=selection_metric,
                estimated_cost_s=cand.estimated_trial_cost_s,
            )
        )

    # Re-estimate validation reservation with actual observed winner
    selection = _select_configuration(stage_successes, selection_metric)
    warnings.extend(
        _excluded_metric_warnings(
            selection.excluded,
            selection_metric,
            "predictive search",
        )
    )
    if validation and budget.budget_s is not None:
        actual_val_budget = budget.estimate_pair_validation_cost(
            initial_config,
            selection.selected.config,
            validation_rounds=validation_rounds_used,
            warmup_runs=warmup_runs,
        )
        validation_reserved = budget.reserve_validation(actual_val_budget)

    prediction_payload: dict[str, Any] = {
        "schema_version": updated_prediction.schema_version,
        "is_predicted": True,
        "requested_model_kind": updated_prediction.requested_model_kind,
        "effective_model_kind": updated_prediction.effective_model_kind,
        "selection_metric": selection_metric,
        "uncertainty": updated_prediction.uncertainty.to_dict(),
        "fallback_triggered": fallback_triggered,
        "fallback_reasons": list(dict.fromkeys(fallback_reasons)),
        "online_update_applied": online_update_applied,
        "feature_extraction_cost_s": updated_prediction.feature_extraction_cost_s,
        "model_fit_cost_s": updated_prediction.model_fit_cost_s,
        "inference_cost_s": updated_prediction.inference_cost_s,
        "knowledge_records_loaded": len(history_records),
        "knowledge_corrupted_skipped": corrupted_records,
        "knowledge_incompatible_skipped": incompatible_records,
        "total_candidates_considered": len(full_candidates),
        "measured_candidates_count": len(measured_configs),
        "measured_configs": [
            cfg.to_dict() for cfg in sorted(measured_configs, key=lambda c: c.simplicity_key())
        ],
        "filtered_candidates": list(updated_prediction.filtered_candidates),
        "top_predicted_candidates": [c.to_dict() for c in updated_prediction.candidates[:10]],
        "fingerprint": updated_prediction.fingerprint.to_dict(),
    }
    return (
        baseline,
        selection,
        stage_successes,
        prediction_payload,
        validation_reserved,
        local_budget_exhausted,
    )


def _emit(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)
