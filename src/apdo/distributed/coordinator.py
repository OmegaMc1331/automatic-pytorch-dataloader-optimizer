from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any

import torch
from torch.utils.data import DataLoader

from apdo.benchmark import BatchPlan, ConfigMeasurement, StageResult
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
    RECOMMENDATION_POLICIES,
    SELECTION_METRICS,
    TIMING_PROFILES,
    VALIDATION_POLICIES,
    BenchmarkSettings,
    LoaderConfig,
)
from apdo.errors import (
    BenchmarkError,
    ConfigurationError,
    DistributedConsensusError,
    DistributedContractError,
    DistributedCoordinatorError,
    DistributedError,
    DistributedFatalError,
    DistributedTrialSpecError,
)
from apdo.lifecycle import (
    assess_representativeness,
    compare_lifecycle_projections,
    project_measurement_lifecycle,
)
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
from apdo.order import RoundOrder, balanced_orders
from apdo.profitability import ProfitabilityEstimate, estimate_profitability
from apdo.report import OptimizationResult
from apdo.resources import EnvironmentInfo, available_cpu_count, collect_environment
from apdo.search import (
    SearchCandidate,
    SearchTrace,
    build_search_trace,
    make_pruned_candidate,
    should_prune_multiworker_family,
)
from apdo.validation import (
    ValidationObservation,
    ValidationResult,
    analyze_validation,
)

from .collectives import all_gather_object, broadcast_object
from .context import DistributedContext, bootstrap_context, device_metadata, resolve_context
from .contract import (
    callable_contract,
    contract_differences,
    contract_digest,
    generator_contract,
    normalize_contract,
)
from .measurement import (
    GlobalTrial,
    aggregate_trial,
    combine_rounds,
    compare_rank_trials,
    run_local_trial,
)
from .protocol import (
    DISTRIBUTED_PROTOCOL_VERSION,
    TrialSpec,
    build_experiment_id,
    make_trial_spec,
)
from .sampler import DistributedLoaderTemplate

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
    selection_metric: str | None = None,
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
    allow_experimental_training: bool = False,
    progress: ProgressCallback | None = None,
    recommendation_policy: str = "performance",
) -> OptimizationResult:
    """Optimize a loader collectively on a user-owned single-node process group.

    ``selection_metric=None`` resolves to amortized throughput. Explicit
    ``sustained`` is rejected because per-rank steady-state windows are not one
    comparable global interval. Distributed training is experimental and needs
    ``allow_experimental_training=True``.
    """
    resolved_selection = "amortized" if selection_metric is None else selection_metric
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc)
    context = bootstrap_context(process_group=process_group)
    _consensus_stage(
        context,
        "arguments",
        lambda: _validate_arguments(
            dataloader=dataloader,
            mode=mode,
            epochs=epochs,
            training_step_factory=training_step_factory,
            training_rounds=training_rounds,
            training_validation_rounds=training_validation_rounds,
            max_training_candidates=max_training_candidates,
            validation_policy=validation_policy,
            timing_profile=timing_profile,
            selection_metric=resolved_selection,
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
            allow_experimental_training=allow_experimental_training,
            progress=progress,
            recommendation_policy=recommendation_policy,
        ),
    )
    context = _consensus_stage(
        context,
        "topology",
        lambda: resolve_context(
            backend=backend,
            device=device,
            process_group=process_group,
            local_rank=local_rank,
        ),
    )
    template = _consensus_stage(
        context,
        "dataloader",
        lambda: DistributedLoaderTemplate.from_dataloader(
            dataloader,
            context=context,
            sample_count_fn=sample_count_fn,
        ),
    )
    initial_config = _consensus_stage(
        context,
        "initial_config",
        lambda: initial_loader_config(dataloader),
    )
    plan = _consensus_stage(
        context,
        "batch_plan",
        lambda: template.plan(max_batches),
    )
    resolved_rounds = repetitions if rounds is None else rounds
    resolved_epochs = (3 if training_step_factory is not None else 1) if epochs is None else epochs
    training_epochs = resolved_epochs if mode == "training" else 1
    search_epochs = 1 if mode == "training" else resolved_epochs
    training_validation = (
        validation_rounds if training_validation_rounds is None else training_validation_rounds
    )
    effective_validation_rounds = training_validation if mode == "training" else validation_rounds
    local_contract = _consensus_stage(
        context,
        "contract_build",
        lambda: _local_contract(
            context=context,
            template=template,
            initial_config=initial_config,
            plan=plan,
            mode=mode,
            selection_metric=resolved_selection,
            allow_experimental_training=allow_experimental_training,
            device=device,
            backend=backend,
            max_ram_gb=max_ram_gb,
            epochs=epochs,
            training_step_factory=training_step_factory,
            training_rounds=training_rounds,
            training_validation_rounds=training_validation_rounds,
            max_training_candidates=max_training_candidates,
            validation_policy=validation_policy,
            timing_profile=timing_profile,
            comparability_policy=comparability_policy,
            sample_fingerprint_fn=sample_fingerprint_fn,
            warmup_runs=warmup_runs,
            repetitions=repetitions,
            rounds=rounds,
            max_batches=max_batches,
            max_workers=max_workers,
            max_total_workers=max_total_workers,
            seed=seed,
            validation=validation,
            validation_rounds=validation_rounds,
            min_improvement=min_improvement,
            time_budget_s=time_budget_s,
            search_strategy=search_strategy,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            cache_policy=cache_policy,
            cache_key=cache_key,
            cache_identity_context=cache_identity_context,
            cache_directory=cache_directory,
            sample_count_fn=sample_count_fn,
            recommendation_policy=recommendation_policy,
        ),
    )

    def settings_factory(worker_cap: int, cpu_count: int) -> BenchmarkSettings:
        return BenchmarkSettings(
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
            selection_metric=resolved_selection,
            comparability_policy=comparability_policy,
            sample_fingerprint=sample_fingerprint_fn is not None,
            search_strategy=search_strategy,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
            cache_policy=cache_policy,
            cache_key=cache_key,
            experimental_training=allow_experimental_training,
            recommendation_policy=recommendation_policy,
        )

    preflight, settings, experiment_id = _contract_consensus(
        context,
        local_contract=local_contract,
        settings_factory=settings_factory,
    )
    selection_metric = resolved_selection
    environment = _shared_environment(context)
    cpu_count = int(settings.cpu_count)
    worker_cap = int(settings.max_workers)
    if (
        max_workers is not None or max_total_workers is not None
    ) and initial_config.num_workers > worker_cap:
        raise ConfigurationError(
            "the initial configuration exceeds the strict distributed worker limit: "
            f"{initial_config.num_workers} workers per rank > {worker_cap} allowed"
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
    stage_one_configs = _coordinator_value(
        context,
        lambda: _stage_one_candidates(
            worker_counts,
            _pin_options(context.device),
            initial_config,
            cached_config,
            cache_policy,
        ),
    )
    pruned_candidates: list[SearchCandidate] = []
    global_timings: dict[LoaderConfig, dict[str, Any]] = {}
    resource_summaries: dict[LoaderConfig, dict[str, Any]] = {}

    if (
        search_strategy == "efficient"
        and not (cache_policy == "revalidate" and cached_config is not None)
        and len(stage_one_configs) > 2
    ):
        anchor_configs, remaining_stage_one = _coordinator_value(
            context,
            lambda: _split_efficient_anchors(stage_one_configs, initial_config),
        )
        _emit(progress, f"Distributed efficient search anchors: {len(anchor_configs)} candidates")
        stage_one_a, diagnostics, timings_a, res_a = _run_search_stage(
            context,
            template,
            plan,
            anchor_configs,
            phase="search_workers",
            warmup_runs=warmup_runs,
            rounds=resolved_rounds,
            epochs=search_epochs,
            training=False,
            training_step_factory=None,
            max_ram_bytes=_max_ram_bytes(max_ram_gb),
            timing_profile=timing_profile,
            selection_metric=selection_metric,
            seed=seed,
            experiment_id=experiment_id,
            fingerprint_fn=sample_fingerprint_fn,
            collect_comparability=comparability_policy != "off",
            comparability_policy=comparability_policy,
            budget=budget,
            budget_category="search",
            progress=progress,
        )
        global_timings.update(timings_a)
        resource_summaries.update(res_a)
        to_measure, pruned_stage_one = _coordinator_value(
            context,
            lambda: _screen_distributed_workers(
                stage_one_a.measurements,
                remaining_stage_one,
                global_timings=global_timings,
                selection_metric=selection_metric,
                expected_batches=plan.expected_batches * context.world_size
                if plan.expected_batches
                else None,
                planned_epochs=planned_epochs,
                planned_sessions=planned_sessions,
                budget=budget,
                initial_config=initial_config,
                validation_rounds=effective_validation_rounds,
                warmup_runs=warmup_runs,
                validation_enabled=validation,
            ),
        )
        pruned_candidates.extend(pruned_stage_one)
        if to_measure:
            _emit(progress, f"Distributed efficient search scan: {len(to_measure)} candidates")
            stage_one_b, diag_b, timings_b, res_b = _run_search_stage(
                context,
                template,
                plan,
                to_measure,
                phase="search_workers",
                warmup_runs=warmup_runs,
                rounds=resolved_rounds,
                epochs=search_epochs,
                training=False,
                training_step_factory=None,
                max_ram_bytes=_max_ram_bytes(max_ram_gb),
                timing_profile=timing_profile,
                selection_metric=selection_metric,
                seed=seed,
                experiment_id=experiment_id,
                fingerprint_fn=sample_fingerprint_fn,
                collect_comparability=comparability_policy != "off",
                comparability_policy=comparability_policy,
                budget=budget,
                budget_category="search",
                progress=progress,
            )
            diagnostics.update(diag_b)
            global_timings.update(timings_b)
            resource_summaries.update(res_b)
            stage_one = StageResult(
                stage_one_a.measurements + stage_one_b.measurements,
                stage_one_a.orders + stage_one_b.orders,
                stage_one_a.budget_exhausted or stage_one_b.budget_exhausted,
            )
        else:
            stage_one = stage_one_a
    else:
        _emit(progress, f"Distributed search stage one: {len(stage_one_configs)} candidates")
        stage_one, diagnostics, timings_1, res_1 = _run_search_stage(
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
            selection_metric=selection_metric,
            seed=seed,
            experiment_id=experiment_id,
            fingerprint_fn=sample_fingerprint_fn,
            collect_comparability=comparability_policy != "off",
            comparability_policy=comparability_policy,
            budget=budget,
            budget_category="search",
            progress=progress,
        )
        global_timings.update(timings_1)
        resource_summaries.update(res_1)
    stages: list[tuple[str, StageResult]] = [("worker_scan", stage_one)]
    stage_rounds: list[int] = [resolved_rounds]
    search_measurements = list(stage_one.measurements)

    if cache_policy == "revalidate" and cached_config is not None:
        stage_two = StageResult((), (), False)
        stage_two_diagnostics: dict[LoaderConfig, tuple[dict[str, Any], ...]] = {}
    else:
        stage_two_configs, pruned_stage_two = _coordinator_value(
            context,
            lambda: _stage_two_plan(
                stage_one.measurements,
                _pin_options(context.device),
                selection_metric,
                search_strategy,
                budget=budget,
                initial_config=initial_config,
                validation_rounds=effective_validation_rounds,
                warmup_runs=warmup_runs,
                validation_enabled=validation,
            ),
        )
        pruned_candidates.extend(pruned_stage_two)
        if not stage_two_configs:
            stage_two = StageResult((), (), stage_one.budget_exhausted)
            stage_two_diagnostics = {}
        else:
            _emit(progress, f"Distributed search stage two: {len(stage_two_configs)} candidates")
            stage_two, stage_two_diagnostics, timings_2, res_2 = _run_search_stage(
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
                selection_metric=selection_metric,
                seed=seed,
                experiment_id=experiment_id,
                fingerprint_fn=sample_fingerprint_fn,
                collect_comparability=comparability_policy != "off",
                comparability_policy=comparability_policy,
                budget=budget,
                budget_category="search",
                progress=progress,
            )
            global_timings.update(timings_2)
            resource_summaries.update(res_2)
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
        training_configs = _coordinator_value(
            context,
            lambda: _training_candidates(
                baseline=search_baseline,
                selection=search_selection,
                measurements=search_measurements,
                limit=max_training_candidates,
                selection_metric=selection_metric,
            ),
        )
        _emit(progress, f"Distributed training finalists: {len(training_configs)} candidates")
        training_stage, training_diagnostics, timings_tr, res_tr = _run_search_stage(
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
            selection_metric=selection_metric,
            seed=seed,
            experiment_id=experiment_id,
            fingerprint_fn=sample_fingerprint_fn,
            collect_comparability=comparability_policy != "off",
            comparability_policy=comparability_policy,
            budget=budget,
            budget_category="training_finalist",
            progress=progress,
        )
        stages.append(("training_finalists", training_stage))
        stage_rounds.append(training_rounds or 2)
        diagnostics.update(training_diagnostics)
        global_timings.update(timings_tr)
        resource_summaries.update(res_tr)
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
        baseline_config=initial_config,
        candidate_config=selection.selected.config,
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
        timing_profile=timing_profile,
        selection_metric=selection_metric,
        seed=seed,
        experiment_id=experiment_id,
        epochs=validation_epochs,
        training=mode == "training",
        training_step_factory=training_step_factory,
        max_ram_bytes=_max_ram_bytes(max_ram_gb),
        fingerprint_fn=sample_fingerprint_fn,
        collect_comparability=comparability_policy != "off",
        comparability_policy=comparability_policy,
        budget=budget,
        validation_reserved=validation_reserved,
        progress=progress,
    )
    global_duration = _global_duration(context, started)
    global_expected_batches = (
        plan.expected_batches * context.world_size if plan.expected_batches else None
    )
    base_proj = project_measurement_lifecycle(
        baseline_measurement,
        expected_batches=global_expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    cand_proj = project_measurement_lifecycle(
        selection.selected,
        expected_batches=global_expected_batches,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    representativeness = assess_representativeness(
        baseline_measurement,
        selection.selected,
        expected_batches=global_expected_batches,
        full_epoch=plan.full_epoch,
        planned_epochs=planned_epochs,
        baseline_projection=base_proj,
        candidate_projection=cand_proj,
    )
    lifecycle_projection_payload = compare_lifecycle_projections(
        base_proj,
        cand_proj,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    if lifecycle_projection_payload is not None:
        lifecycle_projection_payload["representativeness"] = representativeness
    else:
        lifecycle_projection_payload = {"representativeness": representativeness}

    candidate_prof = _profitability(
        baseline_measurement.summary,
        selection.selected.summary,
        validation_result,
        optimization_cost_s=global_duration,
        best_is_baseline=selection.selected.config == initial_config,
        epochs=validation_epochs,
        mode=mode,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
    final_decision = _share_final_decision(
        context,
        initial_config=initial_config,
        selection=selection,
        validation=validation_result,
        recommendation_policy=recommendation_policy,
        candidate_profitability=candidate_prof,
        representativeness=representativeness,
        candidate_resource_exceeded=bool(
            selection.selected.memory is not None and selection.selected.memory.limit_exceeded
        ),
    )
    best_config = final_decision["best_config"]
    validation_result = final_decision["validation"]
    adoption_decision = str(final_decision["adoption_decision"])
    economically_preferred_config = final_decision["economically_preferred_config"]
    if not context.is_coordinator:
        selection = replace(
            selection,
            selected=_measurement_for(candidate_measurements, final_decision["selected_config"]),
            fastest=_measurement_for(candidate_measurements, final_decision["fastest_config"]),
        )
    best_measurement = _measurement_for(candidate_measurements, best_config)
    fastest_measurement = _measurement_for(candidate_measurements, selection.fastest.config)
    final_reason = final_decision["final_reason"]
    adopted_profitability = _profitability(
        baseline_measurement.summary,
        best_measurement.summary,
        validation_result,
        optimization_cost_s=global_duration,
        best_is_baseline=best_config == initial_config,
        epochs=validation_epochs,
        mode=mode,
        planned_epochs=planned_epochs,
        planned_sessions=planned_sessions,
    )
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
        pruned_candidates=pruned_candidates,
        expected_batches=global_expected_batches,
    )
    economic_accounting = _distributed_economic_accounting(
        context=context,
        profitability=adopted_profitability,
        candidate_profitability=candidate_prof,
        optimization_wall_time_s=global_duration,
        adoption_decision=adoption_decision,
        recommendation_policy=recommendation_policy,
    )
    distributed_payload = {
        "protocol_version": DISTRIBUTED_PROTOCOL_VERSION,
        "experiment_id": experiment_id,
        "backend": context.backend,
        "world_size": context.world_size,
        "local_world_size": context.local_world_size,
        "coordinator_rank": 0,
        "this_rank": context.rank,
        "local_rank": context.local_rank,
        "device": str(context.device),
        "device_identity": context.device_identity,
        "device_identity_by_rank": preflight["device_identity_by_rank"],
        "device_metadata_by_rank": preflight.get("device_metadata_by_rank", []),
        "host_fingerprint": context.host_fingerprint,
        "single_node": bool(preflight["single_node_verified"]),
        "single_node_verified": bool(preflight["single_node_verified"]),
        "device_identity_verified": bool(preflight["device_identity_verified"]),
        "cpu_count": cpu_count,
        "cpu_count_by_rank": preflight["cpu_count_by_rank"],
        "local_rank_by_rank": preflight["local_rank_by_rank"],
        "sample_accounting": template.sample_accounting(),
        "sample_accounting_verified": template.sample_count_fn is None,
        "expected_samples_per_rank": template.expected_samples(plan.batches),
        "local_samples": template.local_samples,
        "expected_batches": template.expected_batches,
        "max_total_workers": max_total_workers,
        "workers_per_rank_limit": worker_cap,
        "total_dataloader_workers": best_config.num_workers * context.world_size,
        "global_measurement": {
            "baseline": global_timings.get(initial_config),
            "recommended": global_timings.get(best_config),
            "by_config": {cfg.describe(): dict(timing) for cfg, timing in global_timings.items()},
        },
        "resource_accounting": {
            "baseline": resource_summaries.get(initial_config),
            "recommended": resource_summaries.get(best_config),
            "by_config": {
                cfg.describe(): dict(summary) for cfg, summary in resource_summaries.items()
            },
            "constraints": {
                "max_total_workers": {
                    "limit": max_total_workers,
                    "per_rank_limit": worker_cap,
                    "enforcement": "enforceable_pre_search",
                },
                "max_ram_gb": {
                    "limit": max_ram_gb,
                    "enforcement": "advisory_sampled_per_rank",
                },
            },
        },
        "economic_accounting": economic_accounting,
        "rank_diagnostics": {
            config.describe(): [dict(item) for item in items]
            for config, items in diagnostics.items()
        },
        "validation_reserved": validation_reserved,
        "validation_global_observations": len(validation_result.observations),
        "comparability": (
            validation_result.comparability.to_dict()
            if validation_result.comparability is not None
            else None
        ),
        "comparability_policy": comparability_policy,
        "sample_fingerprint": sample_fingerprint_fn is not None,
        "measurement_window": {
            "timer": "coordinator perf_counter across synchronized collective trial boundaries",
            "global_elapsed": "coordinator wall clock from pre-trial broadcast to post-gather",
            "throughput": "global processed samples divided by coordinator wall clock",
            "sustained_assumption": "ranks start each trial after the same broadcast",
        },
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
        profitability=adopted_profitability,
        cache=cache_payload,
        distributed=distributed_payload,
        recommendation_policy=recommendation_policy,
        adoption_decision=adoption_decision,
        economically_preferred_config=economically_preferred_config,
        candidate_profitability=candidate_prof,
        lifecycle_projection=lifecycle_projection_payload,
    )
    return result


def _consensus_stage(
    context: DistributedContext,
    stage: str,
    factory: Callable[[], Any],
) -> Any:
    value = None
    error: BaseException | None = None
    try:
        value = factory()
    except DistributedFatalError:
        raise
    except BaseException as exc:
        error = exc
    envelope = {
        "rank": context.rank,
        "ok": error is None,
        "error_type": type(error).__name__ if error is not None else None,
        "error_message": _error_text(error) if error is not None else None,
    }
    states = all_gather_object(context, envelope)
    decision = None
    if context.is_coordinator:
        failures = [item for item in states if not item.get("ok")]
        if failures:
            message = "; ".join(
                f"rank {item.get('rank')}: {item.get('error_type')}: {item.get('error_message')}"
                for item in failures
            )
            decision = {"ok": False, "message": message}
        else:
            decision = {"ok": True, "message": ""}
    decision = broadcast_object(context, decision)
    if not isinstance(decision, Mapping) or not decision.get("ok"):
        message = decision.get("message") if isinstance(decision, Mapping) else ""
        raise DistributedConsensusError(f"distributed {stage} stage failed collectively: {message}")
    return value


def _error_text(error: BaseException) -> str:
    return str(error)[:4096]


def _coordinated_decision(
    context: DistributedContext,
    stage: str,
    factory: Callable[[], Any],
) -> Any:
    payload: dict[str, Any] | None = None
    if context.is_coordinator:
        try:
            value = factory()
            payload = {"ok": True, "value": value}
        except DistributedFatalError:
            raise
        except BaseException as exc:
            payload = {
                "ok": False,
                "error_type": type(exc).__name__,
                "error_message": _error_text(exc),
            }
    shared = broadcast_object(context, payload)
    if not isinstance(shared, Mapping):
        raise DistributedCoordinatorError(f"coordinator did not provide a {stage} decision")
    if not shared.get("ok"):
        raise DistributedCoordinatorError(
            f"distributed {stage} decision failed: "
            f"{shared.get('error_type')}: {shared.get('error_message')}"
        )
    return shared.get("value")


def _local_contract(
    *,
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    initial_config: LoaderConfig,
    plan: BatchPlan,
    mode: str,
    selection_metric: str,
    allow_experimental_training: bool,
    device: str | torch.device,
    backend: str | None,
    max_ram_gb: float | None,
    epochs: int | None,
    training_step_factory: Any,
    training_rounds: int | None,
    training_validation_rounds: int | None,
    max_training_candidates: int,
    validation_policy: str,
    timing_profile: str,
    comparability_policy: str,
    sample_fingerprint_fn: Any,
    warmup_runs: int,
    repetitions: int,
    rounds: int | None,
    max_batches: int | None,
    max_workers: int | None,
    max_total_workers: int | None,
    seed: int,
    validation: bool,
    validation_rounds: int,
    min_improvement: float,
    time_budget_s: float | None,
    search_strategy: str,
    planned_epochs: int | None,
    planned_sessions: int,
    cache_policy: str,
    cache_key: str | None,
    cache_identity_context: Mapping[str, Any] | None,
    cache_directory: str | None,
    sample_count_fn: Callable[[Any], int] | None,
    recommendation_policy: str = "performance",
) -> dict[str, Any]:
    return {
        "distributed_protocol": DISTRIBUTED_PROTOCOL_VERSION,
        "benchmark_protocol": BENCHMARK_PROTOCOL_VERSION,
        "backend": context.backend,
        "world_size": context.world_size,
        "local_world_size": context.local_world_size,
        "mode": mode,
        "device_type": str(context.device.type),
        "requested_device": str(device),
        "requested_backend": backend,
        "selection_metric": selection_metric,
        "allow_experimental_training": allow_experimental_training,
        "arguments": {
            "epochs": epochs,
            "training_rounds": training_rounds,
            "training_validation_rounds": training_validation_rounds,
            "max_training_candidates": max_training_candidates,
            "validation_policy": validation_policy,
            "timing_profile": timing_profile,
            "comparability_policy": comparability_policy,
            "warmup_runs": warmup_runs,
            "repetitions": repetitions,
            "rounds": rounds,
            "max_batches": max_batches,
            "max_workers": max_workers,
            "max_total_workers": max_total_workers,
            "seed": seed,
            "validation": validation,
            "validation_rounds": validation_rounds,
            "min_improvement": min_improvement,
            "time_budget_s": time_budget_s,
            "search_strategy": search_strategy,
            "planned_epochs": planned_epochs,
            "planned_sessions": planned_sessions,
            "max_ram_gb": max_ram_gb,
            "cache_policy": cache_policy,
            "cache_key": cache_key,
            "cache_directory": str(cache_directory) if cache_directory is not None else None,
            "recommendation_policy": recommendation_policy,
        },
        "initial_config": initial_config.to_dict(),
        "dataset": {
            "class": f"{type(template.dataset).__module__}.{type(template.dataset).__qualname__}",
            "size": template.dataset_size,
            "local_samples": template.local_samples,
            "total_samples": template.total_samples,
            "expected_batches": template.expected_batches,
            "batch_size": template.batch_size,
            "loader_drop_last": template.loader_drop_last,
            "sampler_drop_last": template.sampler_drop_last,
            "sampler_shuffle": template.sampler_shuffle,
            "sampler_seed": template.sampler_seed,
            "sample_accounting": template.sample_accounting(),
            "padding_samples": template.padding_samples,
            "dropped_samples": template.dropped_samples,
        },
        "plan": {
            "batches": plan.batches,
            "expected_batches": plan.expected_batches,
            "full_epoch": plan.full_epoch,
        },
        "loader_options": {
            "collate": callable_contract(template.collate_fn, "collate_fn"),
            "worker_init": callable_contract(template.worker_init_fn, "worker_init_fn"),
            "generator": generator_contract(template.generator),
            "multiprocessing_context": normalize_contract(template.multiprocessing_context),
            "timeout": float(template.timeout),
            "in_order": bool(template.in_order),
            "pin_memory_device": str(template.pin_memory_device),
        },
        "callbacks": {
            "training_step": callable_contract(training_step_factory, "training_step_factory"),
            "sample_fingerprint": callable_contract(sample_fingerprint_fn, "sample_fingerprint_fn"),
            "sample_count": callable_contract(sample_count_fn, "sample_count_fn"),
        },
        "cache_identity_context": _normalize_context(cache_identity_context),
    }


def _contract_decision(
    context: DistributedContext,
    states: Sequence[Mapping[str, Any]],
    local_contract: Mapping[str, Any],
    settings_factory: Callable[[int, int], BenchmarkSettings],
) -> dict[str, Any]:
    if not states:
        raise DistributedContractError("coordinator received no rank contract states")
    ordered = sorted(states, key=lambda item: int(item["rank"]))
    baseline = ordered[0]["contract"]
    for item in ordered[1:]:
        differences = contract_differences(baseline, item["contract"])
        if differences:
            raise DistributedContractError(
                f"ranks disagree on the collective contract at rank {item['rank']}: "
                + ", ".join(differences[:12])
            )
    preflight = _preflight_states(context, ordered)
    cpu_count = int(preflight["cpu_count"])
    worker_cap = _worker_cap(
        int(local_contract["arguments"]["max_workers"])
        if local_contract["arguments"]["max_workers"] is not None
        else None,
        int(local_contract["arguments"]["max_total_workers"])
        if local_contract["arguments"]["max_total_workers"] is not None
        else None,
        context.world_size,
        cpu_count,
    )
    settings = settings_factory(worker_cap, cpu_count)
    dataset = local_contract["dataset"]
    experiment_id = build_experiment_id(
        int(local_contract["arguments"]["seed"]),
        backend=context.backend,
        world_size=context.world_size,
        dataset_class=dataset["class"],
        dataset_size=int(dataset["size"]),
        batch_size=int(dataset["batch_size"]),
        sampler_seed=int(dataset["sampler_seed"]),
        sampler_shuffle=bool(dataset["sampler_shuffle"]),
        sampler_drop_last=bool(dataset["sampler_drop_last"]),
    )
    authoritative = {
        "local": dict(local_contract),
        "resolved": {
            "cpu_count": cpu_count,
            "worker_cap": worker_cap,
            "experiment_id": experiment_id,
            "settings": settings,
            "preflight": preflight,
        },
    }
    return {
        "contract": authoritative,
        "digest": contract_digest(authoritative["local"]),
        "preflight": preflight,
        "settings": settings,
        "experiment_id": experiment_id,
    }


def _contract_consensus(
    context: DistributedContext,
    *,
    local_contract: Mapping[str, Any],
    settings_factory: Callable[[int, int], BenchmarkSettings],
) -> tuple[dict[str, Any], BenchmarkSettings, str]:
    rank_state = {
        "rank": context.rank,
        "local_rank": context.local_rank,
        "host_fingerprint": context.host_fingerprint,
        "device_identity": context.device_identity,
        "device_metadata": device_metadata(context.device),
        "cpu_count": available_cpu_count(),
        "contract": local_contract,
    }
    states = all_gather_object(context, rank_state)
    try:
        decision = _coordinated_decision(
            context,
            "collective contract",
            lambda: _contract_decision(context, states, local_contract, settings_factory),
        )
    except DistributedCoordinatorError as exc:
        raise DistributedContractError(str(exc)) from exc
    if not isinstance(decision, Mapping):
        raise DistributedContractError("coordinator did not provide a collective contract")
    authoritative = decision.get("contract")
    if not isinstance(authoritative, Mapping):
        raise DistributedContractError("coordinator provided an invalid collective contract")
    differences = contract_differences(local_contract, authoritative.get("local", {}))
    if differences:
        raise DistributedContractError(
            "local loader/callback state differs from the coordinator contract: "
            + ", ".join(differences[:12])
        )
    return (
        dict(decision["preflight"]),
        decision["settings"],
        str(decision["experiment_id"]),
    )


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
    allow_experimental_training: bool,
    progress: ProgressCallback | None,
    recommendation_policy: str = "performance",
) -> None:
    if not isinstance(dataloader, DataLoader):
        raise ConfigurationError("distributed optimization requires a torch DataLoader")
    if mode not in BENCHMARK_MODES:
        raise ConfigurationError(f"mode must be one of {BENCHMARK_MODES}")
    if mode == "training" and not callable(training_step_factory):
        raise ConfigurationError("training mode requires a training_step_factory")
    if mode == "loader" and training_step_factory is not None:
        raise ConfigurationError("training_step_factory is only valid when mode='training'")
    if mode == "training" and not allow_experimental_training:
        raise ConfigurationError(
            "distributed training is experimental and disabled by default; pass "
            "allow_experimental_training=True only after validating your training callback"
        )
    if allow_experimental_training and mode != "training":
        raise ConfigurationError("allow_experimental_training is only valid when mode='training'")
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
    if selection_metric == "sustained":
        raise ConfigurationError(
            "distributed mode cannot aggregate per-rank steady-state windows into a "
            "comparable global sustained metric; use selection_metric='amortized' instead"
        )
    if comparability_policy not in {"off", "warn", "strict"}:
        raise ConfigurationError("comparability_policy must be 'off', 'warn', or 'strict'")
    if sample_fingerprint_fn is not None and not callable(sample_fingerprint_fn):
        raise ConfigurationError("sample_fingerprint_fn must be callable or None")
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
    if search_strategy not in ("grid", "adaptive", "efficient"):
        raise ConfigurationError(
            "distributed mode supports search_strategy='grid', 'adaptive', or 'efficient'"
        )
    if recommendation_policy not in RECOMMENDATION_POLICIES:
        raise ConfigurationError(f"recommendation_policy must be one of {RECOMMENDATION_POLICIES}")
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


def _preflight_states(
    context: DistributedContext,
    states: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not states:
        raise DistributedContractError("coordinator received no rank preflight states")
    host_fingerprints = {str(state.get("host_fingerprint") or "") for state in states}
    if len(host_fingerprints) != 1:
        raise DistributedContractError(
            "multi-node process groups are not supported; ranks report different host fingerprints"
        )
    local_ranks = [int(state["local_rank"]) for state in states]
    if len(set(local_ranks)) != len(local_ranks):
        raise DistributedContractError(
            "local_rank values must be unique within the single-node process group; got "
            f"{local_ranks}"
        )
    cpu_counts = [int(state["cpu_count"]) for state in states]
    device_identities = [state.get("device_identity") for state in states]
    device_identity_verified = True
    if context.backend == "nccl":
        if any(identity is None for identity in device_identities):
            device_identity_verified = False
        elif len(set(str(identity) for identity in device_identities)) != len(device_identities):
            raise DistributedContractError(
                "multiple NCCL ranks resolve to the same physical CUDA device; assign a "
                "distinct device or set CUDA_VISIBLE_DEVICES per rank"
            )
    contract = states[0]["contract"]
    return {
        "dataset_class": contract["dataset"]["class"],
        "cpu_count": min(cpu_counts),
        "cpu_count_by_rank": cpu_counts,
        "local_rank_by_rank": local_ranks,
        "device_identity_by_rank": [
            str(item) if item is not None else None for item in device_identities
        ],
        "device_metadata_by_rank": [
            dict(state["device_metadata"])
            if isinstance(state.get("device_metadata"), Mapping)
            else {"device": None, "name": None, "total_memory_bytes": None, "identity": None}
            for state in states
        ],
        "device_identity_verified": device_identity_verified,
        "single_node_verified": len(host_fingerprints) == 1,
        "host_fingerprint": states[0].get("host_fingerprint"),
        "contract_digest": contract_digest(contract),
    }


def _shared_environment(context: DistributedContext) -> EnvironmentInfo:
    environment = _coordinated_decision(context, "environment", collect_environment)
    if not isinstance(environment, EnvironmentInfo):
        raise DistributedCoordinatorError("coordinator did not provide environment information")
    return environment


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

    def factory() -> dict[str, Any]:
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
        return {
            "policy": cache_policy,
            "hit": hit,
            "reason": reason,
            "key": cache_key or identity,
            "identity": identity,
            "config": config.to_dict() if config is not None else None,
        }

    payload = _coordinated_decision(context, "cache", factory)
    if not isinstance(payload, Mapping):
        raise DistributedCoordinatorError("coordinator did not provide cache state")
    payload = dict(payload)
    config = _cache_config(payload.get("config"))
    cache = ConfigCache(cache_directory) if context.is_coordinator else None
    return _CacheState(
        payload=payload,
        cache=cache,
        identity=str(payload.get("identity") or ""),
        config=config,
    )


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


def _coordinator_value(context: DistributedContext, factory: Callable[[], Any]) -> Any:
    return _coordinated_decision(context, "coordinator value", factory)


def _stage_one_candidates(
    worker_counts: Sequence[int],
    pin_options: Sequence[bool],
    initial_config: LoaderConfig,
    cached_config: LoaderConfig | None,
    cache_policy: str,
) -> list[LoaderConfig]:
    configs = _stage_one_configs(worker_counts, pin_options, initial_config)
    if cached_config is not None and cached_config not in configs:
        configs.insert(1, cached_config)
    if cached_config is not None and cache_policy == "revalidate":
        configs = _deduplicate((initial_config, cached_config))
    return list(configs)


def _split_efficient_anchors(
    stage_one_configs: Sequence[LoaderConfig],
    initial_config: LoaderConfig,
) -> tuple[list[LoaderConfig], list[LoaderConfig]]:
    anchors: list[LoaderConfig] = []
    for cfg in stage_one_configs:
        if (cfg == initial_config or cfg.num_workers == 0) and cfg not in anchors:
            anchors.append(cfg)
    for cfg in stage_one_configs:
        if cfg.num_workers > 0 and cfg not in anchors:
            anchors.append(cfg)
            break
    remaining = [cfg for cfg in stage_one_configs if cfg not in anchors]
    return anchors, remaining


def _screen_distributed_workers(
    anchor_measurements: Sequence[ConfigMeasurement],
    remaining: Sequence[LoaderConfig],
    *,
    global_timings: Mapping[LoaderConfig, Mapping[str, Any]],
    selection_metric: str,
    expected_batches: int | None,
    planned_epochs: int | None,
    planned_sessions: int,
    budget: BudgetController | None,
    initial_config: LoaderConfig,
    validation_rounds: int,
    warmup_runs: int,
    validation_enabled: bool,
) -> tuple[list[LoaderConfig], list[SearchCandidate]]:
    if not remaining:
        return [], []
    imbalances = [
        float(t["rank_imbalance_ratio"])
        for t in global_timings.values()
        if t.get("rank_imbalance_ratio") is not None
    ]
    severe_imbalance = any(ratio >= 1.5 for ratio in imbalances)
    prune_multi = False
    prune_detail = ""
    if not severe_imbalance:
        prune_multi, prune_detail = should_prune_multiworker_family(
            anchor_measurements,
            selection_metric=selection_metric,
            expected_batches=expected_batches,
            planned_epochs=planned_epochs,
            planned_sessions=planned_sessions,
        )
    to_measure: list[LoaderConfig] = []
    pruned: list[SearchCandidate] = []
    for cfg in remaining:
        if prune_multi and cfg.num_workers > 1:
            pruned.append(
                make_pruned_candidate(
                    cfg,
                    phase="search_workers",
                    pruning_reason="dominated_with_margin",
                    detail=prune_detail,
                    selection_metric=selection_metric,
                    estimated_cost_s=(
                        budget.estimate_trial_cost(cfg) if budget is not None else None
                    ),
                )
            )
            continue
        if (
            budget is not None
            and budget.budget_s is not None
            and validation_enabled
            and cfg != initial_config
        ):
            val_est = budget.estimate_pair_validation_cost(
                initial_config,
                cfg,
                validation_rounds=validation_rounds,
                warmup_runs=warmup_runs,
            )
            trial_est = budget.estimate_trial_cost(cfg) or budget.estimated_next_trial_s or 0.0
            remaining_s = budget.remaining_s or 0.0
            if val_est > 0.0 and remaining_s < (val_est + trial_est):
                pruned.append(
                    make_pruned_candidate(
                        cfg,
                        phase="search_workers",
                        pruning_reason="insufficient_budget",
                        detail=(
                            "remaining global budget reserved for independent validation "
                            f"({val_est:.2f} s estimated)"
                        ),
                        selection_metric=selection_metric,
                        estimated_cost_s=trial_est,
                    )
                )
                continue
        to_measure.append(cfg)
    return to_measure, pruned


def _stage_two_plan(
    measurements: Sequence[ConfigMeasurement],
    pin_options: Sequence[bool],
    selection_metric: str,
    search_strategy: str,
    *,
    budget: BudgetController | None,
    initial_config: LoaderConfig,
    validation_rounds: int,
    warmup_runs: int,
    validation_enabled: bool,
) -> tuple[list[LoaderConfig], list[SearchCandidate]]:
    candidates = _stage_two_candidates(measurements, pin_options, selection_metric, search_strategy)
    if search_strategy != "efficient":
        return candidates, []
    measured_set = {m.config for m in measurements}
    candidates = [cfg for cfg in candidates if cfg not in measured_set]
    if not candidates:
        return [], []
    if budget is None or budget.budget_s is None or not validation_enabled:
        return candidates, []
    selected: list[LoaderConfig] = []
    pruned: list[SearchCandidate] = []
    for cfg in candidates:
        val_est = budget.estimate_pair_validation_cost(
            initial_config,
            cfg,
            validation_rounds=validation_rounds,
            warmup_runs=warmup_runs,
        )
        trial_est = budget.estimate_trial_cost(cfg) or budget.estimated_next_trial_s or 0.0
        remaining_s = budget.remaining_s or 0.0
        if val_est > 0.0 and remaining_s < (val_est + trial_est):
            pruned.append(
                make_pruned_candidate(
                    cfg,
                    phase="search_flags",
                    pruning_reason="insufficient_budget",
                    detail=(
                        "remaining global budget reserved for independent validation "
                        f"({val_est:.2f} s estimated)"
                    ),
                    selection_metric=selection_metric,
                    estimated_cost_s=trial_est,
                )
            )
            continue
        selected.append(cfg)
    return selected, pruned


def _stage_two_candidates(
    measurements: Sequence[ConfigMeasurement],
    pin_options: Sequence[bool],
    selection_metric: str,
    search_strategy: str,
) -> list[LoaderConfig]:
    finalist_workers = _finalist_workers(
        measurements,
        selection_metric,
        limit=1 if search_strategy in {"adaptive", "efficient"} else 2,
    )
    return _flag_configs(finalist_workers, pin_options)


def _distributed_economic_accounting(
    *,
    context: DistributedContext,
    profitability: ProfitabilityEstimate,
    candidate_profitability: ProfitabilityEstimate,
    optimization_wall_time_s: float,
    adoption_decision: str,
    recommendation_policy: str,
) -> dict[str, Any]:
    is_gpu = context.backend == "nccl" or context.device.type == "cuda"
    world = context.world_size
    gross_wall = profitability.gross_future_savings_s
    net_wall = profitability.net_savings_s
    cand_gross_wall = candidate_profitability.gross_future_savings_s
    cand_net_wall = candidate_profitability.net_savings_s
    allocated_gpu_opt = optimization_wall_time_s * world if is_gpu else None
    allocated_gpu_gross = (gross_wall * world) if (is_gpu and gross_wall is not None) else None
    allocated_gpu_net = (net_wall * world) if (is_gpu and net_wall is not None) else None
    return {
        "recommendation_policy": recommendation_policy,
        "adoption_decision": adoption_decision,
        "world_size": world,
        "scope": profitability.scope,
        "wall_clock": {
            "optimization_wall_time_s": optimization_wall_time_s,
            "gross_wall_clock_savings_s": gross_wall,
            "net_wall_clock_savings_s": net_wall,
            "conservative_net_wall_clock_savings_s": profitability.conservative_net_savings_s,
            "counterfactual_candidate_gross_savings_s": cand_gross_wall,
            "counterfactual_candidate_net_savings_s": cand_net_wall,
            "note": (
                "Wall-clock savings subtract total optimization wall time once; "
                "optimization time is never multiplied by world_size for wall-clock economics."
            ),
        },
        "gpu_resource_time": {
            "available": is_gpu,
            "allocated_gpu_seconds_optimization": allocated_gpu_opt,
            "allocated_gpu_seconds_gross_savings": allocated_gpu_gross,
            "allocated_gpu_seconds_net_savings": allocated_gpu_net,
            "caveat": (
                "Allocated GPU-seconds equal wall-clock duration multiplied by reserved "
                "GPU count (world_size). They measure reserved device allocation time, "
                "not active GPU compute utilization or financial cost."
            ),
        },
    }


def _share_final_decision(
    context: DistributedContext,
    *,
    initial_config: LoaderConfig,
    selection: Any,
    validation: ValidationResult,
    recommendation_policy: str = "performance",
    candidate_profitability: ProfitabilityEstimate | None = None,
    representativeness: Mapping[str, Any] | None = None,
    candidate_resource_exceeded: bool = False,
) -> dict[str, Any]:
    def factory() -> dict[str, Any]:
        cand_config = selection.selected.config
        if cand_config == initial_config:
            best_config = initial_config
            adoption_decision = "retained_baseline_selected"
            econ_preferred: LoaderConfig | None = initial_config
            reason = _final_reason(initial_config, selection, validation)
        elif validation.status != "confirmed":
            best_config = initial_config
            adoption_decision = "retained_not_confirmed"
            econ_preferred = None
            reason = _final_reason(initial_config, selection, validation)
        elif recommendation_policy == "profitable":
            rep_ok = (
                bool(representativeness.get("representative_for_economics", False))
                if representativeness is not None
                else False
            )
            if candidate_resource_exceeded:
                best_config = initial_config
                adoption_decision = "retained_resource_constraint"
                econ_preferred = initial_config
                reason = (
                    f"{validation.reason} However, the validated candidate exceeded a "
                    "resource limit, so the initial configuration is retained under "
                    "recommendation_policy='profitable'."
                )
            elif not rep_ok:
                best_config = initial_config
                adoption_decision = "retained_insufficient_economic_data"
                econ_preferred = None
                issues = (
                    list(representativeness.get("issues", ()))
                    if representativeness is not None
                    else []
                )
                reason = (
                    f"{validation.reason} However, the measured window is not representative "
                    f"for full-epoch economic adoption ({', '.join(issues) or 'capped window'}); "
                    "the initial configuration is retained under "
                    "recommendation_policy='profitable'."
                )
            elif (
                candidate_profitability is not None
                and candidate_profitability.status == "profitable"
                and (candidate_profitability.conservative_net_savings_s or 0.0) > 0.0
            ):
                best_config = cand_config
                adoption_decision = "adopted"
                econ_preferred = cand_config
                reason = (
                    f"{validation.reason} Projected conservative net wall-clock savings "
                    f"({candidate_profitability.conservative_net_savings_s:.2f} s) are positive "
                    "over the declared horizon; the validated candidate is adopted."
                )
            elif candidate_profitability is not None and candidate_profitability.status in {
                "not_profitable",
                "uncertain",
            }:
                best_config = initial_config
                adoption_decision = "retained_unprofitable"
                econ_preferred = initial_config
                reason = (
                    f"{validation.reason} However, projected distributed profitability is "
                    f"{candidate_profitability.status} ({candidate_profitability.reason}); "
                    "the initial configuration is retained under "
                    "recommendation_policy='profitable'."
                )
            else:
                best_config = initial_config
                adoption_decision = "retained_insufficient_economic_data"
                econ_preferred = None
                reason = (
                    f"{validation.reason} However, sufficient global economic data is "
                    "unavailable to verify net profitability; the initial configuration is "
                    "retained under recommendation_policy='profitable'."
                )
        else:
            best_config = cand_config
            adoption_decision = "adopted"
            econ_preferred = (
                cand_config
                if candidate_profitability is not None
                and candidate_profitability.status == "profitable"
                else None
            )
            reason = _final_reason(initial_config, selection, validation)
        return {
            "best_config": best_config,
            "selected_config": cand_config,
            "fastest_config": selection.fastest.config,
            "validation": validation,
            "final_reason": reason,
            "adoption_decision": adoption_decision,
            "economically_preferred_config": econ_preferred,
        }

    payload = _coordinated_decision(context, "final decision", factory)
    if not isinstance(payload, dict):
        raise DistributedCoordinatorError(
            "coordinator did not provide the final distributed decision"
        )
    required = (
        "best_config",
        "selected_config",
        "fastest_config",
        "validation",
        "final_reason",
        "adoption_decision",
        "economically_preferred_config",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise DistributedCoordinatorError(
            "coordinator final decision is missing fields: " + ", ".join(missing)
        )
    if not isinstance(payload["best_config"], LoaderConfig) or not isinstance(
        payload["validation"], ValidationResult
    ):
        raise DistributedCoordinatorError("coordinator final decision has invalid types")
    return payload


def _share_trial_spec(context: DistributedContext, **kwargs: Any) -> TrialSpec:
    try:
        spec = _coordinated_decision(
            context,
            "trial specification",
            lambda: make_trial_spec(**kwargs),
        )
    except DistributedCoordinatorError as exc:
        raise DistributedTrialSpecError(str(exc)) from exc
    if not isinstance(spec, TrialSpec):
        raise DistributedTrialSpecError("coordinator provided an invalid trial specification")
    return spec


def _share_orders(
    context: DistributedContext,
    orders: Sequence[RoundOrder],
) -> list[RoundOrder]:
    payload = _coordinated_decision(
        context,
        "trial schedule",
        lambda: [order.to_dict() for order in orders],
    )
    if not isinstance(payload, list):
        raise DistributedCoordinatorError(
            "coordinator did not provide a distributed trial schedule"
        )
    result: list[RoundOrder] = []
    for item in payload:
        if not isinstance(item, Mapping):
            raise DistributedCoordinatorError("distributed trial schedule entries must be objects")
        configs = item.get("configs")
        if not isinstance(configs, list):
            raise DistributedCoordinatorError("distributed trial schedule configs must be a list")
        result.append(
            RoundOrder(
                phase=str(item["phase"]),
                round_index=int(item["round_index"]),
                configs=tuple(_loader_config_from_mapping(config) for config in configs),
                measured=bool(item.get("measured", True)),
            )
        )
    return result


def _loader_config_from_mapping(value: Any) -> LoaderConfig:
    if not isinstance(value, Mapping):
        raise DistributedError("distributed loader configuration must be an object")
    return LoaderConfig(
        num_workers=int(value.get("num_workers", 0)),
        pin_memory=bool(value.get("pin_memory", False)),
        prefetch_factor=value.get("prefetch_factor"),
        persistent_workers=bool(value.get("persistent_workers", False)),
    )


def _share_pairs(
    context: DistributedContext,
    pairs: Sequence[tuple[LoaderConfig, LoaderConfig]],
) -> list[tuple[LoaderConfig, LoaderConfig]]:
    payload = _coordinated_decision(
        context,
        "validation schedule",
        lambda: [[left.to_dict(), right.to_dict()] for left, right in pairs],
    )
    if not isinstance(payload, list):
        raise DistributedCoordinatorError(
            "coordinator did not provide a distributed validation schedule"
        )
    result: list[tuple[LoaderConfig, LoaderConfig]] = []
    for item in payload:
        if not isinstance(item, list) or len(item) != 2:
            raise DistributedCoordinatorError(
                "distributed validation schedule entries must be pairs"
            )
        result.append(
            (
                _loader_config_from_mapping(item[0]),
                _loader_config_from_mapping(item[1]),
            )
        )
    return result


def _validation_pair_schedule(
    *,
    baseline: LoaderConfig,
    candidate: LoaderConfig,
    warmup_runs: int,
    validation_rounds: int,
) -> tuple[list[tuple[LoaderConfig, LoaderConfig]], list[tuple[LoaderConfig, LoaderConfig]]]:
    warmup: list[tuple[LoaderConfig, LoaderConfig]] = []
    for index in range(warmup_runs):
        pair = (baseline, candidate)
        if index % 2:
            pair = (candidate, baseline)
        warmup.append(pair)
    measured: list[tuple[LoaderConfig, LoaderConfig]] = []
    for index in range(validation_rounds):
        pair = (baseline, candidate)
        if index % 2:
            pair = (candidate, baseline)
        measured.append(pair)
    return warmup, measured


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
    selection_metric: str,
    seed: int,
    experiment_id: str,
    fingerprint_fn: Any,
    collect_comparability: bool,
    comparability_policy: str,
    budget: BudgetController | None,
    budget_category: str,
    progress: ProgressCallback | None,
) -> tuple[
    StageResult,
    dict[LoaderConfig, tuple[dict[str, Any], ...]],
    dict[LoaderConfig, dict[str, Any]],
    dict[LoaderConfig, dict[str, Any]],
]:
    active = list(configs)
    trials: dict[LoaderConfig, list[GlobalTrial]] = {}
    failures: dict[LoaderConfig, ConfigMeasurement] = {}
    diagnostics: dict[LoaderConfig, tuple[dict[str, Any], ...]] = {}
    global_timings: dict[LoaderConfig, dict[str, Any]] = {}
    resource_summaries: dict[LoaderConfig, dict[str, Any]] = {}
    orders: list[RoundOrder] = []
    budget_exhausted = False
    warmup_orders = _share_orders(
        context,
        balanced_orders(active, warmup_runs, seed=seed, phase=phase, measured=False)
        if context.is_coordinator
        else (),
    )
    measured_orders = _share_orders(
        context,
        balanced_orders(active, rounds, seed=seed, phase=phase, measured=True)
        if context.is_coordinator
        else (),
    )

    for order in warmup_orders:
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
            spec = _share_trial_spec(
                context,
                experiment_id=experiment_id,
                phase=phase,
                round_index=order.round_index,
                position=len(executed),
                config=config,
                epochs=epochs,
                training=training,
                seed=seed,
                expected_batches=plan.batches,
                timing_profile=timing_profile,
                selection_metric=selection_metric,
                expected_contributions=context.world_size,
                comparability_policy=comparability_policy,
                fingerprint_required=fingerprint_fn is not None,
                expected_samples_per_rank=template.expected_samples(plan.batches),
            )
            trial = _run_global_trial(
                context,
                template,
                plan,
                spec,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=collect_comparability,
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

    for order in measured_orders:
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
            spec = _share_trial_spec(
                context,
                experiment_id=experiment_id,
                phase=phase,
                round_index=order.round_index,
                position=len(executed),
                config=config,
                epochs=epochs,
                training=training,
                seed=seed,
                expected_batches=plan.batches,
                timing_profile=timing_profile,
                selection_metric=selection_metric,
                expected_contributions=context.world_size,
                comparability_policy=comparability_policy,
                fingerprint_required=fingerprint_fn is not None,
                expected_samples_per_rank=template.expected_samples(plan.batches),
            )
            trial = _run_global_trial(
                context,
                template,
                plan,
                spec,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=collect_comparability,
                budget=budget,
                budget_category=budget_category,
            )
            executed.append(config)
            diagnostics[config] = trial.rank_diagnostics
            if trial.measurement.succeeded:
                trials.setdefault(config, []).append(trial)
                if trial.global_timing:
                    global_timings[config] = trial.global_timing
                if trial.resource_summary:
                    resource_summaries[config] = trial.resource_summary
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
        global_timings,
        resource_summaries,
    )


def _run_global_trial(
    context: DistributedContext,
    template: DistributedLoaderTemplate,
    plan: BatchPlan,
    spec: TrialSpec,
    *,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    fingerprint_fn: Any,
    collect_comparability: bool,
    budget: BudgetController | None,
    budget_category: str,
) -> GlobalTrial:
    if context.is_coordinator:
        start = time.perf_counter()
        broadcast_object(context, {"start": spec.trial_id})
    else:
        broadcast_object(context, None)
        start = time.perf_counter()
    local = run_local_trial(
        template,
        spec.config,
        plan=plan,
        device=context.device,
        epochs=spec.epochs,
        epoch_base=spec.epoch_base,
        seed=spec.local_seed(context.rank),
        training_step_factory=training_step_factory if spec.training else None,
        max_ram_bytes=max_ram_bytes,
        timing_profile=spec.timing_profile,
        mode="training" if spec.training else "loader",
        fingerprint_fn=fingerprint_fn,
        collect_comparability=collect_comparability,
        spec=spec,
    )
    collected = all_gather_object(context, local)
    global_elapsed = time.perf_counter() - start if context.is_coordinator else None
    shared_elapsed = broadcast_object(context, global_elapsed)
    if not isinstance(shared_elapsed, float | int) or float(shared_elapsed) <= 0.0:
        raise DistributedError("coordinator did not provide a valid global trial duration")
    duration = float(shared_elapsed)
    if context.is_coordinator and budget is not None:
        budget.note_trial(duration, budget_category, config=spec.config)
        budget.category_elapsed_s[budget_category] = (
            budget.category_elapsed_s.get(budget_category, 0.0) + duration
        )
    return aggregate_trial(
        context,
        tuple(collected),
        spec.config,
        phase=spec.phase,
        round_index=spec.round_index,
        position=spec.position,
        epochs=spec.epochs,
        training=spec.training,
        timing_profile=spec.timing_profile,
        spec=spec,
        global_elapsed_s=duration,
    )


def _budget_allows(
    context: DistributedContext,
    budget: BudgetController | None,
    category: str,
    *,
    progress: ProgressCallback | None,
) -> tuple[bool, bool]:
    def factory() -> dict[str, Any]:
        if budget is None:
            return {"allowed": True, "exhausted": False, "state": {}}
        allowed = budget.can_start(category, budget.estimated_next_trial_s or 0.0)
        if not allowed:
            budget.mark_skipped()
            _emit(progress, "Global time budget blocked the next distributed trial")
        return {
            "allowed": allowed,
            "exhausted": budget.expired(),
            "state": budget.to_dict(),
        }

    payload = _coordinated_decision(context, "budget", factory)
    if not isinstance(payload, Mapping):
        raise DistributedCoordinatorError("coordinator did not provide budget state")
    return bool(payload.get("allowed", False)), bool(payload.get("exhausted", False))


def _reserve_validation(
    context: DistributedContext,
    budget: BudgetController | None,
    baseline: ConfigMeasurement,
    *,
    baseline_config: LoaderConfig | None = None,
    candidate_config: LoaderConfig | None = None,
    validation_rounds: int,
    warmup_runs: int,
    enabled: bool,
) -> tuple[bool, dict[str, Any]]:
    def factory() -> dict[str, Any]:
        if budget is None:
            return {"reserved": True, "budget": {}}
        if not enabled:
            return {"reserved": True, "budget": budget.to_dict()}
        if baseline_config is not None and candidate_config is not None:
            amount = budget.estimate_pair_validation_cost(
                baseline_config,
                candidate_config,
                validation_rounds=validation_rounds,
                warmup_runs=warmup_runs,
            )
        else:
            per_trial_s = budget.estimated_next_trial_s or (
                baseline.summary.median_total_elapsed_s if baseline.summary is not None else None
            )
            amount = estimate_validation_budget(
                per_trial_s,
                validation_rounds=validation_rounds,
                warmup_runs=warmup_runs,
            )
        reserved = budget.reserve_validation(amount)
        return {"reserved": reserved, "budget": budget.to_dict()}

    payload = _coordinated_decision(context, "validation reservation", factory)
    if not isinstance(payload, Mapping):
        raise DistributedCoordinatorError("coordinator did not provide budget reservation")
    return bool(payload.get("reserved")), dict(payload.get("budget") or {})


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
    experiment_id: str,
    epochs: int,
    training: bool,
    training_step_factory: Any,
    max_ram_bytes: int | None,
    fingerprint_fn: Any,
    collect_comparability: bool,
    comparability_policy: str,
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
            comparability_policy=comparability_policy,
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
            comparability_policy=comparability_policy,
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
            comparability_policy=comparability_policy,
            planned_pairs=validation_rounds,
            validation_incomplete=True,
        )
        return result, ()

    baseline_passes: dict[int, Any] = {}
    candidate_passes: dict[int, Any] = {}
    baseline_trials: dict[int, GlobalTrial] = {}
    candidate_trials: dict[int, GlobalTrial] = {}
    failures: list[str] = []
    orders: list[RoundOrder] = []
    incomplete = False
    warmup_pairs, measured_pairs = _validation_pair_schedule(
        baseline=baseline_config,
        candidate=candidate_config,
        warmup_runs=warmup_runs,
        validation_rounds=validation_rounds,
    )
    warmup_pairs = _share_pairs(context, warmup_pairs if context.is_coordinator else ())
    measured_pairs = _share_pairs(context, measured_pairs if context.is_coordinator else ())

    for warmup_index, pair in enumerate(warmup_pairs):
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
            spec = _share_trial_spec(
                context,
                experiment_id=experiment_id,
                phase="validation_warmup",
                round_index=warmup_index,
                position=position,
                config=config,
                epochs=epochs,
                training=training,
                seed=seed,
                expected_batches=plan.batches,
                timing_profile=timing_profile,
                selection_metric=selection_metric,
                expected_contributions=context.world_size,
                comparability_policy=comparability_policy,
                fingerprint_required=fingerprint_fn is not None,
                expected_samples_per_rank=template.expected_samples(plan.batches),
            )
            trial = _run_global_trial(
                context,
                template,
                plan,
                spec,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=collect_comparability,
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

    for round_index, pair in enumerate(measured_pairs):
        if incomplete:
            break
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
            spec = _share_trial_spec(
                context,
                experiment_id=experiment_id,
                phase="validation",
                round_index=round_index,
                position=position,
                config=config,
                epochs=epochs,
                training=training,
                seed=seed,
                expected_batches=plan.batches,
                timing_profile=timing_profile,
                selection_metric=selection_metric,
                expected_contributions=context.world_size,
                comparability_policy=comparability_policy,
                fingerprint_required=fingerprint_fn is not None,
                expected_samples_per_rank=template.expected_samples(plan.batches),
            )
            trial = _run_global_trial(
                context,
                template,
                plan,
                spec,
                training_step_factory=training_step_factory,
                max_ram_bytes=max_ram_bytes,
                fingerprint_fn=fingerprint_fn,
                collect_comparability=collect_comparability,
                budget=budget,
                budget_category="validation",
            )
            executed.append(config)
            if trial.measurement.succeeded:
                if trial.measurement.passes:
                    if config == baseline_config:
                        baseline_passes[round_index] = trial.measurement.passes[0]
                        baseline_trials[round_index] = trial
                    else:
                        candidate_passes[round_index] = trial.measurement.passes[0]
                        candidate_trials[round_index] = trial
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
    comparability = (
        compare_rank_trials(
            baseline_trials,
            candidate_trials,
            world_size=context.world_size,
            fingerprint_fn_present=fingerprint_fn is not None,
        )
        if collect_comparability
        else None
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
        comparability=comparability,
        comparability_policy=comparability_policy,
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
    def factory() -> dict[str, Any]:
        payload = dict(state.payload)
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
        return payload

    payload = _coordinated_decision(context, "cache write", factory)
    if not isinstance(payload, Mapping):
        raise DistributedCoordinatorError("coordinator did not provide final cache state")
    return dict(payload)


def _budget_state(
    context: DistributedContext,
    budget: BudgetController | None,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    payload = _coordinated_decision(
        context,
        "budget result",
        lambda: budget.to_dict() if budget is not None else dict(fallback),
    )
    if not isinstance(payload, Mapping):
        raise DistributedCoordinatorError("coordinator did not provide budget results")
    return dict(payload)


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
        "Distributed throughput uses global processed samples divided by the coordinator's "
        "wall clock across synchronized collective trial boundaries. Local throughputs "
        "are never summed."
    )
    warnings.append(
        "Process-group creation, device placement, and DDP state are managed by the caller. "
        "APDO measures loader behavior on the user-owned process group."
    )
    warnings.append(
        "Distributed sustained throughput is unavailable because per-rank steady-state "
        "windows do not share one global interval; selection uses amortized throughput."
    )
    if comparability_policy != "off":
        warnings.append(
            "Distributed comparability is checked per rank for matching round indexes. "
            "Strict confirmation requires batch structure and sample fingerprints on every "
            "rank; without a fingerprint function only structure and counts are verified."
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
            "Distributed training mode is experimental. It executes the explicit "
            "training_step_factory and assumes every rank and trial receives independent "
            "fresh model, optimizer, and environment state."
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
        distributed=True,
    )


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is None:
        return
    try:
        progress(message)
    except Exception:
        return
