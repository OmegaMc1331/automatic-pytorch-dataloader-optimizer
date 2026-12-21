from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.qualify_distributed import _fingerprint


def test_fingerprint_handles_nested_batches_without_numpy() -> None:
    import torch

    first = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    second = torch.arange(4, dtype=torch.float32)
    assert _fingerprint(first) == _fingerprint(first.clone())
    assert _fingerprint([first, second]) == _fingerprint([first.clone(), second.clone()])


def test_fingerprint_rejects_numpy_import(monkeypatch) -> None:
    import torch

    monkeypatch.setitem(sys.modules, "numpy", None)
    assert len(_fingerprint(torch.ones(4))) == 64


def test_api_snapshot_matches_documented_signatures(tmp_path: Path) -> None:
    script = """
import inspect
import json
import apdo
from apdo import distributed

payload = {
    "benchmark_protocol": apdo.BENCHMARK_PROTOCOL_VERSION,
    "distributed_protocol": distributed.DISTRIBUTED_PROTOCOL_VERSION,
    "top_level_all": list(apdo.__all__),
    "distributed_all": list(distributed.__all__),
    "optimize": list(inspect.signature(apdo.optimize).parameters),
    "optimize_distributed": list(
        inspect.signature(distributed.optimize_distributed).parameters
    ),
    "evaluate_stability": list(inspect.signature(apdo.evaluate_stability).parameters),
    "resolve_context": list(inspect.signature(distributed.resolve_context).parameters),
}
for name in apdo.__all__:
    getattr(apdo, name)
for name in distributed.__all__:
    getattr(distributed, name)
print(json.dumps(payload, sort_keys=True))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["benchmark_protocol"] == "6.0"
    assert payload["distributed_protocol"] == "1.5"
    assert payload["top_level_all"] == [
        "BENCHMARK_PROTOCOL_VERSION",
        "CACHE_POLICIES",
        "EARLY_STOP_REASONS",
        "PRUNING_REASONS",
        "RECOMMENDATION_POLICIES",
        "SEARCH_STRATEGIES",
        "VALIDATION_STATUSES",
        "WORKLOAD_CLASSES",
        "ApdoError",
        "BenchmarkError",
        "BenchmarkSettings",
        "BatchObservations",
        "BudgetController",
        "BudgetExhausted",
        "COMPARABILITY_POLICIES",
        "CacheEntry",
        "ComparabilityResult",
        "ConfigCache",
        "ConfigMeasurement",
        "ConfigurationError",
        "CycleMetrics",
        "DatasetError",
        "EarlyStopDecision",
        "FingerprintError",
        "FullEpochProjection",
        "IntegrationError",
        "IntegrationUnavailableError",
        "UnsupportedIntegrationError",
        "EnvironmentInfo",
        "GpuInfo",
        "LoaderConfig",
        "LoaderFactory",
        "LoaderSource",
        "LoaderTemplate",
        "MemoryLimitExceeded",
        "MetricsSummary",
        "OptimizationResult",
        "ProfitabilityEstimate",
        "RoundMeasurement",
        "ReproducibilityInfo",
        "RoundOrder",
        "SELECTION_METRICS",
        "SearchTrace",
        "TIMING_PROFILES",
        "TrainingStepFactory",
        "ValidationObservation",
        "ValidationResult",
        "WorkloadDiagnostic",
        "StabilityReport",
        "StabilityRun",
        "StabilitySummary",
        "__version__",
        "BOTTLENECK_CLASSES",
        "PROFILER_SCHEMA_VERSION",
        "BatchLatencyStats",
        "BottleneckFinding",
        "BottleneckReport",
        "LifecycleBreakdown",
        "PipelineTimeline",
        "ProfileComparison",
        "ProfileMetrics",
        "ProfileRecommendation",
        "ProfileResult",
        "ResourceSummary",
        "StageBreakdown",
        "compare_measurements",
        "compare_profiles",
        "evaluate_stability",
        "instrument_collate",
        "instrument_dataset",
        "instrument_transform",
        "optimize",
        "profile",
        "FINGERPRINT_SCHEMA_VERSION",
        "KNOWLEDGE_POLICIES",
        "KNOWLEDGE_STORE_SCHEMA_VERSION",
        "MODEL_SCHEMA_VERSION",
        "PREDICTION_SCHEMA_VERSION",
        "PREDICTIVE_MODEL_KINDS",
        "BoostedTreePerformanceModel",
        "CandidatePrediction",
        "HeuristicRanker",
        "HybridPredictiveModel",
        "ImportReport",
        "KnowledgeRecord",
        "KnowledgeStore",
        "KnowledgeStoreSummary",
        "PredictionResult",
        "PredictionUncertainty",
        "RidgePerformanceModel",
        "WorkloadFingerprint",
        "extract_fingerprint_from_profile",
        "predict_configurations",
        "DRIFT_DETECTORS",
        "DRIFT_EVENT_TYPES",
        "RUNTIME_MODES",
        "RUNTIME_SCHEMA_VERSION",
        "RUNTIME_STATES",
        "STOCHASTIC_POLICIES",
        "AdaptationEconomicDecision",
        "DriftEvent",
        "DriftObservation",
        "EpochLoaderManager",
        "EpochMetrics",
        "MonitoredEpochLoader",
        "RuntimeConstraints",
        "RuntimeEconomicsSummary",
        "RuntimeOptimizer",
        "RuntimeRecommendation",
        "RuntimeReport",
        "StateTransitionEvent",
        "TransitionRecord",
        "TransitionSafetyReport",
        "WorkloadDriftDetector",
        "extract_fingerprint_from_runtime",
        "CACHE_ADMISSION_POLICIES",
        "CACHE_EVICTION_POLICIES",
        "DETERMINISM_MODES",
        "PIPELINE_SCHEMA_VERSION",
        "PIPELINE_STRATEGIES",
        "STAGE_KINDS",
        "BatchedPipelineDataset",
        "BoundedSampleCache",
        "CacheMemoryAccounting",
        "CacheStats",
        "CachedPipelineDataset",
        "DatasetPipelineSpec",
        "PipelineAnalysis",
        "PipelineEconomics",
        "PipelineFinding",
        "PipelineOptimizationPlan",
        "PipelineRecommendation",
        "PipelineStage",
        "PipelineValidationSummary",
        "RejectedOptimization",
        "SafeDiskSampleCache",
        "StagedDataset",
        "analyze_pipeline",
        "optimize_pipeline",
    ]
    assert payload["distributed_all"] == [
        "DISTRIBUTED_PROTOCOL_VERSION",
        "DistributedContext",
        "optimize_distributed",
        "resolve_context",
    ]
    assert payload["optimize"] == [
        "dataset",
        "batch_size",
        "device",
        "max_ram_gb",
        "dataloader",
        "dataloader_factory",
        "mode",
        "epochs",
        "training_step_factory",
        "training_rounds",
        "training_validation_rounds",
        "max_training_candidates",
        "validation_policy",
        "timing_profile",
        "selection_metric",
        "comparability_policy",
        "sample_fingerprint_fn",
        "warmup_runs",
        "repetitions",
        "rounds",
        "max_batches",
        "max_workers",
        "seed",
        "validation",
        "validation_rounds",
        "min_improvement",
        "time_budget_s",
        "search_strategy",
        "planned_epochs",
        "planned_sessions",
        "cache_policy",
        "cache_key",
        "cache_identity_context",
        "cache_directory",
        "sample_count_fn",
        "progress",
        "recommendation_policy",
        "early_stopping",
        "knowledge_policy",
        "knowledge_directory",
        "predictive_model",
    ]
    assert payload["optimize_distributed"] == [
        "dataloader",
        "device",
        "backend",
        "process_group",
        "local_rank",
        "max_ram_gb",
        "mode",
        "epochs",
        "training_step_factory",
        "training_rounds",
        "training_validation_rounds",
        "max_training_candidates",
        "validation_policy",
        "timing_profile",
        "selection_metric",
        "comparability_policy",
        "sample_fingerprint_fn",
        "warmup_runs",
        "repetitions",
        "rounds",
        "max_batches",
        "max_workers",
        "max_total_workers",
        "seed",
        "validation",
        "validation_rounds",
        "min_improvement",
        "time_budget_s",
        "search_strategy",
        "planned_epochs",
        "planned_sessions",
        "cache_policy",
        "cache_key",
        "cache_identity_context",
        "cache_directory",
        "sample_count_fn",
        "allow_experimental_training",
        "progress",
    ]
    assert payload["evaluate_stability"] == ["experiment", "runs", "base_seed", "progress"]
    assert payload["resolve_context"] == ["backend", "device", "process_group", "local_rank"]


def test_public_defaults_dataclasses_exceptions_cli_and_integrations_match_v1_0() -> None:
    import dataclasses
    import inspect

    import apdo
    from apdo import cli, distributed, errors, integrations

    opt_defaults = {
        name: param.default
        for name, param in inspect.signature(apdo.optimize).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    assert opt_defaults["search_strategy"] == "grid"
    assert opt_defaults["selection_metric"] == "sustained"
    assert opt_defaults["validation_policy"] == "minimum"
    assert opt_defaults["validation_rounds"] == 10
    assert opt_defaults["min_improvement"] == 0.05
    assert opt_defaults["max_workers"] is None
    assert opt_defaults["cache_policy"] == "off"
    assert opt_defaults["time_budget_s"] is None
    assert opt_defaults["validation"] is True
    assert opt_defaults["recommendation_policy"] == "performance"
    assert opt_defaults["early_stopping"] is None
    assert opt_defaults["knowledge_policy"] is None
    assert opt_defaults["knowledge_directory"] is None
    assert opt_defaults["predictive_model"] == "hybrid"

    dist_defaults = {
        name: param.default
        for name, param in inspect.signature(distributed.optimize_distributed).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    assert dist_defaults["search_strategy"] == "grid"
    assert dist_defaults["selection_metric"] is None
    assert dist_defaults["validation_policy"] == "minimum"
    assert dist_defaults["validation_rounds"] == 10
    assert dist_defaults["min_improvement"] == 0.05
    assert dist_defaults["max_workers"] is None
    assert dist_defaults["cache_policy"] == "off"
    assert dist_defaults["allow_experimental_training"] is False

    assert [f.name for f in dataclasses.fields(apdo.LoaderConfig)] == [
        "num_workers",
        "pin_memory",
        "prefetch_factor",
        "persistent_workers",
    ]
    assert "initial_config" in {f.name for f in dataclasses.fields(apdo.BenchmarkSettings)}
    assert hasattr(apdo.OptimizationResult, "initial_config")
    assert hasattr(apdo.OptimizationResult, "validated_config")
    for attr in (
        "best_config",
        "fastest_config",
        "measurements",
        "environment",
        "settings",
        "warnings",
        "selection_reason",
        "validation",
        "profitability",
        "build_dataloader",
        "estimate_profitability",
        "summary",
        "to_dict",
        "to_json",
        "to_html",
    ):
        assert hasattr(apdo.OptimizationResult, attr)

    assert issubclass(errors.ConfigurationError, (errors.ApdoError, ValueError))
    assert issubclass(errors.DatasetError, (errors.ApdoError, ValueError))
    assert issubclass(errors.BenchmarkError, (errors.ApdoError, RuntimeError))
    assert issubclass(errors.MemoryLimitExceeded, errors.BenchmarkError)
    assert issubclass(errors.FingerprintError, (errors.ApdoError, ValueError))
    assert issubclass(errors.BudgetExhausted, (errors.ApdoError, RuntimeError))
    assert issubclass(errors.IntegrationUnavailableError, (errors.IntegrationError, ImportError))
    assert issubclass(errors.UnsupportedIntegrationError, (errors.IntegrationError, ValueError))
    assert issubclass(errors.DistributedError, (errors.ApdoError, RuntimeError))
    assert issubclass(errors.DistributedTopologyError, (errors.DistributedError, ValueError))
    assert issubclass(errors.DistributedCollectiveError, errors.DistributedError)
    assert issubclass(errors.DistributedFatalError, errors.DistributedError)
    assert issubclass(errors.DistributedConsensusError, errors.DistributedError)
    assert issubclass(errors.DistributedContractError, errors.DistributedConsensusError)
    assert issubclass(errors.DistributedCoordinatorError, errors.DistributedError)
    assert issubclass(errors.DistributedTrainingError, errors.DistributedError)
    assert issubclass(errors.DistributedTrialSpecError, errors.DistributedError)

    assert integrations.INTEGRATION_PROTOCOL_VERSION == "2"
    assert callable(integrations.optimize_datamodule)
    assert callable(integrations.optimize_training_arguments)

    parser = cli.build_parser()
    parsed = parser.parse_args(["benchmark", "--dataset", "mod:fn"])
    assert parsed.command == "benchmark"
    assert parsed.search_strategy == "grid"
    assert parsed.selection_metric == "sustained"
    assert parsed.validation_rounds == 10
    assert parsed.validation_policy == "minimum"
    assert parsed.min_improvement == 0.05
    assert parsed.cache_policy == "off"
    assert parser.parse_args(["cache", "list"]).cache_command == "list"
    assert parser.parse_args(["cache", "clear", "--yes"]).yes is True
