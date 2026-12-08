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
    assert payload["distributed_protocol"] == "1.4"
    assert payload["top_level_all"] == [
        "BENCHMARK_PROTOCOL_VERSION",
        "CACHE_POLICIES",
        "SEARCH_STRATEGIES",
        "VALIDATION_STATUSES",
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
        "FingerprintError",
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
        "StabilityReport",
        "StabilityRun",
        "StabilitySummary",
        "__version__",
        "compare_measurements",
        "evaluate_stability",
        "optimize",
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
