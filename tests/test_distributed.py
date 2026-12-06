from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.config import LoaderConfig
from apdo.distributed.context import DistributedContext, resolve_context
from apdo.distributed.measurement import (
    LocalTrialResult,
    aggregate_trial,
    combine_rounds,
    compare_rank_trials,
    run_local_trial,
)
from apdo.distributed.protocol import make_trial_spec
from apdo.distributed.sampler import DistributedLoaderTemplate
from apdo.errors import ConfigurationError, DistributedTopologyError
from apdo.metrics import CycleMetrics, PassMetrics
from apdo.resources import MemorySnapshot


class ToyDataset(Dataset):
    def __init__(self, size: int = 32) -> None:
        self.values = torch.arange(size * 4, dtype=torch.float32).reshape(size, 4)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int):
        value = self.values[index]
        return value, value.sum()


def make_context(rank: int = 0, world_size: int = 2) -> DistributedContext:
    return DistributedContext(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        local_world_size=world_size,
        device=torch.device("cpu"),
    )


def distributed_loader(size: int = 32, rank: int = 0, world_size: int = 2) -> DataLoader:
    dataset = ToyDataset(size)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    )
    return DataLoader(dataset, batch_size=4, sampler=sampler)


def make_local(
    rank: int,
    *,
    samples: int = 8,
    elapsed: float = 2.0,
    ok: bool = True,
    trial_id: str = "",
    phase: str = "",
    round_index: int = 0,
    position: int = 0,
    expected_batches: int = 0,
    config: str = "",
    expected_total_batches: int = 0,
    expected_samples: int | None = None,
    expected_total_samples: int | None = None,
    protocol_version: str = "",
    pair_id: str = "",
    actual_batches: int = 0,
    actual_samples: int = 0,
    completed_epochs: int = 0,
) -> LocalTrialResult:
    pass_metrics = (
        PassMetrics(
            startup_s=0.1,
            steady_elapsed_s=elapsed,
            batches=2,
            steady_samples=samples,
            throughput=samples / elapsed,
            latencies_s=(elapsed / 2,),
            total_elapsed_s=elapsed,
            total_samples=samples,
            cycles=(
                CycleMetrics(
                    cycle_index=0,
                    startup_s=0.1,
                    duration_s=elapsed,
                    batches=2,
                    samples=samples,
                    throughput=samples / elapsed,
                    steady_elapsed_s=elapsed,
                    steady_samples=samples,
                    steady_throughput=samples / elapsed,
                    latencies_s=(elapsed / 2,),
                ),
            ),
        )
        if ok
        else None
    )
    return LocalTrialResult(
        rank=rank,
        ok=ok,
        error_type=None if ok else "RuntimeError",
        error_message=None if ok else "failed",
        pass_metrics=pass_metrics,
        memory=MemorySnapshot(
            baseline_available_bytes=None,
            peak_process_rss_bytes=100,
            peak_system_used_bytes=200,
            limit_bytes=None,
            limit_exceeded=False,
        ),
        cold_start_s=0.1,
        gpu_peak_bytes=None,
        gpu_transfer_active=False,
        duration_s=elapsed,
        sample_accounting={"local_samples": samples},
        trial_id=trial_id,
        phase=phase,
        round_index=round_index,
        position=position,
        expected_batches=expected_batches,
        config=config,
        expected_total_batches=expected_total_batches,
        expected_samples=expected_samples,
        expected_total_samples=expected_total_samples,
        protocol_version=protocol_version,
        pair_id=pair_id,
        actual_batches=actual_batches,
        actual_samples=actual_samples,
        completed_epochs=completed_epochs,
    )


def test_resolve_context_requires_initialized_process_group() -> None:
    if torch.distributed.is_initialized():
        pytest.skip("test requires an uninitialized process group")

    with pytest.raises(DistributedTopologyError, match="initialize"):
        resolve_context(device="cpu")


def test_distributed_template_uses_standard_sampler() -> None:
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )

    assert template.dataset_size == 32
    assert template.local_samples == 16
    assert template.total_samples == 32
    assert template.expected_batches == 4
    assert template.padding_samples == 0
    assert template.dropped_samples == 0
    assert template.sample_accounting()["local_batches"] == 4

    plan = template.plan(3)
    assert plan.batches == 3
    assert not plan.full_epoch
    assert template.plan(None).full_epoch

    built = template.build(LoaderConfig(num_workers=0), epoch=2)
    batches = list(built)
    assert len(batches) == 4


def test_distributed_template_epoch_proxy_calls_set_epoch() -> None:
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )
    proxy = template.sampler_for_epoch(7)

    assert len(proxy) == template.local_samples
    assert len(list(proxy)) == template.local_samples
    assert proxy.epoch == 8


def test_distributed_template_rejects_non_distributed_sampler() -> None:
    dataset = ToyDataset()
    loader = DataLoader(dataset, batch_size=4)

    with pytest.raises(ConfigurationError, match="DistributedSampler"):
        DistributedLoaderTemplate.from_dataloader(loader, context=make_context())


def test_distributed_template_rejects_world_size_mismatch() -> None:
    dataset = ToyDataset()
    sampler = DistributedSampler(dataset, num_replicas=3, rank=0)
    loader = DataLoader(dataset, batch_size=4, sampler=sampler)

    with pytest.raises(ConfigurationError, match="num_replicas"):
        DistributedLoaderTemplate.from_dataloader(loader, context=make_context())


def test_distributed_template_rejects_custom_batch_sampler() -> None:
    dataset = ToyDataset()
    sampler = DistributedSampler(dataset, num_replicas=2, rank=0)
    loader = DataLoader(dataset, batch_sampler=[0, 1, 2, 3])

    with pytest.raises(ConfigurationError, match="fixed batch_size"):
        DistributedLoaderTemplate.from_dataloader(loader, context=make_context())

    loader = DataLoader(dataset, batch_size=4, sampler=sampler)
    assert loader.batch_sampler is not None
    template = DistributedLoaderTemplate.from_dataloader(loader, context=make_context())
    assert template.expected_batches == 4


def test_aggregate_trial_uses_global_samples_and_slowest_elapsed() -> None:
    context = make_context()
    results = (
        make_local(0, samples=8, elapsed=2.0),
        make_local(1, samples=8, elapsed=4.0),
    )

    trial = aggregate_trial(
        context,
        results,
        LoaderConfig(),
        phase="search",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
    )

    assert trial.measurement.succeeded
    assert trial.measurement.summary is not None
    assert trial.measurement.passes[0].total_samples == 16
    assert trial.measurement.summary.median_throughput == 4.0
    assert len(trial.rank_diagnostics) == 2
    assert [item["rank"] for item in trial.rank_diagnostics] == [0, 1]


def test_aggregate_trial_uses_coordinator_collective_duration() -> None:
    context = make_context()
    trial = aggregate_trial(
        context,
        (make_local(0, samples=8, elapsed=2.0), make_local(1, samples=8, elapsed=4.0)),
        LoaderConfig(),
        phase="search",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
        global_elapsed_s=8.0,
    )

    assert trial.measurement.succeeded
    global_pass = trial.measurement.passes[0]
    assert global_pass.total_elapsed_s == 8.0
    assert global_pass.throughput == 2.0
    assert global_pass.total_samples == 16


def test_aggregate_trial_surfaces_rank_failure() -> None:
    context = make_context()
    trial = aggregate_trial(
        context,
        (make_local(0), make_local(1, ok=False)),
        LoaderConfig(),
        phase="search",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
    )

    assert not trial.measurement.succeeded
    assert trial.measurement.error_type == "DistributedRankFailure"
    assert "rank 1 failed" in (trial.measurement.error_message or "")


def test_combine_rounds_keeps_all_global_passes() -> None:
    context = make_context()
    first = aggregate_trial(
        context,
        (make_local(0, elapsed=2.0), make_local(1, elapsed=2.0)),
        LoaderConfig(),
        phase="search",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
    )
    second = aggregate_trial(
        context,
        (make_local(0, elapsed=3.0), make_local(1, elapsed=3.0)),
        LoaderConfig(),
        phase="search",
        round_index=1,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
    )

    measurement = combine_rounds(
        LoaderConfig(),
        "search",
        [first, second],
        epochs=1,
        training=False,
    )

    assert measurement.succeeded
    assert len(measurement.passes) == 2
    assert len(measurement.rounds) == 2
    assert measurement.summary is not None


def test_trial_spec_seed_is_independent_of_config_and_position() -> None:
    first = make_trial_spec(
        experiment_id="experiment",
        phase="validation",
        round_index=3,
        position=0,
        config=LoaderConfig(num_workers=0),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=4,
        timing_profile="standard",
        selection_metric="sustained",
    )
    second = make_trial_spec(
        experiment_id="experiment",
        phase="validation",
        round_index=3,
        position=1,
        config=LoaderConfig(num_workers=4, persistent_workers=True),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=4,
        timing_profile="standard",
        selection_metric="sustained",
    )

    assert first.seed == second.seed
    assert first.epoch_base == second.epoch_base
    assert first.local_seed(0) == second.local_seed(0)
    assert first.local_seed(0) != first.local_seed(1)
    assert first.trial_id != second.trial_id


def test_aggregate_trial_rejects_mixed_trial_metadata() -> None:
    context = make_context()
    spec = make_trial_spec(
        experiment_id="experiment",
        phase="validation",
        round_index=0,
        position=0,
        config=LoaderConfig(),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=2,
        timing_profile="standard",
        selection_metric="sustained",
    )
    results = (
        make_local(
            0,
            trial_id=spec.trial_id,
            phase=spec.phase,
            round_index=spec.round_index,
            position=spec.position,
            expected_batches=spec.expected_batches,
            config=spec.config.describe(),
        ),
        make_local(
            1,
            trial_id="different",
            phase=spec.phase,
            round_index=spec.round_index,
            position=spec.position,
            expected_batches=spec.expected_batches,
            config=spec.config.describe(),
        ),
    )

    trial = aggregate_trial(
        context,
        results,
        LoaderConfig(),
        phase="validation",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
        spec=spec,
    )

    assert not trial.measurement.succeeded
    assert trial.measurement.error_type == "DistributedTrialIdentityMismatch"


def test_production_build_uses_a_real_sampler_that_preserves_set_epoch() -> None:
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )

    built = template.build(LoaderConfig(), epoch=3)

    assert type(built.sampler) is DistributedSampler
    built.sampler.set_epoch(7)
    assert built.sampler.epoch == 7
    assert len(list(built)) == 4
    assert built.sampler.epoch == 7


def test_run_local_trial_collects_distributed_fingerprints() -> None:
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )
    plan = template.plan(None)
    spec = make_trial_spec(
        experiment_id="experiment",
        phase="validation",
        round_index=0,
        position=0,
        config=LoaderConfig(),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=plan.batches,
        timing_profile="standard",
        selection_metric="sustained",
    )

    result = run_local_trial(
        template,
        spec.config,
        plan=plan,
        device=torch.device("cpu"),
        epochs=1,
        epoch_base=spec.epoch_base,
        seed=spec.local_seed(context.rank),
        training_step_factory=None,
        max_ram_bytes=None,
        timing_profile="standard",
        mode="loader",
        fingerprint_fn=lambda batch: batch[1][0].item(),
        collect_comparability=True,
        spec=spec,
    )

    assert result.ok
    assert result.pass_metrics is not None
    observations = result.pass_metrics.cycles[0].batch_observations
    assert observations is not None
    assert observations.fingerprints is not None
    assert len(observations.fingerprints) == plan.batches


def test_run_local_trial_converts_unexpected_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("accelerator exploded")

    monkeypatch.setattr("apdo.distributed.measurement._execute_trial", fail)
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )
    plan = template.plan(None)
    spec = make_trial_spec(
        experiment_id="experiment",
        phase="search",
        round_index=0,
        position=0,
        config=LoaderConfig(),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=plan.batches,
        timing_profile="standard",
        selection_metric="sustained",
    )

    result = run_local_trial(
        template,
        spec.config,
        plan=plan,
        device=torch.device("cpu"),
        epochs=1,
        epoch_base=spec.epoch_base,
        seed=spec.local_seed(context.rank),
        training_step_factory=None,
        max_ram_bytes=None,
        timing_profile="standard",
        mode="loader",
        spec=spec,
    )

    assert not result.ok
    assert result.failure_class == "recoverable"
    assert result.error_type == "RuntimeError"
    assert result.pass_metrics is None
    assert result.trial_id == spec.trial_id


def test_compare_rank_trials_verifies_matching_samples() -> None:
    context = make_context()
    template = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(),
        context=context,
    )
    context_one = make_context(rank=1)
    template_one = DistributedLoaderTemplate.from_dataloader(
        distributed_loader(rank=1),
        context=context_one,
    )
    plan = template.plan(None)

    def trial(round_index: int) -> object:
        spec = make_trial_spec(
            experiment_id="experiment",
            phase="validation",
            round_index=round_index,
            position=0,
            config=LoaderConfig(),
            epochs=1,
            training=False,
            seed=42,
            expected_batches=plan.batches,
            timing_profile="standard",
            selection_metric="sustained",
        )
        local = run_local_trial(
            template,
            spec.config,
            plan=plan,
            device=torch.device("cpu"),
            epochs=1,
            epoch_base=spec.epoch_base,
            seed=spec.local_seed(context.rank),
            training_step_factory=None,
            max_ram_bytes=None,
            timing_profile="standard",
            mode="loader",
            fingerprint_fn=lambda batch: batch[1][0].item(),
            collect_comparability=True,
            spec=spec,
        )
        local_one = run_local_trial(
            template_one,
            spec.config,
            plan=plan,
            device=torch.device("cpu"),
            epochs=1,
            epoch_base=spec.epoch_base,
            seed=spec.local_seed(context_one.rank),
            training_step_factory=None,
            max_ram_bytes=None,
            timing_profile="standard",
            mode="loader",
            fingerprint_fn=lambda batch: batch[1][0].item(),
            collect_comparability=True,
            spec=spec,
        )
        return aggregate_trial(
            context,
            (local, local_one),
            spec.config,
            phase=spec.phase,
            round_index=spec.round_index,
            position=spec.position,
            epochs=1,
            training=False,
            timing_profile="standard",
            spec=spec,
        )

    baseline = {index: trial(index) for index in range(2)}
    candidate = {index: trial(index) for index in range(2)}
    comparability = compare_rank_trials(
        baseline,
        candidate,
        world_size=2,
        fingerprint_fn_present=True,
    )

    assert comparability.rounds_compared == 2
    assert comparability.structural_verified
    assert comparability.sample_identity_verified
    assert comparability.status == "same_order"


def test_reserve_validation_without_budget_allows_validation(monkeypatch) -> None:
    from types import SimpleNamespace

    from apdo.distributed import coordinator as coordinator_module

    monkeypatch.setattr(
        coordinator_module,
        "broadcast_object",
        lambda context, value, **kwargs: value,
    )
    baseline = SimpleNamespace(summary=SimpleNamespace(median_total_elapsed_s=1.5))

    reserved, payload = coordinator_module._reserve_validation(
        make_context(0),
        None,
        baseline,
        validation_rounds=10,
        warmup_runs=1,
        enabled=True,
    )

    assert reserved is True
    assert payload == {}


def test_reserve_validation_uses_baseline_elapsed_for_budget(monkeypatch) -> None:
    from types import SimpleNamespace

    from apdo.budget import BudgetController
    from apdo.distributed import coordinator as coordinator_module

    monkeypatch.setattr(
        coordinator_module,
        "broadcast_object",
        lambda context, value, **kwargs: value,
    )
    budget = BudgetController(1000.0)
    baseline = SimpleNamespace(summary=SimpleNamespace(median_total_elapsed_s=1.5))

    reserved, payload = coordinator_module._reserve_validation(
        make_context(0),
        budget,
        baseline,
        validation_rounds=10,
        warmup_runs=1,
        enabled=True,
    )

    assert reserved is True
    assert budget.reserved_s > 0.0
    assert payload["reserved_validation_s"] > 0.0


def test_aggregate_trial_training_failure_is_fatal() -> None:
    from dataclasses import replace

    from apdo.errors import DistributedTrainingError

    context = make_context(0)
    failed = replace(make_local(0, ok=False), failure_class="training_fatal")
    failed_peer = replace(make_local(1, ok=False), failure_class="training_fatal")

    with pytest.raises(DistributedTrainingError, match="training trial failed"):
        aggregate_trial(
            context,
            (failed, failed_peer),
            LoaderConfig(),
            phase="validation",
            round_index=0,
            position=0,
            epochs=1,
            training=True,
            timing_profile="standard",
        )


def test_distributed_arguments_reject_sustained_selection() -> None:
    from apdo.distributed import coordinator as coordinator_module

    with pytest.raises(ConfigurationError, match="sustained"):
        coordinator_module._validate_arguments(
            dataloader=distributed_loader(),
            mode="loader",
            epochs=None,
            training_step_factory=None,
            training_rounds=None,
            training_validation_rounds=None,
            max_training_candidates=3,
            validation_policy="minimum",
            timing_profile="standard",
            selection_metric="sustained",
            comparability_policy="warn",
            sample_fingerprint_fn=None,
            warmup_runs=1,
            repetitions=2,
            rounds=None,
            max_batches=None,
            max_workers=None,
            max_total_workers=None,
            seed=0,
            validation_rounds=10,
            min_improvement=0.05,
            time_budget_s=None,
            search_strategy="grid",
            planned_epochs=None,
            planned_sessions=1,
            cache_policy="off",
            cache_key=None,
            cache_identity_context=None,
            allow_experimental_training=False,
            progress=None,
        )


def test_distributed_arguments_gate_experimental_training() -> None:
    from apdo.distributed import coordinator as coordinator_module

    with pytest.raises(ConfigurationError, match="experimental"):
        coordinator_module._validate_arguments(
            dataloader=distributed_loader(),
            mode="training",
            epochs=None,
            training_step_factory=lambda *_: None,
            training_rounds=None,
            training_validation_rounds=None,
            max_training_candidates=3,
            validation_policy="minimum",
            timing_profile="standard",
            selection_metric="amortized",
            comparability_policy="warn",
            sample_fingerprint_fn=None,
            warmup_runs=1,
            repetitions=2,
            rounds=None,
            max_batches=None,
            max_workers=None,
            max_total_workers=None,
            seed=0,
            validation_rounds=10,
            min_improvement=0.05,
            time_budget_s=None,
            search_strategy="grid",
            planned_epochs=None,
            planned_sessions=1,
            cache_policy="off",
            cache_key=None,
            cache_identity_context=None,
            allow_experimental_training=False,
            progress=None,
        )


def _work_spec(*, expected_samples: int | None) -> object:
    return make_trial_spec(
        experiment_id="experiment",
        phase="validation",
        round_index=0,
        position=0,
        config=LoaderConfig(),
        epochs=1,
        training=False,
        seed=42,
        expected_batches=2,
        timing_profile="standard",
        selection_metric="amortized",
        expected_samples_per_rank=expected_samples,
    )


def test_aggregate_trial_rejects_sample_shortfall() -> None:
    spec = _work_spec(expected_samples=8)
    results = (
        make_local(
            0,
            samples=8,
            trial_id=spec.trial_id,
            phase=spec.phase,
            expected_batches=2,
            expected_total_batches=2,
            expected_samples=8,
            expected_total_samples=8,
            config=spec.config.describe(),
            protocol_version=spec.protocol_version,
            pair_id=spec.pair_id,
            actual_batches=2,
            actual_samples=8,
            completed_epochs=1,
        ),
        make_local(
            1,
            samples=6,
            trial_id=spec.trial_id,
            phase=spec.phase,
            expected_batches=2,
            expected_total_batches=2,
            expected_samples=8,
            expected_total_samples=8,
            config=spec.config.describe(),
            protocol_version=spec.protocol_version,
            pair_id=spec.pair_id,
            actual_batches=2,
            actual_samples=6,
            completed_epochs=1,
        ),
    )
    trial = aggregate_trial(
        make_context(),
        results,
        LoaderConfig(),
        phase="validation",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
        spec=spec,
    )
    assert not trial.measurement.succeeded
    assert trial.measurement.error_type == "DistributedWorkAccountingMismatch"
    assert "samples" in (trial.measurement.error_message or "")


def test_aggregate_trial_rejects_non_finite_metrics() -> None:
    spec = _work_spec(expected_samples=None)
    result = make_local(
        0,
        samples=8,
        elapsed=float("inf"),
        trial_id=spec.trial_id,
        phase=spec.phase,
        expected_batches=2,
        expected_total_batches=2,
        config=spec.config.describe(),
        protocol_version=spec.protocol_version,
        pair_id=spec.pair_id,
        actual_batches=2,
        actual_samples=8,
        completed_epochs=1,
    )
    trial = aggregate_trial(
        make_context(),
        (
            result,
            make_local(
                1,
                samples=8,
                trial_id=spec.trial_id,
                phase=spec.phase,
                expected_batches=2,
                expected_total_batches=2,
                config=spec.config.describe(),
                protocol_version=spec.protocol_version,
                pair_id=spec.pair_id,
                actual_batches=2,
                actual_samples=8,
                completed_epochs=1,
            ),
        ),
        LoaderConfig(),
        phase="validation",
        round_index=0,
        position=0,
        epochs=1,
        training=False,
        timing_profile="standard",
        spec=spec,
    )
    assert not trial.measurement.succeeded
    assert trial.measurement.error_type == "DistributedWorkAccountingMismatch"
