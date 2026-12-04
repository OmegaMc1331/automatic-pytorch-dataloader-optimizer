from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.config import LoaderConfig
from apdo.distributed.context import DistributedContext, resolve_context
from apdo.distributed.measurement import LocalTrialResult, aggregate_trial, combine_rounds
from apdo.distributed.sampler import DistributedLoaderTemplate
from apdo.errors import ConfigurationError, DistributedTopologyError
from apdo.metrics import PassMetrics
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
