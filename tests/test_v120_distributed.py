from __future__ import annotations

import os
import socket
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from benchmarks.supervisor import ProcessSpec, ProcessSupervisor
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.benchmark import ConfigMeasurement
from apdo.config import LoaderConfig
from apdo.distributed import DISTRIBUTED_PROTOCOL_VERSION, DistributedContext, resolve_context
from apdo.distributed.context import _device_identity, _resolve_device
from apdo.distributed.coordinator import (
    _distributed_economic_accounting,
    _preflight_states,
    _screen_distributed_workers,
)
from apdo.distributed.measurement import LocalTrialResult, aggregate_trial
from apdo.distributed.sampler import DistributedLoaderTemplate
from apdo.errors import DistributedContractError, DistributedTopologyError
from apdo.metrics import CycleMetrics, PassMetrics, summarize_passes
from apdo.profitability import ProfitabilityEstimate
from apdo.resources import MemorySnapshot, cuda_memory_snapshot, process_pss_bytes


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_nccl_auto_device_respects_per_rank_cuda_visible_devices(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    resolved = _resolve_device("nccl", "auto", local_rank=1)
    assert resolved == torch.device("cuda:0")


def test_nccl_auto_device_rejects_out_of_range_local_rank(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(DistributedTopologyError, match="device_count=1"):
        _resolve_device("nccl", "auto", local_rank=1)


def test_nccl_resolve_context_rejects_unavailable_nccl(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "get_backend", lambda group=None: "nccl")
    monkeypatch.setattr(dist, "is_nccl_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(DistributedTopologyError, match="nccl backend is unavailable"):
        resolve_context(backend="nccl", device="auto", local_rank=0)


def test_device_identity_falls_back_to_pci_bus_id(monkeypatch) -> None:
    props = SimpleNamespace(uuid=None, pci_domain_id=0, pci_bus_id=0x1A, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props)
    assert _device_identity(torch.device("cuda:0")) == "pci:0000:1a:00"


def test_preflight_rejects_duplicate_physical_gpu_even_with_isolated_cuda_zero() -> None:
    ctx = DistributedContext(
        backend="nccl",
        rank=0,
        world_size=2,
        local_rank=0,
        local_world_size=2,
        device=torch.device("cuda:0"),
        host_fingerprint="node-a",
        device_identity="GPU-same-uuid",
    )
    contract = {"dataset": {"class": "Toy"}}
    states = [
        {
            "rank": 0,
            "local_rank": 0,
            "host_fingerprint": "node-a",
            "device_identity": "GPU-same-uuid",
            "cpu_count": 8,
            "contract": contract,
        },
        {
            "rank": 1,
            "local_rank": 1,
            "host_fingerprint": "node-a",
            "device_identity": "GPU-same-uuid",
            "cpu_count": 8,
            "contract": contract,
        },
    ]
    with pytest.raises(DistributedContractError, match="same physical CUDA device"):
        _preflight_states(ctx, states)


def test_preflight_accepts_distinct_physical_uuids_under_isolated_cuda_zero() -> None:
    ctx = DistributedContext(
        backend="nccl",
        rank=0,
        world_size=2,
        local_rank=0,
        local_world_size=2,
        device=torch.device("cuda:0"),
        host_fingerprint="node-a",
        device_identity="GPU-uuid-0",
    )
    contract = {"dataset": {"class": "Toy"}}
    states = [
        {
            "rank": 0,
            "local_rank": 0,
            "host_fingerprint": "node-a",
            "device_identity": "GPU-uuid-0",
            "device_metadata": {"device": "cuda:0", "name": "GPU0", "total_memory_bytes": 1000},
            "cpu_count": 8,
            "contract": contract,
        },
        {
            "rank": 1,
            "local_rank": 1,
            "host_fingerprint": "node-a",
            "device_identity": "GPU-uuid-1",
            "device_metadata": {"device": "cuda:0", "name": "GPU1", "total_memory_bytes": 1000},
            "cpu_count": 8,
            "contract": contract,
        },
    ]
    preflight = _preflight_states(ctx, states)
    assert preflight["device_identity_verified"] is True
    assert preflight["device_identity_by_rank"] == ["GPU-uuid-0", "GPU-uuid-1"]


def test_non_divisible_dataset_sample_accounting_separates_padding_and_unique_samples() -> None:
    class _SmallDataset(Dataset):
        def __len__(self) -> int:
            return 37

        def __getitem__(self, idx: int) -> torch.Tensor:
            return torch.tensor([float(idx)])

    ctx = DistributedContext(
        backend="gloo",
        rank=0,
        world_size=2,
        local_rank=0,
        local_world_size=2,
        device=torch.device("cpu"),
    )
    ds = _SmallDataset()
    sampler = DistributedSampler(ds, num_replicas=2, rank=0, shuffle=False, drop_last=False)
    loader = DataLoader(ds, batch_size=4, sampler=sampler, drop_last=False)
    template = DistributedLoaderTemplate.from_dataloader(loader, context=ctx)
    acct = template.sample_accounting()
    assert acct["dataset_size"] == 37
    assert acct["total_samples"] == 38
    assert acct["padding_samples"] == 1
    assert acct["unique_dataset_samples"] == 37
    assert acct["effective_global_batch_size"] == 8
    assert acct["partial_batch_expected"] is True


def test_global_timing_imbalance_and_resource_accounting_never_mask_oom_rank() -> None:
    ctx = DistributedContext(
        backend="nccl",
        rank=0,
        world_size=2,
        local_rank=0,
        local_world_size=2,
        device=torch.device("cuda:0"),
        device_identity="GPU-0",
    )
    cfg = LoaderConfig(num_workers=2, pin_memory=True, prefetch_factor=2, persistent_workers=True)

    def _pass(elapsed: float, pids: tuple[int, ...]) -> PassMetrics:
        c0 = CycleMetrics(
            cycle_index=0,
            startup_s=0.05,
            duration_s=elapsed / 2.0,
            batches=4,
            samples=32,
            throughput=32 / (elapsed / 2.0),
            steady_elapsed_s=elapsed / 2.0 - 0.05,
            steady_samples=24,
            steady_throughput=24 / (elapsed / 2.0 - 0.05),
            latencies_s=(0.1, 0.1, 0.1),
            worker_pids=pids,
            rss_bytes=200_000_000,
        )
        c1 = CycleMetrics(
            cycle_index=1,
            startup_s=0.01,
            duration_s=elapsed / 2.0,
            batches=4,
            samples=32,
            throughput=32 / (elapsed / 2.0),
            steady_elapsed_s=elapsed / 2.0 - 0.01,
            steady_samples=24,
            steady_throughput=24 / (elapsed / 2.0 - 0.01),
            latencies_s=(0.1, 0.1, 0.1),
            worker_pids=pids,
            rss_bytes=200_000_000,
        )
        return PassMetrics(
            startup_s=0.05,
            steady_elapsed_s=elapsed - 0.06,
            batches=8,
            steady_samples=48,
            throughput=64 / elapsed,
            latencies_s=(0.1,) * 6,
            gpu_transfer_active=True,
            total_elapsed_s=elapsed,
            cycles=(c0, c1),
            expected_batches=4,
            full_epoch=True,
            amortized_throughput=64 / elapsed,
            total_samples=64,
        )

    r0 = LocalTrialResult(
        rank=0,
        ok=True,
        error_type=None,
        error_message=None,
        pass_metrics=_pass(1.0, (101, 102)),
        memory=MemorySnapshot(8_000_000_000, 300_000_000, 500_000_000, None, False),
        cold_start_s=0.05,
        gpu_peak_bytes=1_000_000_000,
        gpu_transfer_active=True,
        duration_s=1.0,
        sample_accounting={},
        actual_batches=8,
        actual_samples=64,
        completed_epochs=2,
        process_pss_bytes=150_000_000,
        gpu_memory={
            "device_index": 0,
            "allocated_bytes": 500_000_000,
            "reserved_bytes": 600_000_000,
            "peak_allocated_bytes": 1_000_000_000,
            "peak_reserved_bytes": 1_200_000_000,
            "total_memory_bytes": 8_000_000_000,
            "free_memory_bytes": 6_800_000_000,
        },
        device_identity="GPU-0",
        worker_pids_by_cycle=((101, 102), (101, 102)),
        worker_pids_persisted=True,
    )
    r1 = LocalTrialResult(
        rank=1,
        ok=True,
        error_type=None,
        error_message=None,
        pass_metrics=_pass(2.0, (201, 202)),
        memory=MemorySnapshot(8_000_000_000, 400_000_000, 600_000_000, None, False),
        cold_start_s=0.08,
        gpu_peak_bytes=7_500_000_000,
        gpu_transfer_active=True,
        duration_s=2.0,
        sample_accounting={},
        actual_batches=8,
        actual_samples=64,
        completed_epochs=2,
        process_pss_bytes=220_000_000,
        gpu_memory={
            "device_index": 1,
            "allocated_bytes": 7_000_000_000,
            "reserved_bytes": 7_600_000_000,
            "peak_allocated_bytes": 7_500_000_000,
            "peak_reserved_bytes": 7_800_000_000,
            "total_memory_bytes": 8_000_000_000,
            "free_memory_bytes": 200_000_000,
        },
        device_identity="GPU-1",
        worker_pids_by_cycle=((201, 202), (201, 202)),
        worker_pids_persisted=True,
    )
    trial = aggregate_trial(
        ctx,
        (r0, r1),
        cfg,
        phase="search_workers",
        round_index=0,
        position=0,
        epochs=2,
        training=False,
        timing_profile="standard",
        global_elapsed_s=2.1,
    )
    assert trial.measurement.succeeded
    assert trial.measurement.summary is not None
    # Global throughput = (64 + 64) / 2.1, never summed local throughputs
    assert trial.measurement.summary.median_amortized_throughput == pytest.approx(128.0 / 2.1)
    assert trial.global_timing["fastest_rank_s"] == pytest.approx(1.0)
    assert trial.global_timing["slowest_rank_s"] == pytest.approx(2.0)
    assert trial.global_timing["rank_imbalance_ratio"] == pytest.approx(2.0)
    assert trial.global_timing["coordination_overhead_s"] == pytest.approx(0.1)
    assert trial.global_timing["persistent_workers_verified"] is True
    assert trial.resource_summary["total_dataloader_workers"] == 4
    assert (
        trial.resource_summary["cpu_memory"]["aggregate_rank_rss_upper_bound_bytes"] == 700_000_000
    )
    assert trial.resource_summary["cpu_memory"]["aggregate_rank_pss_bytes"] == 370_000_000
    assert trial.resource_summary["gpu_memory"]["max_peak_allocated_bytes"] == 7_500_000_000
    assert trial.resource_summary["gpu_memory"]["aggregate_peak_allocated_bytes"] == 8_500_000_000


def test_severe_rank_imbalance_blocks_distributed_pruning() -> None:
    cfg0 = LoaderConfig(num_workers=0)
    cfg1 = LoaderConfig(num_workers=1)
    cfg4 = LoaderConfig(num_workers=4)

    def _meas(cfg: LoaderConfig, tput: float) -> ConfigMeasurement:
        p = PassMetrics(
            startup_s=0.01,
            steady_elapsed_s=100.0 / tput,
            batches=10,
            steady_samples=90,
            throughput=tput,
            latencies_s=(0.01,) * 9,
            gpu_transfer_active=False,
            total_elapsed_s=100.0 / tput,
            expected_batches=10,
            full_epoch=True,
            amortized_throughput=tput,
            total_samples=100,
        )
        return ConfigMeasurement(
            config=cfg,
            phase="search_workers",
            status="ok",
            passes=(p, p),
            summary=summarize_passes((p, p)),
        )

    to_measure, pruned = _screen_distributed_workers(
        [_meas(cfg0, 1000.0), _meas(cfg1, 100.0)],
        [cfg4],
        global_timings={cfg1: {"rank_imbalance_ratio": 2.1}},
        selection_metric="amortized",
        expected_batches=10,
        planned_epochs=10,
        planned_sessions=1,
        budget=None,
        initial_config=cfg0,
        validation_rounds=10,
        warmup_runs=1,
        validation_enabled=True,
    )
    assert to_measure == [cfg4]
    assert pruned == []


def test_distributed_economic_accounting_separates_wall_clock_and_allocated_gpu_seconds() -> None:
    ctx = DistributedContext(
        backend="nccl",
        rank=0,
        world_size=2,
        local_rank=0,
        local_world_size=2,
        device=torch.device("cuda:0"),
    )
    prof = ProfitabilityEstimate(
        status="profitable",
        scope="end_to_end_training",
        baseline_epoch_s=20.0,
        optimized_epoch_s=10.0,
        saved_per_epoch_s=10.0,
        optimization_cost_s=50.0,
        planned_epochs=10,
        planned_sessions=1,
        net_savings_s=50.0,
        conservative_net_savings_s=40.0,
        optimistic_net_savings_s=60.0,
        break_even_epochs=5.0,
        validation_status="confirmed",
        reason="ok",
        gross_future_savings_s=100.0,
    )
    econ = _distributed_economic_accounting(
        context=ctx,
        profitability=prof,
        candidate_profitability=prof,
        optimization_wall_time_s=50.0,
        adoption_decision="adopted",
        recommendation_policy="profitable",
    )
    # Wall-clock optimization cost is NOT multiplied by world_size
    assert econ["wall_clock"]["optimization_wall_time_s"] == pytest.approx(50.0)
    assert econ["wall_clock"]["net_wall_clock_savings_s"] == pytest.approx(50.0)
    # Allocated GPU-seconds IS wall_time * world_size (2 GPUs * 50s = 100 GPU-s)
    assert econ["gpu_resource_time"]["available"] is True
    assert econ["gpu_resource_time"]["allocated_gpu_seconds_optimization"] == pytest.approx(100.0)
    assert econ["gpu_resource_time"]["allocated_gpu_seconds_gross_savings"] == pytest.approx(200.0)
    assert econ["gpu_resource_time"]["allocated_gpu_seconds_net_savings"] == pytest.approx(100.0)


def test_resources_helpers_return_safe_values() -> None:
    pss = process_pss_bytes()
    if sys.platform.startswith("linux"):
        assert pss is None or pss > 0
    else:
        assert pss is None
    assert cuda_memory_snapshot(torch.device("cpu")) is None


# --- Real two-rank Gloo multiprocess tests (skipped only on GH Actions Windows) ---


class _StochasticDataset(Dataset):
    def __init__(self, size: int = 32, *, fail_on_rank: int | None = None, rank: int = 0) -> None:
        self.size = size
        self.fail_on_rank = fail_on_rank
        self.rank = rank

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        if self.fail_on_rank is not None and self.rank == self.fail_on_rank and index > 2:
            raise RuntimeError("injected rank-local dataset failure")
        base = torch.full((4,), float(index % 7) / 7.0, dtype=torch.float32)
        noise = torch.randn(4) * 0.01
        label = torch.tensor(float(index % 2), dtype=torch.float32)
        return base + noise, label


class _ToyDdpNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


def _stochastic_ddp_step_factory():
    torch.manual_seed(1234)
    model = DistributedDataParallel(_ToyDdpNet())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()

    def step(batch) -> None:
        x, y = batch
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite DDP loss")
        loss.backward()
        optimizer.step()

    return step


def _gloo_efficient_and_post_collective_worker(
    rank: int, world_size: int, port: int, queue
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from apdo.distributed import optimize_distributed

        ds = _StochasticDataset(size=32, rank=rank)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(ds, batch_size=4, sampler=sampler)
        result = optimize_distributed(
            loader,
            backend="gloo",
            device="cpu",
            search_strategy="efficient",
            recommendation_policy="profitable",
            planned_epochs=10,
            max_workers=2,
            max_total_workers=2,
            max_batches=4,
            warmup_runs=0,
            repetitions=1,
            rounds=1,
            validation=False,
            seed=42,
        )
        # Verify caller-owned process group remains usable after APDO returns (§58)
        probe = torch.tensor([rank + 1], dtype=torch.int64)
        dist.all_reduce(probe, op=dist.ReduceOp.SUM)
        import tempfile
        from pathlib import Path

        summary_text = result.summary()
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = Path(tmpdir) / f"report_{rank}.html"
            result.to_html(html_path)
            html_text = html_path.read_text(encoding="utf-8")
        queue.put(
            (
                rank,
                "ok",
                result.distributed["protocol_version"],
                result.distributed["workers_per_rank_limit"],
                result.distributed["total_dataloader_workers"],
                result.adoption_decision,
                int(probe.item()),
                "Distributed execution" in html_text,
                "distributed: gloo" in summary_text,
                result.distributed["global_measurement"]["recommended"] is not None,
            )
        )
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _gloo_policy_mismatch_worker(rank: int, world_size: int, port: int, queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from apdo.distributed import optimize_distributed

        ds = _StochasticDataset(size=32, rank=rank)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=False)
        loader = DataLoader(ds, batch_size=4, sampler=sampler)
        policy = "performance" if rank == 0 else "profitable"
        optimize_distributed(
            loader,
            backend="gloo",
            device="cpu",
            recommendation_policy=policy,
            max_workers=1,
            max_batches=2,
            warmup_runs=0,
            rounds=1,
            validation=False,
        )
        queue.put((rank, "unexpected_ok", "", ""))
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _gloo_stochastic_ddp_worker(rank: int, world_size: int, port: int, queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from apdo.distributed import optimize_distributed

        ds = _StochasticDataset(size=32, rank=rank)
        sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True)
        loader = DataLoader(ds, batch_size=4, sampler=sampler)
        result = optimize_distributed(
            loader,
            backend="gloo",
            device="cpu",
            mode="training",
            allow_experimental_training=True,
            training_step_factory=_stochastic_ddp_step_factory,
            epochs=1,
            max_workers=1,
            max_batches=4,
            warmup_runs=0,
            rounds=1,
            training_rounds=1,
            validation=False,
            seed=42,
        )
        # Continue real DDP training after APDO returns using recommended loader
        rec_loader = result.build_dataloader()
        torch.manual_seed(999)
        model = DistributedDataParallel(_ToyDdpNet())
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        loss_fn = nn.BCEWithLogitsLoss()
        steps = 0
        for x, y in rec_loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            steps += 1
        param_sum = float(sum(p.detach().sum().item() for p in model.parameters()))
        queue.put((rank, "ok", steps, round(param_sum, 5), result.settings.benchmark_mode))
    except BaseException as exc:
        queue.put((rank, "error", type(exc).__name__, str(exc)))
    finally:
        dist.destroy_process_group()


def _run_two_rank(target) -> list[tuple]:
    world_size = 2
    context = mp.get_context("spawn")
    queue = context.Queue()
    port = _free_port()
    specs = [
        ProcessSpec(rank=rank, target=target, args=(rank, world_size, port, queue))
        for rank in range(world_size)
    ]
    result = ProcessSupervisor(deadline_s=180.0, graceful_timeout_s=2.0).run(
        specs,
        queue=queue,
        message_count=world_size,
        context=context,
    )
    queue.close()
    queue.join_thread()
    assert not result.timed_out, [asdict(item) for item in result.outcomes]
    assert result.cleanup_verified, [asdict(item) for item in result.outcomes]
    assert all(item.exitcode == 0 for item in result.outcomes), result.outcomes
    assert len(result.messages) == world_size, result.messages
    assert sorted(m[0] for m in result.messages) == [0, 1]
    return list(result.messages)


@pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="GitHub Actions Windows runners cannot resolve the Gloo hostname.",
)
def test_two_rank_gloo_efficient_profitable_and_caller_group_usability() -> None:
    messages = _run_two_rank(_gloo_efficient_and_post_collective_worker)
    assert all(m[1] == "ok" for m in messages), messages
    assert {m[2] for m in messages} == {DISTRIBUTED_PROTOCOL_VERSION}
    assert {m[3] for m in messages} == {1}  # max_total_workers=2 across 2 ranks -> 1/rank
    assert {m[5] for m in messages} == {messages[0][5]}  # identical adoption decision
    assert {m[6] for m in messages} == {3}  # post-APDO all_reduce(1 + 2) == 3
    assert all(m[7] and m[8] and m[9] for m in messages)


@pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="GitHub Actions Windows runners cannot resolve the Gloo hostname.",
)
def test_two_rank_gloo_rejects_recommendation_policy_contract_mismatch() -> None:
    messages = _run_two_rank(_gloo_policy_mismatch_worker)
    assert all(m[1] == "error" for m in messages), messages
    assert {m[2] for m in messages} == {"DistributedContractError"}
    assert all("recommendation_policy" in m[3] for m in messages), messages


@pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("GITHUB_ACTIONS") == "true",
    reason="GitHub Actions Windows runners cannot resolve the Gloo hostname.",
)
def test_two_rank_gloo_stochastic_ddp_training_and_continuation() -> None:
    messages = _run_two_rank(_gloo_stochastic_ddp_worker)
    assert all(m[1] == "ok" for m in messages), messages
    assert {m[2] for m in messages} == {4}  # equal optimizer step counts across ranks
    assert messages[0][3] == messages[1][3]  # synchronized DDP parameters across ranks
    assert {m[4] for m in messages} == {"training"}
