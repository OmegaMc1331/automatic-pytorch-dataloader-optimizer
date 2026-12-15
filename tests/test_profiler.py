from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.utils.data._utils.collate import default_collate

from apdo import (
    BOTTLENECK_CLASSES,
    PROFILER_SCHEMA_VERSION,
    LoaderConfig,
    compare_profiles,
    instrument_dataset,
    instrument_transform,
    profile,
)
from apdo.cli import main as cli_main
from apdo.errors import BenchmarkError, ConfigurationError, DatasetError
from apdo.profiler.diagnostics import analyze_bottlenecks, generate_recommendations
from apdo.profiler.instrumentation import StageBreakdown
from apdo.profiler.resources import CudaMemorySummary, ResourceSummary
from apdo.profiler.stats import BatchLatencyStats, BoundedLatencyCollector


def _sleep_transform(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.002)
    return x * 2.0


def _sleep_storage(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.002)
    return x


def _sleep_decode(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.002)
    return x + 1.0


def _slow_collate(batch: list[Any]) -> Any:
    time.sleep(0.012)
    return default_collate(batch)


class StageDataset(Dataset):
    def __init__(self, size: int = 64, stage: str = "transform", use_wrapper: bool = True) -> None:
        self.data = torch.randn(size, 8)
        fn = {
            "transform": _sleep_transform,
            "storage": _sleep_storage,
            "decode": _sleep_decode,
        }[stage]
        self.op = instrument_transform(fn, stage=stage) if use_wrapper else fn

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.op(self.data[index]), index % 2


class SpikyDataset(Dataset):
    def __init__(self, size: int = 160) -> None:
        self.data = torch.randn(size, 8)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if index % 32 == 0:
            time.sleep(0.03)
        return self.data[index], index % 2


class FailingDataset(Dataset):
    def __len__(self) -> int:
        return 16

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if index == 5:
            raise RuntimeError("boom in __getitem__")
        return torch.ones(4), index


class FailingCollate:
    def __call__(self, batch: list[Any]) -> Any:
        raise ValueError("boom in collate_fn")


def _failing_worker_init(worker_id: int) -> None:
    raise RuntimeError(f"worker_init_fn failed on {worker_id}")


def _make_compute_heavy_step():
    model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 4))
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        x, y = batch
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    return step


def _make_fast_step():
    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        _ = batch[0].sum()

    return step


def _make_loader_factory(config: LoaderConfig) -> DataLoader:
    ds = TensorDataset(torch.randn(128, 16), torch.randint(0, 4, (128,)))
    return DataLoader(ds, batch_size=16, **config.to_dataloader_kwargs())


def test_bounded_latency_collector_exact_and_sampled() -> None:
    exact = BoundedLatencyCollector(max_samples=100, seed=7)
    values = [0.001 * (i + 1) for i in range(25)]
    exact.extend(values)
    exact.add(float("nan"))
    exact.add(float("inf"))
    exact.add(-1.0)
    stats = exact.summarize(samples_processed=250, elapsed_s=sum(values))
    assert stats.count == 25
    assert stats.non_finite_excluded == 3
    assert stats.exact_percentiles is True
    assert stats.min_s == pytest.approx(0.001)
    assert stats.max_s == pytest.approx(0.025)
    assert stats.p50_s == pytest.approx(0.013)
    assert stats.p90_s is not None and stats.p95_s is not None and stats.p99_s is not None
    assert stats.p50_s <= stats.p90_s <= stats.p95_s <= stats.p99_s <= stats.max_s
    assert stats.small_sample_caveat is None

    sampled = BoundedLatencyCollector(max_samples=50, seed=7)
    for i in range(500):
        sampled.add(0.001 + (i % 10) * 0.0005)
    s_stats = sampled.summarize(samples_processed=5000)
    assert s_stats.count == 500
    assert s_stats.stored_sample_count == 50
    assert s_stats.exact_percentiles is False
    assert s_stats.small_sample_caveat is not None and "reservoir" in s_stats.small_sample_caveat

    small = BoundedLatencyCollector(max_samples=50, seed=7)
    small.extend([0.01, 0.02, 0.03])
    sm_stats = small.summarize()
    assert (
        sm_stats.small_sample_caveat is not None
        and "discretization" in sm_stats.small_sample_caveat
    )


def test_standalone_loader_only_profile_and_exports(tmp_path: Path) -> None:
    ds = TensorDataset(torch.randn(192, 16), torch.randint(0, 4, (192,)))
    loader = DataLoader(ds, batch_size=16, num_workers=0, shuffle=True)

    result = profile(dataloader=loader, device="cpu", max_batches=8)
    assert result.schema_version == PROFILER_SCHEMA_VERSION
    assert result.mode == "loader"
    assert result.scope == "loader"
    assert result.config == LoaderConfig(num_workers=0)
    assert result.metrics.total_batches == 8
    assert result.metrics.total_samples == 128
    assert result.metrics.full_epoch is False
    assert result.metrics.coverage_ratio == pytest.approx(8 / 12)
    assert result.metrics.batch_latency.count == 7
    assert result.metrics.fetch_latency.count == 7
    assert result.bottlenecks.classification != "compute_bound"
    assert result.duration_s > 0.0

    summary = result.summary()
    assert "APDO Profile Summary" in summary
    assert "Bottleneck diagnosis" in summary
    assert "Recommendations" in summary

    json_path = tmp_path / "profile.json"
    html_path = tmp_path / "profile.html"
    trace_path = tmp_path / "trace.json"
    json_text = result.to_json(json_path)
    html_text = result.to_html(html_path)
    trace_text = result.to_chrome_trace(trace_path)

    parsed = json.loads(json_text)
    assert parsed["report_type"] == "apdo_profile"
    assert parsed["schema_version"] == "1.0"
    assert json_path.exists()
    assert html_path.exists()
    assert trace_path.exists()

    assert "<!DOCTYPE html>" in html_text
    assert "http://" not in html_text and "https://" not in html_text
    assert "apdo-profile-data" in html_text

    trace_obj = json.loads(trace_text)
    assert "traceEvents" in trace_obj
    assert trace_obj["otherData"]["clock_domain"] == "time.perf_counter_relative_s"
    duration_events = [ev for ev in trace_obj["traceEvents"] if ev.get("ph") == "X"]
    assert duration_events
    assert all(ev["dur"] >= 0.0 for ev in duration_events)


def test_profile_from_dataset_and_factory() -> None:
    ds = TensorDataset(torch.randn(96, 8), torch.randint(0, 2, (96,)))
    r1 = profile(ds, batch_size=16, device="cpu", max_batches=None)
    assert r1.metrics.full_epoch is True
    assert r1.metrics.total_batches == 6
    assert r1.metrics.coverage_ratio == pytest.approx(1.0)

    r2 = profile(dataloader_factory=_make_loader_factory, device="cpu", max_batches=4)
    assert r2.metrics.total_batches == 4
    assert r2.metrics.lifecycle.construction_s is not None
    assert r2.metrics.lifecycle.construction_s >= 0.0


def test_training_aware_profile_compute_bound() -> None:
    ds = TensorDataset(torch.randn(192, 64), torch.randint(0, 4, (192,)))
    loader = DataLoader(ds, batch_size=16, num_workers=0)

    result = profile(
        dataloader=loader,
        device="cpu",
        mode="training",
        training_step_factory=_make_compute_heavy_step,
        epochs=1,
        max_batches=12,
    )
    assert result.mode == "training"
    assert result.scope == "end_to_end_training"
    assert result.metrics.data_wait_fraction is not None
    assert result.metrics.data_wait_fraction < 0.15
    assert result.metrics.step_latency is not None
    assert result.metrics.step_latency.count == 12
    assert result.bottlenecks.classification == "compute_bound"
    actions = [rec.action for rec in result.recommendations]
    assert "retain_current_configuration" in actions


def test_stage_instrumentation_positive_and_negative_controls() -> None:
    # Negative control: uninstrumented slow transform must not claim storage/transform bound
    uninst = StageDataset(size=48, stage="transform", use_wrapper=False)
    res_uninst = profile(uninst, batch_size=8, device="cpu", max_batches=6, instrument_stages=False)
    assert res_uninst.stages.instrumented is False
    assert res_uninst.bottlenecks.classification not in {
        "storage_bound",
        "decode_bound",
        "transform_bound",
        "collate_bound",
    }
    assert "cpu_transforms" in res_uninst.bottlenecks.unobserved_phases

    # Positive control: instrumented transform -> transform_bound
    inst_t = StageDataset(size=48, stage="transform", use_wrapper=True)
    res_t = profile(inst_t, batch_size=8, device="cpu", max_batches=6, instrument_stages=True)
    assert res_t.stages.instrumented is True
    assert "transform" in res_t.stages.stages
    assert "transform_bound" in res_t.bottlenecks.all_classifications()

    # Positive control: instrumented storage -> storage_bound
    inst_s = StageDataset(size=48, stage="storage", use_wrapper=True)
    res_s = profile(inst_s, batch_size=8, device="cpu", max_batches=6, instrument_stages=True)
    assert "storage_bound" in res_s.bottlenecks.all_classifications()

    # Positive control: instrumented decode -> decode_bound
    inst_d = StageDataset(size=48, stage="decode", use_wrapper=True)
    res_d = profile(inst_d, batch_size=8, device="cpu", max_batches=6, instrument_stages=True)
    assert "decode_bound" in res_d.bottlenecks.all_classifications()

    # Positive control: instrumented slow collate -> collate_bound
    fast_ds = TensorDataset(torch.randn(48, 8), torch.randint(0, 2, (48,)))
    col_loader = DataLoader(fast_ds, batch_size=8, num_workers=0, collate_fn=_slow_collate)
    res_c = profile(dataloader=col_loader, device="cpu", max_batches=6, instrument_stages=True)
    assert "collate_bound" in res_c.bottlenecks.all_classifications()


def test_worker_telemetry_and_persistent_workers_spawn() -> None:
    ds = StageDataset(size=64, stage="transform", use_wrapper=True)
    loader = DataLoader(
        ds,
        batch_size=8,
        num_workers=2,
        persistent_workers=True,
    )
    result = profile(
        dataloader=loader,
        device="cpu",
        epochs=2,
        max_batches=None,
        instrument_stages=True,
    )
    assert result.metrics.measured_epochs == 2
    assert result.metrics.lifecycle.worker_pids_persisted is True
    assert result.resource_usage.worker_count_observed >= 2
    assert result.stages.instrumented is True
    assert "transform" in result.stages.stages
    assert len(result.stages.worker_pids_observed) >= 1
    assert result.metrics.lifecycle.first_vs_subsequent_delta_s is not None
    assert result.metrics.epochs[0].worker_pids == result.metrics.epochs[1].worker_pids


def test_latency_instability_and_negative_controls_unit() -> None:
    spiky = SpikyDataset(size=160)
    res_spiky = profile(spiky, batch_size=8, device="cpu", max_batches=None)
    assert "latency_instability" in res_spiky.bottlenecks.all_classifications()

    # Unit negative controls for diagnostics engine
    dummy_res = ResourceSummary(
        parent_pid=1,
        parent_start_rss_bytes=100_000_000,
        parent_end_rss_bytes=100_000_000,
        parent_peak_rss_bytes=100_000_000,
        parent_pss_bytes=None,
        owned_worker_pids=(),
        worker_count_configured=0,
        worker_count_observed=0,
        worker_rss_by_pid={},
        worker_pss_by_pid={},
        worker_peak_rss_sum_bytes=None,
        aggregate_rss_upper_bound_bytes=100_000_000,
        aggregate_pss_bytes=None,
        rss_shared_pages_caveat="",
        epoch_end_rss_bytes=(100_000_000,),
        memory_retained_between_epochs_bytes=None,
        system_total_bytes=16_000_000_000,
        system_start_available_bytes=8_000_000_000,
        system_min_available_bytes=8_000_000_000,
        peak_system_used_delta_bytes=0,
        system_memory_pressure_fraction=0.5,
        process_cpu_time_s=1.0,
        process_cpu_utilization_ratio=1.0,
        effective_cpu_count=8,
        cuda_memory=CudaMemorySummary(
            available=True,
            device_name="GPU",
            device_total_bytes=8_000_000_000,
            start_allocated_bytes=100_000_000,
            end_allocated_bytes=100_000_000,
            peak_allocated_observed_bytes=200_000_000,
            start_reserved_bytes=200_000_000,
            end_reserved_bytes=200_000_000,
            peak_reserved_observed_bytes=200_000_000,
            delta_allocated_bytes=0,
            global_max_allocated_bytes=200_000_000,
            global_max_reserved_bytes=200_000_000,
            note="",
        ),
        sampled_gpu_utilization_percent=95.0,
        gpu_utilization_sample_count=10,
        gpu_utilization_note="",
        pressure_signals=(),
        limit_bytes=None,
        limit_exceeded=False,
    )
    clean_stats = BatchLatencyStats(
        count=30,
        samples_processed=960,
        mean_s=0.01,
        median_s=0.01,
        min_s=0.009,
        max_s=0.012,
        stdev_s=0.001,
        cv=0.10,
        p50_s=0.01,
        p90_s=0.011,
        p95_s=0.0115,
        p99_s=0.012,
        throughput_samples_per_s=3200.0,
        tail_ratio_p95_p50=1.15,
        tail_ratio_p99_p50=1.20,
        slow_batch_threshold_s=0.03,
        slow_batch_count=0,
        slow_batch_fraction=0.0,
        exact_percentiles=True,
        stored_sample_count=30,
    )
    empty_stages = StageBreakdown(
        instrumented=False,
        stages={},
        total_cumulative_worker_time_s=0.0,
        worker_ids_observed=(),
        worker_pids_observed=(),
        note="",
    )

    # 1. High GPU util (95%) + high transfer share (25%) -> transfer_bound, NOT compute_bound
    diag_transfer = analyze_bottlenecks(
        mode="training",
        config=LoaderConfig(num_workers=0, pin_memory=False),
        device_type="cuda",
        batch_stats=clean_stats,
        fetch_stats=clean_stats,
        startup_fraction=0.02,
        data_wait_fraction=0.03,
        transfer_fraction=0.25,
        transfer_active=True,
        measured_epochs=1,
        full_epoch=True,
        coverage_ratio=1.0,
        stages=empty_stages,
        resources=dummy_res,
        worker_pids_persisted=None,
    )
    assert diag_transfer.classification == "transfer_bound"
    recs_t = generate_recommendations(
        bottlenecks=diag_transfer,
        config=LoaderConfig(num_workers=0, pin_memory=False),
        mode="training",
        device_type="cuda",
        measured_epochs=1,
        full_epoch=True,
        resources=dummy_res,
        stages=empty_stages,
    )
    assert any(r.action == "evaluate_pin_memory" for r in recs_t)

    # 2. Missing transfer fraction when transfer_active=True must not classify as compute_bound
    diag_missing = analyze_bottlenecks(
        mode="training",
        config=LoaderConfig(num_workers=0),
        device_type="cuda",
        batch_stats=clean_stats,
        fetch_stats=clean_stats,
        startup_fraction=0.02,
        data_wait_fraction=0.02,
        transfer_fraction=None,
        transfer_active=True,
        measured_epochs=1,
        full_epoch=True,
        coverage_ratio=1.0,
        stages=empty_stages,
        resources=dummy_res,
        worker_pids_persisted=None,
    )
    assert diag_missing.classification != "compute_bound"

    # 3. Low median wait + severe occasional stalls -> latency_instability, NOT compute_bound
    stally_stats = BatchLatencyStats(
        count=30,
        samples_processed=960,
        mean_s=0.015,
        median_s=0.010,
        min_s=0.009,
        max_s=0.100,
        stdev_s=0.020,
        cv=1.33,
        p50_s=0.010,
        p90_s=0.015,
        p95_s=0.055,
        p99_s=0.095,
        throughput_samples_per_s=2100.0,
        tail_ratio_p95_p50=5.5,
        tail_ratio_p99_p50=9.5,
        slow_batch_threshold_s=0.03,
        slow_batch_count=3,
        slow_batch_fraction=0.10,
        exact_percentiles=True,
        stored_sample_count=30,
    )
    diag_stalls = analyze_bottlenecks(
        mode="training",
        config=LoaderConfig(num_workers=0),
        device_type="cuda",
        batch_stats=stally_stats,
        fetch_stats=stally_stats,
        startup_fraction=0.02,
        data_wait_fraction=0.04,
        transfer_fraction=0.01,
        transfer_active=True,
        measured_epochs=1,
        full_epoch=True,
        coverage_ratio=1.0,
        stages=empty_stages,
        resources=dummy_res,
        worker_pids_persisted=None,
    )
    assert diag_stalls.classification != "compute_bound"
    assert "latency_instability" in diag_stalls.all_classifications()
    assert all(c in BOTTLENECK_CLASSES for c in diag_stalls.all_classifications())


def test_compare_profiles_comparable_and_incompatible(tmp_path: Path) -> None:
    ds = TensorDataset(torch.randn(128, 16), torch.randint(0, 4, (128,)))
    before = profile(
        dataloader=DataLoader(ds, batch_size=16, num_workers=0),
        device="cpu",
        max_batches=None,
    )
    after = profile(
        dataloader=DataLoader(ds, batch_size=16, num_workers=0),
        device="cpu",
        max_batches=None,
    )
    comp = compare_profiles(before, after)
    assert comp.comparable is True
    assert comp.statistically_validated is False
    assert "Descriptive" in comp.note
    assert "comparable" in comp.summary()

    html_comp = after.to_html(tmp_path / "comp.html", comparison=comp)
    assert "Before / After Comparison" in html_comp

    # Incompatible batch count
    shorter = profile(
        dataloader=DataLoader(ds, batch_size=16, num_workers=0),
        device="cpu",
        max_batches=4,
    )
    bad = compare_profiles(before, shorter)
    assert bad.comparable is False
    assert any("total_batches" in r for r in bad.incompatibility_reasons)
    assert bad.sustained_throughput_delta_percent is None


def test_bounded_timeline_truncation_and_unknown_epoch_length() -> None:
    ds = TensorDataset(torch.randn(160, 8), torch.randint(0, 2, (160,)))
    result = profile(
        ds,
        batch_size=8,
        device="cpu",
        max_batches=20,
        max_timeline_batches=5,
        expected_batches_override=0,
    )
    assert result.timeline.total_batches_observed == 20
    assert result.timeline.stored_batches == 5
    assert result.timeline.truncated is True
    assert result.metrics.full_epoch is False
    assert result.metrics.expected_batches is None
    assert result.metrics.lifecycle_projection is None
    assert any("unknown" in w.lower() for w in result.warnings)


def test_html_xss_escaping() -> None:
    ds = TensorDataset(torch.randn(64, 8), torch.randint(0, 2, (64,)))
    wrapped = instrument_dataset(ds, stage='"><script>alert(1)</script>')
    res = profile(wrapped, batch_size=16, device="cpu", max_batches=4)
    rendered = res.to_html()
    assert "<script>alert(1)</script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered


def test_fault_handling_and_pickling_diagnostics() -> None:
    with pytest.raises(DatasetError):
        profile(TensorDataset(torch.empty(0, 4)), batch_size=4, device="cpu")

    with pytest.raises(ConfigurationError):
        profile(
            TensorDataset(torch.randn(32, 4)),
            batch_size=8,
            device="cpu",
            mode="training",
        )

    with pytest.raises(BenchmarkError, match="dataset_exception"):
        profile(FailingDataset(), batch_size=4, device="cpu", max_batches=4)

    ds = TensorDataset(torch.randn(32, 4), torch.randint(0, 2, (32,)))
    with pytest.raises(BenchmarkError, match="collator_exception"):
        profile(
            dataloader=DataLoader(ds, batch_size=8, collate_fn=FailingCollate()),
            device="cpu",
            max_batches=4,
        )

    # Unpicklable local collate_fn under num_workers=1 should trigger pickling_failure hint
    def _local_collate(batch: list[Any]) -> Any:
        return default_collate(batch)

    with pytest.raises(BenchmarkError, match="pickling_failure|worker"):
        profile(
            dataloader=DataLoader(
                ds,
                batch_size=8,
                num_workers=1,
                collate_fn=_local_collate,
                multiprocessing_context="spawn",
            ),
            device="cpu",
            max_batches=4,
        )

    with pytest.raises(BenchmarkError, match="worker_init_failure|worker"):
        profile(
            dataloader=DataLoader(
                ds, batch_size=8, num_workers=1, worker_init_fn=_failing_worker_init
            ),
            device="cpu",
            max_batches=4,
        )


def test_optional_torch_profiler_and_cli_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = TensorDataset(torch.randn(64, 8), torch.randint(0, 2, (64,)))
    res = profile(ds, batch_size=16, device="cpu", max_batches=4, torch_profiler=True)
    assert res.metrics.torch_profiler_summary is not None
    assert res.metrics.torch_profiler_summary.get("available") is True

    mod_file = tmp_path / "cli_prof_fixture.py"
    mod_file.write_text(
        "import torch\n"
        "from torch.utils.data import DataLoader, TensorDataset\n"
        "def make_loader():\n"
        "    ds = TensorDataset(torch.randn(64, 8), torch.randint(0, 2, (64,)))\n"
        "    return DataLoader(ds, batch_size=16)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    jpath = tmp_path / "out.json"
    hpath = tmp_path / "out.html"
    tpath = tmp_path / "out.trace.json"
    code = cli_main(
        [
            "profile",
            "--dataset",
            "cli_prof_fixture:make_loader",
            "--device",
            "cpu",
            "--max-batches",
            "4",
            "--instrument-stages",
            "--json",
            str(jpath),
            "--html",
            str(hpath),
            "--trace",
            str(tpath),
        ]
    )
    assert code == 0
    assert jpath.exists() and hpath.exists() and tpath.exists()
    data = json.loads(jpath.read_text(encoding="utf-8"))
    assert data["report_type"] == "apdo_profile"
    assert data["stages"]["instrumented"] is True


@pytest.mark.cuda
def test_cuda_profiling_and_non_destructive_peak_stats() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    device = torch.device("cuda:0")
    sentinel = torch.empty((1024, 1024), dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    peak_before = torch.cuda.max_memory_allocated(device)
    del sentinel
    torch.cuda.synchronize(device)

    ds = TensorDataset(torch.randn(128, 64), torch.randint(0, 4, (128,)))
    res_std = profile(ds, batch_size=16, device="cuda", max_batches=8, timing_profile="standard")
    res_det = profile(ds, batch_size=16, device="cuda", max_batches=8, timing_profile="detailed")

    peak_after = torch.cuda.max_memory_allocated(device)
    assert peak_after >= peak_before
    assert res_std.metrics.cuda_execution_s is not None and res_std.metrics.cuda_execution_s >= 0.0
    assert (
        res_det.metrics.transfer_device_s is not None and res_det.metrics.transfer_device_s >= 0.0
    )
    assert res_det.resource_usage.cuda_memory is not None
    assert res_det.resource_usage.cuda_memory.available is True
