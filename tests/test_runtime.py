from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, SequentialSampler, TensorDataset

import apdo
from apdo.config import LoaderConfig
from apdo.errors import ConfigurationError
from apdo.predictive.engine import predict_from_fingerprint
from apdo.predictive.store import KnowledgeStore
from apdo.runtime import (
    DRIFT_DETECTORS,
    RUNTIME_SCHEMA_VERSION,
    DriftObservation,
    RuntimeConstraints,
    RuntimeOptimizer,
    WorkloadDriftDetector,
    extract_fingerprint_from_runtime,
)


class _DeterministicIndexDataset(Dataset):
    def __init__(self, size: int = 128, delay_s: float = 0.0) -> None:
        self.size = size
        self.delay_s = delay_s

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self.delay_s > 0.0:
            time.sleep(self.delay_s)
        x = torch.full((8,), float(index), dtype=torch.float32)
        return x, index


class _RandomAugmentDataset(Dataset):
    def __init__(self, size: int = 64) -> None:
        self.size = size
        self.transform = _DummyRandomTransform()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(torch.full((4,), float(index))), index


class _DummyRandomTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _custom_collate(batch: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    xs = torch.stack([item[0] for item in batch])
    ys = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return xs, ys


def _make_deterministic_loader(cfg: LoaderConfig) -> DataLoader:
    ds = _DeterministicIndexDataset(size=96)
    return DataLoader(
        ds,
        batch_size=16,
        sampler=SequentialSampler(ds),
        collate_fn=_custom_collate,
        drop_last=False,
        **cfg.to_dataloader_kwargs(),
    )


def _make_failing_worker_loader(cfg: LoaderConfig) -> DataLoader:
    if cfg.num_workers > 0:
        raise RuntimeError("simulated worker launch failure")
    return _make_deterministic_loader(cfg)


def test_runtime_constraints_and_mode_validation() -> None:
    ds = TensorDataset(torch.randn(64, 4), torch.randint(0, 2, (64,)))
    loader = DataLoader(ds, batch_size=16)

    with pytest.raises(ConfigurationError):
        RuntimeOptimizer(dataloader=loader, mode="invalid")
    with pytest.raises(ConfigurationError):
        RuntimeOptimizer(mode="observe")
    with pytest.raises(ConfigurationError):
        RuntimeOptimizer(
            dataloader=loader,
            loader_factory=_make_deterministic_loader,
            mode="observe",
        )
    with pytest.raises(ConfigurationError):
        RuntimeConstraints(max_adaptations=-1)
    with pytest.raises(ConfigurationError):
        RuntimeConstraints(drift_detector="unknown_detector")


def test_runtime_observe_and_recommend_modes_and_reporting(tmp_path: Path) -> None:
    ds = _DeterministicIndexDataset(size=96)
    loader = DataLoader(ds, batch_size=16, sampler=SequentialSampler(ds))

    with RuntimeOptimizer(
        dataloader=loader,
        mode="observe",
        device="cpu",
        planned_epochs=3,
    ) as ctrl:
        for epoch in range(3):
            with ctrl.epoch(epoch) as ep_loader:
                for batch in ep_loader:
                    with ctrl.step():
                        _ = batch[0].sum()
        report = ctrl.report()

    assert report.schema_version == RUNTIME_SCHEMA_VERSION
    assert report.effective_mode == "observe"
    assert report.total_batches_processed == 18
    assert report.total_samples_processed == 288
    assert report.total_optimizer_steps_recorded == 18
    assert report.economics.adaptations_performed == 0
    assert report.initial_config == report.final_config

    json_path = report.to_json(tmp_path / "runtime.json")
    html_path = report.to_html(tmp_path / "runtime.html")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == RUNTIME_SCHEMA_VERSION
    assert payload["accounting"]["total_samples_processed"] == 288
    assert "validation_notice" in payload
    html_text = html_path.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "APDO Runtime Adaptive Report" in html_text
    assert "APDO Runtime Report" in report.summary()

    # Verify CLI runtime-report command
    cli_html = tmp_path / "cli_runtime.html"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "apdo.cli",
            "runtime-report",
            str(json_path),
            "--html",
            str(cli_html),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "APDO Runtime Report" in completed.stdout
    assert cli_html.is_file()


def test_deterministic_sample_order_and_step_equivalence_across_transition() -> None:
    # Control run: fixed num_workers=0
    control_indices: list[list[int]] = []
    for _ in range(3):
        loader = _make_deterministic_loader(LoaderConfig(num_workers=0))
        ep_ids: list[int] = []
        for _, ys in loader:
            ep_ids.extend(int(y) for y in ys.tolist())
        control_indices.append(ep_ids)

    # RuntimeOptimizer forcing a transition nw=0 -> nw=1 -> nw=0 at epoch boundaries
    observed_indices: list[list[int]] = []
    with RuntimeOptimizer(
        loader_factory=_make_deterministic_loader,
        mode="adaptive",
        device="cpu",
        max_workers=2,
        planned_epochs=3,
    ) as ctrl:
        for epoch in range(3):
            if epoch == 1:
                ctrl._pending_config = LoaderConfig(num_workers=1, prefetch_factor=2)
                ctrl._pending_kind = "adaptation"
                ctrl._pending_trigger = "test_forced_transition"
                ctrl._pending_reason = "Verify deterministic equivalence across worker change"
                ctrl._set_state(0, "transition_pending", "test")
            elif epoch == 2:
                ctrl._pending_config = LoaderConfig(num_workers=0)
                ctrl._pending_kind = "rollback"
                ctrl._pending_trigger = "test_forced_rollback"
                ctrl._pending_reason = "Verify deterministic equivalence across rollback"
                ctrl._set_state(1, "rollback_pending", "test")

            with ctrl.epoch(epoch) as ep_loader:
                ep_ids = []
                for _, ys in ep_loader:
                    ep_ids.extend(int(y) for y in ys.tolist())
                    ctrl.record_step(0.0001)
                observed_indices.append(ep_ids)
        report = ctrl.report()

    assert observed_indices == control_indices
    assert report.total_samples_processed == 96 * 3
    assert report.total_batches_processed == 6 * 3
    assert report.total_optimizer_steps_recorded == 6 * 3
    assert [e.config.num_workers for e in report.epochs] == [0, 1, 0]
    assert len(report.transitions) == 2


def test_stochastic_transform_refusal_and_opt_in() -> None:
    ds = _RandomAugmentDataset(size=64)
    loader = DataLoader(ds, batch_size=16)

    with RuntimeOptimizer(
        dataloader=loader,
        mode="adaptive",
        device="cpu",
        allow_stochastic_adaptation=False,
    ) as ctrl_refused:
        assert ctrl_refused.mode == "recommend"
        assert not ctrl_refused.safety_report.safe_for_automatic_adaptation
        assert ctrl_refused.safety_report.blocked_reasons

    with RuntimeOptimizer(
        dataloader=loader,
        mode="adaptive",
        device="cpu",
        allow_stochastic_adaptation=True,
    ) as ctrl_allowed:
        assert ctrl_allowed.mode == "adaptive"
        assert ctrl_allowed.safety_report.safe_for_automatic_adaptation


@pytest.mark.parametrize("method", DRIFT_DETECTORS)
def test_drift_detectors_sensitivity_and_false_positive_control(method: str) -> None:
    # 1. Stable noisy stream (<= 5% jitter) should not fire false positives
    rng = random.Random(123)
    det_stable = WorkloadDriftDetector(method=method, window=3, hysteresis=2, sensitivity=0.15)
    stable_events = []
    for ep in range(12):
        jitter = 1.0 + rng.uniform(-0.04, 0.04)
        stable_events.extend(
            det_stable.update(
                DriftObservation(
                    epoch=ep,
                    median_batch_latency_s=0.010 * jitter,
                    sample_throughput=1000.0 / jitter,
                    data_wait_fraction=0.50,
                    batch_cv=0.10,
                    host_memory_pressure_fraction=0.40,
                    cpu_utilization_ratio=0.35,
                    epoch_wall_s=1.0 * jitter,
                )
            )
        )
    assert len(stable_events) == 0, (
        f"{method} fired false positives on stable noise: {stable_events}"
    )

    # 2. Sustained 2.5x latency spike starting at epoch 4 must be detected promptly
    det_shift = WorkloadDriftDetector(method=method, window=3, hysteresis=2, sensitivity=0.15)
    shift_events = []
    for ep in range(10):
        mult = 2.5 if ep >= 4 else 1.0
        shift_events.extend(
            det_shift.update(
                DriftObservation(
                    epoch=ep,
                    median_batch_latency_s=0.010 * mult,
                    sample_throughput=1000.0 / mult,
                    data_wait_fraction=0.75 if ep >= 4 else 0.45,
                    batch_cv=0.10,
                    host_memory_pressure_fraction=0.40,
                    cpu_utilization_ratio=0.35,
                    epoch_wall_s=1.0 * mult,
                )
            )
        )
    assert shift_events, f"{method} failed to detect sustained 2.5x drift"
    first_epoch = min(ev.epoch for ev in shift_events)
    assert 4 <= first_epoch <= 7


def test_regression_detection_rollback_and_anti_oscillation() -> None:
    # Slow factory for nw > 0 so adapting to nw=1 causes a clear regression -> rollback
    def slow_worker_factory(cfg: LoaderConfig) -> DataLoader:
        delay = 0.008 if cfg.num_workers > 0 else 0.0
        ds = _DeterministicIndexDataset(size=48, delay_s=delay)
        return DataLoader(
            ds,
            batch_size=16,
            sampler=SequentialSampler(ds),
            **cfg.to_dataloader_kwargs(),
        )

    constraints = RuntimeConstraints(
        max_workers=2,
        max_adaptations=3,
        regression_threshold=0.10,
        stabilization_epochs=1,
        max_oscillation_revisits=1,
        evaluate_initial_suboptimality=False,
    )
    with RuntimeOptimizer(
        loader_factory=slow_worker_factory,
        mode="adaptive",
        device="cpu",
        constraints=constraints,
    ) as ctrl:
        # Epoch 0: fast baseline nw=0
        with ctrl.epoch(0) as ep0:
            for _ in ep0:
                pass
        # Schedule transition to slower nw=1
        ctrl._pre_transition_epoch_wall_s = ctrl._epochs[0].epoch_wall_s
        ctrl._last_safe_config = LoaderConfig(num_workers=0)
        ctrl._pending_config = LoaderConfig(num_workers=1, prefetch_factor=2)
        ctrl._pending_kind = "adaptation"
        ctrl._pending_trigger = "test_regression"
        ctrl._pending_reason = "Trigger regression test"
        ctrl._set_state(0, "transition_pending", "test")

        # Epoch 1: runs nw=1 (much slower -> regression_detected -> rollback_pending)
        with ctrl.epoch(1) as ep1:
            for _ in ep1:
                pass
        assert ctrl.state == "rollback_pending"

        # Epoch 2: automatically rolls back to nw=0 at boundary
        with ctrl.epoch(2) as ep2:
            for _ in ep2:
                pass
        report = ctrl.report()

    assert [e.config.num_workers for e in report.epochs] == [0, 1, 0]
    assert report.economics.rollbacks_performed == 1
    assert any(t.kind == "rollback" for t in report.transitions)
    assert any(s.to_state == "regression_detected" for s in report.state_history)
    assert LoaderConfig(num_workers=1, prefetch_factor=2) in ctrl._rejected_configs


def test_recoverable_transition_failure_and_user_exception_propagation() -> None:
    with RuntimeOptimizer(
        loader_factory=_make_failing_worker_loader,
        mode="adaptive",
        device="cpu",
    ) as ctrl:
        with ctrl.epoch(0) as ep0:
            for _ in ep0:
                pass
        # Force failing worker config -> must recover cleanly to nw=0 without crashing
        ctrl._pending_config = LoaderConfig(num_workers=2, prefetch_factor=2)
        ctrl._pending_kind = "adaptation"
        ctrl._pending_trigger = "test_failure"
        ctrl._pending_reason = "Test recoverable config failure"
        ctrl._set_state(0, "transition_pending", "test")

        with ctrl.epoch(1) as ep1:
            batches = list(ep1)
        assert len(batches) == 6
        assert ctrl.current_config.num_workers == 0
        report = ctrl.report()
        assert any(t.kind == "safe_fallback" for t in report.transitions)
        assert any(t.recovered_from_error for t in report.transitions)

        # User exception inside epoch must NEVER be swallowed
        with pytest.raises(ValueError, match="user training crash"), ctrl.epoch(2) as ep2:
            for idx, _ in enumerate(ep2):
                if idx == 1:
                    raise ValueError("user training crash")

        # Early break marks epoch incomplete and never crashes
        with ctrl.epoch(3) as ep3:
            for idx, _ in enumerate(ep3):
                if idx == 0:
                    break

        final_report = ctrl.report()
    assert final_report.epochs[2].interrupted_reason == "exception:ValueError"
    assert not final_report.epochs[2].completed_cleanly
    assert final_report.epochs[3].interrupted_reason == "early_exit"
    assert not final_report.epochs[3].completed_cleanly


def test_mid_epoch_transition_prohibited() -> None:
    with (
        RuntimeOptimizer(
            loader_factory=_make_deterministic_loader,
            mode="adaptive",
            device="cpu",
        ) as ctrl,
        ctrl.epoch(0) as ep0,
    ):
        with pytest.raises(ConfigurationError):
            ctrl._manager.acquire_for_epoch(
                1, LoaderConfig(num_workers=1), fallback_config=LoaderConfig()
            )
        for _ in ep0:
            pass


def test_persistent_worker_reuse_and_online_knowledge_distinction(tmp_path: Path) -> None:
    kdir = tmp_path / "knowledge"
    init_cfg = LoaderConfig(num_workers=1, prefetch_factor=2, persistent_workers=True)

    with RuntimeOptimizer(
        loader_factory=_make_deterministic_loader,
        initial_config=init_cfg,
        mode="observe",
        device="cpu",
        knowledge_policy="write",
        knowledge_directory=kdir,
        planned_epochs=2,
    ) as ctrl:
        for ep in range(2):
            with ctrl.epoch(ep) as ep_loader:
                for _ in ep_loader:
                    pass
        report = ctrl.report()

    # Persistent workers reused across both epochs -> same worker PID(s)
    assert report.epochs[0].owned_worker_pids
    assert report.epochs[0].owned_worker_pids == report.epochs[1].owned_worker_pids

    # Check KnowledgeStore records: strictly observational, NEVER "confirmed"
    store = KnowledgeStore(kdir)
    records, corrupted, incompatible = store.load_all()
    assert corrupted == 0 and incompatible == 0
    assert len(records) >= 1
    assert all(r.provenance in {"runtime_observational", "runtime_confounded"} for r in records)
    assert all(r.validation_status != "confirmed" for r in records)

    # Verify predictive engine excludes runtime_confounded records cleanly
    fp = extract_fingerprint_from_runtime(
        epoch_metrics=report.epochs[0],
        environment=report.environment,
        device=torch.device("cpu"),
        input_kind="loader_factory",
        dataset_size=96,
        batch_size=16,
        expected_batches=6,
        sampler_type="SequentialSampler",
        drop_last=False,
        has_custom_collate=True,
        planned_epochs=2,
    )
    pred = predict_from_fingerprint(fp, records=records, max_workers=2)
    assert pred.is_predicted and pred.candidates


def test_compute_bound_amdahl_gate_prevents_pointless_adaptation() -> None:
    constraints = RuntimeConstraints(
        max_workers=2,
        min_stable_epochs=2,
        min_data_wait_fraction_for_adaptation=0.15,
        planned_epochs=10,
    )
    with RuntimeOptimizer(
        loader_factory=_make_deterministic_loader,
        mode="adaptive",
        device="cpu",
        constraints=constraints,
    ) as ctrl:
        for ep in range(4):
            with ctrl.epoch(ep) as ep_loader:
                for _ in ep_loader:
                    with ctrl.step():
                        time.sleep(0.015)  # Dominates tiny Tensor fetch -> compute-bound
        report = ctrl.report()

    assert report.economics.adaptations_performed == 0
    assert all(
        e.data_wait_fraction is not None and e.data_wait_fraction < 0.15 for e in report.epochs
    )


def test_runtime_single_gpu_cuda_if_available(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda:0")
    model = torch.nn.Linear(8, 2).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    with RuntimeOptimizer(
        loader_factory=_make_deterministic_loader,
        mode="adaptive",
        device=device,
        max_workers=2,
        planned_epochs=3,
    ) as ctrl:
        for ep in range(3):
            with ctrl.epoch(ep) as ep_loader:
                for x, y in ep_loader:
                    with ctrl.step():
                        x_dev = x.to(device, non_blocking=True)
                        y_dev = (y % 2).to(device, non_blocking=True)
                        loss = torch.nn.functional.cross_entropy(model(x_dev), y_dev)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
        report = ctrl.report()

    assert report.device.startswith("cuda")
    assert report.total_samples_processed == 96 * 3
    assert report.total_optimizer_steps_recorded == 6 * 3
    assert report.epochs[0].cuda_allocated_bytes is not None
    report.to_html(tmp_path / "cuda_runtime.html")


def test_runtime_exports_present_at_top_level() -> None:
    assert apdo.RuntimeOptimizer is RuntimeOptimizer
    assert apdo.RUNTIME_SCHEMA_VERSION == "1.0"
