from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

import apdo
from apdo import LoaderConfig, optimize
from apdo.benchmark import BatchPlan, benchmark_source
from apdo.lifecycle import project_measurement_lifecycle
from apdo.loader import LoaderSource, LoaderTemplate

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.1.1"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class CpuTransformDataset(Dataset):
    def __init__(self, size: int = 3200, dim: int = 64, work_iters: int = 3) -> None:
        self.x = torch.randn(size, dim)
        self.y = torch.randint(0, 10, (size,))
        self.work_iters = work_iters

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.x[idx]
        for _ in range(self.work_iters):
            v = torch.sin(v) * 0.5 + torch.cos(v) * 0.5
        return v, self.y[idx]


class VariableBatchCollator:
    def __call__(
        self, batch: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = zip(*batch, strict=True)
        return torch.stack(xs), torch.stack(ys)


class SmallGpuTrainFactory:
    def __init__(self, device_str: str, dim: int = 64) -> None:
        self.device_str = device_str
        self.dim = dim

    def __call__(self):
        dev = torch.device(self.device_str)
        model = nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(), nn.Linear(256, 10)).to(dev)
        opt = torch.optim.SGD(model.parameters(), lr=1e-2)
        loss_fn = nn.CrossEntropyLoss()

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
            x, y = batch
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            return float(loss.item())

        return step


def run_lifecycle_coverage_matrix() -> dict[str, Any]:
    """Qualify projection accuracy across 5%, 10%, 25%, 50%, 100% coverages and workload types."""
    coverages = (0.05, 0.10, 0.25, 0.50, 1.00)
    expected_batches = 80
    batch_size = 32
    size = expected_batches * batch_size
    device_cpu = torch.device("cpu")
    device_cuda = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scenarios: list[dict[str, Any]] = [
        {
            "name": "in_memory_nw0",
            "dataset": TensorDataset(torch.randn(size, 64), torch.randint(0, 10, (size,))),
            "config": LoaderConfig(num_workers=0),
            "device": device_cpu,
            "training_factory": None,
            "collate_fn": None,
            "epochs": 1,
        },
        {
            "name": "cpu_heavy_nw0",
            "dataset": CpuTransformDataset(size=size, dim=64, work_iters=4),
            "config": LoaderConfig(num_workers=0),
            "device": device_cpu,
            "training_factory": None,
            "collate_fn": None,
            "epochs": 1,
        },
        {
            "name": "slow_startup_nw1",
            "dataset": TensorDataset(torch.randn(size, 64), torch.randint(0, 10, (size,))),
            "config": LoaderConfig(num_workers=1, prefetch_factor=2, persistent_workers=False),
            "device": device_cpu,
            "training_factory": None,
            "collate_fn": None,
            "epochs": 1,
        },
        {
            "name": "variable_collate_nw0",
            "dataset": TensorDataset(torch.randn(size, 64), torch.randint(0, 10, (size,))),
            "config": LoaderConfig(num_workers=0),
            "device": device_cpu,
            "training_factory": None,
            "collate_fn": VariableBatchCollator(),
            "epochs": 1,
        },
        {
            "name": "gpu_training_nw0",
            "dataset": TensorDataset(torch.randn(size, 64), torch.randint(0, 10, (size,))),
            "config": LoaderConfig(num_workers=0),
            "device": device_cuda,
            "training_factory": SmallGpuTrainFactory(str(device_cuda), dim=64),
            "collate_fn": None,
            "epochs": 1,
        },
    ]

    matrix_rows: list[dict[str, Any]] = []
    for sc in scenarios:
        loader = DataLoader(
            sc["dataset"],
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            collate_fn=sc["collate_fn"],
            **sc["config"].to_dataloader_kwargs(),
        )
        template = LoaderTemplate.from_dataloader(loader)
        source = LoaderSource.from_template(template, "dataloader")

        # Measure empirical 100% full epoch
        full_plan = BatchPlan(
            batches=expected_batches,
            steady_samples=max(1, expected_batches - 1) * batch_size,
            expected_batches=expected_batches,
            full_epoch=True,
        )
        full_stage = benchmark_source(
            source,
            (sc["config"],),
            phase="full_truth",
            device=sc["device"],
            plan=full_plan,
            warmup_rounds=1,
            rounds=3,
            max_ram_bytes=None,
            seed=42,
            epochs=sc["epochs"],
            training_step_factory=sc["training_factory"],
        )
        full_proj = project_measurement_lifecycle(
            full_stage.measurements[0], expected_batches=expected_batches
        )
        assert full_proj is not None
        actual_first_s = full_proj.projected_first_epoch_s

        for cov in coverages:
            cap_batches = max(2, int(round(expected_batches * cov)))
            is_full = cap_batches >= expected_batches
            plan = BatchPlan(
                batches=cap_batches,
                steady_samples=max(1, cap_batches - 1) * batch_size,
                expected_batches=expected_batches,
                full_epoch=is_full,
            )
            st = benchmark_source(
                source,
                (sc["config"],),
                phase=f"cov_{int(cov * 100)}",
                device=sc["device"],
                plan=plan,
                warmup_rounds=1,
                rounds=3,
                max_ram_bytes=None,
                seed=42,
                epochs=sc["epochs"],
                training_step_factory=sc["training_factory"],
            )
            proj = project_measurement_lifecycle(
                st.measurements[0], expected_batches=expected_batches
            )
            assert proj is not None
            abs_err = abs(proj.projected_first_epoch_s - actual_first_s)
            signed_bias = proj.projected_first_epoch_s - actual_first_s
            rel_err_pct = (abs_err / actual_first_s) * 100.0 if actual_first_s > 0 else None
            matrix_rows.append(
                {
                    "scenario": sc["name"],
                    "target_coverage": cov,
                    "measured_batches": cap_batches,
                    "expected_batches": expected_batches,
                    "actual_full_epoch_s": round(actual_first_s, 6),
                    "projected_first_epoch_s": round(proj.projected_first_epoch_s, 6),
                    "abs_error_s": round(abs_err, 6),
                    "signed_bias_s": round(signed_bias, 6),
                    "relative_error_percent": round(rel_err_pct, 2)
                    if rel_err_pct is not None
                    else None,
                    "is_projected": proj.is_projected,
                    "evidence": proj.evidence,
                }
            )

    payload = {
        "apdo_version": apdo.__version__,
        "expected_batches": expected_batches,
        "rows": matrix_rows,
    }
    _write_json(EVIDENCE_ROOT / "lifecycle" / "coverage_matrix.json", payload)
    return payload


def run_controlled_profitable_adoption_and_budget() -> dict[str, Any]:
    """Demonstrate controlled positive profitable adoption + budget reservation error tracking."""
    ds = TensorDataset(torch.randn(4096, 64), torch.randint(0, 10, (4096,)))
    base_loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)

    t0 = time.perf_counter()
    res_adopt = optimize(
        dataloader=base_loader,
        device="cpu",
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=None,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=40,
        planned_sessions=1,
        seed=42,
    )
    wall_adopt = time.perf_counter() - t0
    res_adopt.to_json(EVIDENCE_ROOT / "economics" / "controlled_profitable_adoption.json")

    t0 = time.perf_counter()
    res_budget = optimize(
        dataloader=base_loader,
        device="cpu",
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=None,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="performance",
        time_budget_s=60.0,
        planned_epochs=40,
        seed=42,
    )
    wall_budget = time.perf_counter() - t0
    res_budget.to_json(EVIDENCE_ROOT / "budget" / "controlled_budget_60s.json")

    # Capped window representativeness check with profitable policy
    res_capped = optimize(
        dataloader=base_loader,
        device="cpu",
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=8,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=40,
        seed=42,
    )
    res_capped.to_json(EVIDENCE_ROOT / "representativeness" / "controlled_capped_profitable.json")

    summary = {
        "apdo_version": apdo.__version__,
        "controlled_profitable_adoption": {
            "wall_s": round(wall_adopt, 4),
            "validation_status": res_adopt.validation.status,
            "valid_pairs": res_adopt.validation.valid_pairs,
            "adoption_decision": res_adopt.adoption_decision,
            "best_config": res_adopt.best_config.to_dict(),
            "profitability": res_adopt.profitability.to_dict() if res_adopt.profitability else None,
            "representativeness": (
                res_adopt.lifecycle_projection.get("representativeness")
                if res_adopt.lifecycle_projection
                else None
            ),
        },
        "controlled_budget_60s": {
            "wall_s": round(wall_budget, 4),
            "validation_status": res_budget.validation.status,
            "valid_pairs": res_budget.validation.valid_pairs,
            "predicted_validation_cost_s": res_budget.budget.get("predicted_validation_cost_s"),
            "actual_validation_cost_s": res_budget.budget.get("actual_validation_cost_s"),
            "validation_reservation_error_s": res_budget.budget.get(
                "validation_reservation_error_s"
            ),
            "budget_overrun_s": res_budget.budget.get("budget_overrun_s"),
        },
        "controlled_capped_profitable": {
            "validation_status": res_capped.validation.status,
            "adoption_decision": res_capped.adoption_decision,
            "best_config": res_capped.best_config.to_dict(),
            "representativeness": (
                res_capped.lifecycle_projection.get("representativeness")
                if res_capped.lifecycle_projection
                else None
            ),
        },
    }
    _write_json(EVIDENCE_ROOT / "economics" / "summary.json", summary)
    return summary


def run_stress_20() -> dict[str, Any]:
    ds = TensorDataset(torch.randn(512, 32), torch.randint(0, 4, (512,)))
    loader = DataLoader(ds, batch_size=64, num_workers=0)
    durations: list[float] = []
    passed = 0
    for run_idx in range(20):
        t0 = time.perf_counter()
        res = optimize(
            dataloader=loader,
            device="cpu",
            rounds=2,
            validation_rounds=8,
            max_workers=1,
            search_strategy="efficient",
            selection_metric="amortized",
            recommendation_policy="profitable",
            planned_epochs=10,
            seed=100 + run_idx,
        )
        durations.append(time.perf_counter() - t0)
        assert res.best_config is not None
        passed += 1
    payload = {
        "apdo_version": apdo.__version__,
        "total_runs": 20,
        "passed": passed,
        "failed": 20 - passed,
        "mean_duration_s": round(statistics.mean(durations), 4),
        "max_duration_s": round(max(durations), 4),
    }
    _write_json(EVIDENCE_ROOT / "stress" / "stress20.json", payload)
    return payload


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    print("[v1.1.1] Running lifecycle coverage matrix...", flush=True)
    cov = run_lifecycle_coverage_matrix()
    print(f"  completed {len(cov['rows'])} coverage evaluations", flush=True)
    print("[v1.1.1] Running controlled profitable adoption & budget qualification...", flush=True)
    econ = run_controlled_profitable_adoption_and_budget()
    print(json.dumps(econ, indent=2), flush=True)
    print("[v1.1.1] Running 20-run stress suite...", flush=True)
    stress = run_stress_20()
    print(json.dumps(stress, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
