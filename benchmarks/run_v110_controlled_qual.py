from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import apdo
from apdo import LoaderConfig, optimize
from apdo.lifecycle import project_measurement_lifecycle
from apdo.workload import diagnose_workload

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.1.0"


class CpuTransformDataset(Dataset):
    def __init__(self, size: int = 512, work_iters: int = 0) -> None:
        self.size = size
        self.work_iters = work_iters
        gen = torch.Generator().manual_seed(1234)
        self.x = torch.randn(size, 64, generator=gen)
        self.y = torch.randint(0, 10, (size,), generator=gen)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.x[index]
        if self.work_iters > 0:
            acc = item
            for _ in range(self.work_iters):
                acc = torch.sin(acc) + torch.cos(acc)
            item = acc
        return item, self.y[index]


class ComputeHeavyStepFactory:
    def __init__(self, sleep_s: float = 0.025) -> None:
        self.sleep_s = sleep_s

    def __call__(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        criterion = torch.nn.CrossEntropyLoss()
        sleep_s = self.sleep_s

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
            x, y = batch
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            return float(loss.item())

        return step


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_candidate_pruning_and_budget() -> dict[str, Any]:
    ds_fast = CpuTransformDataset(size=512, work_iters=0)
    loader_nw2 = DataLoader(ds_fast, batch_size=32, num_workers=2)

    results: dict[str, Any] = {}
    for strategy in ("grid", "adaptive", "efficient"):
        t0 = time.perf_counter()
        res = optimize(
            dataloader=loader_nw2,
            device="cpu",
            search_strategy=strategy,
            selection_metric="amortized",
            max_workers=2,
            max_batches=16,
            rounds=2,
            validation_rounds=8,
            planned_epochs=50,
            seed=42,
        )
        wall = time.perf_counter() - t0
        results[f"nw0_dominant_{strategy}"] = {
            "strategy": strategy,
            "wall_s": round(wall, 4),
            "reported_duration_s": round(res.duration_s, 4),
            "best_config": res.best_config.to_dict(),
            "validation_status": res.validation.status,
            "valid_pairs": res.validation.valid_pairs,
            "improvement_percent": res.improvement_percent,
            "measured_candidates": res.search_trace.measured_count if res.search_trace else None,
            "pruned_candidates": res.search_trace.pruned_count if res.search_trace else 0,
            "total_trials": res.search_trace.total_trials if res.search_trace else None,
            "profitability_status": res.profitability.status if res.profitability else None,
            "net_savings_s": res.profitability.net_savings_s if res.profitability else None,
        }
        res.to_json(EVIDENCE_ROOT / "candidate-pruning" / f"nw0_dominant_{strategy}.json")

    ds_heavy = CpuTransformDataset(size=256, work_iters=60)
    loader_heavy = DataLoader(ds_heavy, batch_size=32, num_workers=0)
    t0 = time.perf_counter()
    res_heavy = optimize(
        dataloader=loader_heavy,
        device="cpu",
        search_strategy="efficient",
        selection_metric="sustained",
        max_workers=2,
        max_batches=8,
        rounds=2,
        validation_rounds=8,
        planned_epochs=20,
        seed=42,
    )
    results["cpu_heavy_efficient"] = {
        "wall_s": round(time.perf_counter() - t0, 4),
        "best_config": res_heavy.best_config.to_dict(),
        "search_candidate": res_heavy.search_candidate_config.to_dict(),
        "validation_status": res_heavy.validation.status,
        "pruned_candidates": res_heavy.search_trace.pruned_count if res_heavy.search_trace else 0,
        "false_pruned_multiworker": (
            res_heavy.search_trace.measured_count <= 1 if res_heavy.search_trace else False
        ),
    }
    res_heavy.to_json(EVIDENCE_ROOT / "candidate-pruning" / "cpu_heavy_efficient.json")

    budget_runs: dict[str, Any] = {}
    for budget_s in (20.0, 45.0):
        for strategy in ("adaptive", "efficient"):
            t0 = time.perf_counter()
            res_b = optimize(
                dataloader=loader_nw2,
                device="cpu",
                search_strategy=strategy,
                selection_metric="amortized",
                time_budget_s=budget_s,
                max_workers=2,
                max_batches=16,
                rounds=2,
                validation_rounds=8,
                seed=42,
            )
            wall = time.perf_counter() - t0
            key = f"{strategy}_budget_{int(budget_s)}s"
            budget_runs[key] = {
                "requested_budget_s": budget_s,
                "actual_wall_s": round(wall, 4),
                "overrun_s": res_b.budget.get("budget_overrun_s"),
                "validation_reserved_s": res_b.budget.get("reserved_validation_s"),
                "validation_status": res_b.validation.status,
                "valid_pairs": res_b.validation.valid_pairs,
                "best_config": res_b.best_config.to_dict(),
                "pruned_count": res_b.search_trace.pruned_count if res_b.search_trace else 0,
            }
            res_b.to_json(EVIDENCE_ROOT / "budget" / f"{key}.json")

    _write_json(EVIDENCE_ROOT / "candidate-pruning" / "summary.json", results)
    _write_json(EVIDENCE_ROOT / "budget" / "summary.json", budget_runs)
    return {"candidate_pruning": results, "budget": budget_runs}


def run_compute_bound_and_lifecycle_and_persistent() -> dict[str, Any]:
    ds = CpuTransformDataset(size=256, work_iters=0)
    loader = DataLoader(ds, batch_size=32, num_workers=0)

    t0 = time.perf_counter()
    cb_eff = optimize(
        dataloader=loader,
        device="cpu",
        mode="training",
        training_step_factory=ComputeHeavyStepFactory(sleep_s=0.025),
        search_strategy="efficient",
        early_stopping=True,
        epochs=1,
        max_workers=2,
        max_batches=8,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        planned_epochs=5,
        seed=42,
    )
    cb_eff_wall = time.perf_counter() - t0
    cb_eff.to_json(EVIDENCE_ROOT / "compute-bound" / "compute_bound_efficient.json")

    t0 = time.perf_counter()
    cb_grid = optimize(
        dataloader=loader,
        device="cpu",
        mode="training",
        training_step_factory=ComputeHeavyStepFactory(sleep_s=0.025),
        search_strategy="adaptive",
        early_stopping=False,
        epochs=1,
        max_workers=2,
        max_batches=8,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        planned_epochs=5,
        seed=42,
    )
    cb_grid_wall = time.perf_counter() - t0
    cb_grid.to_json(EVIDENCE_ROOT / "compute-bound" / "compute_bound_adaptive.json")

    compute_summary = {
        "efficient_early_stop": {
            "wall_s": round(cb_eff_wall, 4),
            "classification": (cb_eff.workload_diagnostic or {}).get("classification"),
            "data_wait_fraction": (cb_eff.workload_diagnostic or {}).get("data_wait_fraction"),
            "early_stop": cb_eff.early_stop,
            "best_config": cb_eff.best_config.to_dict(),
            "pruned_count": cb_eff.search_trace.pruned_count if cb_eff.search_trace else 0,
        },
        "adaptive_baseline": {
            "wall_s": round(cb_grid_wall, 4),
            "classification": (cb_grid.workload_diagnostic or {}).get("classification"),
            "best_config": cb_grid.best_config.to_dict(),
            "validation_status": cb_grid.validation.status,
        },
        "cost_reduction_percent": round((1.0 - cb_eff_wall / max(1e-6, cb_grid_wall)) * 100.0, 2),
    }
    _write_json(EVIDENCE_ROOT / "compute-bound" / "summary.json", compute_summary)

    ds_life = CpuTransformDataset(size=1024, work_iters=5)
    loader_life = DataLoader(ds_life, batch_size=32, num_workers=0)
    capped = optimize(
        dataloader=loader_life,
        device="cpu",
        search_strategy="efficient",
        selection_metric="amortized",
        max_workers=1,
        max_batches=8,
        rounds=2,
        validation=False,
        seed=42,
    )
    full = optimize(
        dataloader=loader_life,
        device="cpu",
        search_strategy="efficient",
        selection_metric="amortized",
        max_workers=1,
        max_batches=None,
        rounds=2,
        validation=False,
        seed=42,
    )
    capped_base = next(
        m for m in capped.measurements if m.succeeded and m.config == LoaderConfig(0)
    )
    full_base = next(m for m in full.measurements if m.succeeded and m.config == LoaderConfig(0))
    proj = project_measurement_lifecycle(capped_base, expected_batches=32, planned_epochs=5)
    actual_full_s = full_base.summary.median_total_elapsed_s if full_base.summary else None
    proj_s = proj.projected_first_epoch_s if proj else None
    rel_err = (
        abs(proj_s - actual_full_s) / actual_full_s * 100.0
        if proj_s is not None and actual_full_s
        else None
    )
    lifecycle_summary = {
        "capped_batches": 8,
        "full_epoch_batches": 32,
        "projected_first_epoch_s": round(proj_s, 5) if proj_s is not None else None,
        "measured_full_epoch_s": round(actual_full_s, 5) if actual_full_s is not None else None,
        "absolute_error_s": round(abs(proj_s - actual_full_s), 5)
        if proj_s is not None and actual_full_s is not None
        else None,
        "relative_error_percent": round(rel_err, 2) if rel_err is not None else None,
        "projection": proj.to_dict() if proj else None,
    }
    _write_json(EVIDENCE_ROOT / "lifecycle" / "summary.json", lifecycle_summary)

    res_persist = optimize(
        dataloader=DataLoader(
            CpuTransformDataset(size=256, work_iters=15),
            batch_size=32,
            num_workers=1,
            persistent_workers=True,
        ),
        device="cpu",
        search_strategy="grid",
        epochs=2,
        max_workers=1,
        max_batches=8,
        rounds=2,
        validation=False,
        seed=42,
    )
    persist_m = next(
        (m for m in res_persist.measurements if m.succeeded and m.config.persistent_workers),
        None,
    )
    nonpersist_m = next(
        (
            m
            for m in res_persist.measurements
            if m.succeeded and m.config.num_workers == 1 and not m.config.persistent_workers
        ),
        None,
    )
    persist_proj = (
        project_measurement_lifecycle(persist_m, expected_batches=8, planned_epochs=10)
        if persist_m is not None
        else None
    )
    nonpersist_proj = (
        project_measurement_lifecycle(nonpersist_m, expected_batches=8, planned_epochs=10)
        if nonpersist_m is not None
        else None
    )
    persist_summary = {
        "persistent_workers_true": persist_proj.to_dict() if persist_proj else None,
        "persistent_workers_false": nonpersist_proj.to_dict() if nonpersist_proj else None,
    }
    _write_json(EVIDENCE_ROOT / "persistent-workers" / "summary.json", persist_summary)

    t0 = time.perf_counter()
    for _ in range(50):
        diagnose_workload(capped_base, mode="loader")
        project_measurement_lifecycle(capped_base, expected_batches=32, planned_epochs=10)
    diag_avg_ms = (time.perf_counter() - t0) / 50.0 * 1000.0
    _write_json(
        EVIDENCE_ROOT / "diagnostics" / "overhead.json",
        {
            "iterations": 50,
            "avg_diagnostic_plus_projection_ms": round(diag_avg_ms, 4),
            "note": "Direct timing of diagnose_workload + project_measurement_lifecycle per call.",
        },
    )
    return {
        "compute_bound": compute_summary,
        "lifecycle": lifecycle_summary,
        "persistent_workers": persist_summary,
        "diagnostic_overhead_ms": round(diag_avg_ms, 4),
    }


def run_stress_20() -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    ds = TensorDataset(torch.randn(256, 16), torch.randint(0, 10, (256,)))
    records: list[dict[str, Any]] = []
    rss_start = proc.memory_info().rss
    peak_rss = rss_start

    for idx in range(20):
        t0 = time.perf_counter()
        loader = DataLoader(ds, batch_size=32, num_workers=0)
        err: str | None = None
        best_desc = ""
        try:
            res = optimize(
                dataloader=loader,
                device="cpu",
                search_strategy="efficient",
                recommendation_policy="profitable",
                planned_epochs=10,
                max_workers=1,
                max_batches=4,
                rounds=2,
                validation=False,
                seed=100 + idx,
            )
            best_desc = res.best_config.describe()
            ok = True
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
        dur = time.perf_counter() - t0
        rss = proc.memory_info().rss
        peak_rss = max(peak_rss, rss)
        children = [c.pid for c in proc.children(recursive=True)]
        records.append(
            {
                "run": idx + 1,
                "success": ok,
                "duration_s": round(dur, 4),
                "parent_rss_bytes": rss,
                "remaining_child_pids": children,
                "cleanup_verified": len(children) == 0,
                "best_config": best_desc,
                "error": err,
            }
        )

    payload = {
        "runs": 20,
        "successes": sum(1 for r in records if r["success"]),
        "failures": sum(1 for r in records if not r["success"]),
        "all_cleanup_verified": all(r["cleanup_verified"] for r in records),
        "parent_rss_start_bytes": rss_start,
        "parent_rss_end_bytes": records[-1]["parent_rss_bytes"],
        "parent_rss_peak_bytes": peak_rss,
        "records": records,
    }
    _write_json(EVIDENCE_ROOT / "stress" / "stress20.json", payload)
    return payload


def main() -> int:
    import sys

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if "--only-nw0-efficient" in sys.argv:
        ds_fast = CpuTransformDataset(size=512, work_iters=0)
        loader_nw2 = DataLoader(ds_fast, batch_size=32, num_workers=2)
        t0 = time.perf_counter()
        res = optimize(
            dataloader=loader_nw2,
            device="cpu",
            search_strategy="efficient",
            selection_metric="amortized",
            max_workers=2,
            max_batches=16,
            rounds=2,
            validation_rounds=8,
            planned_epochs=50,
            seed=42,
        )
        wall = time.perf_counter() - t0
        res.to_json(EVIDENCE_ROOT / "candidate-pruning" / "nw0_dominant_efficient.json")
        summary_path = EVIDENCE_ROOT / "candidate-pruning" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["nw0_dominant_efficient"] = {
            "strategy": "efficient",
            "wall_s": round(wall, 4),
            "reported_duration_s": round(res.duration_s, 4),
            "best_config": res.best_config.to_dict(),
            "validation_status": res.validation.status,
            "valid_pairs": res.validation.valid_pairs,
            "improvement_percent": res.improvement_percent,
            "measured_candidates": res.search_trace.measured_count if res.search_trace else None,
            "pruned_candidates": res.search_trace.pruned_count if res.search_trace else 0,
            "total_trials": res.search_trace.total_trials if res.search_trace else None,
            "profitability_status": res.profitability.status if res.profitability else None,
            "net_savings_s": res.profitability.net_savings_s if res.profitability else None,
        }
        _write_json(summary_path, summary)
        ctrl_path = EVIDENCE_ROOT / "baseline" / "controlled_summary.json"
        if ctrl_path.exists():
            ctrl = json.loads(ctrl_path.read_text(encoding="utf-8"))
            ctrl["part1"]["candidate_pruning"]["nw0_dominant_efficient"] = summary[
                "nw0_dominant_efficient"
            ]
            _write_json(ctrl_path, ctrl)
        print(json.dumps(summary["nw0_dominant_efficient"], indent=2))
        return 0
    print(
        f"Running v1.1.0 controlled qualification with apdo {apdo.__version__} on "
        f"{platform.platform()}"
    )
    part1 = run_candidate_pruning_and_budget()
    part2 = run_compute_bound_and_lifecycle_and_persistent()
    part3 = run_stress_20()
    summary = {
        "apdo_version": apdo.__version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "part1": part1,
        "part2": part2,
        "stress": {
            "runs": part3["runs"],
            "successes": part3["successes"],
            "failures": part3["failures"],
            "all_cleanup_verified": part3["all_cleanup_verified"],
        },
    }
    _write_json(EVIDENCE_ROOT / "baseline" / "controlled_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
