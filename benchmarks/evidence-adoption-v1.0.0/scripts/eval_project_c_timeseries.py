from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

import apdo
from apdo import LoaderConfig, optimize

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from measure_utils import compute_economics, run_timed_epochs  # noqa: E402


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _install_sktime_stub_if_missing() -> bool:
    try:
        import sktime  # noqa: F401

        return False
    except ImportError:
        sktime_mod = types.ModuleType("sktime")
        sktime_datasets = types.ModuleType("sktime.datasets")

        def _missing(*args: Any, **kwargs: Any) -> Any:
            raise ImportError("sktime is not installed; UEA .ts loader unavailable")

        sktime_datasets.load_from_tsfile_to_dataframe = _missing
        sktime_mod.datasets = sktime_datasets
        sys.modules["sktime"] = sktime_mod
        sys.modules["sktime.datasets"] = sktime_datasets
        return True


def build_tsl_args(data_root: Path, data_file: str, num_workers: int) -> argparse.Namespace:
    return argparse.Namespace(
        task_name="long_term_forecast",
        data="ETTm1",
        root_path=str(data_root),
        data_path=data_file,
        features="M",
        target="OT",
        freq="min",
        embed="timeF",
        seq_len=96,
        label_len=48,
        pred_len=96,
        seasonal_patterns="Monthly",
        moving_avg=25,
        enc_in=7,
        dec_in=7,
        c_out=7,
        batch_size=32,
        num_workers=num_workers,
        augmentation_ratio=0,
        seed=2021,
        learning_rate=0.0001,
        use_amp=False,
    )


def run_independent_training(
    *,
    dataset: Any,
    model_cls: Any,
    tsl_args: argparse.Namespace,
    config: LoaderConfig,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    seed_all(seed)
    model = model_cls(tsl_args).float().to(device)
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=tsl_args.learning_rate)
    criterion = nn.MSELoss()

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=tsl_args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=gen,
        **config.to_dataloader_kwargs(),
    )

    def step(batch: tuple[torch.Tensor, ...]) -> float:
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        optimizer.zero_grad()
        batch_x = batch_x.float().to(device, non_blocking=True)
        batch_y = batch_y.float().to(device, non_blocking=True)
        batch_x_mark = batch_x_mark.float().to(device, non_blocking=True)
        batch_y_mark = batch_y_mark.float().to(device, non_blocking=True)
        dec_inp = torch.zeros_like(batch_y[:, -tsl_args.pred_len :, :]).float()
        dec_inp = torch.cat([batch_y[:, : tsl_args.label_len, :], dec_inp], dim=1)
        outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        outputs = outputs[:, -tsl_args.pred_len :, 0:]
        target = batch_y[:, -tsl_args.pred_len :, 0:]
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    metrics = run_timed_epochs(
        loader=loader,
        epochs=epochs,
        step_fn=step,
        device=device,
        sample_count_fn=lambda batch: batch[0].size(0),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate APDO v1.0.0 on Time-Series-Library.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(r"D:\apdo-adoption-work\external_projects\Time-Series-Library"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\apdo-adoption-work\datasets\ETT"),
    )
    parser.add_argument("--data-file", default="ETTm1.csv")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/evidence-adoption-v1.0.0"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--apdo-max-batches", type=int, default=64)
    parser.add_argument("--time-budget-s", type=float, default=120.0)
    parser.add_argument("--baseline-workers", type=int, default=2)
    parser.add_argument("--reuse-budgeted-apdo", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    sktime_stubbed = _install_sktime_stub_if_missing()
    sys.path.insert(0, str(args.project_dir))
    from data_provider.data_factory import data_provider
    from models.DLinear import Model as DLinearModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tsl_args_orig = build_tsl_args(
        args.data_root, args.data_file, num_workers=args.baseline_workers
    )
    train_dataset, orig_loader = data_provider(tsl_args_orig, flag="train")

    original_config = LoaderConfig(num_workers=args.baseline_workers, pin_memory=False)
    default_config = LoaderConfig(num_workers=0, pin_memory=False)
    heuristic_config = LoaderConfig(
        num_workers=min(4, args.max_workers),
        pin_memory=(device.type == "cuda"),
    )

    report_dir = args.output_dir / "external-projects" / "project_c_timeseries"
    report_dir.mkdir(parents=True, exist_ok=True)
    apdo_campaigns: dict[str, Any] = {}
    for strategy in ("grid", "adaptive"):
        for metric in ("sustained", "amortized"):
            key = f"{strategy}_{metric}"
            existing_path = report_dir / f"apdo_{key}.json"
            if args.reuse_budgeted_apdo and existing_path.exists():
                payload = json.loads(existing_path.read_text(encoding="utf-8"))
                rec_cfg = payload["recommended"]["config"]
                init_cfg = payload["settings"]["initial_config"]
                val = payload["validation"]
                prof = payload.get("profitability") or {}
                apdo_campaigns[key] = {
                    "status": "completed",
                    "search_strategy": strategy,
                    "selection_metric": metric,
                    "wall_optimization_cost_s": round(float(payload["duration_s"]), 4),
                    "apdo_reported_duration_s": round(float(payload["duration_s"]), 4),
                    "initial_config": LoaderConfig(**init_cfg).describe(),
                    "search_candidate": LoaderConfig(**val["candidate_config"]).describe(),
                    "best_config": LoaderConfig(**rec_cfg).describe(),
                    "best_config_obj": rec_cfg,
                    "retained_initial": rec_cfg == init_cfg,
                    "validation_status": val["status"],
                    "validation_valid_pairs": val.get("valid_pairs", 0),
                    "validation_improvement_pct": val.get("improvement_percent"),
                    "validation_sign_test_p": val.get("statistical_p_value"),
                    "profitability_status": prof.get("status"),
                    "profitability_summary": prof.get("summary"),
                    "failures": payload.get("failures") or [],
                }
                continue
            t0 = time.perf_counter()
            try:
                res = optimize(
                    dataloader=orig_loader,
                    device=device,
                    mode="loader",
                    epochs=1,
                    rounds=2,
                    validation_rounds=10,
                    max_workers=args.max_workers,
                    max_batches=args.apdo_max_batches,
                    search_strategy=strategy,
                    selection_metric=metric,
                    validation_policy="minimum",
                    min_improvement=0.05,
                    time_budget_s=args.time_budget_s,
                    planned_epochs=args.epochs,
                    planned_sessions=1,
                    seed=42,
                    progress=lambda msg, k=key: print(f"[{k}] {msg}", flush=True),
                )
                wall_s = time.perf_counter() - t0
                apdo_campaigns[key] = {
                    "status": "completed",
                    "search_strategy": strategy,
                    "selection_metric": metric,
                    "wall_optimization_cost_s": round(wall_s, 4),
                    "apdo_reported_duration_s": round(res.duration_s, 4),
                    "initial_config": res.settings.initial_config.describe(),
                    "search_candidate": res.search_candidate_config.describe(),
                    "best_config": res.best_config.describe(),
                    "best_config_obj": {
                        "num_workers": res.best_config.num_workers,
                        "pin_memory": res.best_config.pin_memory,
                        "prefetch_factor": res.best_config.prefetch_factor,
                        "persistent_workers": res.best_config.persistent_workers,
                    },
                    "retained_initial": res.best_config == res.settings.initial_config,
                    "validation_status": res.validation.status,
                    "validation_valid_pairs": res.validation.valid_pairs,
                    "validation_improvement_pct": res.validation.improvement_percent,
                    "validation_sign_test_p": res.validation.statistical_p_value,
                    "profitability_status": res.profitability.status if res.profitability else None,
                    "profitability_summary": (
                        res.profitability.summary() if res.profitability else None
                    ),
                    "failures": res.to_dict().get("failures") or [],
                }
                res.to_json(existing_path)
            except Exception as exc:
                wall_s = time.perf_counter() - t0
                apdo_campaigns[key] = {
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "wall_optimization_cost_s": round(wall_s, 4),
                }

    unbudgeted_key = "adaptive_amortized_unbudgeted"
    t0 = time.perf_counter()
    res_unb = optimize(
        dataloader=orig_loader,
        device=device,
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=10,
        max_workers=args.max_workers,
        max_batches=args.apdo_max_batches,
        search_strategy="adaptive",
        selection_metric="amortized",
        validation_policy="minimum",
        min_improvement=0.05,
        time_budget_s=None,
        planned_epochs=args.epochs,
        planned_sessions=1,
        seed=42,
        progress=lambda msg: print(f"[{unbudgeted_key}] {msg}", flush=True),
    )
    wall_unb = time.perf_counter() - t0
    apdo_campaigns[unbudgeted_key] = {
        "status": "completed",
        "search_strategy": "adaptive",
        "selection_metric": "amortized",
        "time_budget_s": None,
        "wall_optimization_cost_s": round(wall_unb, 4),
        "apdo_reported_duration_s": round(res_unb.duration_s, 4),
        "initial_config": res_unb.settings.initial_config.describe(),
        "search_candidate": res_unb.search_candidate_config.describe(),
        "best_config": res_unb.best_config.describe(),
        "best_config_obj": {
            "num_workers": res_unb.best_config.num_workers,
            "pin_memory": res_unb.best_config.pin_memory,
            "prefetch_factor": res_unb.best_config.prefetch_factor,
            "persistent_workers": res_unb.best_config.persistent_workers,
        },
        "retained_initial": res_unb.best_config == res_unb.settings.initial_config,
        "validation_status": res_unb.validation.status,
        "validation_valid_pairs": res_unb.validation.valid_pairs,
        "validation_improvement_pct": res_unb.validation.improvement_percent,
        "validation_sign_test_p": res_unb.validation.statistical_p_value,
        "profitability_status": res_unb.profitability.status if res_unb.profitability else None,
        "profitability_summary": (
            res_unb.profitability.summary() if res_unb.profitability else None
        ),
        "failures": res_unb.to_dict().get("failures") or [],
    }
    res_unb.to_json(report_dir / f"apdo_{unbudgeted_key}.json")

    primary_key = unbudgeted_key
    primary = apdo_campaigns[primary_key]
    primary_cfg = LoaderConfig(**primary["best_config_obj"])

    paired_runs: list[dict[str, Any]] = []
    base_durations: list[float] = []
    rec_durations: list[float] = []
    for pair_idx in range(args.pairs):
        pair_seed = 300 + pair_idx
        order = ("baseline", "recommended") if pair_idx % 2 == 0 else ("recommended", "baseline")
        pair_record: dict[str, Any] = {
            "pair_index": pair_idx,
            "seed": pair_seed,
            "execution_order": list(order),
        }
        for label in order:
            cfg = original_config if label == "baseline" else primary_cfg
            metrics = run_independent_training(
                dataset=train_dataset,
                model_cls=DLinearModel,
                tsl_args=tsl_args_orig,
                config=cfg,
                device=device,
                epochs=args.epochs,
                seed=pair_seed,
            )
            pair_record[label] = metrics
            print(
                f"[pair {pair_idx}] {label} ({cfg.describe()}): "
                f"{metrics['full_training_duration_s']}s",
                flush=True,
            )
        base_durations.append(pair_record["baseline"]["full_training_duration_s"])
        rec_durations.append(pair_record["recommended"]["full_training_duration_s"])
        pair_record["work_equivalent"] = (
            pair_record["baseline"]["total_samples"] == pair_record["recommended"]["total_samples"]
            and pair_record["baseline"]["total_optimizer_steps"]
            == pair_record["recommended"]["total_optimizer_steps"]
        )
        paired_runs.append(pair_record)

    strategy_baselines: dict[str, Any] = {}
    for name, cfg in (
        ("pytorch_default", default_config),
        ("manual_heuristic", heuristic_config),
    ):
        strategy_baselines[name] = {
            "config": cfg.describe(),
            "run": run_independent_training(
                dataset=train_dataset,
                model_cls=DLinearModel,
                tsl_args=tsl_args_orig,
                config=cfg,
                device=device,
                epochs=args.epochs,
                seed=400,
            ),
        }

    economics = compute_economics(
        baseline_durations_s=base_durations,
        recommended_durations_s=rec_durations,
        optimization_cost_s=primary["wall_optimization_cost_s"],
        retained_initial_config=primary.get("retained_initial", True),
        validation_status=primary.get("validation_status", "not_possible"),
        epochs_per_run=args.epochs,
    )

    summary = {
        "project": {
            "id": "project_c_timeseries",
            "name": "thuml/Time-Series-Library",
            "repo_url": "https://github.com/thuml/Time-Series-Library",
            "commit_sha": "4e938a1767106324dd753b2a44832bf870a0252e",
            "license": "MIT",
            "dataset": (
                f"{args.data_file} ({len(train_dataset)} sliding windows, seq_len=96, pred_len=96)"
            ),
            "model": "DLinear (models/DLinear.py)",
            "original_dataloader_config": original_config.describe(),
            "batch_size": 32,
            "epochs_per_independent_run": args.epochs,
            "sktime_import_stubbed": sktime_stubbed,
        },
        "environment": {
            "os": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "apdo_version": apdo.__version__,
            "apdo_file": apdo.__file__,
        },
        "primary_campaign": primary_key,
        "apdo_campaigns": apdo_campaigns,
        "paired_independent_training": paired_runs,
        "strategy_comparisons": strategy_baselines,
        "economics": economics,
        "baseline_mean_throughput_samples_s": round(
            statistics.mean(
                p["baseline"]["overall_training_throughput_samples_s"] for p in paired_runs
            ),
            2,
        ),
        "recommended_mean_throughput_samples_s": round(
            statistics.mean(
                p["recommended"]["overall_training_throughput_samples_s"] for p in paired_runs
            ),
            2,
        ),
    }

    (args.output_dir / "training").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "economics").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "training" / "project_c_timeseries_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "economics" / "project_c_timeseries_economics.json").write_text(
        json.dumps(
            {
                "project": summary["project"],
                "primary_campaign": primary_key,
                "economics": economics,
                "apdo_campaigns": apdo_campaigns,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"project": "project_c_timeseries", "economics": economics}, indent=2))


if __name__ == "__main__":
    main()
