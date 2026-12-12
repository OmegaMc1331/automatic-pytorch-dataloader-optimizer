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
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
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


def build_cifar_dataset(data_root: Path) -> torchvision.datasets.CIFAR10:
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    return torchvision.datasets.CIFAR10(
        root=str(data_root),
        train=True,
        download=True,
        transform=transform_train,
    )


def make_loader(
    dataset: torchvision.datasets.CIFAR10,
    config: LoaderConfig,
    *,
    batch_size: int = 128,
    seed: int = 42,
) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    kwargs = config.to_dataloader_kwargs()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        **kwargs,
    )


def make_training_runner(
    model_cls: Any,
    device: torch.device,
    *,
    lr: float = 0.1,
    seed: int = 42,
):
    seed_all(seed)
    model = model_cls().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

    def step(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
        inputs, targets = batch
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        return float(loss.item())

    return model, optimizer, scheduler, step


def make_apdo_training_step_factory(model_cls: Any, device: torch.device):
    def factory():
        model = model_cls().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
            inputs, targets = batch
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        return step

    return factory


def run_independent_training(
    *,
    dataset: torchvision.datasets.CIFAR10,
    model_cls: Any,
    config: LoaderConfig,
    device: torch.device,
    epochs: int,
    seed: int,
) -> dict[str, Any]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, optimizer, scheduler, step_fn = make_training_runner(model_cls, device, seed=seed)
    model.train()
    loader = make_loader(dataset, config, batch_size=128, seed=seed)
    metrics = run_timed_epochs(
        loader=loader,
        epochs=epochs,
        step_fn=step_fn,
        device=device,
        sample_count_fn=lambda batch: batch[0].size(0),
    )
    for _ in range(epochs):
        scheduler.step()
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate APDO v1.0.0 on kuangliu/pytorch-cifar.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(r"D:\apdo-adoption-work\external_projects\pytorch-cifar"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\apdo-adoption-work\datasets\cifar10"),
    )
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
    parser.add_argument("--reuse-apdo", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    sys.path.insert(0, str(args.project_dir))
    from models.resnet import ResNet18

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_cifar_dataset(args.data_root)

    original_config = LoaderConfig(num_workers=2, pin_memory=False)
    default_config = LoaderConfig(num_workers=0, pin_memory=False)
    heuristic_config = LoaderConfig(
        num_workers=min(4, args.max_workers),
        pin_memory=(device.type == "cuda"),
    )

    campaign_specs = (
        ("adaptive", "amortized", None),
        ("adaptive", "sustained", None),
        ("grid", "amortized", args.time_budget_s),
    )
    report_dir = args.output_dir / "external-projects" / "project_a_cv"
    report_dir.mkdir(parents=True, exist_ok=True)
    apdo_campaigns: dict[str, Any] = {}
    for strategy, metric, budget_s in campaign_specs:
        key = f"{strategy}_{metric}"
        existing_path = report_dir / f"apdo_{key}.json"
        if args.reuse_apdo and existing_path.exists():
            payload = json.loads(existing_path.read_text(encoding="utf-8"))
            rec_cfg = payload["recommended"]["config"]
            init_cfg = payload["settings"]["initial_config"]
            val = payload["validation"]
            prof = payload.get("profitability") or {}
            apdo_campaigns[key] = {
                "search_strategy": strategy,
                "selection_metric": metric,
                "time_budget_s": budget_s,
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
        baseline_loader = DataLoader(
            dataset,
            batch_size=128,
            shuffle=True,
            num_workers=original_config.num_workers,
            pin_memory=original_config.pin_memory,
        )
        t0 = time.perf_counter()
        res = optimize(
            dataloader=baseline_loader,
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
            time_budget_s=budget_s,
            planned_epochs=args.epochs,
            planned_sessions=1,
            seed=42,
            progress=lambda msg, k=key: print(f"[{k}] {msg}", flush=True),
        )
        wall_s = time.perf_counter() - t0
        apdo_campaigns[key] = {
            "search_strategy": strategy,
            "selection_metric": metric,
            "time_budget_s": budget_s,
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
            "profitability_summary": res.profitability.summary() if res.profitability else None,
            "failures": res.to_dict().get("failures") or [],
        }
        report_dir = args.output_dir / "external-projects" / "project_a_cv"
        report_dir.mkdir(parents=True, exist_ok=True)
        res.to_json(report_dir / f"apdo_{key}.json")

    primary_key = "adaptive_amortized"
    primary = apdo_campaigns[primary_key]
    primary_cfg = LoaderConfig(**primary["best_config_obj"])

    paired_runs: list[dict[str, Any]] = []
    base_durations: list[float] = []
    rec_durations: list[float] = []
    for pair_idx in range(args.pairs):
        pair_seed = 100 + pair_idx
        order = ("baseline", "recommended") if pair_idx % 2 == 0 else ("recommended", "baseline")
        pair_record: dict[str, Any] = {
            "pair_index": pair_idx,
            "seed": pair_seed,
            "execution_order": list(order),
        }
        for label in order:
            cfg = original_config if label == "baseline" else primary_cfg
            metrics = run_independent_training(
                dataset=dataset,
                model_cls=ResNet18,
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
                dataset=dataset,
                model_cls=ResNet18,
                config=cfg,
                device=device,
                epochs=args.epochs,
                seed=200,
            ),
        }

    alt_sustained_cfg = LoaderConfig(**apdo_campaigns["adaptive_sustained"]["best_config_obj"])
    if alt_sustained_cfg != primary_cfg and alt_sustained_cfg != original_config:
        strategy_baselines["apdo_adaptive_sustained"] = {
            "config": alt_sustained_cfg.describe(),
            "run": run_independent_training(
                dataset=dataset,
                model_cls=ResNet18,
                config=alt_sustained_cfg,
                device=device,
                epochs=args.epochs,
                seed=200,
            ),
        }

    economics = compute_economics(
        baseline_durations_s=base_durations,
        recommended_durations_s=rec_durations,
        optimization_cost_s=primary["wall_optimization_cost_s"],
        retained_initial_config=primary["retained_initial"],
        validation_status=primary["validation_status"],
        epochs_per_run=args.epochs,
    )

    summary = {
        "project": {
            "id": "project_a_cv",
            "name": "kuangliu/pytorch-cifar",
            "repo_url": "https://github.com/kuangliu/pytorch-cifar",
            "commit_sha": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
            "license": "MIT",
            "dataset": "CIFAR-10 (50,000 train RGB images, PIL transforms)",
            "model": "ResNet18 (models/resnet.py)",
            "original_dataloader_config": original_config.describe(),
            "batch_size": 128,
            "epochs_per_independent_run": args.epochs,
        },
        "environment": {
            "os": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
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
    (args.output_dir / "training" / "project_a_cv_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "economics" / "project_a_cv_economics.json").write_text(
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
    print(json.dumps({"project": "project_a_cv", "economics": economics}, indent=2))


if __name__ == "__main__":
    main()
