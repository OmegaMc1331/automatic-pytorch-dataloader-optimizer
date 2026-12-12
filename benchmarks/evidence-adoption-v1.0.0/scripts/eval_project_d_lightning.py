from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch import LightningDataModule, seed_everything
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import apdo
from apdo import LoaderConfig
from apdo.integrations import optimize_datamodule

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from measure_utils import ResourceMonitor, compute_economics  # noqa: E402


class ExternalMNISTDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: Path,
        batch_size: int = 32,
        loader_config: LoaderConfig | None = None,
    ) -> None:
        super().__init__()
        self.data_root = str(data_root)
        self.batch_size = batch_size
        self.loader_config = loader_config or LoaderConfig()
        dataset = datasets.MNIST(
            self.data_root,
            train=True,
            download=True,
            transform=transforms.ToTensor(),
        )
        self.mnist_train, self.mnist_val = random_split(
            dataset,
            [55000, 5000],
            generator=torch.Generator().manual_seed(42),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.mnist_train,
            batch_size=self.batch_size,
            **self.loader_config.to_dataloader_kwargs(),
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self.mnist_val, batch_size=self.batch_size)


def run_trainer_fit(
    *,
    backbone_cls: Any,
    classifier_cls: Any,
    data_root: Path,
    config: LoaderConfig,
    epochs: int,
    seed: int,
    accelerator: str,
) -> dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_everything(seed, workers=False)
    dm = ExternalMNISTDataModule(data_root, batch_size=32, loader_config=config)
    model = classifier_cls(backbone_cls())
    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    monitor = ResourceMonitor(monitor_gpu=(accelerator == "gpu"))
    monitor.start()
    if accelerator == "gpu":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    trainer.fit(model, datamodule=dm)
    if accelerator == "gpu":
        torch.cuda.synchronize()
    duration_s = time.perf_counter() - t0
    resources = monitor.stop()
    total_samples = len(dm.mnist_train) * epochs
    total_steps = int(trainer.global_step)
    del trainer, model, dm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "full_training_duration_s": round(duration_s, 4),
        "mean_epoch_duration_s": round(duration_s / max(1, epochs), 4),
        "total_samples": total_samples,
        "total_optimizer_steps": total_steps,
        "overall_training_throughput_samples_s": round(total_samples / duration_s, 2)
        if duration_s > 0
        else 0.0,
        "resources": resources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate APDO v1.0.0 Lightning integration on official backbone_image_classifier."
        )
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(
            r"D:\apdo-adoption-work\external_projects\pytorch-lightning\examples\pytorch\basics"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"D:\apdo-adoption-work\datasets\mnist"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmarks/evidence-adoption-v1.0.0"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--apdo-max-batches", type=int, default=64)
    parser.add_argument("--time-budget-s", type=float, default=120.0)
    args = parser.parse_args()

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    sys.path.insert(0, str(args.project_dir))
    from backbone_image_classifier import Backbone, LitClassifier

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    original_config = LoaderConfig(num_workers=0, pin_memory=False)
    dm = ExternalMNISTDataModule(args.data_root, batch_size=32, loader_config=original_config)

    apdo_campaigns: dict[str, Any] = {}
    for metric in ("sustained", "amortized"):
        key = f"adaptive_{metric}"
        t0 = time.perf_counter()
        res = optimize_datamodule(
            dm,
            device=device_str,
            rounds=2,
            validation_rounds=10,
            max_workers=args.max_workers,
            max_batches=args.apdo_max_batches,
            search_strategy="adaptive",
            selection_metric=metric,
            validation_policy="minimum",
            min_improvement=0.05,
            time_budget_s=None,
            planned_epochs=args.epochs,
            planned_sessions=1,
            seed=42,
            progress=lambda msg, k=key: print(f"[{k}] {msg}", flush=True),
        )
        wall_s = time.perf_counter() - t0
        apdo_campaigns[key] = {
            "search_strategy": "adaptive",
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
            "profitability_summary": res.profitability.summary() if res.profitability else None,
            "failures": res.to_dict().get("failures") or [],
        }
        report_dir = args.output_dir / "external-projects" / "project_d_lightning"
        report_dir.mkdir(parents=True, exist_ok=True)
        res.to_json(report_dir / f"apdo_{key}.json")

    primary_key = "adaptive_amortized"
    primary = apdo_campaigns[primary_key]
    primary_cfg = LoaderConfig(**primary["best_config_obj"])

    paired_runs: list[dict[str, Any]] = []
    base_durations: list[float] = []
    rec_durations: list[float] = []
    for pair_idx in range(args.pairs):
        pair_seed = 700 + pair_idx
        order = ("baseline", "recommended") if pair_idx % 2 == 0 else ("recommended", "baseline")
        pair_record: dict[str, Any] = {
            "pair_index": pair_idx,
            "seed": pair_seed,
            "execution_order": list(order),
        }
        for label in order:
            cfg = original_config if label == "baseline" else primary_cfg
            metrics = run_trainer_fit(
                backbone_cls=Backbone,
                classifier_cls=LitClassifier,
                data_root=args.data_root,
                config=cfg,
                epochs=args.epochs,
                seed=pair_seed,
                accelerator=accelerator,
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
            "id": "project_d_lightning",
            "name": "Lightning-AI/pytorch-lightning (backbone_image_classifier.py)",
            "repo_url": "https://github.com/Lightning-AI/pytorch-lightning",
            "commit_sha": "7333bd6b4c22de226223b27f5ed918e7e7833f69",
            "license": "Apache-2.0",
            "dataset": "MNIST (55,000 train images, ToTensor)",
            "model": "LitClassifier(Backbone())",
            "original_dataloader_config": original_config.describe(),
            "batch_size": 32,
            "epochs_per_independent_run": args.epochs,
        },
        "environment": {
            "os": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "lightning": L.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "apdo_version": apdo.__version__,
            "apdo_file": apdo.__file__,
        },
        "primary_campaign": primary_key,
        "apdo_campaigns": apdo_campaigns,
        "paired_independent_training": paired_runs,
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
    (args.output_dir / "training" / "project_d_lightning_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_dir / "economics" / "project_d_lightning_economics.json").write_text(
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
    print(json.dumps({"project": "project_d_lightning", "economics": economics}, indent=2))


if __name__ == "__main__":
    main()
