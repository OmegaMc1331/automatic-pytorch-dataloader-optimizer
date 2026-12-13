from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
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
from torch.utils.data import DataLoader, Dataset, random_split

import apdo
from apdo import LoaderConfig, optimize

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.1.1" / "external-projects"
ADOPTION_SCRIPTS = Path(__file__).resolve().parent / "evidence-adoption-v1.0.0" / "scripts"
if str(ADOPTION_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(ADOPTION_SCRIPTS))

from measure_utils import run_timed_epochs  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _install_tsl_shims() -> None:
    if "sktime" not in sys.modules:
        sktime_mod = types.ModuleType("sktime")
        sktime_datasets = types.ModuleType("sktime.datasets")

        def _missing(*args: Any, **kwargs: Any) -> Any:
            raise ImportError("sktime not installed")

        sktime_datasets.load_from_tsfile_to_dataframe = _missing
        sktime_mod.datasets = sktime_datasets
        sys.modules["sktime"] = sktime_mod
        sys.modules["sktime.datasets"] = sktime_datasets


def _paired_stats(baseline_vals: list[float], cand_vals: list[float]) -> dict[str, Any]:
    diffs = [b - c for b, c in zip(baseline_vals, cand_vals, strict=True)]
    rel = [(b / c - 1.0) * 100.0 for b, c in zip(baseline_vals, cand_vals, strict=True) if c > 0]
    return {
        "pair_count": len(diffs),
        "baseline_mean_s": round(statistics.mean(baseline_vals), 4),
        "baseline_median_s": round(statistics.median(baseline_vals), 4),
        "candidate_mean_s": round(statistics.mean(cand_vals), 4),
        "candidate_median_s": round(statistics.median(cand_vals), 4),
        "mean_paired_diff_s": round(statistics.mean(diffs), 4),
        "median_paired_diff_s": round(statistics.median(diffs), 4),
        "diff_of_medians_s": round(
            statistics.median(baseline_vals) - statistics.median(cand_vals), 4
        ),
        "median_relative_speedup_percent": round(statistics.median(rel), 2) if rel else None,
    }


def _counterfactual_record(
    res: apdo.OptimizationResult,
    wall_s: float,
    observed_gross_savings_s: float | None = None,
) -> dict[str, Any]:
    adopted = res.best_config != res.initial_config
    actual_adoption_benefit = (
        observed_gross_savings_s
        if adopted and observed_gross_savings_s is not None
        else (0.0 if not adopted else None)
    )
    actual_net = (
        round(actual_adoption_benefit - wall_s, 4) if actual_adoption_benefit is not None else None
    )
    return {
        "actual_final_configuration": res.best_config.to_dict(),
        "statistically_validated_candidate": (
            res.validated_config.to_dict() if res.validated_config else None
        ),
        "candidate_counterfactual_profitability": (
            res.candidate_profitability.to_dict() if res.candidate_profitability else None
        ),
        "actual_adoption_benefit": (
            round(actual_adoption_benefit, 4) if actual_adoption_benefit is not None else None
        ),
        "actual_optimization_cost": round(wall_s, 4),
        "actual_net_savings": actual_net,
    }


def _summarize_apdo(res: apdo.OptimizationResult, wall_s: float) -> dict[str, Any]:
    return {
        "wall_s": round(wall_s, 4),
        "reported_duration_s": round(res.duration_s, 4),
        "initial_config": res.initial_config.to_dict(),
        "search_candidate": res.search_candidate_config.to_dict(),
        "validated_config": res.validated_config.to_dict() if res.validated_config else None,
        "economically_preferred_config": (
            res.economically_preferred_config.to_dict()
            if res.economically_preferred_config
            else None
        ),
        "best_config": res.best_config.to_dict(),
        "adoption_decision": res.adoption_decision,
        "recommendation_policy": res.recommendation_policy,
        "validation_status": res.validation.status,
        "valid_pairs": res.validation.valid_pairs,
        "planned_pairs": res.validation.planned_pairs,
        "improvement_percent": res.improvement_percent,
        "sign_test_p": res.validation.statistical_p_value,
        "measured_candidates": res.search_trace.measured_count if res.search_trace else None,
        "pruned_candidates": res.search_trace.pruned_count if res.search_trace else 0,
        "total_trials": res.search_trace.total_trials if res.search_trace else None,
        "budget": {
            "budget_s": res.budget.get("budget_s"),
            "reserved_validation_s": res.budget.get("reserved_validation_s"),
            "predicted_validation_cost_s": res.budget.get("predicted_validation_cost_s"),
            "actual_validation_cost_s": res.budget.get("actual_validation_cost_s"),
            "validation_reservation_error_s": res.budget.get("validation_reservation_error_s"),
            "overrun_s": res.budget.get("budget_overrun_s"),
            "exhausted": res.budget.get("exhausted"),
        },
        "workload_diagnostic": res.workload_diagnostic,
        "early_stop": res.early_stop,
        "lifecycle_projection": res.lifecycle_projection,
        "profitability": res.profitability.to_dict() if res.profitability else None,
        "candidate_profitability": (
            res.candidate_profitability.to_dict() if res.candidate_profitability else None
        ),
        "counterfactual_report": _counterfactual_record(res, wall_s),
        "warnings": list(res.warnings),
    }


def _build_tsl_args(data_root: Path, num_workers: int = 2) -> argparse.Namespace:
    return argparse.Namespace(
        task_name="long_term_forecast",
        is_training=1,
        model_id="ETTm1_96_96",
        model="DLinear",
        data="ETTm1",
        root_path=str(data_root),
        data_path="ETTm1.csv",
        features="M",
        target="OT",
        freq="min",
        checkpoints="",
        seq_len=96,
        label_len=48,
        pred_len=96,
        seasonal_patterns="Monthly",
        inverse=False,
        mask_rate=0.25,
        anomaly_ratio=0.25,
        enc_in=7,
        dec_in=7,
        c_out=7,
        d_model=512,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=2048,
        moving_avg=25,
        factor=1,
        distil=True,
        dropout=0.1,
        embed="timeF",
        activation="gelu",
        channel_independence=1,
        decomp_method="moving_avg",
        use_norm=1,
        down_sampling_layers=0,
        down_sampling_window=1,
        down_sampling_method=None,
        seg_len=48,
        num_workers=num_workers,
        itr=1,
        train_epochs=10,
        batch_size=32,
        patience=3,
        learning_rate=0.0001,
        des="test",
        loss="MSE",
        lradj="type1",
        use_amp=False,
        augmentation_ratio=0,
        seed=2,
        jitter=False,
        scaling=False,
        permutation=False,
        randompermutation=False,
        magwarp=False,
        timewarp=False,
        windowslice=False,
        windowwarp=False,
        rotation=False,
        spawner=False,
        dtwwarp=False,
        shapedtwwarp=False,
        wdba=False,
        discdtw=False,
        discsdtw=False,
        extra_tag="",
        use_dtw=False,
        num_class=1,
    )


def run_project_c(args: argparse.Namespace) -> dict[str, Any]:
    _install_tsl_shims()
    work_dir = Path(args.work_dir)
    tsl_dir = work_dir / "repos" / "Time-Series-Library"
    data_root = work_dir / "datasets" / "ETT"
    if str(tsl_dir) not in sys.path:
        sys.path.insert(0, str(tsl_dir))

    dl_file = tsl_dir / "data_provider" / "data_loader.py"
    dl_src = dl_file.read_text(encoding="utf-8")
    if (
        "from sktime.datasets import load_from_tsfile_to_dataframe" in dl_src
        and "try:\n    from sktime" not in dl_src
    ):
        dl_src = dl_src.replace(
            "from sktime.datasets import load_from_tsfile_to_dataframe",
            (
                "try:\n"
                "    from sktime.datasets import load_from_tsfile_to_dataframe\n"
                "except ImportError:\n"
                "    load_from_tsfile_to_dataframe = None"
            ),
        )
        dl_file.write_text(dl_src, encoding="utf-8")

    # Also ensure spawned workers have StandardScaler fallback if sklearn is not installed
    if (
        "from sklearn.preprocessing import StandardScaler" in dl_src
        and "class StandardScaler:" not in dl_src
    ):
        dl_src = dl_src.replace(
            "from sklearn.preprocessing import StandardScaler",
            (
                "try:\n"
                "    from sklearn.preprocessing import StandardScaler\n"
                "except ImportError:\n"
                "    class StandardScaler:\n"
                "        def fit(self, data):\n"
                "            arr = np.asarray(data, dtype=np.float64)\n"
                "            self.mean_ = arr.mean(axis=0)\n"
                "            std = arr.std(axis=0)\n"
                "            self.scale_ = np.where(std == 0.0, 1.0, std)\n"
                "            return self\n"
                "        def transform(self, data):\n"
                "            arr = np.asarray(data, dtype=np.float64)\n"
                "            return (arr - self.mean_) / self.scale_\n"
                "        def inverse_transform(self, data):\n"
                "            arr = np.asarray(data, dtype=np.float64)\n"
                "            return arr * self.scale_ + self.mean_"
            ),
        )
        dl_file.write_text(dl_src, encoding="utf-8")

    if "from datasets import load_dataset" in dl_src and "try:\n    from datasets" not in dl_src:
        dl_src = dl_src.replace(
            "from datasets import load_dataset",
            (
                "try:\n"
                "    from datasets import load_dataset\n"
                "except ImportError:\n"
                "    load_dataset = None"
            ),
        )
        dl_file.write_text(dl_src, encoding="utf-8")

    from data_provider.data_factory import data_provider
    from models import DLinear

    tsl_args = _build_tsl_args(data_root, num_workers=2)
    train_data, train_loader = data_provider(tsl_args, flag="train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = EVIDENCE_ROOT / "project_c_timeseries"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_sha = _file_sha256(data_root / "ETTm1.csv")

    def _load_saved(path: Path) -> dict[str, Any]:
        raw = json.loads(path.read_text(encoding="utf-8"))
        rec = raw["recommended"]
        best = rec["config"]
        init = raw["settings"]["initial_config"]
        val = raw["validation"]
        b = raw.get("budget") or {}
        st = raw.get("search_trace") or {}
        return {
            "wall_s": round(float(raw["duration_s"]), 4),
            "reported_duration_s": round(float(raw["duration_s"]), 4),
            "initial_config": init,
            "search_candidate": st.get("selected_config"),
            "validated_config": rec.get("validated_config"),
            "economically_preferred_config": rec.get("economically_preferred_config"),
            "best_config": best,
            "adoption_decision": rec.get("adoption_decision"),
            "recommendation_policy": rec.get("recommendation_policy"),
            "validation_status": val["status"],
            "valid_pairs": val["valid_pairs"],
            "planned_pairs": val["planned_pairs"],
            "improvement_percent": rec.get("improvement_percent"),
            "sign_test_p": val.get("statistical_p_value"),
            "measured_candidates": st.get("measured_count"),
            "pruned_candidates": st.get("pruned_count", 0),
            "total_trials": st.get("total_trials"),
            "budget": {
                "budget_s": b.get("budget_s"),
                "reserved_validation_s": b.get("reserved_validation_s"),
                "predicted_validation_cost_s": b.get("predicted_validation_cost_s"),
                "actual_validation_cost_s": b.get("actual_validation_cost_s"),
                "validation_reservation_error_s": b.get("validation_reservation_error_s"),
                "overrun_s": b.get("budget_overrun_s"),
                "exhausted": b.get("exhausted"),
            },
            "workload_diagnostic": raw.get("workload_diagnostic"),
            "early_stop": raw.get("early_stop"),
            "lifecycle_projection": raw.get("lifecycle_projection"),
            "profitability": raw.get("profitability"),
            "candidate_profitability": raw.get("candidate_profitability"),
            "warnings": raw.get("warnings", []),
        }

    campaigns: dict[str, Any] = {}
    budget_sweep: dict[str, Any] = {}

    if args.reuse_apdo and (out_dir / "apdo_efficient_profitable_25ep.json").exists():
        print("[Project C] Reusing saved APDO JSON reports...", flush=True)
        campaigns["efficient_profitable_25ep_fullepoch"] = _load_saved(
            out_dir / "apdo_efficient_profitable_25ep.json"
        )
        campaigns["efficient_profitable_3ep_fullepoch"] = _load_saved(
            out_dir / "apdo_efficient_profitable_3ep.json"
        )
        for b_s in (60, 120, 180, 300):
            budget_sweep[f"{b_s}s"] = _load_saved(out_dir / f"apdo_budget_{b_s}s.json")
        wall_prof25 = campaigns["efficient_profitable_25ep_fullepoch"]["wall_s"]
        adopted_dict = campaigns["efficient_profitable_25ep_fullepoch"]["best_config"]
        init_dict = campaigns["efficient_profitable_25ep_fullepoch"]["initial_config"]
        adopted_cfg = LoaderConfig(**adopted_dict)
        adopted_bool = adopted_dict != init_dict
    else:
        # 1. Primary positive profitable adoption target: 25-epoch full-epoch
        print("[Project C] 1/5 efficient + profitable (25 epochs, full-epoch)...", flush=True)
        t0 = time.perf_counter()
        res_prof25 = optimize(
            dataloader=train_loader,
            device=device,
            mode="loader",
            epochs=1,
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=None,
            search_strategy="efficient",
            selection_metric="amortized",
            recommendation_policy="profitable",
            planned_epochs=25,
            planned_sessions=1,
            seed=42,
        )
        wall_prof25 = time.perf_counter() - t0
        res_prof25.to_json(out_dir / "apdo_efficient_profitable_25ep.json")
        campaigns["efficient_profitable_25ep_fullepoch"] = _summarize_apdo(res_prof25, wall_prof25)

        # 2. Short horizon 3-epoch profitable (should reject conservatively)
        print("[Project C] 2/5 efficient + profitable (3 epochs, full-epoch)...", flush=True)
        t0 = time.perf_counter()
        res_prof3 = optimize(
            dataloader=train_loader,
            device=device,
            mode="loader",
            epochs=1,
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=None,
            search_strategy="efficient",
            selection_metric="amortized",
            recommendation_policy="profitable",
            planned_epochs=3,
            planned_sessions=1,
            seed=42,
        )
        wall_prof3 = time.perf_counter() - t0
        res_prof3.to_json(out_dir / "apdo_efficient_profitable_3ep.json")
        campaigns["efficient_profitable_3ep_fullepoch"] = _summarize_apdo(res_prof3, wall_prof3)

        # 3. Budget sweep: 60s, 120s, 180s, 300s (capped64 loader-only)
        for b_s in (60.0, 120.0, 180.0, 300.0):
            print(f"[Project C] Budget sweep {int(b_s)}s...", flush=True)
            t0 = time.perf_counter()
            res_b = optimize(
                dataloader=train_loader,
                device=device,
                mode="loader",
                epochs=1,
                rounds=2,
                validation_rounds=10,
                max_workers=2,
                max_batches=64,
                search_strategy="efficient",
                selection_metric="amortized",
                recommendation_policy="performance",
                time_budget_s=b_s,
                planned_epochs=25,
                seed=42,
            )
            wall_b = time.perf_counter() - t0
            res_b.to_json(out_dir / f"apdo_budget_{int(b_s)}s.json")
            budget_sweep[f"{int(b_s)}s"] = _summarize_apdo(res_b, wall_b)
        adopted_cfg = res_prof25.best_config
        adopted_bool = res_prof25.best_config != res_prof25.initial_config

    # 4. Independent paired 25-epoch training runs (3 alternating pairs).
    base_cfg = LoaderConfig(
        num_workers=2, pin_memory=False, prefetch_factor=2, persistent_workers=False
    )
    cand_for_training = adopted_cfg if adopted_cfg != base_cfg else LoaderConfig(num_workers=0)
    epochs_run = 25
    pairs_run = 3
    independent_pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    cand_durs: list[float] = []

    def _run_dlinear_train(cfg: LoaderConfig, seed: int) -> dict[str, Any]:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _seed_all(seed)
        model = DLinear.Model(tsl_args).float().to(device)
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=tsl_args.learning_rate)
        criterion = nn.MSELoss()
        loader = DataLoader(
            train_data,
            batch_size=tsl_args.batch_size,
            shuffle=True,
            drop_last=True,
            **cfg.to_dataloader_kwargs(),
        )

        def step_fn(batch: tuple[torch.Tensor, ...]) -> float:
            batch_x, batch_y, _bx_mark, _by_mark = batch
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            optimizer.zero_grad()
            outputs = model(batch_x, None, None, None)
            f_dim = -1 if tsl_args.features == "MS" else 0
            outputs = outputs[:, -tsl_args.pred_len :, f_dim:]
            batch_y = batch_y[:, -tsl_args.pred_len :, f_dim:]
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            return float(loss.item())

        return run_timed_epochs(
            loader=loader,
            epochs=epochs_run,
            step_fn=step_fn,
            device=device,
            sample_count_fn=lambda batch: int(batch[0].shape[0]),
        )

    for pair_idx in range(pairs_run):
        pair_seed = 1000 + pair_idx
        order = ("baseline", "recommended") if pair_idx % 2 == 0 else ("recommended", "baseline")
        print(
            f"[Project C] Independent 25-epoch training pair {pair_idx + 1}/{pairs_run} "
            f"(order={order})...",
            flush=True,
        )
        obs: dict[str, Any] = {}
        for role in order:
            cfg = base_cfg if role == "baseline" else cand_for_training
            obs[role] = _run_dlinear_train(cfg, pair_seed)
        base_durs.append(obs["baseline"]["full_training_duration_s"])
        cand_durs.append(obs["recommended"]["full_training_duration_s"])
        independent_pairs.append({"pair_index": pair_idx + 1, "order": list(order), **obs})

    pstats = _paired_stats(base_durs, cand_durs)
    gross = pstats["mean_paired_diff_s"]
    net_prof25 = (gross - wall_prof25) if adopted_bool else -wall_prof25
    per_epoch_gross = gross / epochs_run
    proj_be_epochs = round(wall_prof25 / per_epoch_gross, 2) if per_epoch_gross > 0 else None
    c25 = campaigns["efficient_profitable_25ep_fullepoch"]
    c25["counterfactual_report"] = {
        "actual_final_configuration": c25["best_config"],
        "statistically_validated_candidate": c25["validated_config"],
        "candidate_counterfactual_profitability": c25["candidate_profitability"],
        "actual_adoption_benefit": round(gross, 4) if adopted_bool else 0.0,
        "actual_optimization_cost": round(wall_prof25, 4),
        "actual_net_savings": round(net_prof25, 4),
    }

    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "dataset": "ETTm1.csv",
        "dataset_sha256": dataset_sha,
        "apdo_version": apdo.__version__,
        "predeclared_horizon_epochs": epochs_run,
        "campaigns": campaigns,
        "budget_sweep": budget_sweep,
        "budget_120s_gate": (
            "PASS"
            if budget_sweep["120s"]["validation_status"] == "confirmed"
            and budget_sweep["120s"]["valid_pairs"] >= 8
            else "FAIL"
        ),
        "independent_training": {
            "epochs": epochs_run,
            "pairs": independent_pairs,
            "paired_statistics": pstats,
            "profitable_25ep_adopted": adopted_bool,
            "observed_gross_savings_s": round(gross, 4),
            "optimization_cost_profitable_25ep_s": round(wall_prof25, 4),
            "observed_net_savings_profitable_25ep_s": round(net_prof25, 4),
            "projected_break_even_epochs_from_observed": proj_be_epochs,
            "economic_outcome_profitable_25ep": (
                "NET_POSITIVE" if adopted_bool and net_prof25 > 0 else "NO_ADOPTED_NET_GAIN"
            ),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary["independent_training"], indent=2), flush=True)
    return summary


class CifarResNetStepFactory:
    def __init__(self, device_str: str, cifar_dir: Path) -> None:
        self.device_str = device_str
        self.cifar_dir = Path(cifar_dir)

    def __call__(self):
        if str(self.cifar_dir) not in sys.path:
            sys.path.insert(0, str(self.cifar_dir))
        from models.resnet import ResNet18

        dev = torch.device(self.device_str)
        model = ResNet18().to(dev)
        model.train()
        opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
            inputs, targets = batch
            inputs = inputs.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True)
            opt.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            opt.step()
            return float(loss.item())

        return step


class CifarLoaderFactory:
    def __init__(self, data_root: Path) -> None:
        self.data_root = Path(data_root)

    def __call__(self, config: LoaderConfig) -> DataLoader:
        import torchvision
        import torchvision.transforms as transforms

        transform_train = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
            ]
        )
        ds = torchvision.datasets.CIFAR10(
            root=str(self.data_root), train=True, download=False, transform=transform_train
        )
        return DataLoader(ds, batch_size=128, shuffle=True, **config.to_dataloader_kwargs())


def run_project_a(args: argparse.Namespace) -> dict[str, Any]:
    import torchvision
    import torchvision.transforms as transforms

    work_dir = Path(args.work_dir)
    cifar_dir = work_dir / "repos" / "pytorch-cifar"
    data_root = work_dir / "datasets" / "cifar10"
    if str(cifar_dir) not in sys.path:
        sys.path.insert(0, str(cifar_dir))
    from models.resnet import ResNet18

    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    dataset = torchvision.datasets.CIFAR10(
        root=str(data_root), train=True, download=True, transform=transform_train
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orig_loader = DataLoader(dataset, batch_size=128, shuffle=True, num_workers=2)
    out_dir = EVIDENCE_ROOT / "project_a_cv"
    out_dir.mkdir(parents=True, exist_ok=True)

    # A1: Capped loader-only with profitable policy (detects inversion/low coverage).
    print("[Project A] 1/3 capped64 loader-only + profitable policy...", flush=True)
    t0 = time.perf_counter()
    res_capped = optimize(
        dataloader=orig_loader,
        device=device,
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=64,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=3,
        seed=42,
    )
    wall_capped = time.perf_counter() - t0
    res_capped.to_json(out_dir / "apdo_capped64_profitable.json")

    # A2: Training-aware mode using explicit dataloader_factory + CifarResNetStepFactory.
    print("[Project A] 2/3 mode='training' with dataloader_factory (ResNet18)...", flush=True)
    t0 = time.perf_counter()
    res_train = optimize(
        dataloader_factory=CifarLoaderFactory(data_root),
        device=device,
        mode="training",
        training_step_factory=CifarResNetStepFactory(str(device), cifar_dir),
        epochs=1,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=128,
        search_strategy="efficient",
        selection_metric="sustained",
        recommendation_policy="profitable",
        planned_epochs=3,
        seed=42,
    )
    wall_train = time.perf_counter() - t0
    res_train.to_json(out_dir / "apdo_training_factory.json")

    # A3: Independent 3-epoch ResNet18 GPU training pairs (nw=2 vs nw=0 control).
    print("[Project A] 3/3 Independent ResNet18 3-epoch paired GPU training...", flush=True)
    base_cfg = LoaderConfig(num_workers=2, prefetch_factor=2)
    nw0_cfg = LoaderConfig(num_workers=0)
    base_durs: list[float] = []
    nw0_durs: list[float] = []
    pairs: list[dict[str, Any]] = []

    def _run_resnet_train(cfg: LoaderConfig, seed: int) -> dict[str, Any]:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _seed_all(seed)
        model = ResNet18().to(device)
        model.train()
        opt = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(dataset, batch_size=128, shuffle=True, **cfg.to_dataloader_kwargs())

        def step_fn(batch: tuple[torch.Tensor, torch.Tensor]) -> float:
            inputs, targets = batch
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            opt.step()
            return float(loss.item())

        return run_timed_epochs(
            loader=loader,
            epochs=3,
            step_fn=step_fn,
            device=device,
            sample_count_fn=lambda batch: int(batch[0].shape[0]),
        )

    for idx in range(2):
        order = (
            ("nw2_safe", "nw0_regression_control")
            if idx % 2 == 0
            else ("nw0_regression_control", "nw2_safe")
        )
        obs: dict[str, Any] = {}
        for role in order:
            cfg = base_cfg if role == "nw2_safe" else nw0_cfg
            obs[role] = _run_resnet_train(cfg, 2000 + idx)
        base_durs.append(obs["nw2_safe"]["full_training_duration_s"])
        nw0_durs.append(obs["nw0_regression_control"]["full_training_duration_s"])
        pairs.append({"pair_index": idx + 1, "order": list(order), **obs})

    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10, ResNet18)",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "apdo_version": apdo.__version__,
        "capped64_loader_profitable": _summarize_apdo(res_capped, wall_capped),
        "training_factory_profitable": _summarize_apdo(res_train, wall_train),
        "independent_training_3ep": {
            "pairs": pairs,
            "nw2_mean_s": round(statistics.mean(base_durs), 4),
            "nw0_mean_s": round(statistics.mean(nw0_durs), 4),
            "capped64_profitable_prevented_regression": (res_capped.best_config.num_workers == 2),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary["independent_training_3ep"], indent=2), flush=True)
    return summary


class DynamicPadCollator:
    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        attention_mask = []
        labels = []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class ListMapDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class BertMrpcStepFactory:
    def __init__(self, model_name: str, device_str: str) -> None:
        self.model_name = model_name
        self.device_str = device_str

    def __call__(self):
        from transformers import AutoModelForSequenceClassification

        dev = torch.device(self.device_str)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(dev)
        model.train()
        opt = optim.AdamW(model.parameters(), lr=2e-5)

        def step(batch: dict[str, torch.Tensor]) -> float:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            loss = out.loss
            loss.backward()
            opt.step()
            return float(loss.item())

        return step


def run_project_b(args: argparse.Namespace) -> dict[str, Any]:
    import pandas as pd
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    work_dir = Path(args.work_dir)
    os.environ.setdefault("HF_HOME", str(work_dir / "hf_cache"))
    parquet_path = work_dir / "datasets" / "mrpc" / "train.parquet"
    df = pd.read_parquet(parquet_path)
    dataset_sha = _file_sha256(parquet_path)
    model_name = "bert-base-cased"
    tok = AutoTokenizer.from_pretrained(model_name)

    items: list[dict[str, Any]] = []
    total_unpadded_tokens = 0
    for row in df.itertuples(index=False):
        enc = tok(str(row.sentence1), str(row.sentence2), truncation=True)
        total_unpadded_tokens += len(enc["input_ids"])
        items.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": int(row.label),
            }
        )

    ds = ListMapDataset(items)
    collator = DynamicPadCollator(pad_token_id=tok.pad_token_id or 0)
    loader = DataLoader(
        ds, batch_size=16, shuffle=True, drop_last=True, collate_fn=collator, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = EVIDENCE_ROOT / "project_b_nlp"
    out_dir.mkdir(parents=True, exist_ok=True)

    apdo_json = out_dir / "apdo_real_mrpc_training.json"
    if args.reuse_apdo and apdo_json.exists():
        print("[Project B] Reusing saved real GLUE MRPC APDO report...", flush=True)
        raw_b = json.loads(apdo_json.read_text(encoding="utf-8"))
        rec_b = raw_b["recommended"]
        val_b = raw_b["validation"]
        st_b = raw_b.get("search_trace") or {}
        b_bud = raw_b.get("budget") or {}
        apdo_summary_b = {
            "wall_s": round(float(raw_b["duration_s"]), 4),
            "reported_duration_s": round(float(raw_b["duration_s"]), 4),
            "initial_config": raw_b["settings"]["initial_config"],
            "search_candidate": st_b.get("selected_config"),
            "validated_config": rec_b.get("validated_config"),
            "economically_preferred_config": rec_b.get("economically_preferred_config"),
            "best_config": rec_b["config"],
            "adoption_decision": rec_b.get("adoption_decision"),
            "recommendation_policy": rec_b.get("recommendation_policy"),
            "validation_status": val_b["status"],
            "valid_pairs": val_b["valid_pairs"],
            "planned_pairs": val_b["planned_pairs"],
            "improvement_percent": rec_b.get("improvement_percent"),
            "sign_test_p": val_b.get("statistical_p_value"),
            "measured_candidates": st_b.get("measured_count"),
            "pruned_candidates": st_b.get("pruned_count", 0),
            "total_trials": st_b.get("total_trials"),
            "budget": {
                "budget_s": b_bud.get("budget_s"),
                "reserved_validation_s": b_bud.get("reserved_validation_s"),
                "predicted_validation_cost_s": b_bud.get("predicted_validation_cost_s"),
                "actual_validation_cost_s": b_bud.get("actual_validation_cost_s"),
                "validation_reservation_error_s": b_bud.get("validation_reservation_error_s"),
                "overrun_s": b_bud.get("budget_overrun_s"),
                "exhausted": b_bud.get("exhausted"),
            },
            "workload_diagnostic": raw_b.get("workload_diagnostic"),
            "early_stop": raw_b.get("early_stop"),
            "lifecycle_projection": raw_b.get("lifecycle_projection"),
            "profitability": raw_b.get("profitability"),
            "candidate_profitability": raw_b.get("candidate_profitability"),
            "warnings": raw_b.get("warnings", []),
        }
    else:
        print(
            f"[Project B] Running real GLUE MRPC ({len(items)} pairs, sha={dataset_sha[:12]}) "
            "training-aware diagnostic...",
            flush=True,
        )
        t0 = time.perf_counter()
        res = optimize(
            dataloader=loader,
            device=device,
            mode="training",
            training_step_factory=BertMrpcStepFactory(model_name, str(device)),
            epochs=1,
            rounds=2,
            training_rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=64,
            search_strategy="efficient",
            selection_metric="amortized",
            recommendation_policy="profitable",
            early_stopping=True,
            planned_epochs=2,
            seed=42,
        )
        wall = time.perf_counter() - t0
        res.to_json(apdo_json)
        apdo_summary_b = _summarize_apdo(res, wall)

    # Independent 2-epoch training verification (nw=0 retained vs manual nw=2) with token accounting
    def _run_bert_train(num_workers: int, seed: int) -> dict[str, Any]:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _seed_all(seed)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(
            device
        )
        model.train()
        opt = optim.AdamW(model.parameters(), lr=2e-5)
        cfg = LoaderConfig(num_workers=num_workers, prefetch_factor=2 if num_workers > 0 else None)
        tr_loader = DataLoader(
            ds,
            batch_size=16,
            shuffle=True,
            drop_last=True,
            collate_fn=collator,
            **cfg.to_dataloader_kwargs(),
        )

        def step_fn(batch: dict[str, torch.Tensor]) -> float:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            return float(loss.item())

        return run_timed_epochs(
            loader=tr_loader,
            epochs=2,
            step_fn=step_fn,
            device=device,
            sample_count_fn=lambda batch: int(batch["input_ids"].shape[0]),
            token_count_fn=lambda batch: (
                int(batch["input_ids"].numel()),
                int(batch["attention_mask"].sum().item()),
            ),
        )

    print(
        "[Project B] Running independent 2-epoch GLUE MRPC training check (nw=0 vs nw=2)...",
        flush=True,
    )
    obs_nw0 = _run_bert_train(0, 3001)
    obs_nw2 = _run_bert_train(2, 3001)

    summary = {
        "project": "Project B - huggingface/accelerate (Real GLUE MRPC, bert-base-cased)",
        "commit": "bcc1fe6c5f58486366477092140179873732c20a",
        "license": "Apache-2.0",
        "dataset": "nyu-mll/glue mrpc train (train-00000-of-00001.parquet)",
        "dataset_examples": len(items),
        "dataset_total_unpadded_tokens": total_unpadded_tokens,
        "dataset_sha256": dataset_sha,
        "apdo_version": apdo.__version__,
        "efficient_training_earlystop": apdo_summary_b,
        "independent_training_2ep": {
            "nw0_retained": obs_nw0,
            "nw2_manual": obs_nw2,
            "manual_nw2_slowdown_s": round(
                obs_nw2["full_training_duration_s"] - obs_nw0["full_training_duration_s"], 4
            ),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary["independent_training_2ep"], indent=2), flush=True)
    return summary


def run_project_d(args: argparse.Namespace) -> dict[str, Any]:
    import lightning as L
    import psutil
    import torchvision
    import torchvision.transforms as transforms

    from apdo.integrations import optimize_datamodule

    work_dir = Path(args.work_dir)
    data_root = work_dir / "datasets" / "mnist"
    full_ds = torchvision.datasets.MNIST(
        root=str(data_root), train=True, download=True, transform=transforms.ToTensor()
    )
    train_ds, val_ds = random_split(
        full_ds, [55000, 5000], generator=torch.Generator().manual_seed(42)
    )

    class MnistDataModule(L.LightningDataModule):
        def __init__(self, num_workers: int = 0) -> None:
            super().__init__()
            self.train_ds = train_ds
            self.val_ds = val_ds
            self.num_workers = num_workers

        def train_dataloader(self) -> DataLoader:
            return DataLoader(
                self.train_ds, batch_size=32, shuffle=True, num_workers=self.num_workers
            )

    class SimpleLitClassifier(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10)
            )
            self.loss_fn = nn.CrossEntropyLoss()

        def training_step(
            self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
        ) -> torch.Tensor:
            x, y = batch
            return self.loss_fn(self.net(x), y)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    dm = MnistDataModule(num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = EVIDENCE_ROOT / "project_d_lightning"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Project D] Running optimize_datamodule with efficient + profitable...", flush=True)
    t0 = time.perf_counter()
    int_res = optimize_datamodule(
        dm,
        device=device,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=2,
        max_workers=2,
        max_batches=64,
        rounds=2,
        validation_rounds=10,
        seed=42,
    )
    wall = time.perf_counter() - t0
    int_res.optimization.to_json(out_dir / "apdo_efficient_profitable.json")

    def _run_trainer_fit(num_workers: int, seed: int) -> dict[str, Any]:
        gc.collect()
        L.seed_everything(seed, workers=True)
        model = SimpleLitClassifier()
        fit_dm = MnistDataModule(num_workers=num_workers)
        proc = psutil.Process(os.getpid())
        rss_before = proc.memory_info().rss
        t_start = time.perf_counter()
        trainer = L.Trainer(
            max_epochs=2,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, datamodule=fit_dm)
        dur = time.perf_counter() - t_start
        rss_after = proc.memory_info().rss
        return {
            "num_workers": num_workers,
            "trainer_fit_duration_s": round(dur, 4),
            "rss_before_mb": round(rss_before / 1e6, 2),
            "rss_after_mb": round(rss_after / 1e6, 2),
        }

    print(
        "[Project D] Running independent Trainer.fit comparison (nw=0 retained vs nw=2)...",
        flush=True,
    )
    fit_nw0 = _run_trainer_fit(0, 4001)
    fit_nw2 = _run_trainer_fit(2, 4001)

    summary = {
        "project": "Project D - Lightning-AI/pytorch-lightning (MNIST backbone_image_classifier)",
        "commit": "7333bd6b4c22de226223b27f5ed918e7e7833f69",
        "license": "Apache-2.0",
        "apdo_version": apdo.__version__,
        "framework_version": int_res.framework_version,
        "efficient_profitable": _summarize_apdo(int_res.optimization, wall),
        "independent_trainer_fit_2ep": {
            "nw0_retained": fit_nw0,
            "nw2_historical_regression": fit_nw2,
            "avoided_regression_s": round(
                fit_nw2["trainer_fit_duration_s"] - fit_nw0["trainer_fit_duration_s"], 4
            ),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary["independent_trainer_fit_2ep"], indent=2), flush=True)
    return summary


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", choices=("a", "b", "c", "d"), required=True)
    parser.add_argument("--work-dir", type=Path, default=Path(".apdo-external-work"))
    parser.add_argument("--reuse-apdo", action="store_true")
    args = parser.parse_args()
    site_extra = args.work_dir / "site"
    if site_extra.exists():
        site_str = str(site_extra.resolve())
        if site_str not in sys.path:
            sys.path.insert(0, site_str)
        existing_pp = os.environ.get("PYTHONPATH", "")
        if site_str not in existing_pp.split(os.pathsep):
            os.environ["PYTHONPATH"] = (
                f"{site_str}{os.pathsep}{existing_pp}" if existing_pp else site_str
            )

    if args.project == "c":
        run_project_c(args)
    elif args.project == "a":
        run_project_a(args)
    elif args.project == "b":
        run_project_b(args)
    elif args.project == "d":
        run_project_d(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
