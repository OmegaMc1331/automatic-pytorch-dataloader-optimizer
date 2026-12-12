from __future__ import annotations

import argparse
import gc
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
from torch.utils.data import DataLoader, random_split

import apdo
from apdo import LoaderConfig, optimize

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.1.0" / "external-projects"
ADOPTION_SCRIPTS = Path(__file__).resolve().parent / "evidence-adoption-v1.0.0" / "scripts"
if str(ADOPTION_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(ADOPTION_SCRIPTS))

from measure_utils import run_timed_epochs  # noqa: E402


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _install_sktime_stub() -> None:
    if "sktime" in sys.modules:
        return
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
        "warnings": list(res.warnings),
    }


def run_project_c(args: argparse.Namespace) -> dict[str, Any]:
    _install_sktime_stub()
    work_dir = Path(args.work_dir)
    tsl_dir = work_dir / "repos" / "Time-Series-Library"
    data_root = work_dir / "datasets" / "ETT"
    if str(tsl_dir) not in sys.path:
        sys.path.insert(0, str(tsl_dir))

    # Ensure data_loader.py works in spawned workers without sktime installed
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

    from data_provider.data_factory import data_provider
    from models.DLinear import Model as DLinearModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tsl_args = argparse.Namespace(
        task_name="long_term_forecast",
        data="ETTm1",
        root_path=str(data_root),
        data_path="ETTm1.csv",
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
        num_workers=2,
        augmentation_ratio=0,
        seed=2021,
        learning_rate=0.0001,
        use_amp=False,
    )
    train_dataset, orig_loader = data_provider(tsl_args, flag="train")
    out_dir = EVIDENCE_ROOT / "project_c_timeseries"
    out_dir.mkdir(parents=True, exist_ok=True)

    campaigns: dict[str, Any] = {}
    campaign_specs = [
        (
            "efficient_amortized_unbudgeted",
            {
                "search_strategy": "efficient",
                "selection_metric": "amortized",
                "recommendation_policy": "performance",
                "time_budget_s": None,
                "max_batches": 64,
                "planned_epochs": args.epochs,
            },
        ),
        (
            "efficient_amortized_budget120s",
            {
                "search_strategy": "efficient",
                "selection_metric": "amortized",
                "recommendation_policy": "performance",
                "time_budget_s": 120.0,
                "max_batches": 64,
                "planned_epochs": args.epochs,
            },
        ),
        (
            "efficient_profitable_15ep_fullepoch",
            {
                "search_strategy": "efficient",
                "selection_metric": "amortized",
                "recommendation_policy": "profitable",
                "time_budget_s": None,
                "max_batches": None,
                "planned_epochs": args.epochs,
            },
        ),
        (
            "efficient_profitable_3ep_fullepoch",
            {
                "search_strategy": "efficient",
                "selection_metric": "amortized",
                "recommendation_policy": "profitable",
                "time_budget_s": None,
                "max_batches": None,
                "planned_epochs": 3,
            },
        ),
    ]
    for name, kwargs in campaign_specs:
        json_file = out_dir / f"apdo_{name}.json"
        if args.reuse_apdo and json_file.exists():
            payload = json.loads(json_file.read_text(encoding="utf-8"))
            trace = payload.get("search_trace") or {}
            rec = payload.get("recommended") or {}
            val = payload.get("validation") or {}
            campaigns[name] = {
                "wall_s": round(float(payload["duration_s"]), 4),
                "reported_duration_s": round(float(payload["duration_s"]), 4),
                "initial_config": payload["settings"]["initial_config"],
                "search_candidate": val["candidate_config"],
                "validated_config": rec.get("validated_config"),
                "economically_preferred_config": rec.get("economically_preferred_config"),
                "best_config": rec["config"],
                "adoption_decision": rec.get("adoption_decision"),
                "recommendation_policy": rec.get("recommendation_policy"),
                "validation_status": val["status"],
                "valid_pairs": val.get("valid_pairs", 0),
                "planned_pairs": val.get("planned_pairs", 0),
                "improvement_percent": rec.get("improvement_percent"),
                "sign_test_p": val.get("statistical_p_value"),
                "measured_candidates": trace.get("measured_count"),
                "pruned_candidates": trace.get("pruned_count", 0),
                "total_trials": trace.get("total_trials"),
                "budget": {
                    "budget_s": (payload.get("budget") or {}).get("budget_s"),
                    "reserved_validation_s": (payload.get("budget") or {}).get(
                        "reserved_validation_s"
                    ),
                    "overrun_s": (payload.get("budget") or {}).get("budget_overrun_s"),
                    "exhausted": (payload.get("budget") or {}).get("exhausted"),
                },
                "workload_diagnostic": payload.get("workload_diagnostic"),
                "early_stop": payload.get("early_stop"),
                "lifecycle_projection": payload.get("lifecycle_projection"),
                "profitability": payload.get("profitability"),
                "candidate_profitability": payload.get("candidate_profitability"),
                "warnings": payload.get("warnings") or [],
            }
            print(f"[Project C] Reused {name}: wall={campaigns[name]['wall_s']:.2f}s", flush=True)
            continue
        print(f"[Project C] Running {name}...", flush=True)
        t0 = time.perf_counter()
        res = optimize(
            dataloader=orig_loader,
            device=device,
            mode="loader",
            epochs=1,
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            validation_policy="minimum",
            min_improvement=0.05,
            planned_sessions=1,
            seed=42,
            **kwargs,
        )
        wall = time.perf_counter() - t0
        res.to_json(json_file)
        campaigns[name] = _summarize_apdo(res, wall)
        print(
            f"[Project C] {name}: wall={wall:.2f}s, status={res.validation.status}, "
            f"adoption={res.adoption_decision}, best={res.best_config.describe()}, "
            f"pruned={campaigns[name]['pruned_candidates']}",
            flush=True,
        )

    def _run_dlinear_training(config: LoaderConfig, epochs: int, seed: int) -> dict[str, Any]:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _seed_all(seed)
        model = DLinearModel(tsl_args).float().to(device)
        model.train()
        opt = optim.Adam(model.parameters(), lr=tsl_args.learning_rate)
        criterion = nn.MSELoss()
        gen = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            drop_last=False,
            generator=gen,
            **config.to_dataloader_kwargs(),
        )

        def step(batch: tuple[torch.Tensor, ...]) -> float:
            batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            opt.zero_grad()
            batch_x = batch_x.float().to(device, non_blocking=True)
            batch_y = batch_y.float().to(device, non_blocking=True)
            batch_x_mark = batch_x_mark.float().to(device, non_blocking=True)
            batch_y_mark = batch_y_mark.float().to(device, non_blocking=True)
            dec_inp = torch.zeros_like(batch_y[:, -tsl_args.pred_len :, :]).float()
            dec_inp = torch.cat([batch_y[:, : tsl_args.label_len, :], dec_inp], dim=1)
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            loss = criterion(
                outputs[:, -tsl_args.pred_len :, 0:], batch_y[:, -tsl_args.pred_len :, 0:]
            )
            loss.backward()
            opt.step()
            return float(loss.item())

        return run_timed_epochs(
            loader=loader,
            epochs=epochs,
            step_fn=step,
            device=device,
            sample_count_fn=lambda batch: batch[0].size(0),
        )

    base_cfg = LoaderConfig(num_workers=2, pin_memory=False)
    rec_dict = campaigns["efficient_amortized_unbudgeted"]["best_config"]
    rec_cfg = LoaderConfig(**rec_dict)
    pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    rec_durs: list[float] = []
    for pair_idx in range(args.pairs):
        seed = 1000 + pair_idx
        order = "B->R" if pair_idx % 2 == 0 else "R->B"
        print(
            f"[Project C] Independent pair {pair_idx} ({order}, {args.epochs} epochs)...",
            flush=True,
        )
        if order == "B->R":
            b_res = _run_dlinear_training(base_cfg, args.epochs, seed)
            r_res = _run_dlinear_training(rec_cfg, args.epochs, seed)
        else:
            r_res = _run_dlinear_training(rec_cfg, args.epochs, seed)
            b_res = _run_dlinear_training(base_cfg, args.epochs, seed)
        base_durs.append(b_res["full_training_duration_s"])
        rec_durs.append(r_res["full_training_duration_s"])
        pairs.append(
            {
                "pair_index": pair_idx,
                "order": order,
                "seed": seed,
                "baseline": b_res,
                "recommended": r_res,
            }
        )

    pstats = _paired_stats(base_durs, rec_durs)
    eff_cost = campaigns["efficient_amortized_unbudgeted"]["wall_s"]
    gross_mean = pstats["mean_paired_diff_s"]
    net_mean = round(gross_mean - eff_cost, 4)
    gross_per_ep = gross_mean / args.epochs
    break_even_ep = round(eff_cost / gross_per_ep, 2) if gross_per_ep > 0 else None

    full_eff_cost = campaigns["efficient_profitable_15ep_fullepoch"]["wall_s"]
    full_net_mean = round(gross_mean - full_eff_cost, 4)

    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "apdo_version": apdo.__version__,
        "predeclared_horizon_epochs": args.epochs,
        "campaigns": campaigns,
        "independent_training_pairs": pairs,
        "paired_statistics": pstats,
        "economics_capped64_efficient": {
            "optimization_cost_s": eff_cost,
            "gross_observed_savings_mean_s": gross_mean,
            "net_observed_savings_mean_s": net_mean,
            "observed_break_even_epochs": break_even_ep,
            "outcome": "NET_POSITIVE" if net_mean > 0 else "GROSS_POSITIVE_NET_NEGATIVE",
            "vs_v100_opt_cost_reduction_percent": round((1.0 - eff_cost / 717.77) * 100.0, 2),
        },
        "economics_fullepoch_profitable": {
            "optimization_cost_s": full_eff_cost,
            "gross_observed_savings_mean_s": gross_mean,
            "net_observed_savings_mean_s": full_net_mean,
            "outcome": "NET_POSITIVE" if full_net_mean > 0 else "GROSS_POSITIVE_NET_NEGATIVE",
        },
        "budget_120s_gate": (
            "PASS"
            if campaigns["efficient_amortized_budget120s"]["validation_status"] == "confirmed"
            else "FAIL"
        ),
    }
    _write_json(out_dir / "summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "independent_training_pairs"}, indent=2
        )
    )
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


def run_project_a(args: argparse.Namespace) -> dict[str, Any]:
    import torchvision
    import torchvision.transforms as transforms

    work_dir = Path(args.work_dir)
    data_root = work_dir / "datasets" / "cifar10"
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

    print("[Project A] Running efficient capped64 loader-only check...", flush=True)
    t0 = time.perf_counter()
    res_capped = optimize(
        dataloader=orig_loader,
        device=device,
        mode="loader",
        epochs=1,
        rounds=2,
        validation_rounds=10,
        max_workers=2,
        max_batches=64,
        search_strategy="efficient",
        selection_metric="amortized",
        planned_epochs=3,
        seed=42,
    )
    wall_capped = time.perf_counter() - t0
    res_capped.to_json(out_dir / "apdo_efficient_capped64.json")

    print("[Project A] Running efficient training-aware ResNet18 check...", flush=True)
    t0 = time.perf_counter()
    res_train = optimize(
        dataloader=orig_loader,
        device=device,
        mode="training",
        training_step_factory=CifarResNetStepFactory(
            str(device), work_dir / "repos" / "pytorch-cifar"
        ),
        epochs=1,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        max_workers=2,
        max_batches=64,
        search_strategy="efficient",
        selection_metric="sustained",
        planned_epochs=3,
        seed=42,
    )
    wall_train = time.perf_counter() - t0
    res_train.to_json(out_dir / "apdo_efficient_training.json")

    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10, ResNet18)",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "apdo_version": apdo.__version__,
        "capped64_loader_efficient": _summarize_apdo(res_capped, wall_capped),
        "training_aware_efficient": _summarize_apdo(res_train, wall_train),
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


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
            moved = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**moved)
            loss = out.loss
            loss.backward()
            opt.step()
            return float(loss.item())

        return step


class DynamicPadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(ex["input_ids"]) for ex in examples)
        input_ids = []
        attention_mask = []
        labels = []
        for ex in examples:
            ids = list(ex["input_ids"])
            mask = list(ex["attention_mask"])
            pad_len = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_len)
            attention_mask.append(mask + [0] * pad_len)
            labels.append(int(ex["labels"]))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class ListMapDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def run_project_b(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir)
    os.environ.setdefault("HF_HOME", str(work_dir / "hf_cache"))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("bert-base-cased")
    model_name = "bert-base-cased"

    # Build variable-length MRPC-style sequence pairs (GLUE MRPC when available,
    # otherwise deterministic tokenized variable-length pairs).
    mrpc_url = "https://dl.fbaipublicfiles.com/glue/data/mrpc_dev_ids.tsv"
    del mrpc_url
    try:
        from datasets import load_dataset

        raw = load_dataset("nyu-mll/glue", "mrpc", split="train")
        items = []
        for row in raw:
            enc = tok(row["sentence1"], row["sentence2"], truncation=True)
            items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": int(row["label"]),
                }
            )
        dataset_source = "nyu-mll/glue mrpc train (3,668 examples)"
    except Exception:
        rng = random.Random(42)
        vocab = [
            "The",
            "company",
            "reported",
            "quarterly",
            "earnings",
            "growth",
            "in",
            "market",
            "data",
            "today",
        ]
        items = []
        for i in range(1024):
            s1 = " ".join(rng.choices(vocab, k=rng.randint(12, 40)))
            s2 = " ".join(rng.choices(vocab, k=rng.randint(12, 40)))
            enc = tok(s1, s2, truncation=True)
            items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": i % 2,
                }
            )
        dataset_source = "fallback tokenized variable-length pairs (1,024 examples)"

    ds = ListMapDataset(items)
    collator = DynamicPadCollator(pad_token_id=tok.pad_token_id or 0)
    loader = DataLoader(
        ds, batch_size=16, shuffle=True, drop_last=True, collate_fn=collator, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = EVIDENCE_ROOT / "project_b_nlp"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Project B] Running efficient training-aware diagnostic on {model_name} "
        f"({dataset_source})...",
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
        max_batches=32,
        search_strategy="efficient",
        early_stopping=True,
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=2,
        seed=42,
    )
    wall = time.perf_counter() - t0
    res.to_json(out_dir / "apdo_efficient_training_earlystop.json")

    summary = {
        "project": "Project B - huggingface/accelerate (bert-base-cased, MRPC dynamic padding)",
        "commit": "bcc1fe6c8a53945effd3987caf6ee2069148ae84",
        "license": "Apache-2.0",
        "dataset_source": dataset_source,
        "apdo_version": apdo.__version__,
        "efficient_training_earlystop": _summarize_apdo(res, wall),
        "vs_v100_opt_cost_reduction_percent": round((1.0 - wall / 823.69) * 100.0, 2),
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def run_project_d(args: argparse.Namespace) -> dict[str, Any]:
    import lightning as L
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
        def __init__(self) -> None:
            super().__init__()
            self.train_ds = train_ds
            self.val_ds = val_ds

        def train_dataloader(self) -> DataLoader:
            return DataLoader(self.train_ds, batch_size=32, shuffle=True, num_workers=0)

    dm = MnistDataModule()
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

    summary = {
        "project": "Project D - Lightning-AI/pytorch-lightning (MNIST backbone_image_classifier)",
        "commit": "7333bd6b4c22de226223b27f5ed918e7e7833f69",
        "license": "Apache-2.0",
        "apdo_version": apdo.__version__,
        "framework_version": int_res.framework_version,
        "efficient_profitable": _summarize_apdo(int_res.optimization, wall),
        "vs_v100_opt_cost_reduction_percent": round((1.0 - wall / 762.22) * 100.0, 2),
    }
    _write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", choices=("a", "b", "c", "d"), required=True)
    parser.add_argument("--work-dir", type=Path, default=Path(".apdo-external-work"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--reuse-apdo", action="store_true")
    args = parser.parse_args()
    site_extra = args.work_dir / "site"
    if site_extra.exists() and str(site_extra) not in sys.path:
        sys.path.insert(0, str(site_extra))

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
