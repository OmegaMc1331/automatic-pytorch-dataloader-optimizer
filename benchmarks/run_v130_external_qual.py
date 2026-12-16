from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

import apdo
from apdo import KnowledgeStore, LoaderConfig, optimize, predict_configurations, profile
from benchmarks.run_v120_external_qual import (
    Cifar10ParquetDataset,
    MnistTensorDataset,
    MrpcTokenizedDataset,
    _build_tsl_args,
    _file_sha256,
    _install_tsl_shims,
    _load_mnist_idx,
    _paired_stats,
    _patch_tsl_optional_imports,
    _seed_all,
    _write_json,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_ROOT = REPO_ROOT / "benchmarks" / "evidence-v1.3.0" / "external-projects"
CORPUS_EXPORT = (
    REPO_ROOT / "benchmarks" / "evidence-v1.3.0" / "training-data" / "corpus_export.json"
)


def _prepare_heldout_store(tmp_dir: Path, exclude_tag: str) -> Path:
    """Build a knowledge store with ONLY controlled synthetic corpus records (no leakage)."""
    kdir = tmp_dir / f"know_ext_{exclude_tag}"
    store = KnowledgeStore(kdir)
    store.clear()
    if CORPUS_EXPORT.is_file():
        tmp_import = KnowledgeStore(tmp_dir / f"raw_import_{exclude_tag}")
        tmp_import.clear()
        tmp_import.import_json(CORPUS_EXPORT)
        # Keep ONLY controlled synthetic families (exclude historical external project records)
        clean_recs = [
            r
            for r in tmp_import.list_records()
            if r.provenance == "optimization"
            and r.workload_family
            and not r.workload_family.startswith("hist-")
        ]
        store.add_records(clean_recs)
    return kdir


def _opt_summary(res: apdo.OptimizationResult, wall_s: float) -> dict[str, Any]:
    pred = res.prediction or {}
    return {
        "strategy": res.settings.search_strategy,
        "duration_s": round(res.duration_s, 4),
        "wall_s": round(wall_s, 4),
        "initial_config": res.initial_config.to_dict(),
        "best_config": res.best_config.to_dict(),
        "search_selected_config": res.search_candidate_config.to_dict(),
        "baseline_retained": res.best_config == res.initial_config,
        "adoption_decision": res.adoption_decision,
        "validation_status": res.validation.status,
        "valid_pairs": res.validation.valid_pairs,
        "p_value": res.validation.statistical_p_value,
        "improvement_percent": res.improvement_percent,
        "measured_candidates": (
            res.search_trace.measured_count if res.search_trace else len(res.measurements)
        ),
        "total_trials": res.search_trace.total_trials if res.search_trace else 0,
        "early_stop": res.early_stop,
        "profitability": res.profitability.to_dict() if res.profitability else None,
        "prediction": (
            {
                "effective_model_kind": pred.get("effective_model_kind"),
                "uncertainty_level": (pred.get("uncertainty") or {}).get("level"),
                "fallback_triggered": pred.get("fallback_triggered"),
                "fallback_reasons": pred.get("fallback_reasons"),
                "online_update_applied": pred.get("online_update_applied"),
                "knowledge_records_loaded": pred.get("knowledge_records_loaded"),
                "measured_candidates_count": pred.get("measured_candidates_count"),
                "total_candidates_considered": pred.get("total_candidates_considered"),
                "overhead_ms": round(
                    (
                        float(pred.get("feature_extraction_cost_s") or 0.0)
                        + float(pred.get("model_fit_cost_s") or 0.0)
                        + float(pred.get("inference_cost_s") or 0.0)
                    )
                    * 1000.0,
                    3,
                ),
            }
            if pred
            else None
        ),
    }


def run_project_c(work_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_c_timeseries"
    out_dir.mkdir(parents=True, exist_ok=True)
    tsl_dir = work_dir / "repos" / "Time-Series-Library"
    data_root = work_dir / "datasets" / "ETT"
    _install_tsl_shims()
    _patch_tsl_optional_imports(tsl_dir)
    if str(tsl_dir) not in sys.path:
        sys.path.insert(0, str(tsl_dir))

    from data_provider.data_factory import data_provider
    from models import DLinear

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tsl_args = _build_tsl_args(data_root, num_workers=2)
    train_data, train_loader = data_provider(tsl_args, flag="train")
    know_dir = _prepare_heldout_store(tmp_dir, "project_c")

    print(
        "[Project C] Running APDO efficient vs predictive (amortized, full epoch, profitable)...",
        flush=True,
    )
    t0 = time.perf_counter()
    res_eff = optimize(
        dataloader=train_loader,
        device=device,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=15,
        max_batches=None,
        max_workers=2,
        rounds=2,
        validation_rounds=8,
        seed=130,
    )
    eff_wall = time.perf_counter() - t0
    res_eff.to_json(out_dir / "apdo_efficient_dlinear.json")

    t1 = time.perf_counter()
    res_pred = optimize(
        dataloader=train_loader,
        device=device,
        search_strategy="predictive",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=15,
        max_batches=None,
        max_workers=2,
        rounds=2,
        validation_rounds=8,
        knowledge_policy="read",
        knowledge_directory=know_dir,
        seed=130,
    )
    pred_wall = time.perf_counter() - t1
    res_pred.to_json(out_dir / "apdo_predictive_dlinear.json")
    res_pred.to_html(out_dir / "apdo_predictive_dlinear.html")

    def run_dlinear_3ep(cfg: LoaderConfig, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        proc = psutil.Process(os.getpid())
        loader = DataLoader(
            train_data,
            batch_size=32,
            shuffle=True,
            drop_last=True,
            **cfg.to_dataloader_kwargs(),
        )
        model = DLinear.Model(tsl_args).float().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        samples = 0
        steps = 0
        last_loss = 0.0
        t_start = time.perf_counter()
        for _ep in range(3):
            for batch_x, batch_y, _x_mark, _y_mark in loader:
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch_x, None, None, None)
                outputs = outputs[:, -tsl_args.pred_len :, 0:]
                target = batch_y[:, -tsl_args.pred_len :, 0:]
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()
                samples += int(batch_x.size(0))
                steps += 1
                last_loss = float(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = time.perf_counter() - t_start
        return {
            "config": cfg.to_dict(),
            "seed": seed,
            "duration_s": round(dur, 4),
            "samples": samples,
            "steps": steps,
            "final_loss": round(last_loss, 6),
            "parent_rss_mib": round(proc.memory_info().rss / (1024 * 1024), 2),
        }

    print(
        "[Project C] Running 3 independent alternating paired 3-epoch DLinear training runs...",
        flush=True,
    )
    base_cfg = LoaderConfig(num_workers=2, pin_memory=False)
    rec_cfg = res_pred.best_config
    pairs = []
    base_durs: list[float] = []
    rec_durs: list[float] = []
    for p_idx in range(3):
        seed = 5000 + p_idx
        if p_idx % 2 == 0:
            rb = run_dlinear_3ep(base_cfg, seed)
            rc = run_dlinear_3ep(rec_cfg, seed)
        else:
            rc = run_dlinear_3ep(rec_cfg, seed)
            rb = run_dlinear_3ep(base_cfg, seed)
        base_durs.append(rb["duration_s"])
        rec_durs.append(rc["duration_s"])
        pairs.append({"pair": p_idx + 1, "baseline": rb, "recommended": rc})

    paired = _paired_stats(base_durs, rec_durs)
    mean_saved_3ep = paired["mean_paired_diff_s"]
    saved_per_ep = mean_saved_3ep / 3.0
    net_15ep_pred = saved_per_ep * 15.0 - res_pred.duration_s
    net_15ep_eff = saved_per_ep * 15.0 - res_eff.duration_s
    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "repository": "https://github.com/thuml/Time-Series-Library",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "dataset": "ETTm1.csv",
        "dataset_sha256": _file_sha256(data_root / "ETTm1.csv"),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "efficient": _opt_summary(res_eff, eff_wall),
        "predictive": _opt_summary(res_pred, pred_wall),
        "optimization_time_reduction_pct": round(
            (1.0 - res_pred.duration_s / max(1e-6, res_eff.duration_s)) * 100.0, 2
        ),
        "independent_3ep_pairs": pairs,
        "independent_paired_stats": paired,
        "observed_economics_15ep": {
            "saved_per_epoch_s": round(saved_per_ep, 4),
            "gross_15ep_savings_s": round(saved_per_ep * 15.0, 4),
            "predictive_opt_cost_s": round(res_pred.duration_s, 4),
            "efficient_opt_cost_s": round(res_eff.duration_s, 4),
            "predictive_net_15ep_savings_s": round(net_15ep_pred, 4),
            "efficient_net_15ep_savings_s": round(net_15ep_eff, 4),
            "predictive_break_even_epochs": (
                round(res_pred.duration_s / saved_per_ep, 2) if saved_per_ep > 0 else None
            ),
        },
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def run_project_b(work_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_b_nlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = work_dir / "datasets" / "mrpc" / "train.parquet"
    acc_repo = work_dir / "repos" / "accelerate"
    acc_sha = "b68a944facaa1462d92ec05b88e9f9215dc0628d"
    if (acc_repo / ".git").exists():
        acc_sha = subprocess.check_output(
            ["git", "-C", str(acc_repo), "rev-parse", "HEAD"], text=True
        ).strip()

    import pandas as pd
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_parquet(parquet_path)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    encoded = tokenizer(
        df["sentence1"].tolist(),
        df["sentence2"].tolist(),
        truncation=True,
        max_length=128,
    )
    rows = [
        {
            "input_ids": encoded["input_ids"][i],
            "attention_mask": encoded["attention_mask"][i],
            "token_type_ids": encoded["token_type_ids"][i],
            "labels": int(df["label"].iloc[i]),
        }
        for i in range(len(df))
    ]
    dataset = MrpcTokenizedDataset(rows)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    def make_bert_step():
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased", num_labels=2
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

        def step(batch: dict[str, torch.Tensor]) -> None:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()

        return step

    loader_nw0 = DataLoader(
        dataset, batch_size=16, shuffle=True, num_workers=0, collate_fn=collator
    )
    know_dir = _prepare_heldout_store(tmp_dir, "project_b")

    print("[Project B] Profiling + predict_configurations on BERT GLUE MRPC...", flush=True)
    prof_train = profile(
        dataloader=loader_nw0,
        device=device,
        mode="training",
        training_step_factory=make_bert_step,
        epochs=1,
        max_batches=30,
    )
    pred_only = predict_configurations(
        prof_train,
        knowledge_directory=know_dir,
        selection_metric="sustained",
        max_workers=2,
        planned_epochs=3,
    )
    pred_only.to_json(out_dir / "predict_from_profile_bert.json")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        "[Project B] Running APDO efficient vs predictive (training mode, compute-bound)...",
        flush=True,
    )
    t0 = time.perf_counter()
    res_eff = optimize(
        dataloader=loader_nw0,
        device=device,
        mode="training",
        training_step_factory=make_bert_step,
        epochs=1,
        max_batches=30,
        max_workers=2,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        search_strategy="efficient",
        seed=130,
    )
    eff_wall = time.perf_counter() - t0
    res_eff.to_json(out_dir / "apdo_efficient_bert.json")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t1 = time.perf_counter()
    res_pred = optimize(
        dataloader=loader_nw0,
        device=device,
        mode="training",
        training_step_factory=make_bert_step,
        epochs=1,
        max_batches=30,
        max_workers=2,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        search_strategy="predictive",
        knowledge_policy="read",
        knowledge_directory=know_dir,
        seed=130,
    )
    pred_wall = time.perf_counter() - t1
    res_pred.to_json(out_dir / "apdo_predictive_bert.json")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def run_mrpc_epoch(num_workers: int, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loader = DataLoader(
            dataset, batch_size=16, shuffle=True, num_workers=num_workers, collate_fn=collator
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased", num_labels=2
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        samples = 0
        steps = 0
        t_start = time.perf_counter()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            samples += int(batch["input_ids"].size(0))
            steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = round(time.perf_counter() - t_start, 4)
        del loader, model, optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "num_workers": num_workers,
            "seed": seed,
            "duration_s": dur,
            "samples": samples,
            "steps": steps,
        }

    print(
        "[Project B] Running 3 independent alternating paired full-epoch MRPC runs...", flush=True
    )
    pairs = []
    nw0_durs: list[float] = []
    nw2_durs: list[float] = []
    for p_idx in range(3):
        seed = 6000 + p_idx
        if p_idx % 2 == 0:
            r0 = run_mrpc_epoch(0, seed)
            r2 = run_mrpc_epoch(2, seed)
        else:
            r2 = run_mrpc_epoch(2, seed)
            r0 = run_mrpc_epoch(0, seed)
        nw0_durs.append(r0["duration_s"])
        nw2_durs.append(r2["duration_s"])
        pairs.append({"pair": p_idx + 1, "nw0_retained": r0, "nw2_control": r2})

    summary = {
        "project": "Project B - huggingface/accelerate (Real GLUE MRPC, bert-base-cased)",
        "repository": "https://github.com/huggingface/accelerate",
        "commit": acc_sha,
        "license": "Apache-2.0",
        "dataset": "nyu-mll/glue mrpc train.parquet (3,668 sentence pairs)",
        "dataset_sha256": _file_sha256(parquet_path),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "predict_from_profile_top1": pred_only.top_candidate.to_dict()
        if pred_only.top_candidate
        else None,
        "efficient": _opt_summary(res_eff, eff_wall),
        "predictive": _opt_summary(res_pred, pred_wall),
        "independent_full_epoch_pairs": pairs,
        "independent_paired_stats_nw0_vs_nw2": _paired_stats(nw0_durs, nw2_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def run_project_a(work_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_a_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    cifar_repo = work_dir / "repos" / "pytorch-cifar"
    parquet_path = work_dir / "datasets" / "cifar10" / "train.parquet"
    if str(cifar_repo) not in sys.path:
        sys.path.insert(0, str(cifar_repo))
    from models.resnet import ResNet18

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_plain = Cifar10ParquetDataset(parquet_path, instrumented=False)
    know_dir = _prepare_heldout_store(tmp_dir, "project_a")

    def make_resnet_step():
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
            inputs, targets = batch
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()

        return step

    def cifar_factory(cfg: LoaderConfig) -> DataLoader:
        return DataLoader(
            ds_plain,
            batch_size=128,
            shuffle=True,
            **cfg.to_dataloader_kwargs(),
        )

    print(
        "[Project A] Running APDO efficient vs predictive (training mode, ResNet18 CIFAR-10)...",
        flush=True,
    )
    t0 = time.perf_counter()
    res_eff = optimize(
        dataloader_factory=cifar_factory,
        device=device,
        mode="training",
        training_step_factory=make_resnet_step,
        epochs=1,
        max_batches=48,
        max_workers=2,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        search_strategy="efficient",
        selection_metric="sustained",
        seed=130,
    )
    eff_wall = time.perf_counter() - t0
    res_eff.to_json(out_dir / "apdo_efficient_resnet18.json")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t1 = time.perf_counter()
    res_pred = optimize(
        dataloader_factory=cifar_factory,
        device=device,
        mode="training",
        training_step_factory=make_resnet_step,
        epochs=1,
        max_batches=48,
        max_workers=2,
        rounds=2,
        training_rounds=2,
        validation_rounds=8,
        search_strategy="predictive",
        selection_metric="sustained",
        knowledge_policy="read",
        knowledge_directory=know_dir,
        seed=130,
    )
    pred_wall = time.perf_counter() - t1
    res_pred.to_json(out_dir / "apdo_predictive_resnet18.json")
    res_pred.to_html(out_dir / "apdo_predictive_resnet18.html")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def run_full_epoch(cfg: LoaderConfig, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        loader = DataLoader(
            ds_plain,
            batch_size=128,
            shuffle=True,
            **cfg.to_dataloader_kwargs(),
        )
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        samples = 0
        steps = 0
        t_start = time.perf_counter()
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            samples += int(inputs.size(0))
            steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = round(time.perf_counter() - t_start, 4)
        del loader, model, optimizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "config": cfg.to_dict(),
            "seed": seed,
            "duration_s": dur,
            "samples": samples,
            "steps": steps,
        }

    print(
        "[Project A] Running 3 independent alternating paired full-epoch ResNet18 runs...",
        flush=True,
    )
    base_cfg = LoaderConfig(num_workers=0, pin_memory=False)
    rec_cfg = res_pred.best_config
    pairs = []
    base_durs: list[float] = []
    rec_durs: list[float] = []
    for p_idx in range(3):
        seed = 7000 + p_idx
        if p_idx % 2 == 0:
            rb = run_full_epoch(base_cfg, seed)
            rc = run_full_epoch(rec_cfg, seed)
        else:
            rc = run_full_epoch(rec_cfg, seed)
            rb = run_full_epoch(base_cfg, seed)
        base_durs.append(rb["duration_s"])
        rec_durs.append(rc["duration_s"])
        pairs.append({"pair": p_idx + 1, "baseline": rb, "recommended": rc})

    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10, ResNet18)",
        "repository": "https://github.com/kuangliu/pytorch-cifar",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "dataset": "uoft-cs/cifar10 train.parquet (50,000 PNG images)",
        "dataset_sha256": _file_sha256(parquet_path),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "efficient": _opt_summary(res_eff, eff_wall),
        "predictive": _opt_summary(res_pred, pred_wall),
        "optimization_time_reduction_pct": round(
            (1.0 - res_pred.duration_s / max(1e-6, res_eff.duration_s)) * 100.0, 2
        ),
        "independent_full_epoch_pairs": pairs,
        "independent_paired_stats": _paired_stats(base_durs, rec_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def run_project_d(work_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_d_lightning"
    out_dir.mkdir(parents=True, exist_ok=True)
    mnist_dir = work_dir / "datasets" / "mnist"
    imgs_gz = mnist_dir / "train-images-idx3-ubyte.gz"
    lbls_gz = mnist_dir / "train-labels-idx1-ubyte.gz"
    x_all, y_all = _load_mnist_idx(imgs_gz, lbls_gz)

    import lightning as L

    from apdo.integrations import optimize_datamodule

    class MnistDataModule(L.LightningDataModule):
        def __init__(self, num_workers: int = 2, batch_size: int = 64) -> None:
            super().__init__()
            self.num_workers = num_workers
            self.batch_size = batch_size
            self.ds = MnistTensorDataset(x_all, y_all)

        def train_dataloader(self) -> DataLoader:
            return DataLoader(
                self.ds,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
            )

    class LitMnistClassifier(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(28 * 28, 128),
                nn.ReLU(),
                nn.Linear(128, 10),
            )
            self.loss_fn = nn.CrossEntropyLoss()

        def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
            x, y = batch
            return self.loss_fn(self.net(x), y)

        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=1e-3)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dm_nw2 = MnistDataModule(num_workers=2, batch_size=64)
    know_dir = _prepare_heldout_store(tmp_dir, "project_d")

    print(
        "[Project D] Running Lightning optimize_datamodule efficient vs predictive...", flush=True
    )
    t0 = time.perf_counter()
    res_eff = optimize_datamodule(
        dm_nw2,
        device=device,
        search_strategy="efficient",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=5,
        max_batches=None,
        max_workers=2,
        rounds=2,
        validation_rounds=8,
        seed=130,
    )
    eff_wall = time.perf_counter() - t0
    res_eff.to_json(out_dir / "apdo_efficient_lightning.json")

    t1 = time.perf_counter()
    res_pred = optimize_datamodule(
        dm_nw2,
        device=device,
        search_strategy="predictive",
        selection_metric="amortized",
        recommendation_policy="profitable",
        planned_epochs=5,
        max_batches=None,
        max_workers=2,
        rounds=2,
        validation_rounds=8,
        knowledge_policy="read",
        knowledge_directory=know_dir,
        seed=130,
    )
    pred_wall = time.perf_counter() - t1
    res_pred.to_json(out_dir / "apdo_predictive_lightning.json")

    def run_trainer_fit(num_workers: int, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        dm = MnistDataModule(num_workers=num_workers, batch_size=64)
        model = LitMnistClassifier()
        trainer = L.Trainer(
            max_epochs=2,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        t_start = time.perf_counter()
        trainer.fit(model, datamodule=dm)
        return {
            "num_workers": num_workers,
            "seed": seed,
            "trainer_fit_duration_s": round(time.perf_counter() - t_start, 4),
            "global_step": int(trainer.global_step),
        }

    print("[Project D] Running 3 independent alternating paired Trainer.fit runs...", flush=True)
    pairs = []
    nw2_durs: list[float] = []
    rec_durs: list[float] = []
    rec_nw = res_pred.best_config.num_workers
    for p_idx in range(3):
        seed = 8000 + p_idx
        if p_idx % 2 == 0:
            r2 = run_trainer_fit(2, seed)
            rr = run_trainer_fit(rec_nw, seed)
        else:
            rr = run_trainer_fit(rec_nw, seed)
            r2 = run_trainer_fit(2, seed)
        nw2_durs.append(r2["trainer_fit_duration_s"])
        rec_durs.append(rr["trainer_fit_duration_s"])
        pairs.append({"pair": p_idx + 1, "nw2_baseline": r2, "recommended": rr})

    summary = {
        "project": "Project D - Lightning-AI/pytorch-lightning (MNIST LightningDataModule)",
        "repository": "https://github.com/Lightning-AI/pytorch-lightning",
        "commit": "7333bd6b4c22de226223b27f5ed918e7e7833f69",
        "license": "Apache-2.0",
        "dataset": "MNIST IDX train (60,000 images)",
        "dataset_sha256": _file_sha256(imgs_gz),
        "apdo_version": apdo.__version__,
        "framework_version": res_pred.framework_version,
        "device": device,
        "efficient": _opt_summary(res_eff.optimization, eff_wall),
        "predictive": _opt_summary(res_pred.optimization, pred_wall),
        "optimization_time_reduction_pct": round(
            (1.0 - res_pred.optimization.duration_s / max(1e-6, res_eff.optimization.duration_s))
            * 100.0,
            2,
        ),
        "independent_trainer_fit_2ep_pairs": pairs,
        "independent_paired_stats": _paired_stats(nw2_durs, rec_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", choices=("a", "b", "c", "d", "all"), default="all")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("TEMP", ".")) / "apdo-v120-ext",
    )
    args = parser.parse_args()

    tmp_dir = Path(tempfile.gettempdir()) / "apdo-v130-ext-tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    projects = ("c", "b", "a", "d") if args.project == "all" else (args.project,)
    for proj in projects:
        if proj == "c":
            res = run_project_c(args.work_dir, tmp_dir)
        elif proj == "b":
            res = run_project_b(args.work_dir, tmp_dir)
        elif proj == "a":
            res = run_project_a(args.work_dir, tmp_dir)
        else:
            res = run_project_d(args.work_dir, tmp_dir)
        print(f"\n=== Completed Project {proj.upper()} ===", flush=True)
        print(json.dumps(res, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
