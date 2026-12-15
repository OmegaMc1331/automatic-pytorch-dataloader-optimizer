from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import io
import json
import os
import random
import statistics
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset

import apdo
from apdo import (
    LoaderConfig,
    compare_profiles,
    instrument_transform,
    optimize,
    profile,
)

EVIDENCE_ROOT = Path(__file__).resolve().parent / "evidence-v1.2.0" / "external-projects"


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
        "median_relative_speedup_percent": round(statistics.median(rel), 2) if rel else None,
    }


def _profile_summary_compact(res: apdo.ProfileResult) -> dict[str, Any]:
    return {
        "config": res.config.to_dict(),
        "mode": res.mode,
        "scope": res.scope,
        "device": res.device,
        "duration_s": round(res.duration_s, 4),
        "trial_elapsed_s": round(res.metrics.trial_elapsed_s, 4),
        "total_batches": res.metrics.total_batches,
        "total_samples": res.metrics.total_samples,
        "full_epoch": res.metrics.full_epoch,
        "coverage_ratio": res.metrics.coverage_ratio,
        "sustained_throughput": (
            round(res.metrics.sustained_throughput_samples_per_s, 2)
            if res.metrics.sustained_throughput_samples_per_s is not None
            else None
        ),
        "amortized_throughput": (
            round(res.metrics.amortized_throughput_samples_per_s, 2)
            if res.metrics.amortized_throughput_samples_per_s is not None
            else None
        ),
        "median_batch_ms": (
            round(res.metrics.batch_latency.median_s * 1000.0, 3)
            if res.metrics.batch_latency.median_s is not None
            else None
        ),
        "p95_batch_ms": (
            round(res.metrics.batch_latency.p95_s * 1000.0, 3)
            if res.metrics.batch_latency.p95_s is not None
            else None
        ),
        "first_batch_ms": round(res.metrics.lifecycle.first_epoch_first_batch_s * 1000.0, 3),
        "startup_fraction": res.metrics.lifecycle.startup_and_teardown_fraction,
        "worker_pids_persisted": res.metrics.lifecycle.worker_pids_persisted,
        "data_wait_fraction": res.metrics.data_wait_fraction,
        "transfer_fraction": res.metrics.transfer_fraction,
        "parent_peak_rss_mib": (
            round(res.resource_usage.parent_peak_rss_bytes / (1024 * 1024), 2)
            if res.resource_usage.parent_peak_rss_bytes is not None
            else None
        ),
        "aggregate_rss_mib": (
            round(res.resource_usage.aggregate_rss_upper_bound_bytes / (1024 * 1024), 2)
            if res.resource_usage.aggregate_rss_upper_bound_bytes is not None
            else None
        ),
        "primary_bottleneck": res.bottlenecks.classification,
        "primary_confidence": res.bottlenecks.confidence,
        "all_bottlenecks": list(res.bottlenecks.all_classifications()),
        "stages": res.stages.to_dict() if res.stages.instrumented else None,
        "recommendations": [r.action for r in res.recommendations],
    }


# ---------------------------------------------------------------------------
# Project A — kuangliu/pytorch-cifar (CIFAR-10, ResNet18)
# ---------------------------------------------------------------------------


def _decode_png_bytes(raw: bytes) -> Image.Image:
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _cifar_random_transform(img: Image.Image) -> torch.Tensor:
    # RandomCrop(32, padding=4) + RandomHorizontalFlip + ToTensor + CIFAR-10 Normalize
    padded = Image.new("RGB", (40, 40), (0, 0, 0))
    padded.paste(img, (4, 4))
    left = random.randint(0, 8)
    top = random.randint(0, 8)
    cropped = padded.crop((left, top, left + 32, top + 32))
    if random.random() < 0.5:
        cropped = cropped.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor((0.4914, 0.4822, 0.4465), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor((0.2023, 0.1994, 0.2010), dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


class Cifar10ParquetDataset(Dataset):
    def __init__(self, parquet_path: Path, instrumented: bool = False) -> None:
        df = pd.read_parquet(parquet_path)
        self.img_bytes: list[bytes] = [
            item["bytes"] if isinstance(item, dict) else bytes(item) for item in df["img"].tolist()
        ]
        self.labels: list[int] = [int(v) for v in df["label"].tolist()]
        self.decode_fn = (
            instrument_transform(_decode_png_bytes, stage="decode")
            if instrumented
            else _decode_png_bytes
        )
        self.transform_fn = (
            instrument_transform(_cifar_random_transform, stage="transform")
            if instrumented
            else _cifar_random_transform
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img = self.decode_fn(self.img_bytes[index])
        tensor = self.transform_fn(img)
        return tensor, self.labels[index]


def run_project_a(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_a_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    cifar_repo = work_dir / "repos" / "pytorch-cifar"
    parquet_path = work_dir / "datasets" / "cifar10" / "train.parquet"
    if str(cifar_repo) not in sys.path:
        sys.path.insert(0, str(cifar_repo))
    from models.resnet import ResNet18

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_plain = Cifar10ParquetDataset(parquet_path, instrumented=False)
    ds_inst = Cifar10ParquetDataset(parquet_path, instrumented=True)

    def make_resnet_step():
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
            inputs, targets = batch
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        return step

    print("[Project A] Loader-only instrumented profile (nw=2, 100 batches)...", flush=True)
    loader_inst_nw2 = DataLoader(ds_inst, batch_size=128, shuffle=True, num_workers=2)
    prof_loader_inst = profile(
        dataloader=loader_inst_nw2,
        device=device,
        max_batches=100,
        instrument_stages=True,
    )
    prof_loader_inst.to_json(out_dir / "profile_loader_inst_nw2.json")
    prof_loader_inst.to_html(out_dir / "profile_loader_inst_nw2.html")

    print("[Project A] Training-aware profile nw=2 vs nw=0 (100 batches)...", flush=True)
    prof_train_nw2 = profile(
        dataloader=DataLoader(ds_plain, batch_size=128, shuffle=True, num_workers=2),
        device=device,
        mode="training",
        training_step_factory=make_resnet_step,
        epochs=1,
        max_batches=100,
        timing_profile="detailed",
    )
    prof_train_nw2.to_json(out_dir / "profile_train_nw2.json")

    prof_train_nw0 = profile(
        dataloader=DataLoader(ds_plain, batch_size=128, shuffle=True, num_workers=0),
        device=device,
        mode="training",
        training_step_factory=make_resnet_step,
        epochs=1,
        max_batches=100,
        timing_profile="detailed",
    )
    prof_train_nw0.to_json(out_dir / "profile_train_nw0.json")
    comp_train = compare_profiles(prof_train_nw2, prof_train_nw0)
    prof_train_nw0.to_html(out_dir / "profile_train_comparison.html", comparison=comp_train)

    # 3 independent alternating paired full-epoch training runs (nw=2 baseline vs nw=0 intervention)
    def run_full_epoch(num_workers: int, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        proc = psutil.Process(os.getpid())
        loader = DataLoader(ds_plain, batch_size=128, shuffle=True, num_workers=num_workers)
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        samples = 0
        steps = 0
        last_loss = 0.0
        t0 = time.perf_counter()
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            samples += int(inputs.size(0))
            steps += 1
            last_loss = float(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = time.perf_counter() - t0
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        return {
            "num_workers": num_workers,
            "seed": seed,
            "duration_s": round(dur, 4),
            "samples": samples,
            "steps": steps,
            "final_loss": round(last_loss, 6),
            "parent_rss_mib": round(rss_mb, 2),
        }

    print("[Project A] Running 3 independent alternating paired full-epoch runs...", flush=True)
    pairs = []
    nw2_durs: list[float] = []
    nw0_durs: list[float] = []
    for p_idx in range(3):
        seed = 1000 + p_idx
        if p_idx % 2 == 0:
            r2 = run_full_epoch(2, seed)
            r0 = run_full_epoch(0, seed)
        else:
            r0 = run_full_epoch(0, seed)
            r2 = run_full_epoch(2, seed)
        nw2_durs.append(r2["duration_s"])
        nw0_durs.append(r0["duration_s"])
        pairs.append({"pair": p_idx + 1, "nw2_baseline": r2, "nw0_intervention": r0})

    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10, ResNet18)",
        "repository": "https://github.com/kuangliu/pytorch-cifar",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "dataset": "uoft-cs/cifar10 train.parquet (50,000 PNG images)",
        "dataset_sha256": _file_sha256(parquet_path),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "profile_loader_inst_nw2": _profile_summary_compact(prof_loader_inst),
        "profile_train_nw2": _profile_summary_compact(prof_train_nw2),
        "profile_train_nw0": _profile_summary_compact(prof_train_nw0),
        "train_profile_comparison_nw2_to_nw0": comp_train.to_dict(),
        "independent_full_epoch_pairs": pairs,
        "independent_paired_stats_nw2_vs_nw0": _paired_stats(nw2_durs, nw0_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Project B — huggingface/accelerate (Real GLUE MRPC, bert-base-cased)
# ---------------------------------------------------------------------------


class MrpcTokenizedDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def run_project_b(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_b_nlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = work_dir / "datasets" / "mrpc" / "train.parquet"
    acc_repo = work_dir / "repos" / "accelerate"
    acc_sha = "b68a944facaa1462d92ec05b88e9f9215dc0628d"
    if (acc_repo / ".git").exists():
        import subprocess

        acc_sha = subprocess.check_output(
            ["git", "-C", str(acc_repo), "rev-parse", "HEAD"], text=True
        ).strip()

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

    print("[Project B] Loader-only instrumented profile (MRPC dynamic padding)...", flush=True)
    prof_loader = profile(
        dataloader=loader_nw0,
        device=device,
        max_batches=40,
        instrument_stages=True,
    )
    prof_loader.to_json(out_dir / "profile_loader_nw0.json")

    print("[Project B] Training-aware profile (BERT on real GLUE MRPC)...", flush=True)
    prof_train = profile(
        dataloader=loader_nw0,
        device=device,
        mode="training",
        training_step_factory=make_bert_step,
        epochs=1,
        max_batches=30,
        timing_profile="detailed",
    )
    prof_train.to_json(out_dir / "profile_train_nw0.json")
    prof_train.to_html(out_dir / "profile_train_nw0.html")
    prof_train.to_chrome_trace(out_dir / "trace_train_nw0.json")

    print("[Project B] APDO efficient optimization (training mode)...", flush=True)
    t_opt = time.perf_counter()
    opt_res = optimize(
        dataloader=loader_nw0,
        device=device,
        mode="training",
        training_step_factory=make_bert_step,
        epochs=1,
        max_batches=30,
        max_workers=2,
        search_strategy="efficient",
        validation_rounds=10,
    )
    opt_wall = time.perf_counter() - t_opt
    opt_res.to_json(out_dir / "apdo_optimize_bert.json")

    # 3 independent alternating paired full-epoch runs (nw=0 retained vs nw=2 intervention)
    def run_mrpc_epoch(num_workers: int, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        proc = psutil.Process(os.getpid())
        loader = DataLoader(
            dataset, batch_size=16, shuffle=True, num_workers=num_workers, collate_fn=collator
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased", num_labels=2
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        samples = 0
        steps = 0
        padded_tokens = 0
        non_padded_tokens = 0
        last_loss = 0.0
        t0 = time.perf_counter()
        for batch in loader:
            padded_tokens += int(batch["input_ids"].numel())
            non_padded_tokens += int(batch["attention_mask"].sum().item())
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            samples += int(batch["input_ids"].size(0))
            steps += 1
            last_loss = float(out.loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = time.perf_counter() - t0
        return {
            "num_workers": num_workers,
            "seed": seed,
            "duration_s": round(dur, 4),
            "samples": samples,
            "steps": steps,
            "padded_tokens": padded_tokens,
            "non_padded_tokens": non_padded_tokens,
            "final_loss": round(last_loss, 6),
            "parent_rss_mib": round(proc.memory_info().rss / (1024 * 1024), 2),
        }

    print(
        "[Project B] Running 3 independent alternating paired full-epoch MRPC runs...", flush=True
    )
    pairs = []
    nw0_durs: list[float] = []
    nw2_durs: list[float] = []
    for p_idx in range(3):
        seed = 2000 + p_idx
        if p_idx % 2 == 0:
            r0 = run_mrpc_epoch(0, seed)
            r2 = run_mrpc_epoch(2, seed)
        else:
            r2 = run_mrpc_epoch(2, seed)
            r0 = run_mrpc_epoch(0, seed)
        nw0_durs.append(r0["duration_s"])
        nw2_durs.append(r2["duration_s"])
        pairs.append({"pair": p_idx + 1, "nw0_retained": r0, "nw2_intervention": r2})

    summary = {
        "project": "Project B - huggingface/accelerate (Real GLUE MRPC, bert-base-cased)",
        "repository": "https://github.com/huggingface/accelerate",
        "commit": acc_sha,
        "license": "Apache-2.0",
        "dataset": "nyu-mll/glue mrpc train.parquet (3,668 sentence pairs)",
        "dataset_sha256": _file_sha256(parquet_path),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "profile_loader_nw0": _profile_summary_compact(prof_loader),
        "profile_train_nw0": _profile_summary_compact(prof_train),
        "apdo_optimize": {
            "wall_s": round(opt_wall, 4),
            "best_config": opt_res.best_config.to_dict(),
            "initial_config": opt_res.initial_config.to_dict(),
            "baseline_retained": opt_res.best_config == opt_res.initial_config,
            "early_stop": opt_res.early_stop,
        },
        "independent_full_epoch_pairs": pairs,
        "independent_paired_stats_nw0_vs_nw2": _paired_stats(nw0_durs, nw2_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Project C — thuml/Time-Series-Library (ETTm1, DLinear)
# ---------------------------------------------------------------------------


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
        seq_len=96,
        label_len=48,
        pred_len=96,
        seasonal_patterns="Monthly",
        enc_in=7,
        dec_in=7,
        c_out=7,
        moving_avg=25,
        individual=False,
        embed="timeF",
        batch_size=32,
        num_workers=num_workers,
        augmentation_ratio=0,
        seed=2021,
        num_class=1,
    )


def _patch_tsl_optional_imports(tsl_dir: Path) -> None:
    dl_file = tsl_dir / "data_provider" / "data_loader.py"
    src = dl_file.read_text(encoding="utf-8")
    changed = False
    if (
        "from sktime.datasets import load_from_tsfile_to_dataframe" in src
        and "try:\n    from sktime" not in src
    ):
        src = src.replace(
            "from sktime.datasets import load_from_tsfile_to_dataframe",
            "try:\n    from sktime.datasets import load_from_tsfile_to_dataframe\n"
            "except Exception:\n    load_from_tsfile_to_dataframe = None",
        )
        changed = True
    m4_file = tsl_dir / "data_provider" / "m4.py"
    if m4_file.exists():
        m4_src = m4_file.read_text(encoding="utf-8")
        if "import patoolib" in m4_src and "try:\n    import patoolib" not in m4_src:
            m4_file.write_text(
                m4_src.replace(
                    "import patoolib",
                    "try:\n    import patoolib\nexcept Exception:\n    patoolib = None",
                ),
                encoding="utf-8",
            )
    if (
        "from sklearn.preprocessing import StandardScaler" in src
        and "try:\n    from sklearn" not in src
    ):
        src = src.replace(
            "from sklearn.preprocessing import StandardScaler",
            "try:\n    from sklearn.preprocessing import StandardScaler\n"
            "except Exception:\n"
            "    class StandardScaler:\n"
            "        def fit(self, data):\n"
            "            arr = np.asarray(data, dtype=np.float64)\n"
            "            self.mean_ = arr.mean(axis=0)\n"
            "            self.scale_ = np.where(arr.std(axis=0) == 0, 1.0, arr.std(axis=0))\n"
            "            return self\n"
            "        def transform(self, data):\n"
            "            return (np.asarray(data, dtype=np.float64) - self.mean_) / self.scale_\n"
            "        def inverse_transform(self, data):\n"
            "            return np.asarray(data, dtype=np.float64) * self.scale_ + self.mean_",
        )
        changed = True
    if "from datasets import load_dataset" in src and "try:\n    from datasets" not in src:
        src = src.replace(
            "from datasets import load_dataset",
            "try:\n    from datasets import load_dataset\n"
            "except Exception:\n    load_dataset = None",
        )
        changed = True
    if changed:
        dl_file.write_text(src, encoding="utf-8")


def run_project_c(work_dir: Path) -> dict[str, Any]:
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

    print(
        "[Project C] Profiling baseline nw=2 (1 epoch & 2 epochs non-persistent vs persistent)...",
        flush=True,
    )
    prof_before_1ep = profile(dataloader=train_loader, device=device, epochs=1, max_batches=None)
    prof_before_1ep.to_json(out_dir / "profile_before_nw2_1ep.json")
    prof_before_1ep.to_html(out_dir / "profile_before_nw2_1ep.html")

    prof_nw2_2ep = profile(dataloader=train_loader, device=device, epochs=2, max_batches=None)
    prof_nw2_2ep.to_json(out_dir / "profile_nw2_2ep_nonpersistent.json")

    pers_loader = DataLoader(
        train_data,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        drop_last=True,
        persistent_workers=True,
    )
    prof_nw2_2ep_pers = profile(dataloader=pers_loader, device=device, epochs=2, max_batches=None)
    prof_nw2_2ep_pers.to_json(out_dir / "profile_nw2_2ep_persistent.json")
    comp_pers = compare_profiles(prof_nw2_2ep, prof_nw2_2ep_pers)

    print(
        "[Project C] Running APDO efficient optimization (amortized, full epoch, 10 rounds)...",
        flush=True,
    )
    t_opt = time.perf_counter()
    opt_res = optimize(
        dataloader=train_loader,
        device=device,
        search_strategy="efficient",
        selection_metric="amortized",
        max_batches=None,
        max_workers=2,
        validation_rounds=10,
        planned_epochs=15,
    )
    opt_wall = time.perf_counter() - t_opt
    opt_res.to_json(out_dir / "apdo_optimize_dlinear.json")

    print("[Project C] Profiling recommended configuration & comparing before/after...", flush=True)
    after_loader = opt_res.build_dataloader()
    prof_after_1ep = profile(dataloader=after_loader, device=device, epochs=1, max_batches=None)
    prof_after_1ep.to_json(out_dir / "profile_after_1ep.json")
    comp_before_after = compare_profiles(prof_before_1ep, prof_after_1ep)
    prof_after_1ep.to_html(
        out_dir / "profile_before_after_comparison.html", comparison=comp_before_after
    )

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
        t0 = time.perf_counter()
        for _ep in range(3):
            for batch_x, batch_y, _x_mark, _y_mark in loader:
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch_x, None, None, None)
                f_dim = 0
                outputs = outputs[:, -tsl_args.pred_len :, f_dim:]
                target = batch_y[:, -tsl_args.pred_len :, f_dim:]
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()
                samples += int(batch_x.size(0))
                steps += 1
                last_loss = float(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dur = time.perf_counter() - t0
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
        "[Project C] Running 3 independent alternating paired 3-epoch DLinear runs...", flush=True
    )
    baseline_cfg = LoaderConfig(num_workers=2, pin_memory=False)
    rec_cfg = opt_res.best_config
    pairs = []
    base_durs: list[float] = []
    rec_durs: list[float] = []
    for p_idx in range(3):
        seed = 3000 + p_idx
        if p_idx % 2 == 0:
            rb = run_dlinear_3ep(baseline_cfg, seed)
            rc = run_dlinear_3ep(rec_cfg, seed)
        else:
            rc = run_dlinear_3ep(rec_cfg, seed)
            rb = run_dlinear_3ep(baseline_cfg, seed)
        base_durs.append(rb["duration_s"])
        rec_durs.append(rc["duration_s"])
        pairs.append({"pair": p_idx + 1, "baseline": rb, "recommended": rc})

    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "repository": "https://github.com/thuml/Time-Series-Library",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "dataset": "ETTm1.csv",
        "dataset_sha256": _file_sha256(data_root / "ETTm1.csv"),
        "apdo_version": apdo.__version__,
        "device": str(device),
        "profile_before_nw2_1ep": _profile_summary_compact(prof_before_1ep),
        "profile_after_1ep": _profile_summary_compact(prof_after_1ep),
        "profile_comparison_before_after": comp_before_after.to_dict(),
        "profile_nw2_2ep_nonpersistent": _profile_summary_compact(prof_nw2_2ep),
        "profile_nw2_2ep_persistent": _profile_summary_compact(prof_nw2_2ep_pers),
        "profile_comparison_persistent": comp_pers.to_dict(),
        "apdo_optimize": {
            "wall_s": round(opt_wall, 4),
            "initial_config": opt_res.initial_config.to_dict(),
            "best_config": opt_res.best_config.to_dict(),
            "validation_status": opt_res.validation.status,
            "valid_pairs": len(opt_res.validation.observations),
            "statistical_p_value": opt_res.validation.statistical_p_value,
        },
        "independent_3ep_pairs": pairs,
        "independent_paired_stats": _paired_stats(base_durs, rec_durs),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Project D — Lightning-AI/pytorch-lightning (Real MNIST IDX + LightningDataModule)
# ---------------------------------------------------------------------------


def _load_mnist_idx(images_gz: Path, labels_gz: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with gzip.open(images_gz, "rb") as f:
        _magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols).copy()
    with gzip.open(labels_gz, "rb") as f:
        _magic, num_l = struct.unpack(">II", f.read(8))
        lbls = np.frombuffer(f.read(), dtype=np.uint8).copy()
    assert num == num_l
    x = torch.from_numpy(imgs).float() / 255.0
    y = torch.from_numpy(lbls).long()
    return x, y


class MnistTensorDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return int(self.y.size(0))

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def run_project_d(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_d_lightning"
    out_dir.mkdir(parents=True, exist_ok=True)
    mnist_dir = work_dir / "datasets" / "mnist"
    imgs_gz = mnist_dir / "train-images-idx3-ubyte.gz"
    lbls_gz = mnist_dir / "train-labels-idx1-ubyte.gz"
    x_all, y_all = _load_mnist_idx(imgs_gz, lbls_gz)

    import lightning as L

    from apdo.integrations import optimize_datamodule, profile_datamodule

    class MnistDataModule(L.LightningDataModule):
        def __init__(self, num_workers: int = 0, batch_size: int = 64) -> None:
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
    dm_nw0 = MnistDataModule(num_workers=0, batch_size=64)
    dm_nw2 = MnistDataModule(num_workers=2, batch_size=64)

    print("[Project D] Profiling Lightning DataModule (nw=0 vs nw=2)...", flush=True)
    prof_nw0 = profile_datamodule(dm_nw0, device=device, epochs=2, max_batches=None)
    prof_nw0.to_json(out_dir / "profile_datamodule_nw0.json")
    prof_nw2 = profile_datamodule(dm_nw2, device=device, epochs=2, max_batches=None)
    prof_nw2.to_json(out_dir / "profile_datamodule_nw2.json")
    comp_dm = compare_profiles(prof_nw2, prof_nw0)
    prof_nw0.to_html(out_dir / "profile_datamodule_comparison.html", comparison=comp_dm)

    print("[Project D] Running APDO optimize_datamodule (efficient + profitable)...", flush=True)
    t_opt = time.perf_counter()
    int_res = optimize_datamodule(
        dm_nw0,
        device=device,
        search_strategy="efficient",
        recommendation_policy="profitable",
        planned_epochs=5,
        max_batches=None,
        max_workers=2,
        validation_rounds=10,
    )
    opt_wall = time.perf_counter() - t_opt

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
        t0 = time.perf_counter()
        trainer.fit(model, datamodule=dm)
        dur = time.perf_counter() - t0
        return {
            "num_workers": num_workers,
            "seed": seed,
            "trainer_fit_duration_s": round(dur, 4),
            "global_step": int(trainer.global_step),
        }

    print("[Project D] Running 3 independent alternating paired Trainer.fit runs...", flush=True)
    pairs = []
    nw0_durs: list[float] = []
    nw2_durs: list[float] = []
    for p_idx in range(3):
        seed = 4000 + p_idx
        if p_idx % 2 == 0:
            r0 = run_trainer_fit(0, seed)
            r2 = run_trainer_fit(2, seed)
        else:
            r2 = run_trainer_fit(2, seed)
            r0 = run_trainer_fit(0, seed)
        nw0_durs.append(r0["trainer_fit_duration_s"])
        nw2_durs.append(r2["trainer_fit_duration_s"])
        pairs.append({"pair": p_idx + 1, "nw0_retained": r0, "nw2_intervention": r2})

    summary = {
        "project": "Project D - Lightning-AI/pytorch-lightning (MNIST LightningDataModule)",
        "repository": "https://github.com/Lightning-AI/pytorch-lightning",
        "commit": "7333bd6b4c22de226223b27f5ed918e7e7833f69",
        "license": "Apache-2.0",
        "dataset": "MNIST IDX train (60,000 images)",
        "dataset_sha256": _file_sha256(imgs_gz),
        "apdo_version": apdo.__version__,
        "framework_version": int_res.framework_version,
        "device": device,
        "profile_datamodule_nw0": _profile_summary_compact(prof_nw0),
        "profile_datamodule_nw2": _profile_summary_compact(prof_nw2),
        "profile_comparison_nw2_to_nw0": comp_dm.to_dict(),
        "optimize_datamodule": {
            "wall_s": round(opt_wall, 4),
            "original_config": int_res.initial_config.to_dict(),
            "recommended_config": int_res.best_config.to_dict(),
            "baseline_retained": int_res.initial_config == int_res.best_config,
        },
        "independent_trainer_fit_2ep_pairs": pairs,
        "independent_paired_stats_nw2_vs_nw0": _paired_stats(nw2_durs, nw0_durs),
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

    projects = ("c", "b", "a", "d") if args.project == "all" else (args.project,)
    for proj in projects:
        if proj == "c":
            res = run_project_c(args.work_dir)
        elif proj == "b":
            res = run_project_b(args.work_dir)
        elif proj == "a":
            res = run_project_a(args.work_dir)
        else:
            res = run_project_d(args.work_dir)
        print(f"\n=== Completed Project {proj.upper()} ===", flush=True)
        print(json.dumps(res, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
