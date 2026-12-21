from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import io
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image, ImageFilter
from torch import nn, optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apdo import (  # noqa: E402
    DatasetPipelineSpec,
    LoaderConfig,
    PipelineStage,
    StagedDataset,
    optimize_pipeline,
)
from apdo.resources import process_rss_bytes  # noqa: E402
from apdo.runtime.transitions import shutdown_loader_workers  # noqa: E402
from benchmarks.run_v120_external_qual import (  # noqa: E402
    _build_tsl_args,
    _file_sha256,
    _install_tsl_shims,
    _paired_stats,
    _patch_tsl_optional_imports,
    _seed_all,
    _write_json,
)

EVIDENCE_ROOT = REPO_ROOT / "benchmarks" / "evidence-v1.5.0" / "external-projects"


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _live_children() -> int:
    try:
        return len(psutil.Process().children(recursive=True))
    except Exception:
        return 0


# --- Project A: CIFAR-10 ResNet18 (deterministic decode + stochastic augmentation) ---


class _CifarRawSource:
    def __init__(self, parquet_path: Path, max_items: int = 8000) -> None:
        df = pd.read_parquet(parquet_path)
        if max_items < len(df):
            df = df.iloc[:max_items].reset_index(drop=True)
        self._images = df["img"].tolist()
        self._labels = [int(v) for v in df["label"].tolist()]

    def __len__(self) -> int:
        return len(self._labels)

    def fetch(self, index: int) -> tuple[bytes, int]:
        raw = self._images[index]
        img_bytes = raw["bytes"] if isinstance(raw, dict) else raw
        return img_bytes, self._labels[index]


def _cifar_deterministic_decode_and_preprocess(item: tuple[bytes, int]) -> tuple[torch.Tensor, int]:
    """Deterministic PNG decode, anti-aliased multi-pass filter, and channel normalization."""
    img_bytes, label = item
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    big = img.resize((64, 64), Image.Resampling.BILINEAR)
    big = big.filter(ImageFilter.GaussianBlur(radius=0.8))
    big = big.filter(ImageFilter.SHARPEN)
    img = big.resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)
    arr = (arr - mean) / std
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
    return tensor, label


def _cifar_stochastic_augment(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    """Standard CIFAR-10 stochastic augmentation (random horizontal flip + random crop)."""
    tensor, label = item
    if torch.rand(1).item() < 0.5:
        tensor = torch.flip(tensor, dims=[2])
    padded = torch.nn.functional.pad(tensor.unsqueeze(0), (4, 4, 4, 4), mode="reflect").squeeze(0)
    top = int(torch.randint(0, 9, (1,)).item())
    left = int(torch.randint(0, 9, (1,)).item())
    cropped = padded[:, top : top + 32, left : left + 32].contiguous()
    return cropped, label


def run_project_a(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_a_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    cifar_repo = work_dir / "repos" / "pytorch-cifar"
    parquet_path = work_dir / "datasets" / "cifar10" / "train.parquet"
    if str(cifar_repo) not in sys.path:
        sys.path.insert(0, str(cifar_repo))
    from models.resnet import ResNet18

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw_source = _CifarRawSource(parquet_path, max_items=8000)
    epochs = 8

    spec = DatasetPipelineSpec(
        name="cifar10_decode_then_augment",
        dataset_version="cifar10-train-8k-v1",
        source_fn=raw_source.fetch,
        stages=(
            PipelineStage(
                name="decode_preprocess",
                kind="decode",
                fn=_cifar_deterministic_decode_and_preprocess,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
            PipelineStage(
                name="stochastic_flip_crop",
                kind="stochastic_augment",
                fn=_cifar_stochastic_augment,
                determinism="stochastic",
                cacheable=False,
                version="1",
            ),
        ),
    )

    staged_ds = StagedDataset(spec, length=len(raw_source))
    base_loader = DataLoader(staged_ds, batch_size=128, shuffle=False, num_workers=0)

    def _resnet_step_factory():
        _seed_all(42)
        m = ResNet18().to(device)
        opt = optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        crit = nn.CrossEntropyLoss()

        def _step(batch):
            x, y = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(m(x), y)
            loss.backward()
            opt.step()
            return loss

        return _step

    print("[Project A] Running APDO v1.5.0 optimize_pipeline() on CIFAR-10 ResNet18...", flush=True)
    plan = optimize_pipeline(
        base_loader,
        pipeline=spec,
        device=device,
        mode="training",
        training_step_factory=_resnet_step_factory,
        allow_cache=True,
        max_cache_bytes=256 * 1024 * 1024,
        planned_epochs=epochs,
        max_batches=16,
        validation_rounds=6,
    )
    plan.to_json(out_dir / "pipeline_plan.json")
    plan.to_html(out_dir / "pipeline_plan.html")
    print(
        f"  plan: strategy={plan.recommended_strategy} validated={plan.validated} "
        f"opt_cost={plan.total_optimization_cost_s:.2f}s cached={plan.cached_stages}",
        flush=True,
    )

    def _run_arm(arm: str, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        loader = (
            DataLoader(staged_ds, batch_size=128, shuffle=False, num_workers=0)
            if arm == "original_pipeline"
            else plan.create_dataloader()
        )
        samples = 0
        steps = 0
        final_loss = 0.0
        epoch_times: list[float] = []
        peak_rss = process_rss_bytes() or 0
        ep0_b0: torch.Tensor | None = None
        ep1_b0: torch.Tensor | None = None

        _sync(device)
        t_all = time.perf_counter()
        for ep in range(epochs):
            t_ep = time.perf_counter()
            for b_idx, (inputs, targets) in enumerate(loader):
                if b_idx == 0:
                    if ep == 0:
                        ep0_b0 = inputs.detach().cpu().clone()
                    elif ep == 1:
                        ep1_b0 = inputs.detach().cpu().clone()
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs), targets)
                loss.backward()
                optimizer.step()
                samples += int(inputs.shape[0])
                steps += 1
                final_loss = float(loss.detach())
            _sync(device)
            epoch_times.append(round(time.perf_counter() - t_ep, 4))
            rss = process_rss_bytes() or 0
            if rss > peak_rss:
                peak_rss = rss
        wall_s = time.perf_counter() - t_all
        cstats = (
            loader.dataset.cache_stats().to_dict()
            if hasattr(loader.dataset, "cache_stats")
            else None
        )
        aug_varied = ep0_b0 is not None and ep1_b0 is not None and not torch.equal(ep0_b0, ep1_b0)
        shutdown_loader_workers(loader)
        del model, optimizer, loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "arm": arm,
            "seed": seed,
            "wall_s": round(wall_s, 4),
            "epoch_times_s": epoch_times,
            "cold_epoch_s": epoch_times[0],
            "warm_median_epoch_s": round(statistics.median(epoch_times[1:]), 4),
            "samples": samples,
            "steps": steps,
            "final_loss": round(final_loss, 6),
            "peak_rss_bytes": peak_rss,
            "cache_stats": cstats,
            "stochastic_augmentation_active": aug_varied,
            "lingering_children": _live_children(),
        }

    pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    opt_durs: list[float] = []
    print("[Project A] Running 3 alternating paired 8-epoch CIFAR-10 ResNet18 runs...", flush=True)
    for idx in range(3):
        seed = 8100 + idx
        order = (
            ("original_pipeline", "v150_pipeline_optimized")
            if idx % 2 == 0
            else ("v150_pipeline_optimized", "original_pipeline")
        )
        rmap = {arm: _run_arm(arm, seed) for arm in order}
        base_durs.append(rmap["original_pipeline"]["wall_s"])
        opt_durs.append(rmap["v150_pipeline_optimized"]["wall_s"])
        pairs.append({"pair": idx + 1, "order": list(order), "arms": rmap})
        print(
            f"  pair {idx + 1}: orig={rmap['original_pipeline']['wall_s']:.2f}s "
            f"opt={rmap['v150_pipeline_optimized']['wall_s']:.2f}s "
            f"aug_active={rmap['v150_pipeline_optimized']['stochastic_augmentation_active']}",
            flush=True,
        )

    med_base = statistics.median(base_durs)
    med_opt = statistics.median(opt_durs)
    gross_s = med_base - med_opt
    net_s = gross_s - plan.total_optimization_cost_s
    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10 PNGs, ResNet18)",
        "repository": "https://github.com/kuangliu/pytorch-cifar",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "role": "deterministic_decode_caching_plus_stochastic_augmentation",
        "dataset": "uoft-cs/cifar10 train.parquet (8,000 real PNG images)",
        "dataset_sha256": _file_sha256(parquet_path),
        "device": str(device),
        "epochs_per_run": epochs,
        "recommended_strategy": plan.recommended_strategy,
        "cached_stages": list(plan.cached_stages),
        "validated": plan.validated,
        "equivalence_status": plan.validation.equivalence_status,
        "deterministic_prefix_verified": plan.validation.deterministic_prefix_verified,
        "stochastic_execution_verified": plan.validation.stochastic_execution_verified,
        "validation_coverage_ratio": round(plan.validation.validation_coverage_ratio, 4),
        "full_dataset_equivalence_verified": plan.validation.full_dataset_equivalence_verified,
        "validation_evidence_level": plan.validation.validation_evidence_level,
        "statistically_confirmed": plan.validation.statistically_confirmed,
        "sign_test_p_value": plan.validation.sign_test_p_value,
        "optimization_cost_s": round(plan.total_optimization_cost_s, 4),
        "median_baseline_s": round(med_base, 4),
        "median_optimized_s": round(med_opt, 4),
        "gross_median_savings_s": round(gross_s, 4),
        "net_median_savings_s": round(net_s, 4),
        "net_improvement_pct": round((net_s / max(1e-9, med_base)) * 100.0, 2),
        "optimized_vs_original": _paired_stats(base_durs, opt_durs),
        "all_samples_and_steps_exact": all(
            p["arms"]["original_pipeline"]["samples"]
            == p["arms"]["v150_pipeline_optimized"]["samples"]
            and p["arms"]["original_pipeline"]["steps"]
            == p["arms"]["v150_pipeline_optimized"]["steps"]
            for p in pairs
        ),
        "stochastic_augmentation_verified_all_pairs": all(
            p["arms"]["v150_pipeline_optimized"]["stochastic_augmentation_active"] for p in pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in pairs for a in p["arms"].values()
        ),
        "pairs": pairs,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


# --- Project B: BERT GLUE MRPC (compute-bound unprofitable negative control) ---


class _MrpcRawSource:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def fetch(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "input_ids": list(r["input_ids"]),
            "attention_mask": list(r["attention_mask"]),
            "token_type_ids": list(r["token_type_ids"]),
            "labels": int(r["labels"]),
        }


def _mrpc_det_prepare(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
        "token_type_ids": torch.tensor(item["token_type_ids"], dtype=torch.long),
        "labels": int(item["labels"]),
    }


def run_project_b(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_b_nlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = work_dir / "datasets" / "mrpc" / "train.parquet"

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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
    src = _MrpcRawSource(rows)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    epochs = 3

    spec = DatasetPipelineSpec(
        name="mrpc_bert_tensorize",
        dataset_version="glue-mrpc-train-v1",
        source_fn=src.fetch,
        stages=(
            PipelineStage(
                name="tensorize_tokens",
                kind="tensor_convert",
                fn=_mrpc_det_prepare,
                determinism="deterministic",
                cacheable=True,
            ),
        ),
    )
    staged_ds = StagedDataset(spec, length=len(rows))
    base_loader = DataLoader(
        staged_ds, batch_size=16, shuffle=False, collate_fn=collator, num_workers=0
    )

    def _bert_step_factory():
        _seed_all(42)
        m = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2).to(
            device
        )
        opt = torch.optim.AdamW(m.parameters(), lr=2e-5)

        def _step(batch):
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = m(**b)
            out.loss.backward()
            opt.step()
            return out.loss

        return _step

    print("[Project B] Running APDO v1.5.0 optimize_pipeline() on BERT GLUE MRPC...", flush=True)
    plan = optimize_pipeline(
        base_loader,
        pipeline=spec,
        device=device,
        mode="training",
        training_step_factory=_bert_step_factory,
        allow_cache=True,
        max_cache_bytes=128 * 1024 * 1024,
        planned_epochs=epochs,
        max_batches=16,
        validation_rounds=3,
    )
    plan.to_json(out_dir / "pipeline_plan.json")
    plan.to_html(out_dir / "pipeline_plan.html")
    print(
        f"  plan: strategy={plan.recommended_strategy} dwf={plan.analysis.data_wait_fraction} "
        f"opt_cost={plan.total_optimization_cost_s:.2f}s",
        flush=True,
    )

    def _run_arm(arm: str, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased", num_labels=2
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        loader = (
            DataLoader(staged_ds, batch_size=16, shuffle=False, collate_fn=collator, num_workers=0)
            if arm == "original_pipeline"
            else plan.create_dataloader()
        )
        samples = 0
        steps = 0
        final_loss = 0.0
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(epochs):
            for batch in loader:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                out = model(**b)
                out.loss.backward()
                optimizer.step()
                samples += int(b["input_ids"].shape[0])
                steps += 1
                final_loss = float(out.loss.detach())
        _sync(device)
        wall_s = time.perf_counter() - t0
        del model, optimizer, loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "arm": arm,
            "seed": seed,
            "wall_s": round(wall_s, 4),
            "samples": samples,
            "steps": steps,
            "final_loss": round(final_loss, 6),
            "lingering_children": _live_children(),
        }

    pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    opt_durs: list[float] = []
    print(
        "[Project B] Running 3 alternating paired 3-epoch BERT MRPC negative-control runs...",
        flush=True,
    )
    for idx in range(3):
        seed = 8200 + idx
        order = (
            ("original_pipeline", "v150_pipeline_plan")
            if idx % 2 == 0
            else ("v150_pipeline_plan", "original_pipeline")
        )
        rmap = {arm: _run_arm(arm, seed) for arm in order}
        base_durs.append(rmap["original_pipeline"]["wall_s"])
        opt_durs.append(rmap["v150_pipeline_plan"]["wall_s"])
        pairs.append({"pair": idx + 1, "order": list(order), "arms": rmap})
        print(
            f"  pair {idx + 1}: orig={rmap['original_pipeline']['wall_s']:.2f}s "
            f"plan={rmap['v150_pipeline_plan']['wall_s']:.2f}s",
            flush=True,
        )

    med_base = statistics.median(base_durs)
    med_opt = statistics.median(opt_durs)
    e2e_plan_s = med_opt + plan.total_optimization_cost_s
    exec_ov_pct = ((med_opt - med_base) / max(1e-9, med_base)) * 100.0
    e2e_ov_pct = ((e2e_plan_s - med_base) / max(1e-9, med_base)) * 100.0
    gross_s = med_base - med_opt
    net_s = med_base - e2e_plan_s
    summary = {
        "project": "Project B - huggingface/accelerate (Real GLUE MRPC, bert-base-cased)",
        "repository": "https://github.com/huggingface/accelerate",
        "commit": "b68a944facaa1462d92ec05b88e9f9215dc0628d",
        "license": "Apache-2.0",
        "role": "compute_bound_unprofitable_negative_control",
        "dataset": "nyu-mll/glue mrpc train.parquet (3,668 sentence pairs)",
        "dataset_sha256": _file_sha256(parquet_path),
        "device": str(device),
        "epochs_per_run": epochs,
        "data_wait_fraction": plan.analysis.data_wait_fraction,
        "recommended_strategy": plan.recommended_strategy,
        "safe_non_adoption": plan.recommended_strategy == "none",
        "optimization_cost_s": round(plan.total_optimization_cost_s, 4),
        "analysis_cost_s": round(plan.analysis.analysis_cost_s, 4),
        "validation_cost_s": round(plan.validation.validation_cost_s, 4),
        "median_baseline_s": round(med_base, 4),
        "median_plan_s": round(med_opt, 4),
        "median_total_end_to_end_s": round(e2e_plan_s, 4),
        "gross_median_savings_s": round(gross_s, 4),
        "net_median_savings_s": round(net_s, 4),
        "execution_only_overhead_pct": round(exec_ov_pct, 2),
        "total_end_to_end_overhead_pct": round(e2e_ov_pct, 2),
        "median_overhead_pct": round(e2e_ov_pct, 2),
        "plan_vs_original": _paired_stats(base_durs, opt_durs),
        "all_samples_and_steps_exact": all(
            p["arms"]["original_pipeline"]["samples"] == p["arms"]["v150_pipeline_plan"]["samples"]
            and p["arms"]["original_pipeline"]["steps"] == p["arms"]["v150_pipeline_plan"]["steps"]
            for p in pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in pairs for a in p["arms"].values()
        ),
        "pairs": pairs,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


# --- Project C: Time-Series-Library DLinear (explicit batched window retrieval) ---


class _EttBatchedSource:
    """Explicit batch-aware window slicer for Dataset_ETT_minute preserving exact values."""

    def __init__(self, train_data: Any) -> None:
        self.train_data = train_data
        self.seq_len = int(train_data.seq_len)
        self.label_len = int(train_data.label_len)
        self.pred_len = int(train_data.pred_len)
        self.data_x = torch.as_tensor(np.asarray(train_data.data_x))
        self.data_y = torch.as_tensor(np.asarray(train_data.data_y))
        self.data_stamp = torch.as_tensor(np.asarray(train_data.data_stamp))
        self._x_offsets = torch.arange(self.seq_len, dtype=torch.long)
        self._y_offsets = torch.arange(self.label_len + self.pred_len, dtype=torch.long)

    def single(self, index: int):
        return self.train_data[index]

    def batched_collated(self, indices: list[int]):
        idx = torch.tensor(indices, dtype=torch.long)
        x_idx = idx[:, None] + self._x_offsets[None, :]
        r_begin = idx + (self.seq_len - self.label_len)
        y_idx = r_begin[:, None] + self._y_offsets[None, :]
        return (
            self.data_x[x_idx],
            self.data_y[y_idx],
            self.data_stamp[x_idx],
            self.data_stamp[y_idx],
        )


def _tsl_noop_stage(batch: Any) -> Any:
    return batch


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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tsl_args = _build_tsl_args(data_root, num_workers=2)
    train_data, _ = data_provider(tsl_args, flag="train")
    epochs = 6

    ett_src = _EttBatchedSource(train_data)
    spec = DatasetPipelineSpec(
        name="ettm1_batched_windows",
        dataset_version="ettm1-train-v1",
        source_fn=ett_src.single,
        batched_source_fn=ett_src.batched_collated,
        batched_returns_collated=True,
        stages=(
            PipelineStage(
                name="window_slice",
                kind="deterministic_preprocess",
                fn=_tsl_noop_stage,
                batched_fn=_tsl_noop_stage,
                determinism="deterministic",
                cacheable=False,
            ),
        ),
    )
    staged_ds = StagedDataset(spec, length=len(train_data))
    base_nw0_loader = DataLoader(
        staged_ds, batch_size=tsl_args.batch_size, shuffle=False, drop_last=True, num_workers=0
    )

    print(
        "[Project C] Running APDO v1.5.0 optimize_pipeline() on Time-Series-Library DLinear...",
        flush=True,
    )
    plan = optimize_pipeline(
        base_nw0_loader,
        pipeline=spec,
        device=device,
        allow_cache=False,
        allow_batched_retrieval=True,
        planned_epochs=epochs,
        max_batches=64,
        validation_rounds=6,
    )
    plan.to_json(out_dir / "pipeline_plan.json")
    plan.to_html(out_dir / "pipeline_plan.html")
    print(
        f"  plan: strategy={plan.recommended_strategy} validated={plan.validated} "
        f"warm_gain={(plan.validation.warm_relative_gain or 0) * 100:.1f}% "
        f"opt_cost={plan.total_optimization_cost_s:.2f}s",
        flush=True,
    )

    def _run_arm(arm: str, seed: int) -> dict[str, Any]:
        _seed_all(seed)
        model = DLinear.Model(tsl_args).float().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        if arm == "original_nw2":
            loader = DataLoader(
                train_data,
                batch_size=tsl_args.batch_size,
                shuffle=False,
                drop_last=True,
                num_workers=2,
            )
        elif arm == "v140_nw0":
            loader = DataLoader(
                train_data,
                batch_size=tsl_args.batch_size,
                shuffle=False,
                drop_last=True,
                num_workers=0,
            )
        else:
            loader = plan.create_dataloader(config=LoaderConfig(num_workers=0))

        samples = 0
        steps = 0
        final_loss = 0.0
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(epochs):
            for batch_x, batch_y, _, _ in loader:
                batch_x = batch_x.float().to(device, non_blocking=True)
                batch_y = batch_y.float().to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(batch_x, None, None, None)
                f_dim = -1 if tsl_args.features == "MS" else 0
                outputs = outputs[:, -tsl_args.pred_len :, f_dim:]
                target = batch_y[:, -tsl_args.pred_len :, f_dim:]
                loss = criterion(outputs, target)
                loss.backward()
                optimizer.step()
                samples += int(batch_x.shape[0])
                steps += 1
                final_loss = float(loss.detach())
        _sync(device)
        wall_s = time.perf_counter() - t0
        shutdown_loader_workers(loader)
        del model, optimizer, loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "arm": arm,
            "seed": seed,
            "wall_s": round(wall_s, 4),
            "samples": samples,
            "steps": steps,
            "final_loss": round(final_loss, 6),
            "lingering_children": _live_children(),
        }

    pairs: list[dict[str, Any]] = []
    d_orig: list[float] = []
    d_nw0: list[float] = []
    d_batched: list[float] = []
    print("[Project C] Running 3 alternating paired 6-epoch DLinear runs...", flush=True)
    for idx in range(3):
        seed = 8300 + idx
        order = (
            ("original_nw2", "v140_nw0", "v150_batched_nw0")
            if idx % 2 == 0
            else ("v150_batched_nw0", "v140_nw0", "original_nw2")
        )
        rmap = {arm: _run_arm(arm, seed) for arm in order}
        d_orig.append(rmap["original_nw2"]["wall_s"])
        d_nw0.append(rmap["v140_nw0"]["wall_s"])
        d_batched.append(rmap["v150_batched_nw0"]["wall_s"])
        pairs.append({"pair": idx + 1, "order": list(order), "arms": rmap})
        loss_eq = (
            abs(rmap["original_nw2"]["final_loss"] - rmap["v150_batched_nw0"]["final_loss"]) < 1e-5
            and abs(rmap["v140_nw0"]["final_loss"] - rmap["v150_batched_nw0"]["final_loss"]) < 1e-5
        )
        print(
            f"  pair {idx + 1}: orig_nw2={rmap['original_nw2']['wall_s']:.2f}s "
            f"v140_nw0={rmap['v140_nw0']['wall_s']:.2f}s "
            f"v150_batched={rmap['v150_batched_nw0']['wall_s']:.2f}s loss_match={loss_eq}",
            flush=True,
        )

    med_orig = statistics.median(d_orig)
    med_nw0 = statistics.median(d_nw0)
    med_batched = statistics.median(d_batched)
    net_vs_orig = (med_orig - med_batched) - plan.total_optimization_cost_s
    net_vs_nw0 = (med_nw0 - med_batched) - plan.total_optimization_cost_s
    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "repository": "https://github.com/thuml/Time-Series-Library",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "role": "explicit_batched_retrieval_and_combined_optimization",
        "dataset": "ETTm1.csv",
        "dataset_sha256": _file_sha256(data_root / "ETTm1.csv"),
        "device": str(device),
        "epochs_per_run": epochs,
        "recommended_strategy": plan.recommended_strategy,
        "validated": plan.validated,
        "equivalence_status": plan.validation.equivalence_status,
        "validation_coverage_ratio": round(plan.validation.validation_coverage_ratio, 4),
        "full_dataset_equivalence_verified": plan.validation.full_dataset_equivalence_verified,
        "validation_evidence_level": plan.validation.validation_evidence_level,
        "statistically_confirmed": plan.validation.statistically_confirmed,
        "sign_test_p_value": plan.validation.sign_test_p_value,
        "optimization_cost_s": round(plan.total_optimization_cost_s, 4),
        "median_original_nw2_s": round(med_orig, 4),
        "median_v140_nw0_s": round(med_nw0, 4),
        "median_v150_batched_nw0_s": round(med_batched, 4),
        "net_savings_vs_original_s": round(net_vs_orig, 4),
        "net_improvement_vs_original_pct": round((net_vs_orig / max(1e-9, med_orig)) * 100.0, 2),
        "net_savings_vs_v140_nw0_s": round(net_vs_nw0, 4),
        "net_improvement_vs_v140_nw0_pct": round((net_vs_nw0 / max(1e-9, med_nw0)) * 100.0, 2),
        "batched_vs_original": _paired_stats(d_orig, d_batched),
        "batched_vs_v140_nw0": _paired_stats(d_nw0, d_batched),
        "all_samples_and_steps_exact": all(
            len({a["samples"] for a in p["arms"].values()}) == 1
            and len({a["steps"] for a in p["arms"].values()}) == 1
            for p in pairs
        ),
        "all_losses_exact": all(
            max(a["final_loss"] for a in p["arms"].values())
            - min(a["final_loss"] for a in p["arms"].values())
            < 1e-5
            for p in pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in pairs for a in p["arms"].values()
        ),
        "pairs": pairs,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "apdo-v140-ext",
    )
    parser.add_argument(
        "--projects",
        nargs="+",
        choices=("a", "b", "c"),
        default=["a", "b", "c"],
    )
    args = parser.parse_args()
    if "a" in args.projects:
        run_project_a(args.work_dir)
    if "b" in args.projects:
        run_project_b(args.work_dir)
    if "c" in args.projects:
        run_project_c(args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
