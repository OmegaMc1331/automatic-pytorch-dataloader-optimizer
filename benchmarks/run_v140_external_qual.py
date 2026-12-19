from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import io
import subprocess
import sys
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
from torch.utils.data import DataLoader, Dataset

from apdo import LoaderConfig, RuntimeConstraints, RuntimeOptimizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_v120_external_qual import (  # noqa: E402
    MrpcTokenizedDataset,
    _build_tsl_args,
    _file_sha256,
    _install_tsl_shims,
    _paired_stats,
    _patch_tsl_optional_imports,
    _seed_all,
    _write_json,
)

EVIDENCE_ROOT = REPO_ROOT / "benchmarks" / "evidence-v1.4.0" / "external-projects"


class _DynamicCifarAugDataset(Dataset):
    """Real CIFAR-10 PNG dataset with explicit per-epoch augmentation intensity."""

    def __init__(self, parquet_path: Path, heavy_aug: bool = False, max_items: int = 10000) -> None:
        df = pd.read_parquet(parquet_path)
        if max_items < len(df):
            df = df.iloc[:max_items].reset_index(drop=True)
        self._images = df["img"].tolist()
        self._labels = [int(v) for v in df["label"].tolist()]
        self.heavy_aug = heavy_aug

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        raw = self._images[index]
        img_bytes = raw["bytes"] if isinstance(raw, dict) else raw
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if self.heavy_aug:
            # Explicit CPU image-processing pipeline (multi-pass filter + resize)
            big = img.resize((64, 64), Image.Resampling.BILINEAR)
            big = big.filter(ImageFilter.GaussianBlur(radius=1.0))
            big = big.filter(ImageFilter.SHARPEN)
            img = big.resize((32, 32), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
        std = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
        return tensor, self._labels[index]


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _live_children() -> int:
    try:
        return len(psutil.Process().children(recursive=True))
    except Exception:
        return 0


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
    init_cfg = LoaderConfig(num_workers=2, prefetch_factor=2, persistent_workers=False)

    def run_arm(arm: str, seed: int, save_tag: str | None = None) -> dict[str, Any]:
        _seed_all(seed)
        model = DLinear.Model(tsl_args).float().to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        samples = 0
        steps = 0
        final_loss = 0.0

        def _make_loader(cfg: LoaderConfig) -> DataLoader:
            return DataLoader(
                train_data,
                batch_size=tsl_args.batch_size,
                shuffle=False,
                drop_last=True,
                **cfg.to_dataloader_kwargs(),
            )

        _sync(device)
        t0 = time.perf_counter()
        rep_dict: dict[str, Any] | None = None
        if arm == "fixed_baseline":
            for _ in range(epochs):
                loader = _make_loader(init_cfg)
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
        else:
            mode = "observe" if arm == "v140_observe" else "adaptive"
            constraints = RuntimeConstraints(
                max_workers=2,
                max_adaptations=2,
                min_stable_epochs=2,
                cooldown_epochs=1,
                min_expected_improvement=0.08,
                planned_epochs=epochs,
                knowledge_policy="off",
            )
            with RuntimeOptimizer(
                loader_factory=_make_loader,
                initial_config=init_cfg,
                mode=mode,
                device=device,
                constraints=constraints,
            ) as ctrl:
                for ep in range(epochs):
                    with ctrl.epoch(ep) as ep_loader:
                        for batch_x, batch_y, _, _ in ep_loader:
                            with ctrl.step():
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
                rep = ctrl.report()
                rep_dict = rep.to_dict()
                if save_tag is not None:
                    rep.to_json(out_dir / f"runtime_{save_tag}.json")
                    if arm == "v140_adaptive":
                        rep.to_html(out_dir / f"runtime_{save_tag}.html")

        _sync(device)
        wall_s = time.perf_counter() - t0
        del model, optimizer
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
            "final_config": (
                rep_dict["final_config"] if rep_dict is not None else init_cfg.to_dict()
            ),
            "adaptations": (
                rep_dict["economics"]["adaptations_performed"] if rep_dict is not None else 0
            ),
            "rollbacks": (
                rep_dict["economics"]["rollbacks_performed"] if rep_dict is not None else 0
            ),
            "monitoring_overhead_fraction": (
                rep_dict["economics"]["monitoring_overhead_fraction"]
                if rep_dict is not None
                else None
            ),
            "lingering_children": _live_children(),
        }

    pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    obs_durs: list[float] = []
    adapt_durs: list[float] = []

    print(
        "[Project C] Running 3 alternating paired 6-epoch DLinear runs on RTX 4060...", flush=True
    )
    for idx in range(3):
        seed = 5000 + idx
        order = (
            ("fixed_baseline", "v140_observe", "v140_adaptive")
            if idx % 2 == 0
            else ("v140_adaptive", "v140_observe", "fixed_baseline")
        )
        res_map: dict[str, Any] = {}
        for arm in order:
            tag = f"pair1_{arm}" if idx == 0 else None
            res_map[arm] = run_arm(arm, seed, save_tag=tag)
        base_durs.append(res_map["fixed_baseline"]["wall_s"])
        obs_durs.append(res_map["v140_observe"]["wall_s"])
        adapt_durs.append(res_map["v140_adaptive"]["wall_s"])
        pairs.append({"pair": idx + 1, "order": list(order), "arms": res_map})
        loss_eq = res_map["fixed_baseline"]["final_loss"] == res_map["v140_adaptive"]["final_loss"]
        print(
            f"  pair {idx + 1}: base={res_map['fixed_baseline']['wall_s']:.2f}s "
            f"obs={res_map['v140_observe']['wall_s']:.2f}s "
            f"adapt={res_map['v140_adaptive']['wall_s']:.2f}s "
            f"loss_match={loss_eq}",
            flush=True,
        )

    summary = {
        "project": "Project C - thuml/Time-Series-Library (ETTm1, DLinear)",
        "repository": "https://github.com/thuml/Time-Series-Library",
        "commit": "4e938a1767106324dd753b2a44832bf870a0252e",
        "license": "MIT",
        "dataset": "ETTm1.csv",
        "dataset_sha256": _file_sha256(data_root / "ETTm1.csv"),
        "device": str(device),
        "epochs_per_run": epochs,
        "initial_config": init_cfg.to_dict(),
        "pairs": pairs,
        "adaptive_vs_baseline": _paired_stats(base_durs, adapt_durs),
        "observe_vs_baseline": _paired_stats(base_durs, obs_durs),
        "all_samples_and_steps_exact": all(
            len({a["samples"] for a in p["arms"].values()}) == 1
            and len({a["steps"] for a in p["arms"].values()}) == 1
            for p in pairs
        ),
        "all_losses_exact": all(
            len({a["final_loss"] for a in p["arms"].values()}) == 1 for p in pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in pairs for a in p["arms"].values()
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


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
    dataset = MrpcTokenizedDataset(rows)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    epochs = 3
    init_cfg = LoaderConfig(num_workers=0)

    def run_arm(arm: str, seed: int, save_tag: str | None = None) -> dict[str, Any]:
        _seed_all(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-cased", num_labels=2
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        samples = 0
        steps = 0
        final_loss = 0.0

        def _make_loader(cfg: LoaderConfig) -> DataLoader:
            return DataLoader(
                dataset,
                batch_size=16,
                shuffle=False,
                collate_fn=collator,
                **cfg.to_dataloader_kwargs(),
            )

        _sync(device)
        t0 = time.perf_counter()
        rep_dict: dict[str, Any] | None = None
        if arm == "fixed_baseline":
            for _ in range(epochs):
                loader = _make_loader(init_cfg)
                for batch in loader:
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                    optimizer.zero_grad(set_to_none=True)
                    out = model(**batch)
                    out.loss.backward()
                    optimizer.step()
                    samples += int(batch["input_ids"].shape[0])
                    steps += 1
                    final_loss = float(out.loss.detach())
        else:
            mode = "observe" if arm == "v140_observe" else "adaptive"
            constraints = RuntimeConstraints(
                max_workers=2,
                max_adaptations=2,
                min_stable_epochs=2,
                planned_epochs=epochs,
                knowledge_policy="off",
            )
            with RuntimeOptimizer(
                loader_factory=_make_loader,
                initial_config=init_cfg,
                mode=mode,
                device=device,
                constraints=constraints,
            ) as ctrl:
                for ep in range(epochs):
                    with ctrl.epoch(ep) as ep_loader:
                        for batch in ep_loader:
                            with ctrl.step():
                                batch = {
                                    k: v.to(device, non_blocking=True) for k, v in batch.items()
                                }
                                optimizer.zero_grad(set_to_none=True)
                                out = model(**batch)
                                out.loss.backward()
                                optimizer.step()
                                samples += int(batch["input_ids"].shape[0])
                                steps += 1
                                final_loss = float(out.loss.detach())
                rep = ctrl.report()
                rep_dict = rep.to_dict()
                if save_tag is not None:
                    rep.to_json(out_dir / f"runtime_{save_tag}.json")
                    if arm == "v140_adaptive":
                        rep.to_html(out_dir / f"runtime_{save_tag}.html")

        _sync(device)
        wall_s = time.perf_counter() - t0
        del model, optimizer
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
            "final_config": (
                rep_dict["final_config"] if rep_dict is not None else init_cfg.to_dict()
            ),
            "adaptations": (
                rep_dict["economics"]["adaptations_performed"] if rep_dict is not None else 0
            ),
            "rollbacks": (
                rep_dict["economics"]["rollbacks_performed"] if rep_dict is not None else 0
            ),
            "mean_data_wait_fraction": (
                round(
                    sum(e["data_wait_fraction"] or 0.0 for e in rep_dict["epochs"])
                    / max(1, len(rep_dict["epochs"])),
                    4,
                )
                if rep_dict is not None
                else None
            ),
            "lingering_children": _live_children(),
        }

    pairs: list[dict[str, Any]] = []
    base_durs: list[float] = []
    obs_durs: list[float] = []
    adapt_durs: list[float] = []
    print(
        "[Project B] Running 3 alternating paired 3-epoch BERT GLUE MRPC negative-control runs...",
        flush=True,
    )
    for idx in range(3):
        seed = 6000 + idx
        order = (
            ("fixed_baseline", "v140_observe", "v140_adaptive")
            if idx % 2 == 0
            else ("v140_adaptive", "v140_observe", "fixed_baseline")
        )
        res_map: dict[str, Any] = {}
        for arm in order:
            tag = f"pair1_{arm}" if idx == 0 else None
            res_map[arm] = run_arm(arm, seed, save_tag=tag)
        base_durs.append(res_map["fixed_baseline"]["wall_s"])
        obs_durs.append(res_map["v140_observe"]["wall_s"])
        adapt_durs.append(res_map["v140_adaptive"]["wall_s"])
        pairs.append({"pair": idx + 1, "order": list(order), "arms": res_map})
        print(
            f"  pair {idx + 1}: base={res_map['fixed_baseline']['wall_s']:.2f}s "
            f"obs={res_map['v140_observe']['wall_s']:.2f}s "
            f"adapt={res_map['v140_adaptive']['wall_s']:.2f}s "
            f"adapts={res_map['v140_adaptive']['adaptations']} "
            f"dwf={res_map['v140_adaptive']['mean_data_wait_fraction']}",
            flush=True,
        )

    summary = {
        "project": "Project B - huggingface/accelerate (Real GLUE MRPC, bert-base-cased)",
        "repository": "https://github.com/huggingface/accelerate",
        "commit": "b68a944facaa1462d92ec05b88e9f9215dc0628d",
        "license": "Apache-2.0",
        "role": "stable_compute_bound_negative_control",
        "dataset": "nyu-mll/glue mrpc train.parquet (3,668 sentence pairs)",
        "dataset_sha256": _file_sha256(parquet_path),
        "device": str(device),
        "epochs_per_run": epochs,
        "initial_config": init_cfg.to_dict(),
        "pairs": pairs,
        "adaptive_vs_baseline": _paired_stats(base_durs, adapt_durs),
        "observe_vs_baseline": _paired_stats(base_durs, obs_durs),
        "zero_spurious_adaptations": all(
            p["arms"]["v140_adaptive"]["adaptations"] == 0 for p in pairs
        ),
        "all_samples_and_steps_exact": all(
            len({a["samples"] for a in p["arms"].values()}) == 1
            and len({a["steps"] for a in p["arms"].values()}) == 1
            for p in pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in pairs for a in p["arms"].values()
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def run_project_a(work_dir: Path) -> dict[str, Any]:
    out_dir = EVIDENCE_ROOT / "project_a_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    cifar_repo = work_dir / "repos" / "pytorch-cifar"
    parquet_path = work_dir / "datasets" / "cifar10" / "train.parquet"
    if str(cifar_repo) not in sys.path:
        sys.path.insert(0, str(cifar_repo))
    from models.resnet import ResNet18

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds_light = _DynamicCifarAugDataset(parquet_path, heavy_aug=False, max_items=10000)
    ds_heavy = _DynamicCifarAugDataset(parquet_path, heavy_aug=True, max_items=10000)
    init_cfg = LoaderConfig(num_workers=0)

    def run_cifar_arm(
        *,
        arm: str,
        seed: int,
        epochs: int,
        dynamic_curriculum: bool,
        save_tag: str | None = None,
    ) -> dict[str, Any]:
        _seed_all(seed)
        model = ResNet18().to(device)
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        samples = 0
        steps = 0
        final_loss = 0.0
        state = {"epoch": 0}

        def _make_loader(cfg: LoaderConfig) -> DataLoader:
            ds = ds_heavy if (dynamic_curriculum and state["epoch"] >= 2) else ds_light
            return DataLoader(
                ds,
                batch_size=128,
                shuffle=False,
                **cfg.to_dataloader_kwargs(),
            )

        _sync(device)
        t0 = time.perf_counter()
        rep_dict: dict[str, Any] | None = None
        if arm == "fixed_baseline":
            for ep in range(epochs):
                state["epoch"] = ep
                loader = _make_loader(init_cfg)
                for inputs, targets in loader:
                    inputs = inputs.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(inputs), targets)
                    loss.backward()
                    optimizer.step()
                    samples += int(inputs.shape[0])
                    steps += 1
                    final_loss = float(loss.detach())
        else:
            mode = "observe" if arm == "v140_observe" else "adaptive"
            constraints = RuntimeConstraints(
                max_workers=4,
                max_adaptations=2,
                min_stable_epochs=2,
                cooldown_epochs=1,
                min_expected_improvement=0.06,
                planned_epochs=epochs,
                drift_window=2,
                drift_hysteresis=1,
                knowledge_policy="off",
            )
            with RuntimeOptimizer(
                loader_factory=_make_loader,
                initial_config=init_cfg,
                mode=mode,
                device=device,
                constraints=constraints,
            ) as ctrl:
                for ep in range(epochs):
                    state["epoch"] = ep
                    if dynamic_curriculum and ep == 2 and ctrl._manager._active_loader is not None:
                        ctrl._manager.close()
                    with ctrl.epoch(ep) as ep_loader:
                        for inputs, targets in ep_loader:
                            with ctrl.step():
                                inputs = inputs.to(device, non_blocking=True)
                                targets = targets.to(device, non_blocking=True)
                                optimizer.zero_grad(set_to_none=True)
                                loss = criterion(model(inputs), targets)
                                loss.backward()
                                optimizer.step()
                                samples += int(inputs.shape[0])
                                steps += 1
                                final_loss = float(loss.detach())
                rep = ctrl.report()
                rep_dict = rep.to_dict()
                if save_tag is not None:
                    rep.to_json(out_dir / f"runtime_{save_tag}.json")
                    if arm == "v140_adaptive":
                        rep.to_html(out_dir / f"runtime_{save_tag}.html")

        _sync(device)
        wall_s = time.perf_counter() - t0
        del model, optimizer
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
            "final_config": (
                rep_dict["final_config"] if rep_dict is not None else init_cfg.to_dict()
            ),
            "adaptations": (
                rep_dict["economics"]["adaptations_performed"] if rep_dict is not None else 0
            ),
            "rollbacks": (
                rep_dict["economics"]["rollbacks_performed"] if rep_dict is not None else 0
            ),
            "drift_events": len(rep_dict["drift_events"]) if rep_dict is not None else 0,
            "lingering_children": _live_children(),
        }

    # 1. Stable negative control (4 epochs, 2 alternating pairs)
    stable_pairs: list[dict[str, Any]] = []
    sb_base: list[float] = []
    sb_obs: list[float] = []
    sb_adapt: list[float] = []
    print(
        "[Project A - Stable] Running 2 alternating 4-epoch CIFAR-10 ResNet18 pairs...", flush=True
    )
    for idx in range(2):
        seed = 7000 + idx
        order = (
            ("fixed_baseline", "v140_observe", "v140_adaptive")
            if idx % 2 == 0
            else ("v140_adaptive", "v140_observe", "fixed_baseline")
        )
        rmap: dict[str, Any] = {}
        for arm in order:
            tag = f"stable_pair1_{arm}" if idx == 0 else None
            rmap[arm] = run_cifar_arm(
                arm=arm, seed=seed, epochs=4, dynamic_curriculum=False, save_tag=tag
            )
        sb_base.append(rmap["fixed_baseline"]["wall_s"])
        sb_obs.append(rmap["v140_observe"]["wall_s"])
        sb_adapt.append(rmap["v140_adaptive"]["wall_s"])
        stable_pairs.append({"pair": idx + 1, "order": list(order), "arms": rmap})
        print(
            f"  stable pair {idx + 1}: base={rmap['fixed_baseline']['wall_s']:.2f}s "
            f"obs={rmap['v140_observe']['wall_s']:.2f}s "
            f"adapt={rmap['v140_adaptive']['wall_s']:.2f}s",
            flush=True,
        )

    # 2. Controlled dynamic augmentation curriculum (6 epochs: ep 0-1 light, ep 2-5 heavy CPU aug)
    dyn_pairs: list[dict[str, Any]] = []
    dy_base: list[float] = []
    dy_adapt: list[float] = []
    print(
        "[Project A - Dynamic Curriculum] Running 2 alternating 6-epoch CIFAR-10 ResNet18 pairs...",
        flush=True,
    )
    for idx in range(2):
        seed = 7100 + idx
        order = (
            ("fixed_baseline", "v140_adaptive")
            if idx % 2 == 0
            else ("v140_adaptive", "fixed_baseline")
        )
        rmap = {}
        for arm in order:
            tag = f"dynamic_pair1_{arm}" if idx == 0 else None
            rmap[arm] = run_cifar_arm(
                arm=arm, seed=seed, epochs=6, dynamic_curriculum=True, save_tag=tag
            )
        dy_base.append(rmap["fixed_baseline"]["wall_s"])
        dy_adapt.append(rmap["v140_adaptive"]["wall_s"])
        dyn_pairs.append({"pair": idx + 1, "order": list(order), "arms": rmap})
        print(
            f"  dynamic pair {idx + 1}: base={rmap['fixed_baseline']['wall_s']:.2f}s "
            f"adapt={rmap['v140_adaptive']['wall_s']:.2f}s "
            f"adapts={rmap['v140_adaptive']['adaptations']} "
            f"drifts={rmap['v140_adaptive']['drift_events']}",
            flush=True,
        )

    summary = {
        "project": "Project A - kuangliu/pytorch-cifar (CIFAR-10 PNGs, ResNet18)",
        "repository": "https://github.com/kuangliu/pytorch-cifar",
        "commit": "49b7aa97b0c12fe0d4054e670403a16b6b834ddd",
        "license": "MIT",
        "dataset": "uoft-cs/cifar10 train.parquet (10,000 PNG image subset for bounded runtime)",
        "dataset_sha256": _file_sha256(parquet_path),
        "device": str(device),
        "initial_config": init_cfg.to_dict(),
        "stable_negative_control": {
            "epochs_per_run": 4,
            "pairs": stable_pairs,
            "adaptive_vs_baseline": _paired_stats(sb_base, sb_adapt),
            "observe_vs_baseline": _paired_stats(sb_base, sb_obs),
        },
        "dynamic_augmentation_curriculum": {
            "epochs_per_run": 6,
            "schedule": "epochs 0-1 light PNG decode; epochs 2-5 heavy multi-pass PIL augmentation",
            "pairs": dyn_pairs,
            "adaptive_vs_baseline": _paired_stats(dy_base, dy_adapt),
        },
        "all_samples_and_steps_exact": all(
            len({a["samples"] for a in p["arms"].values()}) == 1
            and len({a["steps"] for a in p["arms"].values()}) == 1
            for p in stable_pairs + dyn_pairs
        ),
        "max_lingering_children": max(
            a["lingering_children"] for p in stable_pairs + dyn_pairs for a in p["arms"].values()
        ),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", choices=("a", "b", "c", "all"), default="all")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("TEMP", ".")) / "apdo-v140-ext",
    )
    args = parser.parse_args()
    if args.project == "all":
        for proj in ("c", "b", "a"):
            cmd = [
                sys.executable,
                str(Path(__file__)),
                "--project",
                proj,
                "--work-dir",
                str(args.work_dir),
            ]
            completed = subprocess.run(cmd, check=False)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"External project {proj} failed with exit {completed.returncode}"
                )
        return 0
    if args.project == "c":
        run_project_c(args.work_dir)
    elif args.project == "b":
        run_project_b(args.work_dir)
    else:
        run_project_a(args.work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
