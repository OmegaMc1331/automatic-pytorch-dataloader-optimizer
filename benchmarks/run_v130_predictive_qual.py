from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import random
import statistics
import tempfile
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

import apdo
from apdo import (
    KnowledgeRecord,
    KnowledgeStore,
    LoaderConfig,
    optimize,
)
from apdo.predictive.engine import predict_from_fingerprint
from apdo.predictive.store import records_from_optimization_result, records_from_report_dict
from apdo.resources import collect_environment
from benchmarks.workloads import (
    ComputeBoundDataset,
    DiskBackedDataset,
    InMemoryDataset,
    StartupBoundDataset,
    build_compute_bound_training_step_factory,
    build_training_step_factory,
    materialize_disk_data,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = REPO_ROOT / "benchmarks" / "evidence-v1.3.0"


# ---------------------------------------------------------------------------
# Top-level spawn-safe datasets for diverse workload families
# ---------------------------------------------------------------------------


class MediumTransformDataset(Dataset):
    def __init__(self, size: int = 1024, feature_dim: int = 96, loops: int = 2) -> None:
        gen = torch.Generator().manual_seed(3101)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 10, (size,), generator=gen)
        self.weights = torch.randn(loops, feature_dim, feature_dim, generator=gen) / (
            feature_dim**0.5
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index]
        for w in self.weights:
            x = torch.sin(x @ w) + 0.1 * x
        return x, self.labels[index]


class HeavyTransformDataset(Dataset):
    def __init__(self, size: int = 768, feature_dim: int = 160, loops: int = 8) -> None:
        gen = torch.Generator().manual_seed(3102)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 10, (size,), generator=gen)
        self.weights = torch.randn(loops, feature_dim, feature_dim, generator=gen) / (
            feature_dim**0.5
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index]
        for w in self.weights:
            x = torch.tanh(x @ w)
            x = x / (1.0 + x.abs())
        return x, self.labels[index]


class CompressedImageDecodeDataset(Dataset):
    """Real compressed byte-stream image decoding + normalization per sample."""

    def __init__(self, size: int = 768, height: int = 64, width: int = 64) -> None:
        gen = torch.Generator().manual_seed(3103)
        self.height = height
        self.width = width
        self.labels = torch.randint(0, 10, (size,), generator=gen)
        # Pre-generate 32 distinct compressed RGB image buffers to avoid huge RAM
        self._blobs: list[bytes] = []
        for _ in range(32):
            img = torch.randint(0, 256, (3, height, width), dtype=torch.uint8, generator=gen)
            self._blobs.append(zlib.compress(img.numpy().tobytes(), level=6))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw = zlib.decompress(self._blobs[index % len(self._blobs)])
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(3, self.height, self.width)
        f = t.float().div_(255.0)
        # Lightweight spatial normalization + horizontal flip simulation
        f = (f - 0.5) / 0.25
        f = torch.flip(f, dims=[2])
        return f, self.labels[index]


class VariableLatencyDataset(Dataset):
    """Periodic heavy samples producing realistic latency jitter."""

    def __init__(self, size: int = 768, feature_dim: int = 128) -> None:
        gen = torch.Generator().manual_seed(3104)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 10, (size,), generator=gen)
        self.weight = torch.randn(feature_dim, feature_dim, generator=gen) / (feature_dim**0.5)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index]
        reps = 10 if (index % 17 == 0) else 1
        for _ in range(reps):
            x = torch.tanh(x @ self.weight)
        return x, self.labels[index]


class DataBoundCudaDataset(Dataset):
    """Heavy CPU decode/transform feeding a small GPU classifier."""

    def __init__(self, size: int = 640, feature_dim: int = 192, loops: int = 10) -> None:
        gen = torch.Generator().manual_seed(3105)
        self.features = torch.randn(size, feature_dim, generator=gen)
        self.labels = torch.randint(0, 10, (size,), generator=gen)
        self.weights = torch.randn(loops, feature_dim, feature_dim, generator=gen) / (
            feature_dim**0.5
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[index]
        for w in self.weights:
            x = torch.tanh(x @ w)
        return x, self.labels[index]


def make_small_cuda_step(device: str, feature_dim: int = 192):
    return build_training_step_factory(device, feature_dim=feature_dim, hidden_dim=64)


@dataclass(frozen=True)
class FamilySpec:
    family: str
    campaign_id: str
    mode: str
    device: str
    selection_metric: str
    batch_size: int
    max_batches: int | None
    epochs: int
    planned_epochs: int
    baseline_workers: int


def _build_family_loader(spec: FamilySpec, tmp_dir: Path) -> tuple[DataLoader, Any]:
    step_factory = None
    if spec.family == "in_memory_fast":
        ds: Dataset = InMemoryDataset(size=2048, feature_dim=64)
    elif spec.family == "startup_dominated":
        ds = StartupBoundDataset(size=1024, feature_dim=8)
    elif spec.family == "cpu_transforms_medium":
        ds = MediumTransformDataset(size=1024, feature_dim=96, loops=2)
    elif spec.family == "cpu_transforms_heavy":
        ds = HeavyTransformDataset(size=768, feature_dim=160, loops=8)
    elif spec.family == "image_decode_png":
        ds = CompressedImageDecodeDataset(size=768, height=64, width=64)
    elif spec.family == "storage_disk_random":
        bin_path = materialize_disk_data(tmp_dir / "disk_v130.bin", size=1536, feature_dim=128)
        ds = DiskBackedDataset(bin_path, size=1536, feature_dim=128)
    elif spec.family == "variable_latency_jitter":
        ds = VariableLatencyDataset(size=768, feature_dim=128)
    elif spec.family == "long_epoch_sustained":
        ds = MediumTransformDataset(size=2048, feature_dim=96, loops=3)
    elif spec.family == "cuda_compute_bound":
        ds = ComputeBoundDataset(size=1024, feature_dim=128)
        step_factory = build_compute_bound_training_step_factory(spec.device, feature_dim=128)
    elif spec.family == "cuda_data_bound":
        ds = DataBoundCudaDataset(size=640, feature_dim=192, loops=10)
        step_factory = make_small_cuda_step(spec.device, feature_dim=192)
    else:
        raise ValueError(f"unknown family: {spec.family}")

    loader = DataLoader(
        ds,
        batch_size=spec.batch_size,
        num_workers=spec.baseline_workers,
        pin_memory=False,
        shuffle=False,
    )
    return loader, step_factory


def _collect_training_corpus(tmp_dir: Path, corpus_dir: Path) -> list[KnowledgeRecord]:
    has_cuda = torch.cuda.is_available()
    specs = [
        FamilySpec("in_memory_fast", "gen-inmem", "loader", "cpu", "amortized", 32, 40, 1, 5, 0),
        FamilySpec(
            "startup_dominated", "gen-startup", "loader", "cpu", "amortized", 32, 24, 1, 3, 2
        ),
        FamilySpec(
            "cpu_transforms_medium", "gen-cpumed", "loader", "cpu", "sustained", 32, 24, 1, 20, 0
        ),
        FamilySpec(
            "cpu_transforms_heavy", "gen-cpuheavy", "loader", "cpu", "sustained", 32, 20, 1, 30, 0
        ),
        FamilySpec(
            "image_decode_png", "gen-imgdec", "loader", "cpu", "sustained", 32, 20, 1, 30, 0
        ),
        FamilySpec(
            "storage_disk_random", "gen-disk", "loader", "cpu", "sustained", 32, 24, 1, 20, 0
        ),
        FamilySpec(
            "variable_latency_jitter", "gen-varlat", "loader", "cpu", "sustained", 32, 20, 1, 20, 0
        ),
        FamilySpec(
            "long_epoch_sustained", "gen-longep", "loader", "cpu", "amortized", 32, 64, 2, 20, 0
        ),
    ]
    if has_cuda:
        specs.extend(
            [
                FamilySpec(
                    "cuda_compute_bound",
                    "gen-cudacomp",
                    "training",
                    "cuda",
                    "sustained",
                    64,
                    16,
                    1,
                    20,
                    0,
                ),
                FamilySpec(
                    "cuda_data_bound",
                    "gen-cudadata",
                    "training",
                    "cuda",
                    "sustained",
                    32,
                    16,
                    1,
                    20,
                    0,
                ),
            ]
        )

    store = KnowledgeStore(corpus_dir)
    all_records: list[KnowledgeRecord] = []
    corpus_meta: list[dict[str, Any]] = []

    for spec in specs:
        print(
            f"[corpus] generating family={spec.family} ({spec.mode}/{spec.device})...", flush=True
        )
        loader, step_factory = _build_family_loader(spec, tmp_dir)
        t0 = time.perf_counter()
        res = optimize(
            dataloader=loader,
            device=spec.device,
            mode=spec.mode,
            epochs=spec.epochs,
            training_step_factory=step_factory,
            max_batches=spec.max_batches,
            max_workers=4,
            rounds=2,
            training_rounds=2,
            warmup_runs=1,
            validation=False,
            selection_metric=spec.selection_metric,
            search_strategy="grid",
            planned_epochs=spec.planned_epochs,
            seed=130,
        )
        elapsed = time.perf_counter() - t0
        recs = records_from_optimization_result(
            res,
            campaign_id=spec.campaign_id,
            workload_family=spec.family,
            provenance="optimization",
        )
        store.add_records(recs)
        all_records.extend(recs)
        corpus_meta.append(
            {
                "family": spec.family,
                "campaign_id": spec.campaign_id,
                "mode": spec.mode,
                "device": spec.device,
                "selection_metric": spec.selection_metric,
                "records_collected": len(recs),
                "duration_s": round(elapsed, 3),
                "fastest_config": res.fastest_config.to_dict(),
            }
        )
        print(
            f"  -> {len(recs)} records in {elapsed:.1f}s "
            f"(fastest: {res.fastest_config.describe()})",
            flush=True,
        )

    # Also ingest compatible historical evidence from v1.1.0 / v1.1.1 / v1.2.0
    hist_ingested = 0
    hist_sources: list[str] = []
    for ev_dir, tag in (
        (REPO_ROOT / "benchmarks" / "evidence-v1.1.0", "hist-v110"),
        (REPO_ROOT / "benchmarks" / "evidence-v1.1.1", "hist-v111"),
    ):
        if not ev_dir.is_dir():
            continue
        for jf in sorted(ev_dir.rglob("*.json")):
            try:
                raw = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict) or raw.get("schema_version") != 5:
                continue
            fam = f"{tag}_{jf.parent.name}"
            recs = records_from_report_dict(
                raw,
                campaign_id=f"{tag}-{jf.stem}",
                workload_family=fam,
                provenance="external_evidence",
            )
            if recs:
                store.add_records(recs)
                all_records.extend(recs)
                hist_ingested += len(recs)
                hist_sources.append(str(jf.relative_to(REPO_ROOT)))

    out = EVIDENCE_DIR / "training-data"
    out.mkdir(parents=True, exist_ok=True)
    store.export_json(out / "corpus_export.json")
    (out / "corpus_summary.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_records": len(all_records),
                "generated_families": corpus_meta,
                "historical_records_ingested": hist_ingested,
                "historical_sources": hist_sources,
                "store_summary": store.inspect().to_dict(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return list(store.list_records())


def _evaluate_lowfo_models(records: list[KnowledgeRecord]) -> dict[str, Any]:
    """Leave-One-Workload-Family-Out (zero-leakage) evaluation of all 5 ranking models."""
    by_family: dict[str, list[KnowledgeRecord]] = {}
    for rec in records:
        if rec.outcome != "succeeded" or not rec.workload_family:
            continue
        by_family.setdefault(rec.workload_family, []).append(rec)

    # Evaluate on every generated family that has >= 4 succeeded configs
    eval_families = sorted(
        fam
        for fam, recs in by_family.items()
        if not fam.startswith("hist-") and len({r.config for r in recs}) >= 4
    )

    model_names = ("heuristic", "learned_ridge", "learned_gbdt", "hybrid", "random_control")
    per_model: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}

    for held_family in eval_families:
        held_recs = by_family[held_family]
        metric = held_recs[0].selection_metric
        mode = held_recs[0].fingerprint.benchmark_mode

        # Strict leakage prevention: exclude held_family AND its campaign_id
        held_campaigns = {r.campaign_id for r in held_recs if r.campaign_id}
        train_recs = [
            r
            for r in records
            if r.outcome == "succeeded"
            and r.workload_family != held_family
            and r.campaign_id not in held_campaigns
            and r.fingerprint.benchmark_mode == mode
        ]

        # Actual relative throughput per candidate config in held-out family
        actuals: dict[LoaderConfig, float] = {}
        fp = held_recs[0].fingerprint
        for r in held_recs:
            val = (
                r.relative_amortized_throughput
                if metric == "amortized"
                else r.relative_sustained_throughput
            )
            if val is not None and val > 0.0:
                actuals[r.config] = val
        if len(actuals) < 4:
            continue

        configs = list(actuals.keys())
        best_actual = max(actuals.values())
        best_cfgs = {c for c, v in actuals.items() if v >= best_actual * 0.99}

        for mname in model_names:
            t0 = time.perf_counter()
            if mname == "random_control":
                # Average metrics over 100 deterministic random orderings
                rng = random.Random(42 + len(held_family))
                t1_hits = 0
                t3_hits = 0
                t1_regrets: list[float] = []
                t3_regrets: list[float] = []
                pw_accs: list[float] = []
                for _ in range(100):
                    perm = list(configs)
                    rng.shuffle(perm)
                    t1_hits += int(perm[0] in best_cfgs)
                    t3_hits += int(any(c in best_cfgs for c in perm[:3]))
                    t1_regrets.append(max(0.0, 1.0 - actuals[perm[0]] / best_actual))
                    best_in_3 = max(actuals[c] for c in perm[:3])
                    t3_regrets.append(max(0.0, 1.0 - best_in_3 / best_actual))
                    pw_accs.append(_pairwise_accuracy(perm, actuals))
                per_model[mname].append(
                    {
                        "family": held_family,
                        "metric": metric,
                        "n_candidates": len(configs),
                        "train_records": 0,
                        "log_mae": None,
                        "log_rmse": None,
                        "pairwise_accuracy": sum(pw_accs) / len(pw_accs),
                        "top1_recall": t1_hits / 100.0,
                        "top3_recall": t3_hits / 100.0,
                        "top1_regret": sum(t1_regrets) / len(t1_regrets),
                        "top3_regret": sum(t3_regrets) / len(t3_regrets),
                        "ci90_coverage": None,
                        "fit_and_infer_ms": 0.0,
                    }
                )
                continue

            pred_res = predict_from_fingerprint(
                fp,
                candidates=configs,
                records=train_recs,
                selection_metric=metric,
                model_kind=mname,
                workload_family=held_family,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ordered_cfgs = [c.config for c in pred_res.candidates]
            pred_map = {c.config: c for c in pred_res.candidates}

            log_errs: list[float] = []
            ci_hits = 0
            ci_total = 0
            for cfg, act in actuals.items():
                cp = pred_map.get(cfg)
                if cp is None:
                    continue
                err = abs(
                    math.log(max(0.02, act)) - math.log(max(0.02, cp.predicted_relative_throughput))
                )
                log_errs.append(err)
                if (
                    cp.predicted_relative_throughput_low is not None
                    and cp.predicted_relative_throughput_high is not None
                ):
                    ci_total += 1
                    if (
                        cp.predicted_relative_throughput_low
                        <= act
                        <= cp.predicted_relative_throughput_high
                    ):
                        ci_hits += 1

            top1_cfg = ordered_cfgs[0]
            top3_cfgs = ordered_cfgs[:3]
            best_in_3 = max(actuals[c] for c in top3_cfgs)
            per_model[mname].append(
                {
                    "family": held_family,
                    "metric": metric,
                    "effective_model": pred_res.effective_model_kind,
                    "n_candidates": len(configs),
                    "train_records": len(train_recs),
                    "log_mae": sum(log_errs) / len(log_errs) if log_errs else None,
                    "log_rmse": (
                        math.sqrt(sum(e * e for e in log_errs) / len(log_errs))
                        if log_errs
                        else None
                    ),
                    "pairwise_accuracy": _pairwise_accuracy(ordered_cfgs, actuals),
                    "top1_recall": 1.0 if top1_cfg in best_cfgs else 0.0,
                    "top3_recall": 1.0 if any(c in best_cfgs for c in top3_cfgs) else 0.0,
                    "top1_regret": max(0.0, 1.0 - actuals[top1_cfg] / best_actual),
                    "top3_regret": max(0.0, 1.0 - best_in_3 / best_actual),
                    "ci90_coverage": (ci_hits / ci_total) if ci_total > 0 else None,
                    "fit_and_infer_ms": round(dt_ms, 3),
                }
            )

    summary_by_model: dict[str, Any] = {}
    for mname, rows in per_model.items():
        if not rows:
            continue
        maes = [r["log_mae"] for r in rows if r["log_mae"] is not None]
        rmses = [r["log_rmse"] for r in rows if r["log_rmse"] is not None]
        ci_covs = [r["ci90_coverage"] for r in rows if r["ci90_coverage"] is not None]
        summary_by_model[mname] = {
            "evaluated_families": len(rows),
            "mean_log_mae": round(sum(maes) / len(maes), 4) if maes else None,
            "mean_log_rmse": round(sum(rmses) / len(rmses), 4) if rmses else None,
            "mean_pairwise_accuracy": round(
                sum(r["pairwise_accuracy"] for r in rows) / len(rows), 4
            ),
            "top1_recall": round(sum(r["top1_recall"] for r in rows) / len(rows), 4),
            "top3_recall": round(sum(r["top3_recall"] for r in rows) / len(rows), 4),
            "mean_top1_regret": round(sum(r["top1_regret"] for r in rows) / len(rows), 4),
            "mean_top3_regret": round(sum(r["top3_regret"] for r in rows) / len(rows), 4),
            "within_5pct_top3_rate": round(
                sum(1 for r in rows if r["top3_regret"] <= 0.05) / len(rows), 4
            ),
            "mean_ci90_coverage": round(sum(ci_covs) / len(ci_covs), 4) if ci_covs else None,
            "mean_fit_and_infer_ms": round(sum(r["fit_and_infer_ms"] for r in rows) / len(rows), 3),
            "per_family": rows,
        }

    out = EVIDENCE_DIR / "model-evaluation"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "leave-one-workload-family-out (zero campaign/family leakage)",
        "evaluated_families": eval_families,
        "models": summary_by_model,
    }
    (out / "lowfo_evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _pairwise_accuracy(ordered: list[LoaderConfig], actuals: dict[LoaderConfig, float]) -> float:
    correct = 0
    total = 0
    for i in range(len(ordered)):
        for j in range(i + 1, len(ordered)):
            a_i = actuals[ordered[i]]
            a_j = actuals[ordered[j]]
            if abs(a_i - a_j) <= 0.02 * max(a_i, a_j):
                continue
            total += 1
            if a_i > a_j:
                correct += 1
    return (correct / total) if total > 0 else 1.0


def _run_live_strategy_comparisons(
    tmp_dir: Path,
    corpus_records: list[KnowledgeRecord],
    *,
    only_family: str | None = None,
) -> dict[str, Any]:
    """Compare grid, adaptive, efficient, and predictive strategies on held-out workloads."""
    has_cuda = torch.cuda.is_available()
    cases = [
        FamilySpec(
            "startup_dominated", "cmp-startup", "loader", "cpu", "amortized", 32, 24, 1, 10, 2
        ),
        FamilySpec(
            "cpu_transforms_heavy", "cmp-cpuheavy", "loader", "cpu", "sustained", 32, 20, 1, 30, 0
        ),
        FamilySpec(
            "image_decode_png", "cmp-imgdec", "loader", "cpu", "sustained", 32, 20, 1, 30, 0
        ),
        FamilySpec(
            "storage_disk_random", "cmp-disk", "loader", "cpu", "sustained", 32, 24, 1, 20, 0
        ),
    ]
    if has_cuda:
        cases.extend(
            [
                FamilySpec(
                    "cuda_compute_bound",
                    "cmp-cudacomp",
                    "training",
                    "cuda",
                    "sustained",
                    64,
                    16,
                    1,
                    20,
                    0,
                ),
                FamilySpec(
                    "cuda_data_bound",
                    "cmp-cudadata",
                    "training",
                    "cuda",
                    "sustained",
                    32,
                    16,
                    1,
                    200,
                    0,
                ),
            ]
        )
    if only_family is not None:
        cases = [c for c in cases if c.family == only_family]
        if not cases:
            raise ValueError(f"unknown comparison family: {only_family}")

    out_dir = EVIDENCE_DIR / "search-comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_table: list[dict[str, Any]] = []

    for spec in cases:
        print(f"\n[compare] workload={spec.family} ({spec.mode}/{spec.device})...", flush=True)
        # Build strictly held-out knowledge store excluding this family!
        held_out_know_dir = tmp_dir / f"know_heldout_{spec.family}"
        held_out_store = KnowledgeStore(held_out_know_dir)
        held_out_store.clear()
        train_only = [r for r in corpus_records if r.workload_family != spec.family]
        held_out_store.add_records(train_only)

        case_runs: dict[str, Any] = {}
        # Run grid, adaptive, efficient, predictive_hybrid, predictive_heuristic, predictive_cold
        strategy_configs = [
            ("grid", "grid", "off", "hybrid"),
            ("adaptive", "adaptive", "off", "hybrid"),
            ("efficient", "efficient", "off", "hybrid"),
            ("predictive_hybrid", "predictive", "read", "hybrid"),
            ("predictive_heuristic", "predictive", "off", "heuristic"),
            ("predictive_cold", "predictive", "off", "hybrid"),
        ]

        grid_best_tp = 0.0
        grid_tp_by_cfg: dict[LoaderConfig, float] = {}

        for label, strat, kpol, pmodel in strategy_configs:
            loader, step_factory = _build_family_loader(spec, tmp_dir)
            t0 = time.perf_counter()
            res = optimize(
                dataloader=loader,
                device=spec.device,
                mode=spec.mode,
                epochs=spec.epochs,
                training_step_factory=step_factory,
                max_batches=spec.max_batches,
                max_workers=4,
                rounds=2,
                training_rounds=2,
                warmup_runs=1,
                validation=True,
                validation_rounds=8,
                training_validation_rounds=8,
                selection_metric=spec.selection_metric,
                search_strategy=strat,
                planned_epochs=spec.planned_epochs,
                knowledge_policy=kpol,
                knowledge_directory=held_out_know_dir if kpol != "off" else None,
                predictive_model=pmodel,
                seed=777,
            )
            wall_s = time.perf_counter() - t0
            res.to_json(out_dir / f"{spec.family}_{label}.json")

            if label == "grid":
                for m in res.measurements:
                    if (
                        m.succeeded
                        and m.summary is not None
                        and m.training == (spec.mode == "training")
                    ):
                        val = (
                            m.summary.median_amortized_throughput
                            if spec.selection_metric == "amortized"
                            else (
                                m.summary.median_sustained_throughput or m.summary.median_throughput
                            )
                        )
                        if val and val > 0.0:
                            grid_tp_by_cfg[m.config] = val
                grid_best_tp = max(grid_tp_by_cfg.values()) if grid_tp_by_cfg else 0.0

            rec_tp = grid_tp_by_cfg.get(res.best_config)
            if rec_tp is None and res.best_summary is not None:
                rec_tp = (
                    res.best_summary.median_amortized_throughput
                    if spec.selection_metric == "amortized"
                    else (
                        res.best_summary.median_sustained_throughput
                        or res.best_summary.median_throughput
                    )
                )
            regret = (
                max(0.0, 1.0 - (rec_tp / grid_best_tp)) if rec_tp and grid_best_tp > 0.0 else None
            )
            pred_info = res.prediction or {}
            search_t = (res.budget or {}).get("search_elapsed_s", 0.0) + (res.budget or {}).get(
                "training_finalist_elapsed_s", 0.0
            )
            val_t = (res.budget or {}).get("validation_elapsed_s", 0.0)
            entry = {
                "strategy_label": label,
                "search_strategy": strat,
                "duration_s": round(res.duration_s, 3),
                "wall_s": round(wall_s, 3),
                "search_elapsed_s": round(search_t, 3),
                "validation_elapsed_s": round(val_t, 3),
                "measured_candidates": res.search_trace.measured_count
                if res.search_trace
                else len(res.measurements),
                "total_trials": res.search_trace.total_trials if res.search_trace else 0,
                "best_config": res.best_config.to_dict(),
                "search_selected_config": res.search_candidate_config.to_dict(),
                "validation_status": res.validation.status,
                "valid_pairs": res.validation.valid_pairs,
                "p_value": res.validation.statistical_p_value,
                "improvement_percent": res.improvement_percent,
                "regret_vs_grid_best": round(regret, 4) if regret is not None else None,
                "peak_rss_bytes": res.best_summary.peak_process_rss_bytes,
                "prediction_overhead_ms": round(
                    (
                        float(pred_info.get("feature_extraction_cost_s") or 0.0)
                        + float(pred_info.get("model_fit_cost_s") or 0.0)
                        + float(pred_info.get("inference_cost_s") or 0.0)
                    )
                    * 1000.0,
                    3,
                )
                if pred_info
                else 0.0,
                "fallback_triggered": pred_info.get("fallback_triggered") if pred_info else None,
                "uncertainty_level": (pred_info.get("uncertainty") or {}).get("level")
                if pred_info
                else None,
            }
            case_runs[label] = entry
            print(
                f"  {label:<22} dur={res.duration_s:6.2f}s  search={search_t:5.2f}s  "
                f"meas={entry['measured_candidates']:2d}  val={res.validation.status:<13}  "
                f"best={res.best_config.describe()}  regret={entry['regret_vs_grid_best']}",
                flush=True,
            )

        eff_dur = case_runs["efficient"]["duration_s"]
        eff_search = case_runs["efficient"]["search_elapsed_s"]
        pred_dur = case_runs["predictive_hybrid"]["duration_s"]
        pred_search = case_runs["predictive_hybrid"]["search_elapsed_s"]
        grid_dur = case_runs["grid"]["duration_s"]
        row_obj = {
            "family": spec.family,
            "mode": spec.mode,
            "device": spec.device,
            "selection_metric": spec.selection_metric,
            "time_reduction_vs_efficient_pct": round(
                (1.0 - pred_dur / max(1e-6, eff_dur)) * 100.0, 2
            ),
            "search_time_reduction_vs_efficient_pct": round(
                (1.0 - pred_search / max(1e-6, eff_search)) * 100.0, 2
            )
            if eff_search > 0
            else 0.0,
            "time_reduction_vs_grid_pct": round((1.0 - pred_dur / max(1e-6, grid_dur)) * 100.0, 2),
            "runs": case_runs,
        }
        (out_dir / f"summary_{spec.family}.json").write_text(
            json.dumps(row_obj, indent=2) + "\n", encoding="utf-8"
        )
        results_table.append(row_obj)

    if only_family is not None:
        return {"workloads": results_table}

    return _aggregate_comparison_summaries(out_dir)


def _aggregate_comparison_summaries(out_dir: Path) -> dict[str, Any]:
    order = [
        "startup_dominated",
        "cpu_transforms_heavy",
        "image_decode_png",
        "storage_disk_random",
        "cuda_compute_bound",
        "cuda_data_bound",
    ]
    results_table: list[dict[str, Any]] = []
    for fam in order:
        p = out_dir / f"summary_{fam}.json"
        if p.is_file():
            results_table.append(json.loads(p.read_text(encoding="utf-8")))
    if not results_table:
        return {"workload_count": 0, "workloads": []}
    red_eff = [row["time_reduction_vs_efficient_pct"] for row in results_table]
    red_search_eff = [row["search_time_reduction_vs_efficient_pct"] for row in results_table]
    red_grid = [row["time_reduction_vs_grid_pct"] for row in results_table]
    regrets = [
        row["runs"]["predictive_hybrid"]["regret_vs_grid_best"]
        for row in results_table
        if row["runs"]["predictive_hybrid"]["regret_vs_grid_best"] is not None
    ]
    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "workload_count": len(results_table),
        "median_total_time_reduction_vs_efficient_pct": round(statistics.median(red_eff), 2),
        "mean_total_time_reduction_vs_efficient_pct": round(statistics.mean(red_eff), 2),
        "median_search_time_reduction_vs_efficient_pct": round(
            statistics.median(red_search_eff), 2
        ),
        "median_total_time_reduction_vs_grid_pct": round(statistics.median(red_grid), 2),
        "within_5pct_regret_count": sum(1 for r in regrets if r <= 0.05),
        "total_regret_evaluated": len(regrets),
        "max_regret": round(max(regrets), 4) if regrets else None,
        "workloads": results_table,
    }
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _run_stress_20(tmp_dir: Path) -> dict[str, Any]:
    print(
        "\n[stress] running 20 independent predictive optimizations + child process audit...",
        flush=True,
    )
    import psutil

    know_dir = tmp_dir / "stress_knowledge"
    ds = InMemoryDataset(size=512, feature_dim=32)
    runs: list[dict[str, Any]] = []
    proc = psutil.Process(os.getpid())
    baseline_children = len(proc.children(recursive=True))

    for i in range(20):
        t0 = time.perf_counter()
        res = optimize(
            ds,
            batch_size=32,
            device="cpu",
            max_batches=8,
            max_workers=2,
            rounds=2,
            warmup_runs=1,
            validation=False,
            search_strategy="predictive",
            knowledge_directory=know_dir,
            seed=1000 + i,
        )
        elapsed = time.perf_counter() - t0
        lingering = max(0, len(proc.children(recursive=True)) - baseline_children)
        runs.append(
            {
                "run": i + 1,
                "duration_s": round(elapsed, 3),
                "best_config": res.best_config.to_dict(),
                "measured_candidates": res.prediction["measured_candidates_count"]
                if res.prediction
                else 0,
                "lingering_children": lingering,
                "ok": lingering == 0,
            }
        )
    max_lingering = max(r["lingering_children"] for r in runs)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs_completed": len(runs),
        "runs_passed": sum(1 for r in runs if r["ok"]),
        "max_lingering_children": max_lingering,
        "knowledge_store_summary": KnowledgeStore(know_dir).inspect().to_dict(),
        "runs": runs,
    }
    out = EVIDENCE_DIR / "stress"
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictive_stress20.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"  -> stress20: {report['runs_passed']}/20 passed, max_lingering_children={max_lingering}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run APDO v1.3.0 predictive qualification suite.")
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--family", default=None)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()

    if args.aggregate:
        comp = _aggregate_comparison_summaries(EVIDENCE_DIR / "search-comparison")
        print(json.dumps(comp, indent=2))
        return 0

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    compat_dir = EVIDENCE_DIR / "compatibility"
    compat_dir.mkdir(parents=True, exist_ok=True)
    env = collect_environment()
    (compat_dir / "hardware_inventory.json").write_text(
        json.dumps(
            {
                "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                "apdo_version": apdo.__version__,
                "environment": env.to_dict(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    tmp_dir = Path(tempfile.gettempdir()) / "apdo-v130-qual"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    corpus_dir = tmp_dir / "corpus_store"

    if args.skip_corpus and (EVIDENCE_DIR / "training-data" / "corpus_export.json").is_file():
        store = KnowledgeStore(corpus_dir)
        store.clear()
        store.import_json(EVIDENCE_DIR / "training-data" / "corpus_export.json")
        corpus_records = list(store.list_records())
    else:
        store = KnowledgeStore(corpus_dir)
        store.clear()
        corpus_records = _collect_training_corpus(tmp_dir, corpus_dir)

    lowfo = _evaluate_lowfo_models(corpus_records)
    print("\n=== LOWFO Model Evaluation Summary ===")
    for mname, mdata in lowfo["models"].items():
        print(
            f"  {mname:<16} top3_recall={mdata['top3_recall'] * 100:5.1f}%  "
            f"top1_recall={mdata['top1_recall'] * 100:5.1f}%  "
            f"pairwise={mdata['mean_pairwise_accuracy'] * 100:5.1f}%  "
            f"top3_regret={mdata['mean_top3_regret'] * 100:4.2f}%  "
            f"log_mae={mdata['mean_log_mae']}"
        )

    if not args.skip_compare:
        comp = _run_live_strategy_comparisons(tmp_dir, corpus_records, only_family=args.family)
        if args.family is None:
            print("\n=== Comparative Search Summary ===")
            print(
                f"  median total time reduction vs efficient: "
                f"{comp['median_total_time_reduction_vs_efficient_pct']:+.2f}%"
            )
            print(
                f"  median search time reduction vs efficient: "
                f"{comp['median_search_time_reduction_vs_efficient_pct']:+.2f}%"
            )
            print(
                f"  median total time reduction vs grid:      "
                f"{comp['median_total_time_reduction_vs_grid_pct']:+.2f}%"
            )
            print(
                f"  within 5% regret vs grid best: "
                f"{comp['within_5pct_regret_count']}/{comp['total_regret_evaluated']}"
            )

    if not args.skip_stress:
        _run_stress_20(tmp_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
