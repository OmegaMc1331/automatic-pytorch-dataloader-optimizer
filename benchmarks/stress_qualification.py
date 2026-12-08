from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import optimize


def _dataset(size: int, feature_dim: int, seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(size, feature_dim, generator=generator)
    labels = torch.randint(0, 2, (size,), generator=generator).to(torch.float32)
    return TensorDataset(features, labels)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run repeated APDO optimization smoke qualifications."
    )
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--dataset-size", type=int, default=128)
    parser.add_argument("--feature-dim", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=4)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/evidence-v0.9.1/stress20.json"),
    )
    args = parser.parse_args()
    records = []
    failures = 0
    for index in range(args.runs):
        seed = args.seed + index
        started = time.perf_counter()
        try:
            dataset = _dataset(args.dataset_size, args.feature_dim, seed)
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
            result = optimize(
                loader,
                device="cpu",
                max_batches=args.max_batches,
                max_workers=args.max_workers,
                warmup_runs=1,
                repetitions=2,
                rounds=2,
                validation=False,
                seed=seed,
            )
            record = {
                "run": index,
                "seed": seed,
                "success": True,
                "duration_s": time.perf_counter() - started,
                "recommended": result.best_config.describe(),
                "validation_status": result.validation.status,
            }
        except Exception as exc:
            failures += 1
            record = {
                "run": index,
                "seed": seed,
                "success": False,
                "duration_s": time.perf_counter() - started,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        records.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
    payload = {
        "runs": args.runs,
        "successes": args.runs - failures,
        "failures": failures,
        "settings": {
            "dataset_size": args.dataset_size,
            "feature_dim": args.feature_dim,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "max_workers": args.max_workers,
            "seed": args.seed,
            "device": "cpu",
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
