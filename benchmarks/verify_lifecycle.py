from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from workloads import build_workload_spec

from apdo import LoaderConfig
from apdo.benchmark import benchmark_config, plan_batches

CONFIGS = (
    ("workers_0", LoaderConfig(num_workers=0)),
    (
        "workers_1_not_persistent",
        LoaderConfig(num_workers=1, prefetch_factor=2, persistent_workers=False),
    ),
    (
        "workers_1_persistent",
        LoaderConfig(num_workers=1, prefetch_factor=2, persistent_workers=True),
    ),
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure first, subsequent, and fixed epoch cost with and without persistence."
    )
    parser.add_argument("--workload", default="in-memory")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--cache-directory", type=Path, default=Path("benchmarks/.cache"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.epochs < 5:
        raise SystemExit("--epochs must be at least 5 for lifecycle qualification")

    spec = build_workload_spec(args.workload, args.cache_directory)
    plan = plan_batches(len(spec.dataset), spec.batch_size, 128)
    device = torch.device("cpu")
    results = {}
    for name, config in CONFIGS:
        totals = []
        firsts = []
        subsequents = []
        fixed = []
        for _ in range(args.repetitions):
            measurement = benchmark_config(
                spec.dataset,
                config,
                phase="lifecycle",
                batch_size=spec.batch_size,
                device=device,
                plan=plan,
                warmup_runs=1,
                repetitions=1,
                max_ram_bytes=None,
                epochs=args.epochs,
                collect_comparability=False,
            )
            if not measurement.succeeded or measurement.summary is None:
                raise RuntimeError(measurement.error_message or "lifecycle measurement failed")
            summary = measurement.summary
            total = summary.median_total_elapsed_s
            if total is None:
                raise RuntimeError("lifecycle measurement did not record total time")
            cycles = measurement.passes[0].cycles
            totals.append(total)
            firsts.append(cycles[0].cycle_wall_s)
            subsequents.append(statistics.mean(cycle.cycle_wall_s for cycle in cycles[1:]))
            fixed.append(max(0.0, total - sum(cycle.cycle_wall_s for cycle in cycles)))
        results[name] = {
            "config": config.describe(),
            "total_s": statistics.median(totals),
            "first_epoch_s": statistics.median(firsts),
            "subsequent_epoch_s": statistics.median(subsequents),
            "fixed_setup_s": statistics.median(fixed),
            "epochs": args.epochs,
        }
    payload = {
        "workload": args.workload,
        "repetitions": args.repetitions,
        "results": results,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
