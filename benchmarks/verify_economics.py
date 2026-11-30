from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from workloads import build_workload_spec

from apdo import LoaderConfig
from apdo.benchmark import benchmark_config, plan_batches


def _config(payload: dict[str, object]) -> LoaderConfig:
    return LoaderConfig(
        num_workers=int(payload["num_workers"]),
        pin_memory=bool(payload["pin_memory"]),
        prefetch_factor=(
            int(payload["prefetch_factor"]) if payload.get("prefetch_factor") is not None else None
        ),
        persistent_workers=bool(payload["persistent_workers"]),
    )


def _measure(
    dataset,
    config: LoaderConfig,
    *,
    batch_size: int,
    plan,
    epochs: int,
    repetitions: int,
    device: torch.device,
) -> float:
    durations = []
    for _ in range(repetitions):
        measurement = benchmark_config(
            dataset,
            config,
            phase="economics",
            batch_size=batch_size,
            device=device,
            plan=plan,
            warmup_runs=1,
            repetitions=1,
            max_ram_bytes=None,
            epochs=epochs,
            collect_comparability=False,
        )
        if not measurement.succeeded or measurement.summary is None:
            raise RuntimeError(measurement.error_message or "measurement failed")
        total = measurement.summary.median_total_elapsed_s
        if total is None:
            raise RuntimeError("measurement did not record total elapsed time")
        durations.append(total)
    return statistics.median(durations)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare APDO projected lifecycle durations with fresh measurements."
    )
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--cache-directory", type=Path, default=Path("benchmarks/.cache"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    estimate = report["profitability"]
    if estimate["status"] in {"not_evaluated", "insufficient_data"}:
        raise SystemExit(f"report has no economic projection: {estimate['status']}")
    baseline_future = estimate["baseline_future_duration_s"]
    optimized_future = estimate["optimized_future_duration_s"]
    if baseline_future is None or optimized_future is None:
        raise SystemExit("report does not contain projected future durations")

    spec = build_workload_spec(args.workload, args.cache_directory)
    plan = plan_batches(len(spec.dataset), spec.batch_size, 128)
    device = torch.device("cpu")
    baseline_config = _config(report["settings"]["initial_config"])
    optimized_config = _config(report["recommended"]["config"])

    baseline_session = _measure(
        spec.dataset,
        baseline_config,
        batch_size=spec.batch_size,
        plan=plan,
        epochs=args.epochs,
        repetitions=args.repetitions,
        device=device,
    )
    optimized_session = _measure(
        spec.dataset,
        optimized_config,
        batch_size=spec.batch_size,
        plan=plan,
        epochs=args.epochs,
        repetitions=args.repetitions,
        device=device,
    )
    baseline_observed = baseline_session * args.sessions
    optimized_observed = optimized_session * args.sessions
    observed_gross = baseline_observed - optimized_observed
    payload = {
        "workload": args.workload,
        "report": str(args.report.as_posix()),
        "epochs": args.epochs,
        "sessions": args.sessions,
        "repetitions": args.repetitions,
        "baseline_config": baseline_config.describe(),
        "optimized_config": optimized_config.describe(),
        "projected_baseline_s": baseline_future,
        "observed_baseline_s": baseline_observed,
        "baseline_error_s": baseline_observed - baseline_future,
        "projected_optimized_s": optimized_future,
        "observed_optimized_s": optimized_observed,
        "optimized_error_s": optimized_observed - optimized_future,
        "projected_gross_s": estimate["gross_future_savings_s"],
        "observed_gross_s": observed_gross,
        "gross_error_s": (
            observed_gross - estimate["gross_future_savings_s"]
            if estimate["gross_future_savings_s"] is not None
            else None
        ),
        "baseline_relative_error": (
            (baseline_observed - baseline_future) / baseline_future if baseline_future else None
        ),
        "optimized_relative_error": (
            (optimized_observed - optimized_future) / optimized_future if optimized_future else None
        ),
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
