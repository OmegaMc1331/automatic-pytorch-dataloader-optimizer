from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import apdo

EXAMPLES: tuple[tuple[str, str], ...] = (
    ("examples/quickstart.py", "cpu"),
    ("examples/existing_dataloader.py", "cpu_or_cuda"),
    ("examples/computer_vision.py", "cuda_or_cpu"),
    ("examples/training_quickstart.py", "cpu"),
    ("examples/profitability.py", "cpu"),
    ("examples/lightning_example.py", "optional_lightning"),
    ("examples/transformers_example.py", "optional_transformers"),
    ("examples/distributed_quickstart.py", "distributed_gloo_cpu"),
    ("examples/ddp_training_quickstart.py", "distributed_gloo_cpu_experimental"),
)


def main() -> int:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")

    results: list[dict[str, Any]] = []
    for script_path, category in EXAMPLES:
        print(f"Running {script_path} ({category})...", flush=True)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=420,
                check=False,
            )
            dur = time.perf_counter() - t0
            entry = {
                "script": script_path,
                "category": category,
                "status": "pass" if proc.returncode == 0 else "fail",
                "returncode": proc.returncode,
                "duration_s": round(dur, 2),
                "stdout_tail": (proc.stdout or "")[-1200:],
                "stderr_tail": (proc.stderr or "")[-800:],
            }
        except subprocess.TimeoutExpired:
            dur = time.perf_counter() - t0
            entry = {
                "script": script_path,
                "category": category,
                "status": "timeout",
                "returncode": None,
                "duration_s": round(dur, 2),
                "stdout_tail": "",
                "stderr_tail": "Timed out after 420 s",
            }
        print(
            f"  -> {entry['status']} (rc={entry['returncode']}, {entry['duration_s']}s)",
            flush=True,
        )
        results.append(entry)

    out_path = Path(
        "benchmarks/evidence-adoption-v1.0.0/integration-examples/examples_validation.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "apdo_version": apdo.__version__,
        "apdo_file": apdo.__file__,
        "python": sys.version,
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "pass"),
        "failed": sum(1 for r in results if r["status"] != "pass"),
        "not_executed_paths": [
            "NCCL multi-GPU distributed (unavailable on single-GPU Windows host)",
            "Multi-node distributed (out of scope in v1.0.0)",
        ],
        "examples": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({payload['passed']}/{payload['total']} passed)", flush=True)
    return 0 if payload["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
