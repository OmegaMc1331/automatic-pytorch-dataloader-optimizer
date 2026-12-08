from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.qualify_distributed import _fingerprint


def test_fingerprint_handles_nested_batches_without_numpy() -> None:
    import torch

    first = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    second = torch.arange(4, dtype=torch.float32)
    assert _fingerprint(first) == _fingerprint(first.clone())
    assert _fingerprint([first, second]) == _fingerprint([first.clone(), second.clone()])


def test_fingerprint_rejects_numpy_import(monkeypatch) -> None:
    import torch

    monkeypatch.setitem(sys.modules, "numpy", None)
    assert len(_fingerprint(torch.ones(4))) == 64


def test_api_snapshot_matches_documented_signatures(tmp_path: Path) -> None:
    script = """
import inspect
import json
import apdo
from apdo import distributed

payload = {
    "protocol": distributed.DISTRIBUTED_PROTOCOL_VERSION,
    "optimize": list(inspect.signature(apdo.optimize).parameters),
    "optimize_distributed": list(
        inspect.signature(distributed.optimize_distributed).parameters
    ),
    "evaluate_stability": list(inspect.signature(apdo.evaluate_stability).parameters),
    "exports": {
        "OptimizationResult": apdo.OptimizationResult.__name__,
        "LoaderConfig": apdo.LoaderConfig.__name__,
        "BenchmarkSettings": apdo.BenchmarkSettings.__name__,
        "DistributedContext": distributed.DistributedContext.__name__,
    },
}
print(json.dumps(payload, sort_keys=True))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["protocol"] == "1.4"
    assert payload["optimize_distributed"][0] == "dataloader"
    assert "context" not in payload["optimize_distributed"]
    assert "batch_size" not in payload["optimize_distributed"]
    assert payload["optimize"][0] == "dataset"
    assert "dataloader" in payload["optimize"]
    assert payload["evaluate_stability"][0] == "experiment"
    assert payload["exports"] == {
        "OptimizationResult": "OptimizationResult",
        "LoaderConfig": "LoaderConfig",
        "BenchmarkSettings": "BenchmarkSettings",
        "DistributedContext": "DistributedContext",
    }
