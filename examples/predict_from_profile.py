"""Predict candidate DataLoader rankings directly from an APDO ProfileResult.

Demonstrates:
1. Profiling an existing DataLoader without launching a full configuration search.
2. Predicting candidate rankings and inspecting uncertainty & fallback signals.
3. Distinguishing predicted relative throughput from independently validated gains.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

import apdo


def main() -> None:
    dataset = TensorDataset(torch.randn(1024, 64), torch.randint(0, 10, (1024,)))
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    prof = apdo.profile(loader, device="auto", max_batches=32)
    print(prof.summary())

    with tempfile.TemporaryDirectory(prefix="apdo-pred-profile-") as tmp:
        prediction = apdo.predict_configurations(
            prof,
            knowledge_directory=Path(tmp) / "knowledge",
            selection_metric="amortized",
            max_workers=4,
            planned_epochs=20,
        )
        print("\n" + prediction.summary())


if __name__ == "__main__":
    main()
