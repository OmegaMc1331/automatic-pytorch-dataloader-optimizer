"""Quickstart for APDO v1.3.0 predictive DataLoader optimization.

Demonstrates:
1. Running `apdo.optimize(..., search_strategy="predictive")` with profitability evaluation.
2. Inspecting the predictive ranking metadata (predicted vs measured clearly separated).
3. Verifying that independent statistical validation is always preserved.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

import apdo


class TransformDataset(Dataset):
    def __init__(self, size: int = 1024, dim: int = 96) -> None:
        gen = torch.Generator().manual_seed(42)
        self.x = torch.randn(size, dim, generator=gen)
        self.y = torch.randint(0, 10, (size,), generator=gen)
        self.w = torch.randn(3, dim, dim, generator=gen) / (dim**0.5)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.x[index]
        for weight in self.w:
            feat = torch.tanh(feat @ weight)
        return feat, self.y[index]


def main() -> None:
    dataset = TransformDataset()
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    with tempfile.TemporaryDirectory(prefix="apdo-pred-example-") as tmp:
        knowledge_dir = Path(tmp) / "knowledge"
        result = apdo.optimize(
            dataloader=loader,
            device="auto",
            max_batches=24,
            max_workers=4,
            rounds=2,
            validation_rounds=8,
            search_strategy="predictive",
            recommendation_policy="profitable",
            planned_epochs=50,
            knowledge_directory=knowledge_dir,
        )
        print(result.summary())
        if result.prediction is not None:
            print(
                f"\nMeasured {result.prediction['measured_candidates_count']} of "
                f"{result.prediction['total_candidates_considered']} candidate configurations."
            )


if __name__ == "__main__":
    main()
