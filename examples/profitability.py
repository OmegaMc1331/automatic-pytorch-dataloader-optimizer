from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from apdo import optimize


class TransformHeavyDataset(Dataset):
    def __init__(self, size: int = 512, work_steps: int = 40) -> None:
        generator = torch.Generator().manual_seed(11)
        self.matrix = torch.randn(48, 48, generator=generator)
        self.features = torch.randn(size, 32, generator=generator)
        self.labels = torch.randint(0, 4, (size,), generator=generator)
        self.work_steps = work_steps

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        acc = self.matrix
        for _ in range(self.work_steps):
            acc = torch.matmul(acc, acc.T) * 1e-4 + self.matrix
        return self.features[index] + acc[0, :32] * 1e-6, self.labels[index]


def main() -> None:
    dataset = TransformHeavyDataset(size=512, work_steps=40)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    for metric in ("sustained", "amortized"):
        result = optimize(
            dataloader=loader,
            device="cpu",
            epochs=2,
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=16,
            search_strategy="adaptive",
            selection_metric=metric,
            planned_epochs=10,
            planned_sessions=1,
            seed=42,
        )
        print(f"=== selection_metric={metric} ===")
        print(f"Recommended: {result.best_config.describe()}")
        print(f"Validation:  {result.validation.status}")
        print(f"Opt cost:    {result.duration_s:.2f} s")
        print(f"10 epochs:   {result.profitability.summary()}")
        long_horizon = result.estimate_profitability(planned_epochs=200, planned_sessions=1)
        print(f"200 epochs:  {long_horizon.summary()}")


if __name__ == "__main__":
    main()
