from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from apdo import instrument_collate, instrument_transform, profile


def slow_transform(x: torch.Tensor) -> torch.Tensor:
    time.sleep(0.001)
    return x * 2.0 + 1.0


class TransformDataset(Dataset):
    def __init__(self, size: int = 128) -> None:
        self.data = torch.randn(size, 16)
        self.transform = instrument_transform(slow_transform, stage="transform")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.data[index]), index % 4


def main() -> None:
    dataset = TransformDataset(size=128)
    loader = DataLoader(
        dataset,
        batch_size=16,
        num_workers=0,
        collate_fn=instrument_collate(default_collate),
    )

    result = profile(
        dataloader=loader,
        device="cpu",
        max_batches=8,
        instrument_stages=True,
    )
    print(result.summary())


if __name__ == "__main__":
    main()
