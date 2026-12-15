from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import compare_profiles, profile


def main() -> None:
    dataset = TensorDataset(torch.randn(256, 32), torch.randint(0, 4, (256,)))

    non_persistent = DataLoader(
        dataset,
        batch_size=32,
        num_workers=2,
        persistent_workers=False,
    )
    persistent = DataLoader(
        dataset,
        batch_size=32,
        num_workers=2,
        persistent_workers=True,
    )

    before = profile(dataloader=non_persistent, device="cpu", epochs=2, max_batches=None)
    after = profile(dataloader=persistent, device="cpu", epochs=2, max_batches=None)

    print("=== Non-persistent workers ===")
    print(before.summary())
    print("\n=== Persistent workers ===")
    print(after.summary())
    print("\n=== Comparison (descriptive) ===")
    print(compare_profiles(before, after).summary())


if __name__ == "__main__":
    main()
