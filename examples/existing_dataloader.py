from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import optimize


def main() -> None:
    generator = torch.Generator().manual_seed(7)
    features = torch.randn(1024, 64, generator=generator)
    labels = torch.randint(0, 10, (1024,), generator=generator)
    dataset = TensorDataset(features, labels)

    original_loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    result = optimize(
        dataloader=original_loader,
        device="auto",
        rounds=2,
        validation_rounds=10,
        max_workers=2,
        max_batches=16,
        search_strategy="adaptive",
        selection_metric="amortized",
        seed=42,
    )

    print(result.summary())
    print(f"Initial config:     {result.settings.initial_config.describe()}")
    print(f"Recommended config: {result.best_config.describe()}")
    print(f"Validation status:  {result.validation.status}")
    print(f"Optimization cost:  {result.duration_s:.2f} s")

    if result.validation.status != "confirmed":
        print(
            "No statistically confirmed gain; retaining original loader configuration. "
            f"Search candidate was: {result.search_candidate_config.describe()}"
        )

    optimized_loader = result.build_dataloader()
    batch_features, batch_labels = next(iter(optimized_loader))
    print(
        f"Rebuilt loader preserves batch_size={optimized_loader.batch_size}, "
        f"drop_last={optimized_loader.drop_last}, batch shapes="
        f"{tuple(batch_features.shape)}, {tuple(batch_labels.shape)}"
    )


if __name__ == "__main__":
    main()
