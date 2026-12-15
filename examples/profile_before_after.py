from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import compare_profiles, optimize, profile


def main() -> None:
    dataset = TensorDataset(torch.randn(512, 32), torch.randint(0, 4, (512,)))
    train_loader = DataLoader(dataset, batch_size=32, num_workers=2)

    before = profile(dataloader=train_loader, device="cpu", max_batches=None)
    print("=== Before Optimization ===")
    print(before.summary())

    opt_result = optimize(
        dataloader=train_loader,
        device="cpu",
        search_strategy="efficient",
        max_batches=None,
        max_workers=2,
        validation_rounds=10,
    )
    print("\n=== APDO Optimization ===")
    print(opt_result.summary())

    after_loader = opt_result.build_dataloader()
    after = profile(dataloader=after_loader, device="cpu", max_batches=None)
    print("\n=== After Optimization ===")
    print(after.summary())

    comparison = compare_profiles(before, after)
    print("\n=== Descriptive Comparison ===")
    print(comparison.summary())

    out_dir = Path("reports/profile_before_after")
    after.to_html(out_dir / "comparison.html", comparison=comparison)
    print(f"\nComparison HTML written to {out_dir / 'comparison.html'}")


if __name__ == "__main__":
    main()
