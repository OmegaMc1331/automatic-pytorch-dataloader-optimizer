from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import profile


def main() -> None:
    dataset = TensorDataset(
        torch.randn(512, 32),
        torch.randint(0, 4, (512,)),
    )
    loader = DataLoader(dataset, batch_size=32, num_workers=0, shuffle=True)

    result = profile(
        dataloader=loader,
        device="auto",
        max_batches=16,
    )
    print(result.summary())

    out_dir = Path("reports/profile_quickstart")
    result.to_json(out_dir / "profile.json")
    result.to_html(out_dir / "profile.html")
    result.to_chrome_trace(out_dir / "trace.json")
    print(f"\nReports written to {out_dir}")


if __name__ == "__main__":
    main()
