from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import RuntimeOptimizer


def main() -> None:
    ds = TensorDataset(torch.randn(256, 16), torch.randint(0, 4, (256,)))
    loader = DataLoader(ds, batch_size=32, num_workers=0)

    with RuntimeOptimizer(
        dataloader=loader,
        mode="recommend",
        device="cpu",
        planned_epochs=4,
    ) as controller:
        for epoch in range(4):
            with controller.epoch(epoch) as ep_loader:
                for x, _ in ep_loader:
                    with controller.step():
                        _ = x.mean()
        report = controller.report()

    print(report.summary())
    with tempfile.TemporaryDirectory() as tmp:
        json_path = report.to_json(Path(tmp) / "runtime_report.json")
        html_path = report.to_html(Path(tmp) / "runtime_report.html")
        print(
            f"Exported JSON ({json_path.stat().st_size} B) and HTML ({html_path.stat().st_size} B)"
        )


if __name__ == "__main__":
    main()
