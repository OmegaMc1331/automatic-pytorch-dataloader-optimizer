from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from apdo.errors import IntegrationUnavailableError
from apdo.integrations import optimize_datamodule


def main() -> None:
    try:
        import lightning as L
    except ImportError as exc:
        raise SystemExit(
            'Install the Lightning extra first: pip install "apdo[lightning]==1.0.0"'
        ) from exc

    class ToyDataModule(L.LightningDataModule):
        def __init__(self, batch_size: int = 32) -> None:
            super().__init__()
            self.batch_size = batch_size
            self.train_ds: TensorDataset | None = None
            self._override_loader: DataLoader | None = None

        def setup(self, stage: str | None = None) -> None:
            del stage
            gen = torch.Generator().manual_seed(42)
            self.train_ds = TensorDataset(
                torch.randn(512, 16, generator=gen),
                torch.randint(0, 2, (512,), generator=gen),
            )

        def train_dataloader(self) -> DataLoader:
            if self._override_loader is not None:
                return self._override_loader
            assert self.train_ds is not None
            return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True)

    class ToyModule(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 2)
            self.loss_fn = nn.CrossEntropyLoss()

        def training_step(self, batch, batch_idx: int):
            del batch_idx
            x, y = batch
            return self.loss_fn(self.linear(x), y)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01)

    dm = ToyDataModule(batch_size=32)
    dm.setup("fit")

    try:
        result = optimize_datamodule(
            dm,
            datamodule_prepared=True,
            device="cpu",
            rounds=2,
            validation_rounds=10,
            max_workers=2,
            max_batches=16,
            planned_epochs=20,
            seed=42,
        )
    except IntegrationUnavailableError as exc:
        raise SystemExit(str(exc)) from exc

    print(result.summary())
    print(f"Recommended config: {result.best_config.describe()}")
    print(f"Validation status:  {result.validation.status}")
    print(f"Optimization cost:  {result.duration_s:.2f} s")

    dm._override_loader = result.build_dataloader()
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    trainer.fit(ToyModule(), datamodule=dm)
    print("Completed 1 Lightning Trainer epoch with the recommended DataLoader.")


if __name__ == "__main__":
    main()
