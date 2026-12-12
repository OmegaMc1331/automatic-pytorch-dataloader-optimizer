from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from apdo import optimize


class SyntheticImageDataset(Dataset):
    def __init__(self, size: int = 512, image_size: int = 64, num_classes: int = 10) -> None:
        generator = torch.Generator().manual_seed(17)
        self.raw_images = torch.randint(
            0, 256, (size, 3, image_size, image_size), dtype=torch.uint8, generator=generator
        )
        self.labels = torch.randint(0, num_classes, (size,), generator=generator)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.raw_images[index].to(torch.float32) / 255.0
        if index % 2 == 0:
            image = torch.flip(image, dims=[2])
        image = (image - self.mean) / self.std
        return image, self.labels[index]


class SmallConvNet(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_training_step_factory(device: torch.device):
    def create_step():
        model = SmallConvNet().to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        loss_fn = nn.CrossEntropyLoss()

        def step(batch: tuple[torch.Tensor, torch.Tensor]) -> None:
            images, targets = batch
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()

        return step

    return create_step


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SyntheticImageDataset(size=512, image_size=64)
    baseline_loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    result = optimize(
        dataloader=baseline_loader,
        device=device,
        mode="training",
        epochs=2,
        training_step_factory=make_training_step_factory(device),
        rounds=2,
        training_rounds=2,
        validation_rounds=10,
        max_workers=2,
        max_batches=16,
        selection_metric="amortized",
        planned_epochs=20,
        seed=42,
    )

    print(result.summary())
    print(f"Device:             {device}")
    print(f"Recommended config: {result.best_config.describe()}")
    print(f"Validation status:  {result.validation.status}")
    print(f"Optimization cost:  {result.duration_s:.2f} s")
    print(result.profitability.summary())

    optimized_loader = result.build_dataloader()
    step = make_training_step_factory(device)()
    for images, targets in optimized_loader:
        step((images.to(device, non_blocking=True), targets.to(device, non_blocking=True)))
    print("Completed 1 verification epoch with the recommended DataLoader.")


if __name__ == "__main__":
    main()
