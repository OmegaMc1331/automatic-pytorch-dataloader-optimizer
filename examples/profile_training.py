from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from apdo import profile


def make_training_step():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    def step(batch):
        inputs, targets = batch
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()

    return step


def main() -> None:
    dataset = TensorDataset(
        torch.randn(512, 64),
        torch.randint(0, 10, (512,)),
    )
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    result = profile(
        dataloader=loader,
        device="cuda" if torch.cuda.is_available() else "cpu",
        mode="training",
        training_step_factory=make_training_step,
        epochs=1,
        max_batches=16,
        timing_profile="detailed",
    )
    print(result.summary())


if __name__ == "__main__":
    main()
