from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, SequentialSampler

from apdo import LoaderConfig, RuntimeConstraints, RuntimeOptimizer


class _DemoWorkDataset(Dataset):
    def __init__(self, size: int = 128, cpu_iters: int = 120) -> None:
        self.size = size
        self.cpu_iters = cpu_iters

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        g = torch.Generator().manual_seed(42 + index)
        x = torch.randn(32, generator=g)
        for _ in range(self.cpu_iters):
            x = torch.sin(x * 1.01 + 0.1) + torch.cos(x * 0.97)
        return x, index % 4


def make_loader(cfg: LoaderConfig) -> DataLoader:
    ds = _DemoWorkDataset(size=128, cpu_iters=120)
    return DataLoader(
        ds,
        batch_size=16,
        sampler=SequentialSampler(ds),
        **cfg.to_dataloader_kwargs(),
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 4)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)

    constraints = RuntimeConstraints(
        max_workers=2,
        max_adaptations=3,
        min_stable_epochs=2,
        planned_epochs=5,
        knowledge_policy="off",
    )
    with RuntimeOptimizer(
        loader_factory=make_loader,
        initial_config=LoaderConfig(num_workers=0),
        mode="adaptive",
        device=device,
        constraints=constraints,
    ) as controller:
        for epoch in range(5):
            with controller.epoch(epoch) as loader:
                for x, y in loader:
                    with controller.step():
                        x = x.to(device, non_blocking=(device.type == "cuda"))
                        y = y.to(device, non_blocking=(device.type == "cuda"))
                        optimizer.zero_grad(set_to_none=True)
                        loss = nn.functional.cross_entropy(model(x), y)
                        loss.backward()
                        optimizer.step()
        print(controller.summary())


if __name__ == "__main__":
    main()
