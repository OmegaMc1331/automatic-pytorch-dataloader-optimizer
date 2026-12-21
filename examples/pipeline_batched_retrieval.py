from __future__ import annotations

import torch
from torch.utils.data import DataLoader

import apdo


class _TabularBatchSource:
    def __init__(self, size: int = 2048, dim: int = 32) -> None:
        gen = torch.Generator().manual_seed(7)
        self.x = torch.randn(size, dim, generator=gen)
        self.y = torch.arange(size, dtype=torch.long) % 6

    def single(self, index: int) -> tuple[torch.Tensor, int]:
        return self.x[index], int(self.y[index].item())

    def batched_collated(self, indices: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.tensor(indices, dtype=torch.long)
        return self.x[idx], self.y[idx]


def single_normalize(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return torch.sin(x) * 1.1 + 0.2, y


def batched_normalize(
    batch: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = batch
    return torch.sin(x) * 1.1 + 0.2, y


def main() -> None:
    source = _TabularBatchSource(size=2048, dim=32)
    spec = apdo.DatasetPipelineSpec(
        name="tabular_vectorized_retrieval",
        dataset_version="1.0",
        source_fn=source.single,
        batched_source_fn=source.batched_collated,
        batched_returns_collated=True,
        stages=(
            apdo.PipelineStage(
                name="normalize",
                kind="deterministic_preprocess",
                fn=single_normalize,
                batched_fn=batched_normalize,
                determinism="deterministic",
                cacheable=False,
            ),
        ),
    )

    base_loader = DataLoader(apdo.StagedDataset(spec, length=2048), batch_size=128, num_workers=0)
    plan = apdo.optimize_pipeline(
        base_loader,
        pipeline=spec,
        device="cpu",
        allow_cache=False,
        allow_batched_retrieval=True,
        planned_epochs=15,
        max_batches=16,
        validation_rounds=4,
    )
    print(plan.summary())

    opt_loader = plan.create_dataloader()
    ref_batches = list(base_loader)
    opt_batches = list(opt_loader)
    assert len(ref_batches) == len(opt_batches)
    for (rx, ry), (ox, oy) in zip(ref_batches, opt_batches, strict=True):
        assert torch.allclose(rx, ox)
        assert torch.equal(ry, oy)
    print(f"Verified exact equivalence across {len(opt_batches)} batches.")


if __name__ == "__main__":
    main()
