from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import apdo


class _SyntheticSignalSource:
    def __init__(self, size: int = 128, dim: int = 32) -> None:
        gen = torch.Generator().manual_seed(42)
        self.signals = torch.randn(size, dim, generator=gen)
        self.labels = torch.arange(size, dtype=torch.long) % 4

    def fetch(self, index: int) -> tuple[torch.Tensor, int]:
        return self.signals[index], int(self.labels[index].item())


def deterministic_filter(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    out = x.clone()
    for _ in range(120):
        out = torch.sin(out) * 0.99 + 0.01
    return out, y


def stochastic_noise(item: tuple[torch.Tensor, int]) -> tuple[torch.Tensor, int]:
    x, y = item
    return x + torch.randn_like(x) * 0.05, y


def main() -> None:
    source = _SyntheticSignalSource(size=128, dim=32)
    pipeline_spec = apdo.DatasetPipelineSpec(
        name="signal_filter_and_augment",
        dataset_version="1.0",
        source_fn=source.fetch,
        stages=(
            apdo.PipelineStage(
                name="deterministic_filter",
                kind="deterministic_preprocess",
                fn=deterministic_filter,
                determinism="deterministic",
                cacheable=True,
                version="1",
            ),
            apdo.PipelineStage(
                name="stochastic_noise",
                kind="stochastic_augment",
                fn=stochastic_noise,
                determinism="stochastic",
                cacheable=False,
                version="1",
            ),
        ),
    )

    dataset = apdo.StagedDataset(pipeline_spec, length=128)
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    analysis = apdo.analyze_pipeline(loader, device="cpu", max_batches=4, planned_epochs=15)
    print(analysis.summary())

    plan = apdo.optimize_pipeline(
        loader,
        pipeline=pipeline_spec,
        device="cpu",
        allow_cache=True,
        max_cache_bytes=32 * 1024 * 1024,
        planned_epochs=15,
        max_batches=4,
        validation_rounds=3,
    )
    print("\n" + plan.summary())

    optimized_loader = plan.create_dataloader()
    ep0_first = None
    ep1_first = None
    for epoch in range(3):
        for batch_idx, (x, _y) in enumerate(optimized_loader):
            if batch_idx == 0:
                if epoch == 0:
                    ep0_first = x.clone()
                elif epoch == 1:
                    ep1_first = x.clone()

    assert ep0_first is not None and ep1_first is not None
    print("Stochastic stage varied across epochs:", not torch.equal(ep0_first, ep1_first))
    if hasattr(optimized_loader.dataset, "cache_stats"):
        stats = optimized_loader.dataset.cache_stats()
        if stats is not None:
            print(
                f"Cache hits={stats.hits} misses={stats.misses} "
                f"hit_rate={stats.hit_rate * 100:.1f}% "
                f"logical_bytes={stats.memory.logical_payload_bytes}"
            )

    with tempfile.TemporaryDirectory() as tmp:
        json_path = plan.to_json(Path(tmp) / "pipeline_plan.json")
        html_path = plan.to_html(Path(tmp) / "pipeline_plan.html")
        print(f"Exported reports: {json_path.name}, {html_path.name}")

    plan.invalidate_cache()


if __name__ == "__main__":
    main()
