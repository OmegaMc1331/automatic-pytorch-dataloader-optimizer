from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from apdo.distributed import optimize_distributed


class QualificationDataset(Dataset):
    def __init__(self, size: int = 128, feature_dim: int = 8) -> None:
        self.features = torch.randn(size, feature_dim)
        self.labels = torch.randint(0, 2, (size,)).to(torch.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]


def _run(rank: int, world_size: int, port: str, args) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = port
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        dataset = QualificationDataset(size=args.dataset_size, feature_dim=args.feature_dim)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.initial_workers,
        )
        result = optimize_distributed(
            loader,
            device="cpu",
            max_workers=args.max_workers,
            max_batches=args.max_batches,
            warmup_runs=args.warmup_runs,
            repetitions=args.repetitions,
            rounds=args.rounds,
            validation_rounds=args.validation_rounds,
            seed=args.seed,
            progress=(lambda message: print(f"rank {rank}: {message}", flush=True))
            if args.verbose
            else None,
        )
        if result.distributed["world_size"] != world_size:
            raise RuntimeError(
                f"rank {rank} reported world_size={result.distributed['world_size']}, "
                f"expected {world_size}"
            )
        if rank == 0:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            result.to_json(output)
            result.to_html(output.with_suffix(".html"))
            print(result.summary(), flush=True)
            print(f"wrote {output} and {output.with_suffix('.html')}", flush=True)
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Qualify APDO distributed Gloo CPU optimization")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--initial-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=8)
    parser.add_argument("--dataset-size", type=int, default=128)
    parser.add_argument("--feature-dim", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--validation-rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", default="29582")
    parser.add_argument(
        "--output",
        default="benchmarks/evidence-v0.7.0/distributed_qualification.json",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.world_size < 2:
        parser.error("--world-size must be at least 2")
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = args.port
    mp.spawn(_run, args=(args.world_size, args.port, args), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
