# APDO v1.0.0 Frequently Asked Questions

## What does APDO actually change?

APDO changes at most four `torch.utils.data.DataLoader` performance arguments: `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers`. It never mutates your original `DataLoader` and preserves `dataset`, `batch_size`, `sampler`, `batch_sampler`, `collate_fn`, `drop_last`, `timeout`, `worker_init_fn`, `generator`, `multiprocessing_context`, `in_order`, and `pin_memory_device`.

## Does APDO guarantee faster training or lower cloud bills?

No. APDO is a measurement and decision-support tool, not a guaranteed accelerator. On compute-bound workloads (such as `bert-base-cased` on MRPC) or already well-tuned loaders, APDO often retains the initial configuration (`not_needed` or `inconclusive`), meaning net time savings are negative by the optimization cost. Even when a real speedup is confirmed (such as `4.56x` on `Time-Series-Library` `ETTm1`), net savings depend on training for enough epochs or sessions to amortize the one-time optimization cost.

## Why did `pip install apdo==1.0.0` give me CPU-only PyTorch on Windows?

PyPI's default `torch` wheel for Windows is CPU-only. If you want CUDA benchmarking on Windows, install your CUDA-enabled PyTorch build from the PyTorch wheel index first, then run `python -m pip install apdo==1.0.0`.

## When should I use `selection_metric="amortized"` vs `"sustained"`?

- `sustained` (default) excludes first-batch worker startup and worker teardown. It measures steady-state batch throughput but can confirm multi-worker configurations that slow down short epochs or `spawn`-based runs (observed on PyTorch Lightning MNIST, where `sustained` confirmed `num_workers=2` and slowed `Trainer.fit()` by `51.5%`).
- `amortized` divides total samples by the complete trial wall time (including startup and cleanup). Prefer `amortized` on Windows/macOS (`spawn`) and startup-sensitive workloads, and avoid capping `max_batches` far below a full epoch when optimizing GPU-overlapped training.

## When should I use `mode="training"` instead of `mode="loader"`?

Use `mode="training"` (with a `training_step_factory`) when your model performs non-trivial GPU compute that overlaps with CPU data transforms. Loader-only mode does not observe model forward/backward work and—especially with a small `max_batches` cap—can misrank worker counts on GPU-overlapped pipelines (observed on `kuangliu/pytorch-cifar` `ResNet18`).

## Why did APDO retain my original configuration even though a search candidate looked faster?

APDO separates search from validation. The search winner must pass fresh paired validation rounds (at least `8` valid pairs, a 95% paired bootstrap interval meeting the selected policy, and an exact one-sided paired sign test with `p < 0.05`). Retaining the baseline prevents adopting noisy or startup-harmful configurations.

## Does APDO work with `IterableDataset`, FSDP, DeepSpeed, or multi-GPU NCCL?

Not in v1.0.0:
- `IterableDataset` and `DataLoader` subclasses are rejected explicitly.
- Single-node Gloo CPU DDP is supported and qualified via `apdo.distributed.optimize_distributed`.
- Multi-GPU NCCL is **not tested (`NOT_TESTED`)** in v1.0.0; multi-node, subgroups, FSDP, and DeepSpeed are out of scope.

## Does APDO collect any telemetry?

No. APDO has zero built-in telemetry, never phones home, and never uploads datasets, configurations, or reports.

## How do I handle Windows `spawn` errors with custom `collate_fn` or scripts?

1. Wrap script entry points in `if __name__ == "__main__":`.
2. Move local nested `collate_fn` closures or lambdas to top-level functions or callable classes so worker processes can pickle them.
3. Cap `max_workers` (e.g., `2` or `4`) and set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
