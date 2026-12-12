# PyTorch Forums Post — APDO v1.0.0

> **Recommended channel:** `discuss.pytorch.org` -> **data** category (strictly relevant to `torch.utils.data.DataLoader` performance diagnostics and benchmarking; verify current forum guidelines before posting; not posted automatically).

---

**Title:** APDO v1.0.0: Open-source PyTorch DataLoader benchmarking and statistically validated configuration tuning

Hello PyTorch community,

Picking `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers` for a `torch.utils.data.DataLoader` is notoriously fragile across OS multiprocessing modes (`fork` vs `spawn`), storage layouts, CPU transforms, and GPU utilization profiles. Heuristics like `num_workers = 4 * num_gpus` can help on one Linux box and cause a `2x–4x` slowdown or pagefile exhaustion on another.

I released **APDO (Automatic PyTorch DataLoader Optimizer) v1.0.0** (MIT license) as a small, measurement-driven benchmarking and configuration-selection tool for standard map-style `DataLoader` pipelines.

- **GitHub:** https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer
- **PyPI:** https://pypi.org/project/apdo/

### Installation

```bash
python -m pip install apdo==1.0.0
```

### How it works

Given an existing `DataLoader`, map-style `Dataset`, or config-aware factory:

1. Measures candidate combinations of `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers` in seeded, balanced rounds while preserving `batch_size`, `sampler`, `collate_fn`, `drop_last`, and RNG isolation.
2. Separates steady-state execution throughput (`selection_metric="sustained"`) from complete trial wall time including worker startup and teardown (`selection_metric="amortized"`).
3. Supports both loader-only measurement (`mode="loader"`) and explicit end-to-end training measurement (`mode="training"` with a user-supplied `training_step_factory`).
4. Runs fresh independent paired validation rounds (`>= 8` valid pairs, 95% paired bootstrap CI, exact one-sided paired sign test at `alpha = 0.05`) and keeps your original configuration unless a gain is confirmed.
5. Outputs schema-v5 JSON and self-contained HTML reports with lifecycle timings and horizon-based profitability estimates.

```python
from apdo import optimize

if __name__ == "__main__":
    result = optimize(
        dataloader=train_loader,
        device="auto",
        search_strategy="adaptive",
        selection_metric="amortized",
        max_workers=4,
        planned_epochs=50,
    )
    print(result.summary())
    optimized_loader = result.build_dataloader()
```

### What we observed on external PyTorch repositories

We evaluated `apdo==1.0.0` (installed from PyPI) on four external repositories (`kuangliu/pytorch-cifar`, `huggingface/accelerate`, `thuml/Time-Series-Library`, and `Lightning-AI/pytorch-lightning`) on Windows 11 + RTX 4060:

- **`Time-Series-Library` (`ETTm1`, `DLinear`, 3 epochs):** APDO confirmed switching from `num_workers=2` to `num_workers=0`, reducing real training time from `76.30 s` to `16.73 s` (`4.56x` faster, `-60%` peak CPU RAM; `717.8 s` optimization cost, break-even `36.2` epochs).
- **`accelerate` (GLUE MRPC, `bert-base-cased`) & `pytorch-lightning` (MNIST):** `amortized` validation was `inconclusive` and safely retained `num_workers=0`, avoiding `51%–99%` regressions seen with manual multi-worker settings or `sustained`-only selection.
- **`pytorch-cifar` (`ResNet18`, CIFAR-10):** A capped loader-only `amortized` run (`max_batches=64` out of `391` batches) confirmed `num_workers=0`, which **regressed** full-epoch GPU training (`182.1 s -> 190.0 s` median, GPU util `95% -> 57–72%`) because it did not see full-epoch GPU/CPU overlap.

### Current limitations

- Map-style datasets only (`IterableDataset` and `DataLoader` subclasses are explicitly rejected).
- Optimization overhead on Windows `spawn` is still substantial (`10–15` minutes unbudgeted) and does not pay off on short training runs.
- Loader-only mode with capped `max_batches` can misrank GPU-overlapped pipelines; full-epoch or `mode="training"` benchmarking is needed in those cases.
- Optional Lightning and Transformers adapters support single-process, single-device training only. Distributed support is qualified for single-node Gloo CPU; multi-GPU NCCL is not tested.

I would appreciate feedback from PyTorch users running on Linux (`fork`), macOS, or disk-bound vision/audio datasets — especially on where search overhead or `sustained` vs `amortized` selection behaves poorly for your workloads.
