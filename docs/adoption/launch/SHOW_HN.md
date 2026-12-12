# Hacker News — Show HN Draft

> **Community guidelines check (verified):** Title must begin with `Show HN:`, link directly to runnable open-source software (GitHub repo), speak peer-to-peer with zero hype, and do not solicit upvotes. Not posted automatically.

---

**Title:** Show HN: APDO – Benchmark and statistically validate PyTorch DataLoader settings

**URL:** https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer

**Text (first comment / post body):**

Hi HN,

I built **APDO** (`pip install apdo==1.0.0`), an MIT-licensed Python tool that benchmarks PyTorch `DataLoader` settings (`num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers`) on the machine where training actually runs.

### Why I built it

DataLoader tuning advice is full of folklore ("set `num_workers = 4 * GPUs`"). In practice, optimal settings depend heavily on `fork` vs `spawn`, CPU transform cost, disk I/O, and whether the model is GPU-bound. Worse, short naive benchmarks often pick noisy winners or ignore worker startup/shutdown overhead.

### How it works

- Takes an existing `DataLoader`, map-style `Dataset`, or factory without mutating the original loader or changing batch size, sampler, or `collate_fn`.
- Runs seeded, balanced rounds with RNG isolation and records lifecycle timings separately: construction, first-batch worker startup, steady-state (`sustained`), full trial wall (`amortized`), worker shutdown, and cleanup.
- Separates search from proof: the search winner faces fresh paired validation rounds (minimum 8 valid pairs, 95% paired bootstrap CI, exact one-sided paired sign test at `alpha = 0.05`). If validation is `inconclusive` or regresses, APDO keeps your original configuration.
- Exports schema-v5 JSON and offline self-contained HTML reports, plus horizon-based gross vs net profitability estimates that explicitly charge APDO's own optimization runtime.

```bash
python -m pip install apdo==1.0.0
```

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
    optimized_loader = result.build_dataloader()
```

### Honest results and limitations from external testing

Before launching, we tested `apdo==1.0.0` from PyPI on four independent open-source repos (`pytorch-cifar`, `huggingface/accelerate`, `Time-Series-Library`, and `pytorch-lightning`) on a Windows 11 + RTX 4060 machine:

- **What worked:** On `Time-Series-Library` (`ETTm1`, `DLinear`), APDO confirmed dropping `num_workers=2` to `0`, cutting 3-epoch training from `76.3 s` to `16.7 s` (`4.56x` faster, `-60%` RAM, break-even at `36.2` epochs). On GPU-bound BERT fine-tuning (`accelerate`) and Lightning MNIST, `amortized` validation safely retained `num_workers=0`, avoiding `51%–99%` slowdowns from manual multi-worker heuristics.
- **What did not work well yet:**
  1. Unbudgeted Windows `spawn` searches took `12–14` minutes (`718–824 s`), making APDO net-negative on short runs and motivating major search-overhead reductions for `v1.1.0`.
  2. Loader-only `amortized` benchmarking with capped `max_batches=64` on `pytorch-cifar` (`ResNet18`) confirmed `num_workers=0`, which regressed real 391-batch GPU training (`182.1 s -> 190.0 s` median) because it missed full-epoch GPU/CPU overlap.
  3. Map-style datasets only (`IterableDataset` is rejected), and multi-GPU NCCL is `NOT_TESTED` (distributed qualification covers single-node Gloo CPU only).

PyPI: https://pypi.org/project/apdo/
Real-world evaluation report: https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/blob/main/docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md

Happy to answer questions on the statistical validation design, lifecycle accounting, or trade-offs we hit on Windows `spawn` vs Linux `fork`.
