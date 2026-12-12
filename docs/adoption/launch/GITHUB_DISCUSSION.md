# GitHub Discussions Announcement — APDO v1.0.0

> **Recommended channel:** Repository Discussions -> *Announcements* category (owner-published; not posted automatically).

---

**Title:** APDO v1.0.0 is now on PyPI — measurement-driven PyTorch DataLoader benchmarking and validation

Hi everyone,

**Automatic PyTorch DataLoader Optimizer (`apdo`) v1.0.0** is now published on PyPI and GitHub under the MIT license.

- **Repository:** https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer
- **PyPI:** https://pypi.org/project/apdo/

### What APDO does

APDO benchmarks candidate PyTorch `DataLoader` settings (`num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers`) directly on your target machine while preserving your dataset, batch size, sampler, `collate_fn`, and training semantics. Instead of relying on rules of thumb or trusting a single fast search trial, APDO runs fresh paired validation rounds (minimum 8 valid pairs, 95% paired bootstrap interval, and an exact one-sided paired sign test at `alpha = 0.05`) and retains your original configuration unless a gain is confirmed.

### Install

```bash
python -m pip install apdo==1.0.0
```

*(On Windows with CUDA, install your CUDA-enabled PyTorch build first, then install `apdo==1.0.0`.)*

### Minimal usage

```python
from torch.utils.data import DataLoader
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
    result.to_json("apdo_report.json")
    result.to_html("apdo_report.html")
```

### What we measured on four external open-source projects

Before announcing v1.0.0, we tested `apdo==1.0.0` from PyPI on four independent repositories (`kuangliu/pytorch-cifar`, `huggingface/accelerate`, `thuml/Time-Series-Library`, and `Lightning-AI/pytorch-lightning`) on a single-GPU Windows CUDA host (RTX 4060):

- On `Time-Series-Library` (`ETTm1`, `DLinear`, 3 epochs), APDO confirmed dropping `num_workers=2` to `num_workers=0`, cutting real training duration from `76.30 s` to `16.73 s` (`-78.1%`, `4.56x` faster, `-60%` peak CPU RAM), with a projected break-even of `36.2` epochs against the `717.8 s` optimization cost.
- On `accelerate` (`bert-base-cased` on GLUE MRPC) and `pytorch-lightning` (MNIST), APDO's `amortized` validation was `inconclusive` and safely retained `num_workers=0` — avoiding `51%–99%` regressions caused by naive multi-worker heuristics.
- On `pytorch-cifar` (`ResNet18`, CIFAR-10), loader-only `amortized` optimization with capped `max_batches=64` confirmed `num_workers=0`, which **regressed** full-epoch GPU training (`182.1 s -> 190.0 s` median) because it missed full-epoch GPU compute overlap.

Full methodology, JSON artifacts, and economic accounting are published in [`docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md`](../REAL_WORLD_PERFORMANCE_REPORT.md).

### Known limitations in v1.0.0

- Map-style datasets only (`IterableDataset` and `DataLoader` subclasses are rejected).
- Optimization cost is high on Windows `spawn` (`10–15` minutes unbudgeted); lowering search overhead is the primary goal for `v1.1.0`.
- Loader-only optimization with capped `max_batches` can misrank GPU-overlapped pipelines; use `mode="training"` or `max_batches=None` when measuring GPU training.
- Distributed optimization is qualified for single-node Gloo CPU only; multi-GPU NCCL is `NOT_TESTED`.

### Feedback welcome

If you try `apdo==1.0.0` on Linux (`fork`), macOS, or CUDA training pipelines, please share your JSON reports, friction points, or issues in this thread or on GitHub Issues. Real external workload evidence will directly drive `v1.0.x` fixes and `v1.1.0` search-efficiency work.
