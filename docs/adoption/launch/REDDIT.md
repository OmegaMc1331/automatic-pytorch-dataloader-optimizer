# Reddit Announcement Draft (`r/MachineLearning` / `r/pytorch`)

> **Community rules check (verified before recommendation):**
> - **`r/MachineLearning`:** Use the `[P]` (Project) tag only for substantive open-source engineering work with real code, methodology, and empirical benchmarks — never commercial pitches or shallow wrappers. Do not cross-post repetitively across subreddits.
> - **`r/pytorch`:** Open-source MIT utilities solving real PyTorch workflows with full author disclosure and transparent benchmarks are well-suited; avoid promotional tone.
> - **Owner action required:** Verify current sidebar rules immediately before posting; choose at most one primary subreddit first and do not spam. Not posted automatically.

---

**Title:** [P] APDO v1.0.0: Measurement-driven PyTorch DataLoader benchmarking with paired statistical validation and honest external-project benchmarks

Hi everyone,

I am sharing **APDO (Automatic PyTorch DataLoader Optimizer) v1.0.0**, an MIT-licensed open-source tool I built to benchmark and statistically validate PyTorch `DataLoader` settings (`num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers`) on the target host.

- **GitHub:** https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer
- **PyPI:** https://pypi.org/project/apdo/
- **Install:** `python -m pip install apdo==1.0.0`

### Problem

DataLoader configuration advice rarely generalizes across OS process models (`fork` vs `spawn`), storage speed, CPU transform cost, and GPU utilization. Even simple tuning scripts often pick noisy configurations or confuse steady-state batch speed with full-epoch wall time (ignoring worker spawn and teardown).

### Technical approach

- **Preserves your pipeline:** Accepts an existing `DataLoader`, map-style `Dataset`, or factory without altering batch size, sampler, `collate_fn`, `drop_last`, model, or optimizer.
- **Separates search from validation:** Candidates are measured in seeded, balanced rounds. The search winner is then tested against your baseline in fresh paired validation rounds (`>= 8` valid pairs, 95% paired bootstrap CI, exact one-sided paired sign test at `alpha = 0.05`). If validation is `inconclusive` or regresses, APDO retains your original configuration.
- **Lifecycle-aware accounting:** Tracks construction, first-batch startup, steady-state (`sustained`), full-trial (`amortized`), worker shutdown, cleanup, and horizon-based profitability (explicitly subtracting APDO's own optimization time).
- **Modes & optional adapters:** Supports `mode="loader"`, explicit `mode="training"` (with a user-supplied `training_step_factory`), optional single-device Lightning/Transformers adapters, and single-node Gloo CPU DDP.

### Empirical findings on 4 independent external repos

Rather than relying on synthetic benchmarks, I evaluated `apdo==1.0.0` (from PyPI) on four independent repositories on a Windows 11 + RTX 4060 machine (`3` alternating paired runs per project):

1. **`thuml/Time-Series-Library` (`ETTm1`, `DLinear`, 3 epochs):** APDO confirmed reducing `num_workers=2 -> 0`, cutting training from `76.30 s` to `16.73 s` (`4.56x` faster, `-60%` peak CPU RAM; `717.8 s` optimization cost -> breaks even at `36.2` epochs).
2. **`huggingface/accelerate` (`nlp_example.py`, GLUE MRPC + `bert-base-cased`, 2 epochs):** GPU compute-bound (`95–97%` median GPU util). APDO validation was `inconclusive` and retained `num_workers=0`, avoiding a `2x` slowdown (`98.1 s -> 195.5 s`) from a manual `num_workers=2, pin_memory=True` heuristic.
3. **`Lightning-AI/pytorch-lightning` (`backbone_image_classifier`, MNIST, 2 epochs):** `amortized` mode safely retained `num_workers=0` (`35.6 s`), whereas `sustained` mode confirmed `num_workers=2` (`+133%` sustained loader gain) which **slowed `Trainer.fit()` by 51.5%** (`53.9 s`) and used `4.7x` more RAM (`3.9 GB`).
4. **`kuangliu/pytorch-cifar` (`ResNet18`, CIFAR-10, 3 epochs):** Important failure case — loader-only `amortized` with capped `max_batches=64` (16% of an epoch) confirmed `num_workers=0`, which **regressed** real 391-batch GPU training (`182.1 s -> 190.0 s` median, GPU util dropped `95% -> 57–72%`) because it missed GPU/CPU overlap.

### Limitations

- Does not guarantee training speedups or net cost savings (especially on short runs where a `10–14` minute Windows `spawn` search outweighs savings).
- Map-style datasets only (`IterableDataset` is rejected).
- Multi-GPU NCCL is `NOT_TESTED` in v1.0.0.

Full report & reproducible scripts: [`docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md`](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/blob/main/docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md). Feedback on Linux `fork` workloads, real bottlenecks, and `v1.1.0` overhead reduction ideas is very welcome.
