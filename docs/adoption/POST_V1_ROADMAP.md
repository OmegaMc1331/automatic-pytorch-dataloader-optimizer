# APDO Post-v1.0 Evidence-Driven Roadmap

This roadmap derives concrete engineering priorities for `v1.0.x`, `v1.1.0`, and `v1.2.0` strictly from observed evidence across the v1.0.0 qualification suite, the isolated first-time developer experience audit, and four independent external ML project evaluations.

> **Source distinction:** As of 2026-12-11 (pre-launch baseline), there are `0` external GitHub issues and `0` external community reports. **100% of the evidence below comes from internal qualification and controlled external-project adoption tests**, not yet from organic third-party user feedback. Priorities should be re-weighted once real external user reports arrive after public launch.

> **Release boundary:** This document is a planning proposal only. No `v1.0.1`, `v1.1.0`, or `v1.2.0` code changes or releases are created in this phase.

---

## 1. Evidence Classification Matrix

| Category | Observed Finding | Source Evidence | Severity / Impact | Target Track |
| --- | --- | --- | --- | --- |
| **Correctness Bug (Confirmed)** | `apdo.distributed.contract._code_digest()` hashes `repr(code.co_consts)`, which embeds per-process memory addresses (`<code object ... at 0x...>`) whenever a `training_step_factory` contains a nested `def step(batch):` function. Across `mp.spawn` ranks, this causes spurious `DistributedContractError: ranks disagree ... callbacks.training_step.code_sha256` failures (reproduced on the shipped `examples/ddp_training_quickstart.py`). | Example Validation (`examples/ddp_training_quickstart.py`) | **High** (breaks standard nested-function `training_step_factory` in distributed training) | **`v1.0.1`** |
| **Correctness / Hygiene Bug** | `DatasetError` for `IterableDataset` reports stale version text (`"not supported in v0.4.0"`) in `apdo==1.0.0`. | FTUX Audit (`ftux_audit_results.json`) | Low (cosmetic/confusing) | `v1.0.x` |
| **Compatibility Risk** | Optional extras enforce tight minor upper bounds (`lightning>=2.6.6,<2.7`, `transformers>=5.14,<5.15`, `accelerate>=1.16,<1.17`) that reject newer minor framework releases. | Packaging & DX Audit | Medium (will break users on next minor release) | `v1.0.x` |
| **Search Efficiency** | Stage 2 (`flag_sweep`) sweeps 6 multi-worker `prefetch_factor`/`persistent_workers` configs even when `num_workers=0` already beats `num_workers=1,2` by `90x–186x` in Stage 1, burning `120–400 s` and starving cooperative budgets before validation. | Project C (`Time-Series-Library`, 4/4 budgeted runs exhausted; unbudgeted took `717.8 s`) | **Critical** (primary blocker to `NET_POSITIVE` economics) | `v1.1.0` |
| **Economic Usefulness** | Unbudgeted Windows `spawn` optimization costs `718–1,409 s`, making even a real `4.56x` (`-78.1%`) training speedup `GROSS_POSITIVE_NET_NEGATIVE` over short horizons (`36.2` epochs to break even). | Projects A, B, C, D (`REAL_WORLD_PERFORMANCE_REPORT.md`) | **Critical** | `v1.1.0` |
| **Recommendation Quality** | Default `selection_metric="sustained"` ignores first-batch worker startup and confirmed `num_workers=2` (`+133.2%` sustained), causing a **`+51.5%` real training slowdown** and **`4.7x` RAM increase** (`3.89 GB`). | Project D (`Lightning` MNIST) & FTUX (`existing_loader`) | **High** | `v1.1.0` |
| **Recommendation Quality** | Loader-only `amortized` with capped `max_batches=64` (16% of epoch) penalized worker startup too harshly and ignored GPU compute overlap, confirming `num_workers=0` and causing a **`REGRESSION`** in 3/3 paired full-epoch `ResNet18` runs (GPU util `95% -> 57–72%`). | Project A (`kuangliu/pytorch-cifar`, `ResNet18`) | **High** | `v1.1.0` |
| **Developer Experience** | `OptimizationResult` has no top-level `initial_config` alias (`result.settings.initial_config` is non-obvious); `summary()` does not surface pickling errors prominently when `spawn` workers fail on local `collate_fn` closures. | FTUX Audit & Project B (`accelerate/nlp_example.py`) | Medium | `v1.1.0` |
| **Developer Experience** | Fresh `pip install apdo==1.0.0` without `numpy` prints >150 `UserWarning: Failed to initialize NumPy` lines across spawned workers; Windows `spawn` crashes/stalls on `num_workers=10` and hits WinError `1455` after long multi-campaign processes. | FTUX Audit, Project A, Project C | Medium | `v1.0.x` / `v1.1.0` |
| **Hardware Qualification** | Multi-GPU NCCL distributed optimization and Linux `fork` external-project economics are `NOT_TESTED`. | v1.0.0 Qualification & Adoption Reports | High (for multi-GPU adoption) | `v1.2.0` |

---

## 2. `v1.0.x` Maintenance Proposal (Strictly Corrective, API-Compatible)

Trigger a `v1.0.1` patch **only if** confirmed correctness or compatibility bugs justify a release (for example, when upstream `transformers 5.15` or `lightning 2.7` releases break `apdo[integrations]` or when early external users report reproducible bugs). Candidate low-risk fixes that preserve 100% backward compatibility within the v1.x public API freeze:

1. **Fix `_code_digest()` non-determinism across spawned ranks (`src/apdo/distributed/contract.py:128`)**: Recursively hash nested `types.CodeType` entries in `code.co_consts` instead of calling `repr(code.co_consts)` (which embeds process-specific memory addresses and breaks nested-function `training_step_factory` callbacks under `mp.spawn`). Minimal reproduction: run `optimize_distributed(..., mode="training", allow_experimental_training=True, training_step_factory=...)` with any nested `def step(batch):` across two spawned Gloo ranks; workaround in v1.0.0 is using a top-level callable step class.
2. Fix the stale version string in `DatasetError` (`"IterableDataset is not supported in v0.4.0"` -> remove hardcoded version).
3. Review and widen tested upper compatibility bounds for `lightning`, `transformers`, and `accelerate` after CI qualification against newer minor releases.
4. Improve error-summary visibility when all multi-worker candidates fail with `PicklingError` / `AttributeError` (`Can't pickle local object`) on `spawn` platforms so users immediately see an actionable hint.

No new features, schema changes, or statistical-gate relaxations belong in `v1.0.x`.

---

## 3. `v1.1.0` Engineering Proposal (Search Efficiency & Economic Usefulness)

External testing proved that **optimization cost (`718–1,409 s`) and loader-vs-training mismatch are the dominant barriers to real-world adoption**, far more than missing features. Every proposed `v1.1.0` axis is evaluated below against observed measurements:

| Proposed Axis | Priority | Evidence-Based Assessment |
| --- | :---: | --- |
| **1. Skip Stage 2 when `num_workers=0` wins Stage 1 (better candidate screening)** | **P0** | **Strongly justified.** In Project C, `num_workers=0` beat `num_workers=1` by `92x` in Stage 1, yet Stage 2 still spent ~350 s sweeping 6 `num_workers=1` prefetch/persistent configs and exhausted the `120 s` budget on 4/4 runs. Skipping multi-worker `flag_sweep` when `num_workers=0` leads by a large margin would cut Project C optimization cost by ~50%+ and allow validation to complete inside `120 s`. |
| **2. Lower optimization overhead & faster baseline diagnostics** | **P0** | **Strongly justified.** On Windows `spawn`, `718–1,409 s` optimization cost made every 2–3 epoch run net-negative. Adding a fast pre-screen / baseline diagnostic (e.g., measuring baseline batch-wait ratio and detecting `spawn` startup cost before launching a full worker sweep) and tightening budget reservation math for `spawn` platforms directly addresses the #1 adoption blocker. |
| **3. Early rejection of unprofitable searches** | **P1** | **Strongly justified.** In Project B (`bert-base-cased`, 95–97% GPU util, `3–5 ms` batch fetch), spending `824 s` searching for loader gains on a strictly compute-bound workload cannot pay off. Estimating maximum plausible epoch savings from baseline data-wait fraction and rejecting/short-circuiting when break-even exceeds `planned_epochs` would save >80% of wasted optimization time. |
| **4. Better default guidance & `amortized` / horizon-aware selection policy** | **P1** | **Strongly justified.** Default `selection_metric="sustained"` caused a `+51.5%` real regression and `4.7x` RAM jump in Project D, while capped `max_batches=64` `amortized` caused a real `REGRESSION` in Project A. `v1.1.0` should: (a) warn explicitly when `selection_metric="amortized"` is combined with `max_batches < full_epoch`, (b) model full-epoch amortized duration by scaling steady-state batch time to the actual dataset epoch size plus one-time startup/shutdown, and (c) support a profitability-aware recommendation gate that refuses adoption when projected net savings over `planned_epochs` are negative. |
| **5. Improved `persistent_workers` & multi-epoch lifecycle qualification** | **P2** | **Moderately justified.** Single-epoch trials (`epochs=1` default in loader mode) cannot observe `persistent_workers=True` avoiding epoch-2+ worker respawn costs (`12–21 s/epoch` in Projects A & C!). On Project A (`ResNet18`), `num_workers=2, persistent_workers=True` across 3 epochs would eliminate ~35 s of epoch-2 and epoch-3 respawn overhead. Multi-epoch (`epochs>=2`) evaluation of `persistent_workers` is needed to model lifecycle savings accurately. |
| **6. Additive DX conveniences (`OptimizationResult.initial_config` alias)** | **P2** | **Justified, low cost.** Exposing `result.initial_config` as a read-only property forwarding `self.settings.initial_config` removes an observed first-time user `AttributeError` while keeping schema v5 and v1.x compatibility intact. |

**Cross-platform qualification gap to close alongside `v1.1.0`:** Run the same four external projects on a Linux (`fork`) CUDA host so `v1.1.0` design decisions account for both low-startup `fork` environments and high-startup Windows/macOS `spawn` environments.

---

## 4. `v1.2.0` Delivery & Deferred Multi-GPU Track

> **Roadmap Update (2026-12-15):** Because a Linux host with at least two distinct physical NVIDIA CUDA GPUs is not currently available to execute Mandatory NCCL Qualification, the multi-GPU distributed candidate (`feat/v1.2.0-multi-gpu-distributed`, commit `faaecc6836a16c18be5489916bad1a73da16d832`, Draft PR #2) is **preserved and deferred** to a future minor release (`v1.3.0+`). The `v1.2.0` release is assigned to the **DataLoader Profiler & Bottleneck Analyzer** (`apdo.profile`, `apdo.compare_profiles`, `apdo profile` CLI, spawn-safe stage instrumentation, 12-class bottleneck diagnostics, offline HTML dashboard, and Chrome/Perfetto trace export).

Deferred Multi-GPU Distributed & NCCL Qualification track (preserved on `feat/v1.2.0-multi-gpu-distributed`):

1. **Real multi-GPU NCCL qualification**: Execute multi-rank NCCL CUDA distributed loader and DDP training benchmarks on a genuine `>= 2` GPU Linux host (not emulated on single-GPU or CPU Gloo).
2. **Distributed resource accounting**: Extend memory and process tracking to per-rank GPU memory and per-rank worker RSS without inflating collective payload bounds.
3. **Distributed profitability modeling**: Address the current `insufficient_data` limitation in distributed profitability by defining an honest global lifecycle model based on synchronized rank-0 collective epoch walls (rather than summing local throughputs).
4. **Distributed training reliability**: Graduate `allow_experimental_training=True` only after multi-GPU NCCL stress tests verify collective failure propagation, clean DDP teardown, and zero rank stranding under worker/OOM faults.
