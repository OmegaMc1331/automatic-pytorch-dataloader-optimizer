# Automatic PyTorch DataLoader Optimizer (`apdo`)

[![CI](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/apdo.svg)](https://pypi.org/project/apdo/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

APDO is a measurement-driven PyTorch `DataLoader` profiler, bottleneck analyzer, and configuration optimizer. It diagnoses where a data pipeline loses time (`apdo.profile`), benchmarks candidate settings for `num_workers`, `pin_memory`, `prefetch_factor`, and `persistent_workers` (`apdo.optimize`), evaluates lifecycle and resource costs, and uses independent paired statistical validation before recommending a change.

It does not replace `torch.utils.data.DataLoader`, does not rely on hardware heuristics, and retains your original configuration whenever a gain is not statistically confirmed.

## Installation

Install the latest stable release (`1.4.0`) from [PyPI](https://pypi.org/project/apdo/):

```bash
python -m pip install apdo
```

To pin `1.4.0` or upgrade an existing installation:

```bash
python -m pip install apdo==1.4.0
python -m pip install --upgrade apdo
```

> **CUDA users (especially on Windows):** Running `pip install apdo` in a fresh virtual environment installs PyPI's default CPU-only `torch` build on Windows. Install your CUDA-enabled PyTorch build first (from the PyTorch CUDA wheel index), then install `apdo`.

Optional framework adapters:

```bash
python -m pip install "apdo[lightning]"
python -m pip install "apdo[transformers]"
python -m pip install "apdo[integrations]"
```

Reproducible source install from the immutable GitHub tag:

```bash
python -m pip install "git+https://github.com/OmegaMc1331/automatic-pytorch-dataloader-optimizer.git@v1.4.0"
```

Requirements: Python `3.10–3.14`, PyTorch `>= 2.10`, and map-style datasets (`__len__` and `__getitem__`).

## Quickstart

Optimize an existing `DataLoader` (guard with `if __name__ == "__main__":` on Windows/macOS `spawn`):

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from apdo import optimize

if __name__ == "__main__":
    dataset = TensorDataset(torch.randn(1024, 64), torch.randint(0, 10, (1024,)))
    original_loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    result = optimize(
        dataloader=original_loader,
        device="auto",
        search_strategy="adaptive",
        selection_metric="amortized",
        max_workers=4,
        planned_epochs=50,
    )

    print(result.summary())
    optimized_loader = result.build_dataloader()
    result.to_json("benchmark.json")
    result.to_html("benchmark.html")
```

CLI usage:

```bash
apdo profile \
  --dataset my_project.data:build_loader \
  --device auto \
  --json profile.json \
  --html profile.html \
  --trace trace.json

apdo benchmark \
  --dataset my_project.data:build_loader \
  --device auto \
  --search-strategy efficient \
  --selection-metric amortized \
  --json report.json \
  --html report.html
```

Standalone profiling and before/after comparison (`v1.2.0`), plus opt-in predictive optimization (`v1.3.0`):

```python
from apdo import compare_profiles, optimize, predict_configurations, profile

before = profile(dataloader=original_loader, device="auto", max_batches=100)
print(before.summary())

# Inspect predicted rankings without running a full search (predicted, not measured)
print(predict_configurations(before, max_workers=4, planned_epochs=50).summary())

# Run opt-in predictive search (still requires independent statistical validation)
opt = optimize(
    dataloader=original_loader,
    device="auto",
    search_strategy="predictive",
    recommendation_policy="profitable",
    planned_epochs=50,
)
after = profile(dataloader=opt.build_dataloader(), device="auto", max_batches=100)
print(compare_profiles(before, after).summary())
```

Opt-in runtime adaptive optimization at explicit epoch boundaries (`v1.4.0`):

```python
from apdo import LoaderConfig, RuntimeOptimizer

with RuntimeOptimizer(
    loader_factory=make_loader,
    initial_config=LoaderConfig(num_workers=2),
    mode="adaptive",
    max_workers=4,
    planned_epochs=10,
) as controller:
    for epoch in range(10):
        with controller.epoch(epoch) as loader:
            for batch in loader:
                with controller.step():
                    train_step(batch)
print(controller.summary())
```

See [`docs/adoption/INTEGRATION_GUIDE.md`](docs/adoption/INTEGRATION_GUIDE.md) for end-to-end training mode, `dataloader_factory`, `OptimizationResult` attributes, and CLI options.

## Why APDO?

Published `num_workers` rules of thumb frequently degrade performance across machines, operating systems (`fork` vs `spawn`), storage backends, and transform pipelines. In our external project evaluations on Windows CUDA, naive multi-worker defaults slowed training by `2x–4.6x` and increased CPU RAM by `2.5x–4.7x`.

**When APDO is useful:**
- Pipelines with non-trivial CPU decoding, disk I/O, or augmentation running over long training horizons (tens of epochs or repeated runs) where optimization cost can be amortized.
- Validating whether an existing multi-worker configuration is actually helping or hurting on the target machine.
- Reproducible DataLoader benchmarking with JSON (schema v5) and self-contained HTML reports.

**When APDO is unlikely to help:**
- Short training runs (minutes or a few epochs) where one-time optimization cost exceeds potential savings.
- Strictly GPU compute-bound workloads where data-wait time is already negligible.
- Small in-memory datasets with trivial transforms (`num_workers=0` is usually already optimal).

## Core Capabilities

- **Non-invasive preservation**: Optimizes an existing `DataLoader`, map-style `Dataset`, or config-aware `dataloader_factory` while preserving `dataset`, `batch_size`, `sampler`, `batch_sampler`, `collate_fn`, `drop_last`, `timeout`, `worker_init_fn`, `generator`, `multiprocessing_context`, `in_order`, and `pin_memory_device`.
- **Two benchmark modes**: Loader-only mode (`mode="loader"`) and explicit end-to-end training mode (`mode="training"` with a user-supplied `training_step_factory`).
- **Lifecycle-aware metrics**: Separates loader construction, iterator init, first-batch startup, steady-state (`selection_metric="sustained"`), full-trial wall (`selection_metric="amortized"`), worker shutdown, and cleanup.
- **Independent statistical validation**: Never treats search scores as proof; runs fresh balanced paired rounds (minimum `8` valid pairs, paired bootstrap 95% CI, exact one-sided paired sign test at `alpha = 0.05`) and falls back to the initial configuration on `inconclusive`, `regression`, or `not_possible`.
- **Search, budgets, cache, and economics**: Grid (default), adaptive, `v1.1.0` `efficient` search (baseline diagnostics, conservative multi-worker pruning, dynamic validation budget reservation, compute-bound early stopping), and `v1.3.0` opt-in `predictive` search (workload fingerprinting, optional local knowledge store, hybrid heuristic + Ridge ranking, online re-ranking, and uncertainty/contradiction-gated fallback), opt-in local JSON cache (`off`, `hint`, `revalidate`), full-epoch lifecycle projections, and profitability-aware recommendations (`recommendation_policy="performance"` default or `"profitable"`).
- **Stability analysis**: `evaluate_stability` and `apdo stability` measure recommendation agreement across independent seeds while separating confirmed gains from fallbacks.
- **Standalone DataLoader Profiler & Bottleneck Analyzer (`v1.2.0`)**: `apdo.profile()` and `apdo profile` diagnose bottlenecks across 12 conservative classes (`compute_bound`, `data_loading_bound`, `worker_startup_bound`, `transfer_bound`, `storage_bound`, `decode_bound`, `transform_bound`, `collate_bound`, `memory_constrained`, `latency_instability`, `mixed`, `unknown`) with explicit `unobserved_phases`, spawn-safe opt-in stage wrappers (`instrument_dataset`, `instrument_transform`, `instrument_collate`), bounded latency/timeline storage, parent + owned worker RSS/PSS and non-destructive CUDA memory snapshots, explainable recommendations, `compare_profiles()`, offline interactive HTML dashboards, and Perfetto/Chrome Trace Event export.
- **Self-contained reports**: Schema-v5 JSON (optimization), schema-1.0 JSON (profiling & runtime), Chrome/Perfetto traces, and offline HTML reports with zero remote assets.
- **Runtime Adaptive Optimization (`v1.4.0`)**: Opt-in `apdo.RuntimeOptimizer` (`mode="observe"`, `"recommend"`, or `"adaptive"`) monitors live training with `< 1%` median overhead, detects workload drift (`hybrid` EWMA + Page-Hinkley + robust rolling window), safely adapts `(num_workers, pin_memory, prefetch_factor, persistent_workers)` strictly at verified epoch boundaries with stochastic-transform refusal by default, protects against regressions via automatic rollback, and exports Schema `1.0` JSON + offline SVG HTML timelines (`apdo runtime-report`).

## Verified Benchmarks

APDO does not claim universal speedups or guaranteed cost savings. Below is a summary of verified measurements for `apdo==1.0.0` (Windows 11, Intel i5-12500H, 16 GB RAM, RTX 4060 Laptop GPU, Python 3.14.5, PyTorch 2.14.0+cu130):

### Internal v1.0.0 Qualification (`docs/V1.0.0_QUALIFICATION.md`)

| Qualification | Outcome | Summary |
| --- | --- | --- |
| 20-run stress suite | `PASS` | `20/20` runs succeeded |
| Two-rank Gloo CPU distributed | `PASS` | Verified global sample accounting and protocol `1.4` |
| CUDA end-to-end training workload | `INCONCLUSIVE` | `+16.2%` median sustained gain (`p=0.0547`); initial config retained |
| `cpu-heavy` loader economics | `NOT_PROFITABLE` | Confirmed `+312.5%` sustained gain, but `-313.05 s` net over 6 epochs / 2 sessions |

### External Open-Source Project Qualification (`docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md`)

Four independent repositories were evaluated with `apdo==1.0.0` from PyPI (`adaptive` + `amortized` primary protocol, 3 independent alternating paired runs per project):

| External Project | Baseline -> APDO Rec | APDO Validation (Opt Cost) | Real Training Duration (Mean) | Economic Outcome |
| --- | --- | --- | --- | --- |
| [`thuml/Time-Series-Library`](https://github.com/thuml/Time-Series-Library) (`ETTm1`, `DLinear`, 3 ep) | `nw=2` -> `nw=0` *(upstream `nw=10` stalled >60 s)* | `confirmed` (`717.8 s`) | `76.30 s -> 16.73 s` (**`-78.1%`**, `4.56x` faster, `-60%` RAM) | `GROSS_POSITIVE_NET_NEGATIVE` (break-even `36.2` epochs) |
| [`huggingface/accelerate`](https://github.com/huggingface/accelerate) (`nlp_example.py`, MRPC `bert-base-cased`, 2 ep) | `nw=0` -> `nw=0` (retained) | `inconclusive` (`823.7 s`) | `98.13 s` *(compute-bound, 95–97% GPU util; manual `nw=2` regressed to `195.5 s`)* | `INCONCLUSIVE` (`net -823.7 s`) |
| [`Lightning-AI/pytorch-lightning`](https://github.com/Lightning-AI/pytorch-lightning) (`backbone_image_classifier`, MNIST, 2 ep) | `nw=0` -> `nw=0` (retained) | `inconclusive` (`762.2 s`) | `35.59 s` *(while `sustained` confirmed `nw=2`, which regressed `Trainer.fit` to `53.93 s`)* | `INCONCLUSIVE` (`net -762.2 s`) |
| [`kuangliu/pytorch-cifar`](https://github.com/kuangliu/pytorch-cifar) (`CIFAR-10`, `ResNet18`, 3 ep) | `nw=2` -> `nw=0` | `confirmed` (`793.2 s`, loader-only `max_batches=64`) | `188.05 s -> 356.14 s` (med `182.12 -> 190.04 s`, GPU util dropped `95% -> 57–72%`) | `REGRESSION` (capped loader-only `amortized` missed full-epoch GPU overlap) |

### v1.5.0 Advanced Dataset Pipeline Optimization Qualification (`docs/V1.5.0_DELIVERY.md`)

- **Controlled pipeline suite (12 workloads, 6-pair validation)**: **`+37.46%`** median net training time improvement on qualifying workloads (meeting the `>= 20%` experimental target, including all analysis, validation, and cache population costs), `0` spurious adoptions on negative controls (`+1.33%` median execution-only overhead `<= 3%` target met; `+44.71%` total end-to-end overhead on `0.04 s`–`1.3 s` synthetic horizons due to fixed one-time analysis cost), `12/12` exact sample/step/loss correctness, and `12/12` strict cache boundedness (including `+47.03%` net on expensive deterministic CPU transforms, `+36.80%` net with verified deterministic-prefix + active stochastic augmentation, `+28.89%` net on opt-in cross-process locked `SafeDiskSampleCache`, and `+57.51%` net on explicit `__getitems__` batched retrieval).
- **Three real-world external ML projects (RTX 4060 CUDA, 3 alternating pairs each)**:
  - **`kuangliu/pytorch-cifar` (real CIFAR-10 PNGs, `ResNet18`, 8 ep)**: `memory_cache` on deterministic decode prefix + fresh stochastic flip/crop (`p=0.03125`, `verified_deterministic_prefix_with_stochastic_execution`) reduced full-training median wall time **`84.56 s -> 54.58 s` (`+25.58%` net / `+21.63 s` net savings after `8.34 s` opt cost, `87.5%` hit rate, stochastic augmentation active `3/3`)**.
  - **`huggingface/accelerate` (real GLUE MRPC, `bert-base-cased`, 3 ep)**: Compute-bound negative control (`dwf = 1.26%`) safely retained **`none`** (`safe_non_adoption=True`), **`+0.11%` execution-only overhead**, **`+6.89%` total end-to-end overhead** including `10.76 s` training-mode analysis, exact samples/steps/loss (`3/3`), `0` lingering children.
  - **`thuml/Time-Series-Library` (`ETTm1.csv`, `DLinear`, 6 ep)**: Explicit `batched_retrieval` (`+42.9%` warm loader gain, `p=0.03125`, `0.96 s` opt cost) reduced full-training median wall time **`93.43 s -> 25.74 s` (`+71.43%` net vs original `nw=2`)** and **`28.44 s -> 25.74 s` (`+6.14%` additional net vs `v1.4.0 nw=0`)** with exact final loss `0.289337` across all `3/3` pairs.
- **20-run real pipeline stress suite**: `20/20` passed (including real cross-process `spawn` disk-cache quota + orphan temp cleanup stress), `0` lingering child worker processes, zero leftover temporary cache files.

### v1.4.0 Runtime Adaptive Optimization Qualification (`docs/V1.4.0_DELIVERY.md`)

- **Monitoring overhead (5 alternating pairs)**: **`+0.78%`** median on CPU and **`+0.11%`** median on RTX 4060 CUDA (both `<= 3%` target).
- **Drift detection (6 streams, 4 detectors)**: Default `hybrid` achieved `0.0%` false-positive rate, `100%` detection (`0` missed), and `0.0` epoch median latency (`0.5` mean).
- **Controlled qualification (12 scenarios)**: **`+37.21%`** median net improvement on qualifying dynamic/data-bound workloads (`+45.4%` data-bound, `+82.8%` CPU contention, `+46.9%` long horizon), `12/12` exact sample & optimizer-step accounting, `0` orphan workers, and `0` false adaptations on stable compute-bound, noisy, and short-horizon negative controls.
- **Three real-world external ML projects (RTX 4060 CUDA)**:
  - **`thuml/Time-Series-Library` (`ETTm1`, `DLinear`, 6 ep × 3 alternating pairs)**: Reduced total full-training wall time from **`103.64 s` → `52.73 s` median (`-49.1%` / `+101.95%` speedup)** with zero upfront search, exact sample/step accounting, and bit-for-bit identical final training loss.
  - **`huggingface/accelerate` (real GLUE MRPC `bert-base-cased`, 3 ep × 3 pairs)**: Compute-bound negative control (`dwf ~ 0.6%`) executed **`0/3` spurious adaptations** (`+0.53%` adaptive overhead on steady pair 3).
  - **`kuangliu/pytorch-cifar` (real CIFAR-10 `ResNet18`)**: Stable negative control executed **`0/2` adaptations** (`-0.06%` overhead); dynamic augmentation curriculum caught the epoch-2 shift immediately and rolled back cleanly on pair 1 when Windows `spawn` IPC regressed epoch 3.
- **20-run real adaptation stress suite**: `20/20` passed, `0` lingering child worker processes.

### v1.3.0 Predictive Configuration Engine Qualification (`docs/V1.3.0_DELIVERY.md`)

- **Controlled held-out search comparison (6 workloads, CPU + RTX 4060 CUDA)**: `search_strategy="predictive"` reduced median total optimization time by **`-33.27%`** vs `efficient` (median search phase `-52.30%`, total vs `grid` `-65.16%`), including `-69.00%` (`83.81 s` vs `270.35 s`, `0.0%` regret, `+209.7%` confirmed `8/8`) on `cuda_data_bound`.
- **Leakage-free LOWFO model evaluation (8 loader families)**: `hybrid` achieved the lowest `log_mae` (`0.4628` vs `0.6086` heuristic / `0.8761` Ridge / `1.0379` GBDT), highest Top-1 recall (`50.0%`), and highest pairwise accuracy (`66.9%` vs `50.4%` random control), with `75.0%` within-5% Top-3 regret (`87.5%` Top-3 recall for heuristic; `>= 90%` experimental Top-3 recall target noted as partial due to uninstrumented single-file disk contention).
- **Four real-world external ML projects (zero external leakage, RTX 4060)**: `-74.8%` vs `efficient` on CIFAR-10 ResNet18 (`75.56 s` vs `299.97 s` with live contradiction-triggered fallback), `-73.9%` on BERT GLUE MRPC (`127.08 s` vs `487.08 s`), `-69.6%` on Lightning MNIST (`63.21 s` vs `207.95 s`), and `+13.8%` on Time-Series-Library DLinear (honest OOD conservative fallback preserving `retained_unprofitable`).
- **20-run stress suite**: `20/20` passed, `0` lingering child worker processes.

### v1.2.0 DataLoader Profiler Qualification (`docs/V1.2.0_REAL_WORLD_QUALIFICATION.md`)

- **Controlled diagnostics (`11/11` passed)**: Verified positive controls (`transform_bound`, `storage_bound`, `decode_bound`, `collate_bound`, `worker_startup_bound`, `latency_instability`, `compute_bound`, `data_loading_bound`, `transfer_bound`, persistent worker PID reuse) and negative controls (uninstrumented slow transforms never fabricate stage bottlenecks; missing signals and tail stalls block `compute_bound`).
- **Measured overhead (5 alternating reps)**: CPU transforms `-2.16%` (within noise), short CUDA training `+1.35%`, representative CUDA training `+2.16%` standard / `+2.45%` detailed CUDA events (vs `+7.18%` for opt-in `sync_per_batch=True`), all meeting the `<= 5%` experimental standard target.
- **Four external ML projects (`12` independent alternating paired full-training runs on RTX 4060 Laptop GPU)**:
  - **Time-Series-Library (`ETTm1`, `DLinear`)**: Initial profile (`7.80 s`) flagged `worker_startup_bound` (`83.0%`); `optimize()` validated `nw=0` (`10/10`, `p=0.00098`); independent 3-epoch training improved `27.97 s -> 8.43 s` (`+229.5%`, `-61.4%` aggregate RSS).
  - **Hugging Face Accelerate (real GLUE MRPC, `bert-base-cased`)**: Training-aware profile diagnosed `compute_bound` (`data_wait=0.59%`) -> `retain_current_configuration` in **`7.61 s`** (`-98.8%` vs `614.74 s` optimization); independent 1-epoch training confirmed `nw=0` (`39.84 s`) outperforms `nw=2` (`52.56 s`, `-24.3%`).
  - **`kuangliu/pytorch-cifar` (real CIFAR-10, `ResNet18`)**: Instrumented worker telemetry isolated `47.3%` PNG `decode` + `47.3%` CPU `transform`; training-aware profile exposed `data_wait_fraction` rising from `0.72%` (`nw=2`) to `38.5%` (`nw=0`, `data_loading_bound`), explaining the `-6.17%` full-epoch regression (`35.83 s -> 38.13 s`).
  - **PyTorch Lightning (`MNIST`, `profile_datamodule`)**: Flagged `nw=2` `worker_startup_bound` (`83.8%`, `4.11 GiB` aggregate RSS) vs `nw=0` (`0.96 s`, `-69.1%` RSS); independent 2-epoch `Trainer.fit` confirmed `4.31 s` (`nw=0`) vs `11.76 s` (`nw=2`).

## Framework Integrations

- **PyTorch Lightning**: `apdo.integrations.optimize_datamodule(datamodule, ...)` and `apdo.integrations.profile_datamodule(datamodule, ...)` measure `train_dataloader()` without calling `Trainer.fit()` or mutating the `LightningDataModule`.
- **Hugging Face Transformers**: `apdo.integrations.optimize_training_arguments(training_args, train_loader, ...)` and `apdo.integrations.profile_training_arguments(training_args, train_loader, ...)` operate in loader-only scope without modifying model/optimizer/scheduler settings.
- **Single-node DDP (Gloo CPU)**: `apdo.distributed.optimize_distributed(loader, device="cpu", ...)` coordinates search and validation across ranks on a caller-owned process group using standard `DistributedSampler`. Distributed training requires explicit `allow_experimental_training=True`. Multi-GPU NCCL qualification is deferred on branch `feat/v1.2.0-multi-gpu-distributed` pending multi-GPU Linux hardware.

## Limitations

- **Map-style datasets only**: `IterableDataset` and `DataLoader` subclasses are rejected explicitly.
- **Optimization overhead on `spawn` platforms**: Unbudgeted searches on Windows can take `10–15+` minutes; use `search_strategy="adaptive"`, cap `max_workers`, and consider planned training horizon before running.
- **Loader-only vs end-to-end training**: Loader-only optimization (especially with capped `max_batches`) does not observe GPU compute overlap and can regress full-epoch GPU training on compute/transform-overlapped workloads (see Project A above). Use `mode="training"` or `max_batches=None` when evaluating GPU-overlapped pipelines.
- **`sustained` vs `amortized` tradeoff**: Default `selection_metric="sustained"` ignores worker startup and teardown and can confirm multi-worker configs that slow down short-epoch training (see Project D above). Prefer `selection_metric="amortized"` for startup-sensitive workloads.
- **Distributed & hardware scope**: Single-node Gloo CPU distributed optimization uses protocol `1.5` in `v1.0.1` (all ranks must run matching APDO versions; distributed training requires `allow_experimental_training=True`). NCCL/CUDA multi-GPU distributed optimization is **not qualified (`NOT_TESTED`)**. Multi-node, subgroups, FSDP, DeepSpeed, and macOS CI are not covered.
- **Integration version bounds**: Optional `lightning` (`>=2.6.6,<2.7`) and `transformers` (`>=5.14,<5.15`) adapters support single-process, single-device training only.
- **Memory guard**: `max_ram_gb` is a sampled guard, not a hard OS memory limit.

## Documentation

- Practical Integration Guide: [`docs/adoption/INTEGRATION_GUIDE.md`](docs/adoption/INTEGRATION_GUIDE.md)
- Developer Experience Audit: [`docs/adoption/DEVELOPER_EXPERIENCE_AUDIT.md`](docs/adoption/DEVELOPER_EXPERIENCE_AUDIT.md)
- External ML Project Qualification: [`docs/adoption/EXTERNAL_PROJECT_QUALIFICATION.md`](docs/adoption/EXTERNAL_PROJECT_QUALIFICATION.md)
- Real-World Performance & Economics Report: [`docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md`](docs/adoption/REAL_WORLD_PERFORMANCE_REPORT.md)
- Post-v1.0 Roadmap: [`docs/adoption/POST_V1_ROADMAP.md`](docs/adoption/POST_V1_ROADMAP.md)
- API Stability & Migration: [`docs/API_STABILITY.md`](docs/API_STABILITY.md), [`docs/MIGRATION.md`](docs/MIGRATION.md)
- v1.5.0 Advanced Dataset Pipeline Optimization: [`docs/V1.5.0_DELIVERY.md`](docs/V1.5.0_DELIVERY.md), [`docs/V1.5.0_PIPELINE_ARCHITECTURE.md`](docs/V1.5.0_PIPELINE_ARCHITECTURE.md), [`docs/V1.5.0_DETERMINISTIC_CACHING.md`](docs/V1.5.0_DETERMINISTIC_CACHING.md), [`docs/V1.5.0_BATCHED_RETRIEVAL.md`](docs/V1.5.0_BATCHED_RETRIEVAL.md), [`docs/V1.5.0_SEMANTIC_CORRECTNESS.md`](docs/V1.5.0_SEMANTIC_CORRECTNESS.md), [`docs/V1.5.0_PIPELINE_ECONOMICS.md`](docs/V1.5.0_PIPELINE_ECONOMICS.md), [`docs/V1.5.0_REAL_WORLD_QUALIFICATION.md`](docs/V1.5.0_REAL_WORLD_QUALIFICATION.md), [`docs/V1.5.0_COMPATIBILITY_AND_SECURITY.md`](docs/V1.5.0_COMPATIBILITY_AND_SECURITY.md)
- v1.4.0 Runtime Adaptive Optimization: [`docs/V1.4.0_DELIVERY.md`](docs/V1.4.0_DELIVERY.md), [`docs/V1.4.0_RUNTIME_ARCHITECTURE.md`](docs/V1.4.0_RUNTIME_ARCHITECTURE.md), [`docs/V1.4.0_DRIFT_DETECTION.md`](docs/V1.4.0_DRIFT_DETECTION.md), [`docs/V1.4.0_TRANSITION_SAFETY.md`](docs/V1.4.0_TRANSITION_SAFETY.md), [`docs/V1.4.0_RUNTIME_ECONOMICS.md`](docs/V1.4.0_RUNTIME_ECONOMICS.md), [`docs/V1.4.0_REAL_WORLD_QUALIFICATION.md`](docs/V1.4.0_REAL_WORLD_QUALIFICATION.md), [`docs/V1.4.0_COMPATIBILITY_AND_SECURITY.md`](docs/V1.4.0_COMPATIBILITY_AND_SECURITY.md)
- v1.3.0 Predictive Configuration Engine: [`docs/V1.3.0_DELIVERY.md`](docs/V1.3.0_DELIVERY.md), [`docs/V1.3.0_PREDICTIVE_ARCHITECTURE.md`](docs/V1.3.0_PREDICTIVE_ARCHITECTURE.md), [`docs/V1.3.0_WORKLOAD_FINGERPRINTING.md`](docs/V1.3.0_WORKLOAD_FINGERPRINTING.md), [`docs/V1.3.0_KNOWLEDGE_STORE.md`](docs/V1.3.0_KNOWLEDGE_STORE.md), [`docs/V1.3.0_MODEL_EVALUATION.md`](docs/V1.3.0_MODEL_EVALUATION.md), [`docs/V1.3.0_PREDICTIVE_SEARCH.md`](docs/V1.3.0_PREDICTIVE_SEARCH.md), [`docs/V1.3.0_REAL_WORLD_QUALIFICATION.md`](docs/V1.3.0_REAL_WORLD_QUALIFICATION.md), [`docs/V1.3.0_COMPATIBILITY_AND_SECURITY.md`](docs/V1.3.0_COMPATIBILITY_AND_SECURITY.md)
- v1.2.0 DataLoader Profiler & Bottleneck Analyzer: [`docs/V1.2.0_DELIVERY.md`](docs/V1.2.0_DELIVERY.md), [`docs/V1.2.0_PROFILER_AUDIT.md`](docs/V1.2.0_PROFILER_AUDIT.md), [`docs/V1.2.0_PROFILER_ARCHITECTURE.md`](docs/V1.2.0_PROFILER_ARCHITECTURE.md), [`docs/V1.2.0_TIMING_MODEL.md`](docs/V1.2.0_TIMING_MODEL.md), [`docs/V1.2.0_BOTTLENECK_ANALYSIS.md`](docs/V1.2.0_BOTTLENECK_ANALYSIS.md), [`docs/V1.2.0_PROFILING_OVERHEAD.md`](docs/V1.2.0_PROFILING_OVERHEAD.md), [`docs/V1.2.0_REAL_WORLD_QUALIFICATION.md`](docs/V1.2.0_REAL_WORLD_QUALIFICATION.md), [`docs/V1.2.0_COMPATIBILITY_AND_SECURITY.md`](docs/V1.2.0_COMPATIBILITY_AND_SECURITY.md)
- v1.1.1 Reliability & External Qualification: [`docs/V1.1.1_DELIVERY.md`](docs/V1.1.1_DELIVERY.md), [`docs/V1.1.1_ROOT_CAUSE_AUDIT.md`](docs/V1.1.1_ROOT_CAUSE_AUDIT.md), [`docs/V1.1.1_LIFECYCLE_CORRECTNESS.md`](docs/V1.1.1_LIFECYCLE_CORRECTNESS.md), [`docs/V1.1.1_ECONOMIC_RELIABILITY.md`](docs/V1.1.1_ECONOMIC_RELIABILITY.md), [`docs/V1.1.1_REAL_WORLD_QUALIFICATION.md`](docs/V1.1.1_REAL_WORLD_QUALIFICATION.md), [`docs/V1.1.1_COMPATIBILITY_AND_SECURITY.md`](docs/V1.1.1_COMPATIBILITY_AND_SECURITY.md)
- v1.1.0 Architecture & Real-World Qualification: [`docs/V1.1.0_DELIVERY.md`](docs/V1.1.0_DELIVERY.md), [`docs/V1.1.0_SEARCH_ARCHITECTURE.md`](docs/V1.1.0_SEARCH_ARCHITECTURE.md), [`docs/V1.1.0_BUDGET_CONTROL.md`](docs/V1.1.0_BUDGET_CONTROL.md), [`docs/V1.1.0_LIFECYCLE_MODEL.md`](docs/V1.1.0_LIFECYCLE_MODEL.md), [`docs/V1.1.0_PROFITABILITY_MODEL.md`](docs/V1.1.0_PROFITABILITY_MODEL.md), [`docs/V1.1.0_REAL_WORLD_QUALIFICATION.md`](docs/V1.1.0_REAL_WORLD_QUALIFICATION.md)
- v1.0.1 Patch Notes & Delivery: [`docs/V1.0.1_DELIVERY.md`](docs/V1.0.1_DELIVERY.md), [`docs/V1.0.1_DISTRIBUTED_CONTRACT_FIX.md`](docs/V1.0.1_DISTRIBUTED_CONTRACT_FIX.md), [`docs/V1.0.1_DEVELOPER_EXPERIENCE_FIXES.md`](docs/V1.0.1_DEVELOPER_EXPERIENCE_FIXES.md), [`docs/V1.0.1_COMPATIBILITY_AND_SECURITY.md`](docs/V1.0.1_COMPATIBILITY_AND_SECURITY.md)
- Publication & Maintenance: [`docs/PYPI_PUBLICATION_REPORT.md`](docs/PYPI_PUBLICATION_REPORT.md), [`docs/RELEASE_MAINTENANCE.md`](docs/RELEASE_MAINTENANCE.md), [`CHANGELOG.md`](CHANGELOG.md)

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup, lint/test commands, and design invariants (including preserving statistical gates and fail-closed defaults). Security reporting instructions are in [`SECURITY.md`](SECURITY.md).

## License

MIT License — see [`LICENSE`](LICENSE).
