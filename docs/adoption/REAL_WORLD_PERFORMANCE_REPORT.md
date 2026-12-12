# APDO v1.0.0 Real-World Performance & Economic Qualification Report

This report evaluates the real-world training performance and economic utility of `apdo==1.0.0` (installed from PyPI) across four independent open-source PyTorch projects on a single-GPU Windows CUDA host.

All raw APDO reports, independent paired training traces, and economic calculations are archived in [`benchmarks/evidence-adoption-v1.0.0/`](../../benchmarks/evidence-adoption-v1.0.0/).

## 1. Pre-Registered Experimental Protocol

All parameters below were fixed before executing each campaign and were not changed after inspecting results:

- **Host hardware**: Windows 11, Intel Core i5-12500H (12 physical cores / 16 logical threads), 16 GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM).
- **Software stack**: Python `3.14.5`, PyTorch `2.14.0+cu130`, `torchvision 0.29.2+cpu`, `transformers 5.14.1`, `accelerate 1.16.0`, `lightning 2.6.6`, `datasets 5.2.0`, `apdo==1.0.0` (from PyPI). Thread caps: `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
- **APDO search settings**: `mode="loader"`, `epochs=1`, `rounds=2`, `validation_rounds=10`, `validation_policy="minimum"`, `min_improvement=0.05`, `max_workers=2` (Windows CUDA pagefile-safe cap), `max_batches=64`, `seed=42`.
- **Pre-selected primary campaign**: `search_strategy="adaptive"`, `selection_metric="amortized"` (unbudgeted so validation completes; Project C also compares four `120 s`-budgeted `grid`/`adaptive` × `sustained`/`amortized` campaigns).
- **Independent training protocol**: `3` independent paired comparisons per project with fresh seeded model, optimizer, scheduler, and DataLoader state per run, alternating execution order (`baseline -> recommended`, `recommended -> baseline`, `baseline -> recommended`). Internal APDO trials are never reused as independent training proof.
- **Economic rules**:
  - `gross_observed_savings = baseline_training_duration - recommended_training_duration`
  - `net_observed_savings = gross_observed_savings - optimization_cost`
  - When APDO retains the initial configuration, `configuration_adoption_benefit = 0.0 s` and `net_optimization_savings = -optimization_cost` (natural run-to-run variance between identical configs is never credited to APDO).
  - GPU memory allocated (`torch.cuda.max_memory_allocated`) is reported separately from sampled GPU compute utilization (`nvidia-smi utilization.gpu`).

---

## 2. Executive Summary Across All Four External Projects

| Project | Baseline Config | Primary APDO Rec (`adaptive_amortized`) | APDO Validation | Opt Cost | Independent Training (Mean Base -> Rec) | Gross Savings (Mean) | Net Savings (Mean) | Break-Even Horizon | Economic Decision |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **A: CV** (`pytorch-cifar`, `ResNet18`, 3 ep) | `nw=2, pin=F` | `nw=0, pin=F` | `confirmed` (`+468.5%`, `p=0.0010`) | `793.15 s` | `188.05 s -> 356.14 s` (med `182.12 -> 190.04 s`) | `-168.09 s` (med `-7.92 s`) | `-961.24 s` | None | **`REGRESSION`** |
| **B: NLP** (`accelerate`, `bert-base-cased`, 2 ep) | `nw=0, pin=F` | `nw=0, pin=F` (retained) | `inconclusive` (`p=0.1719`) | `823.69 s` | `98.13 s -> 100.08 s` (same config) | `0.00 s` | `-823.69 s` | None | **`INCONCLUSIVE`** |
| **C: Time Series** (`Time-Series-Library`, `DLinear`, 3 ep) | `nw=2, pin=F` *(upstream `nw=10` stalled >60 s)* | `nw=0, pin=F` | `confirmed` (`+18,172%`, `p=0.0010`) | `717.77 s` | `76.30 s -> 16.73 s` (`-78.07%`) | **`+59.57 s`** (`+19.86 s/ep`) | `-658.21 s` | **`36.15` epochs** | **`GROSS_POSITIVE_NET_NEGATIVE`** *(upstream `nw=10`: `ENVIRONMENT_LIMITED`)* |
| **D: Lightning** (`backbone_image_classifier`, MNIST, 2 ep) | `nw=0, pin=F` | `nw=0, pin=F` (retained) | `inconclusive` (`p=0.0547`) | `762.22 s` | `35.59 s -> 32.50 s` (same config) | `0.00 s` | `-762.22 s` | None | **`INCONCLUSIVE`** |

**Core empirical answer to the adoption question**: None of the four external short-horizon campaigns achieved `NET_POSITIVE` savings within a 2–3 epoch horizon, primarily because unbudgeted Windows `spawn` optimization cost was `718–824 s` (`12–14 min`). However, APDO delivered two distinct real-world technical behaviors:
1. **Substantial gross speedup on over-provisioned multi-worker defaults (Project C)**: APDO confirmed reducing `num_workers=2 -> 0`, cutting 3-epoch `DLinear` training from `76.30 s` to `16.73 s` (`4.56x` faster, `+19.86 s/epoch`, breaking even at `36.2` epochs) while cutting peak CPU RAM by `60%`.
2. **Real failure mode uncovered on capped loader-only optimization (Project A)**: Capping `max_batches=64` (16% of CIFAR-10's 391 batches) in loader-only `amortized` mode caused APDO to confirm `num_workers=0`, which **regressed** full-epoch `ResNet18` GPU training in `3/3` pairs because GPU utilization dropped from `95–96%` to `57–72%` while waiting on single-process PIL transforms.

---

## 3. Detailed Project Results

### Project A — Computer Vision (`kuangliu/pytorch-cifar`, CIFAR-10, `ResNet18`)

- **Work equivalence**: All 3 pairs processed exactly `150,000` samples and `1,173` optimizer steps (`3` full epochs × `391` batches of `128`).
- **APDO strategy & metric comparison**:

| APDO Campaign | Opt Cost | Search Candidate | Validation Status | Final Recommendation |
| --- | ---: | --- | --- | --- |
| `adaptive_amortized` *(primary)* | `793.15 s` | `nw=0, pin=F` | `confirmed` (`10/10`, `+468.5%`, `p=0.0010`) | `nw=0, pin=F` |
| `adaptive_sustained` | `894.05 s` | `nw=2, pin=F, pf=4` | `regression` (`10/10`, `-2.4%`, `p=0.9893`) | `nw=2, pin=F` (retained) |
| `grid_amortized` (`120 s` budget) | `123.40 s` | `nw=1, pin=T` | `not_possible` (`0/10`, budget exhausted) | `nw=2, pin=F` (retained) |

- **Independent 3-epoch `ResNet18` paired measurements**:

| Pair (Order) | Config | Full Duration | Mean Epoch | Train Throughput | DL Throughput | Worker Startup | Worker Shutdown | Batch Fetch Mean | Peak CPU RSS | Peak GPU Alloc | GPU Util (Mean / Med) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pair 0 (`B -> R`) | Baseline (`nw=2`) | `182.12 s` | `60.68 s` | `823.6 samp/s` | `2,392.3 samp/s` | `20.45 s` | `0.11 s` | `1.14 ms` | `2,934 MB` | `720.6 MB` | `76.4% / 95.0%` |
| Pair 0 (`B -> R`) | APDO (`nw=0`) | `190.04 s` | `63.32 s` | `789.3 samp/s` | `1,704.2 samp/s` | `0.07 s` | `0.11 s` | `75.04 ms` | `1,042 MB` | `721.1 MB` | `56.0% / 57.0%` |
| Pair 1 (`R -> B`) | Baseline (`nw=2`) | `239.75 s` | `79.88 s` | `625.7 samp/s` | `2,326.4 samp/s` | `21.04 s` | `0.12 s` | `1.16 ms` | `2,088 MB` | `721.1 MB` | `78.2% / 96.0%` |
| Pair 1 (`R -> B`) | APDO (`nw=0`) | `720.59 s` *(host contention)* | `240.17 s` | `208.2 samp/s` | `1,486.4 samp/s` | `0.07 s` | `0.13 s` | `86.08 ms` | `1,072 MB` | `721.1 MB` | `86.7% / 98.0%` |
| Pair 2 (`B -> R`) | Baseline (`nw=2`) | `142.28 s` | `47.40 s` | `1,054.2 samp/s` | `4,081.0 samp/s` | `11.91 s` | `0.11 s` | `0.87 ms` | `2,090 MB` | `721.1 MB` | `75.3% / 96.0%` |
| Pair 2 (`B -> R`) | APDO (`nw=0`) | `157.79 s` | `52.56 s` | `950.6 samp/s` | `2,550.4 samp/s` | `0.03 s` | `0.12 s` | `50.19 ms` | `535 MB` | `721.1 MB` | `67.3% / 72.0%` |

- **Additional strategy comparisons (single 3-epoch runs, seed 200)**:
  - PyTorch default (`nw=0, pin=F`): `162.15 s` (`925.1 samp/s`, median GPU util `65.0%`).
  - Manual heuristic (`nw=2, pin=T`): `158.32 s` (`947.4 samp/s`, median GPU util `96.0%`).
- **Root-cause diagnosis**: On full 391-batch epochs with `ResNet18` GPU compute, `num_workers=2` paid `12–21 s/epoch` of Windows spawn cost but reduced per-batch wait from `50–86 ms` to `0.9–1.2 ms`, keeping RTX 4060 median utilization at `95–96%`. Because APDO ran loader-only with `max_batches=64`, the 20 s spawn penalty overwhelmed 64 batches and caused `amortized` to recommend `num_workers=0`, producing a confirmed **`REGRESSION`** in real training (even excluding Pair 1's contention spike, Pairs 0 and 2 were `+7.92 s` and `+15.51 s` slower).

---

### Project B — Natural Language Processing (`huggingface/accelerate`, GLUE MRPC, `bert-base-cased`)

- **Work equivalence & NLP token accounting**: Every pair processed identical samples (`7,328`), optimizer steps (`458`), **padded tokens** (`579,568` / `578,800` / `577,664`), and **unpadded non-mask tokens** (`400,770` / `400,710` / `400,754`, `69.2%` non-padding efficiency across variable-length sequences).
- **APDO strategy & metric comparison**:

| APDO Campaign | Opt Cost | Search Candidate | Validation Status | Final Recommendation |
| --- | ---: | --- | --- | --- |
| `adaptive_amortized` *(primary)* | `823.69 s` | `nw=0, pin=T` | `inconclusive` (`10/10`, `+81.8%`, `p=0.1719`) | `nw=0, pin=F` (retained) |
| `adaptive_sustained` | `1,228.29 s` | `nw=2, pin=F` | `inconclusive` (`10/10`, `+133.4%`, `p=0.1719`) | `nw=0, pin=F` (retained) |
| `grid_amortized` (`120 s` budget) | `124.63 s` | `nw=0, pin=T` | `not_possible` (`0/10`, budget exhausted) | `nw=0, pin=F` (retained) |

- **Independent 2-epoch `bert-base-cased` paired measurements**:

| Pair (Order) | Config | Full Duration | Mean Epoch | Train Throughput | DL Throughput | Batch Fetch Mean | Padded / Unpadded Tokens | Peak CPU RSS | Peak GPU Alloc | GPU Util (Mean / Med) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Pair 0 (`B -> R`) | Baseline (`nw=0`) | `93.38 s` | `46.62 s` | `78.5 samp/s` | `4,991.5 samp/s` | `3.20 ms` | `579,568 / 400,770` | `929 MB` | `2,373.7 MB` | `91.7% / 96.0%` |
| Pair 0 (`B -> R`) | APDO (`nw=0`, retained) | `100.12 s` | `49.94 s` | `73.2 samp/s` | `3,583.4 samp/s` | `4.46 ms` | `579,568 / 400,770` | `929 MB` | `2,374.2 MB` | `91.3% / 97.0%` |
| Pair 1 (`R -> B`) | Baseline (`nw=0`) | `99.80 s` | `49.79 s` | `73.4 samp/s` | `3,098.5 samp/s` | `5.17 ms` | `578,800 / 400,710` | `680 MB` | `2,373.5 MB` | `91.5% / 95.0%` |
| Pair 1 (`R -> B`) | APDO (`nw=0`, retained) | `100.48 s` | `50.13 s` | `72.9 samp/s` | `3,251.8 samp/s` | `4.91 ms` | `578,800 / 400,710` | `827 MB` | `2,373.5 MB` | `90.2% / 95.0%` |
| Pair 2 (`B -> R`) | Baseline (`nw=0`) | `101.20 s` | `50.53 s` | `72.4 samp/s` | `3,456.9 samp/s` | `4.62 ms` | `577,664 / 400,754` | `468 MB` | `2,369.1 MB` | `91.4% / 96.0%` |
| Pair 2 (`B -> R`) | APDO (`nw=0`, retained) | `99.64 s` | `49.71 s` | `73.6 samp/s` | `3,244.2 samp/s` | `4.93 ms` | `577,664 / 400,754` | `428 MB` | `2,369.1 MB` | `91.5% / 96.0%` |
| Strategy baseline | Manual heuristic (`nw=2, pin=T`) | **`195.50 s`** | `97.75 s` | `37.5 samp/s` | — | — | `576,544 / 400,678` | `2,003 MB` | `2,374.3 MB` | `64.0% / 82.5%` |

- **Diagnosis**: `bert-base-cased` fine-tuning on MRPC is strictly GPU compute-bound (`95–97%` median GPU utilization, `3.2–5.2 ms` batch fetch). APDO's statistical validation protected the user from adopting an unhelpful multi-worker configuration (a manual `num_workers=2, pin_memory=True` heuristic slowed training nearly `2x` to `195.50 s` and tripled CPU RAM), but because the initial configuration was already optimal, the `823.69 s` search was pure overhead (`INCONCLUSIVE`, net `-823.69 s`).

---

### Project C — Time-Series Deep Learning (`thuml/Time-Series-Library`, `ETTm1.csv`, `DLinear`)

- **Work equivalence**: All 3 pairs processed exactly `103,107` samples and `3,225` optimizer steps (`3` full epochs × `1,075` batches of `32`).
- **APDO strategy & metric comparison**:

| APDO Campaign | Opt Cost | Search Candidate | Validation Status | Final Recommendation |
| --- | ---: | --- | --- | --- |
| `grid_sustained` (`120 s` budget) | `134.68 s` | `nw=0, pin=F` | `not_possible` (`0/10`, budget exhausted) | `nw=2, pin=F` (retained) |
| `grid_amortized` (`120 s` budget) | `121.84 s` | `nw=0, pin=F` | `not_possible` (`0/10`, budget exhausted) | `nw=2, pin=F` (retained) |
| `adaptive_sustained` (`120 s` budget) | `131.32 s` | `nw=0, pin=F` | `not_possible` (`0/10`, budget exhausted) | `nw=2, pin=F` (retained) |
| `adaptive_amortized` (`120 s` budget) | `120.99 s` | `nw=0, pin=F` | `not_possible` (`0/10`, budget exhausted) | `nw=2, pin=F` (retained) |
| `adaptive_amortized_unbudgeted` *(primary)* | `717.77 s` | `nw=0, pin=F` | **`confirmed`** (`10/10`, `+18,172%`, `p=0.0010`) | **`nw=0, pin=F`** |

- **Independent 3-epoch `DLinear` paired measurements**:

| Pair (Order) | Config | Full Duration | Mean Epoch | Train Throughput | DL Throughput | Worker Startup | Worker Shutdown | Batch Fetch Mean | Peak CPU RSS | Peak GPU Alloc | GPU Util (Mean / Med) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pair 0 (`B -> R`) | Baseline (`nw=2`) | `75.80 s` | `25.21 s` | `1,360.3 samp/s` | `1,826.7 samp/s` | `17.99 s` | `0.16 s` | `0.77 ms` | `2,247 MB` | `17.5 MB` | `30.0% / 30.0%` |
| Pair 0 (`B -> R`) | APDO (`nw=0`) | **`16.80 s`** | `5.56 s` | `6,135.6 samp/s` | `29,162.5 samp/s` | `0.003 s` | `0.13 s` | `1.10 ms` | `889 MB` | `17.5 MB` | `31.6% / 30.0%` |
| Pair 1 (`R -> B`) | Baseline (`nw=2`) | `75.64 s` | `25.17 s` | `1,363.1 samp/s` | `1,788.7 samp/s` | `18.39 s` | `0.14 s` | `0.77 ms` | `2,246 MB` | `17.5 MB` | `25.9% / 25.0%` |
| Pair 1 (`R -> B`) | APDO (`nw=0`) | **`16.45 s`** | `5.44 s` | `6,267.9 samp/s` | `29,943.4 samp/s` | `0.002 s` | `0.13 s` | `1.07 ms` | `889 MB` | `17.5 MB` | `30.1% / 30.0%` |
| Pair 2 (`B -> R`) | Baseline (`nw=2`) | `77.44 s` | `25.77 s` | `1,331.4 samp/s` | `1,749.9 samp/s` | `18.78 s` | `0.15 s` | `0.80 ms` | `2,244 MB` | `17.5 MB` | `30.6% / 30.0%` |
| Pair 2 (`B -> R`) | APDO (`nw=0`) | **`16.93 s`** | `5.60 s` | `6,089.0 samp/s` | `29,046.7 samp/s` | `0.002 s` | `0.13 s` | `1.10 ms` | `889 MB` | `17.5 MB` | `37.1% / 36.0%` |
| Strategy baseline | PyTorch default (`nw=0`) | `16.20 s` | — | `6,364.3 samp/s` | — | — | — | — | `889 MB` | `17.5 MB` | `30.3% / 32.0%` |
| Strategy baseline | Manual heuristic (`nw=2, pin=T`) | `77.73 s` | — | `1,326.5 samp/s` | — | — | — | — | `2,249 MB` | `17.5 MB` | `33.7% / 34.0%` |

- **Diagnosis**: APDO produced a genuine, repeatable **`4.56x` end-to-end training speedup (`-78.07%` wall time, `+19.86 s/epoch`, `-60%` CPU RAM)** over the multi-worker baseline and beat the manual `num_workers=2, pin_memory=True` heuristic (`77.73 s`). Yet two structural weaknesses in `apdo==1.0.0` prevented immediate net profitability:
  1. All four `120 s`-budgeted runs failed to reach validation because Stage 2 still swept 6 multi-worker `prefetch_factor`/`persistent_workers` variants on `num_workers=1` even after `num_workers=0` beat `num_workers=1` by `92x` (`15,273` vs `166` amortized samples/s) in Stage 1.
  2. The unbudgeted run cost `717.77 s`, requiring **`36.15` epochs** to break even (economically `NET_POSITIVE` for a 40+ epoch run or 4× 10-epoch runs, but `GROSS_POSITIVE_NET_NEGATIVE` over 3 epochs).

---

### Project D *(Optional)* — PyTorch Lightning (`backbone_image_classifier.py`, MNIST)

- **Work equivalence**: All 3 pairs processed exactly `110,000` samples and `3,438` optimizer steps (`2` full epochs of `55,000` MNIST samples, `batch_size=32`).
- **APDO strategy & metric comparison (`optimize_datamodule`)**:

| APDO Campaign | Opt Cost | Search Candidate | Validation Status | Final Recommendation | Independent 2-Epoch `Trainer.fit` |
| --- | ---: | --- | --- | --- | ---: |
| `adaptive_amortized` *(primary)* | `762.22 s` | `nw=0, pin=T` | `inconclusive` (`10/10`, `+13.6%`, `p=0.0547`) | `nw=0, pin=F` (retained) | `32.50 s` mean (`35.59 s` base, same config; `829 MB` RSS) |
| `adaptive_sustained` | `1,408.94 s` | `nw=2, pin=T, pf=4` | **`confirmed`** (`10/10`, `+133.2%`, `p=0.0010`) | `nw=2, pin=T, pf=4` | **`53.93 s`** (`+51.5%` slower; **`3,886 MB` RSS**) |

- **Diagnosis**: This experiment directly contrasts `selection_metric="sustained"` vs `selection_metric="amortized"` on a real Lightning pipeline. `adaptive_sustained` confirmed a `+133.2%` sustained loader gain that **slowed real `Trainer.fit()` by `51.5%` (`35.59 s -> 53.93 s`) and increased peak CPU RAM `4.7x` (`829 MB -> 3,886 MB`)**. Meanwhile `adaptive_amortized` safely retained `num_workers=0, pin_memory=False` (`INCONCLUSIVE`, net `-762.22 s`).

---

## 4. Synthesis: When APDO Adds Value vs Manual Tuning

1. **Where APDO adds genuine value today**:
   - **Diagnosing over-provisioned multi-worker configs** (Project C: `76.3 s -> 16.7 s`, `-60%` RAM) and **rejecting harmful heuristic changes** (Project B: avoiding `98.1 s -> 195.5 s`; Project D: `amortized` avoiding `35.6 s -> 53.9 s` and Lightning's own `num_workers=15` warning).
   - **Long training horizons (`>= 40` epochs or repeated training sessions)** where a one-time `10–15 min` measurement cost can be amortized across hours of training.
2. **Where APDO v1.0.0 falls short today (primary roadmap drivers)**:
   - **Optimization cost is too high on Windows `spawn` (`718–1,409 s`)** because Stage 2 sweeps multi-worker flags even when `num_workers=0` dominates Stage 1 by >10x, and because cooperative time budgets (`120 s`) fail to reserve enough time for Windows validation.
   - **Loader-only mode with capped `max_batches` can regress full-epoch GPU training** (Project A: `max_batches=64` penalized worker startup over 64 batches instead of 391 batches and ignored GPU compute overlap).
   - **Default `selection_metric="sustained"` misleads startup-sensitive workloads** (Project D: confirmed `+133.2%` sustained gain caused a `+51.5%` training regression and `4.7x` RAM increase).
