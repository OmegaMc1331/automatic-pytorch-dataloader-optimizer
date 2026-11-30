# APDO v0.5.1 Evidence Bundle

This directory contains the machine-readable evidence used by `docs/V0.5.1_BENCHMARK_REPORT.md`. It is an aggregate qualification bundle, not a performance guarantee.

## Environment

| Component | Value |
| --- | --- |
| APDO | 0.5.1 |
| Protocol | 5.1 |
| JSON schema | 5 |
| OS | Windows 11, 64-bit |
| Python | 3.14.5 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| CPU | 16 logical processors |
| RAM | 15.7 GiB |
| Seed | 42 for the controlled grid/adaptive, cache, budget, CUDA, and verification runs; stability used 42 through 46 |
| Thread caps | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |

The runs were performed on one Windows laptop under intermittent pagefile and virtual-memory pressure. Worker-startup failures are retained in the evidence. They are not converted into successful measurements.

## Contents

- `summary-grid.json`: controlled grid search on in-memory, disk-backed, and startup-bound workloads.
- `summary-adaptive.json`: controlled adaptive search on the same three workloads.
- `summary-cache-cold.json`: cold cache lookup and confirmed store.
- `summary-cache-hint.json`: cache hint hit with full search exploration.
- `summary-cache-revalidate.json`: direct cache revalidation.
- `summary-cache-incompatible.json`: identity-mismatch rejection.
- `summary-cache-failed.json`: unreadable-entry rejection.
- `summary-budget-15.json`, `summary-budget-60.json`, `summary-budget-120.json`: cooperative budget behavior.
- `cuda-training.json`: full CUDA training report, including the recorded worker-startup failure.
- `stability-startup-bound.json`, `stability-startup-bound.html`: five-run stability qualification.
- `economics-grid-in-memory.json`, `economics-grid-disk-backed.json`: projected-versus-observed duration checks.
- `lifecycle-in-memory.json`: six-epoch fixed, first-epoch, subsequent-epoch, and persistent-worker measurements.
- `commands.md`: exact qualification commands.
- `manifest.json`: file metadata and SHA-256 checksums.
- `SHA256SUMS.txt`: checksum list for the bundle files.

The controlled comparison ran grid first and adaptive second. It was not randomized or alternated. The full six-workload qualification exceeded the command timeout, so only the three completed workloads are included.

## Anonymization

The bundle contains aggregate benchmark metrics, environment details, commands, and checksums. It does not contain usernames, home-directory paths, credentials, raw datasets, model weights, or generated benchmark data.

## Interpretation limits

- Sustained-throughput confirmation and lifecycle profitability are separate results. A confirmed sustained gain can still be `not_profitable` after startup, first-epoch, cleanup, and optimization costs are charged.
- The stability qualification is `partial`: five runs completed, but only three had at least eight valid pairs and only one confirmed a gain.
- The CUDA run had one failed training finalist and no confirmed gain. It qualifies the CUDA code path, not a CUDA speedup.
- Cache `hint` does not suppress search. Cache `revalidate` skips the fallback search but still requires fresh validation.
- A blocked budget trial is not the same as an exhausted budget.
- The evidence is specific to the recorded hardware, PyTorch build, workloads, memory pressure, and commands.

## Reproduction

Run the commands in `commands.md` from the repository root after installing the development dependencies. Generated data and result directories are ignored by git; this bundle preserves the summaries and verification outputs used in the release report.
