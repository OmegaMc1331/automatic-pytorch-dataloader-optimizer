# APDO v0.6.1 Evidence Bundle

This directory contains the machine-readable evidence used by `docs/V0.6.1_BENCHMARK_REPORT.md`. It is an integration reliability qualification bundle, not a performance guarantee.

## Environment

| Component | Value |
| --- | --- |
| APDO | 0.6.1 |
| Protocol | 6.0 |
| JSON schema | 5 |
| Integration protocol | 2 |
| OS | Windows 11, 64-bit, build 10.0.26200 |
| Python | 3.14.5 |
| PyTorch | 2.14.0+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| CPU | 16 logical processors |
| RAM | 15.7 GiB |
| Seed | 42 |
| Thread caps | `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` |
| Lightning | 2.6.6 |
| Transformers | 5.14.1 |
| Accelerate | 1.16.0 |

The runs were performed on one Windows laptop. Worker-startup hangs are retained in the record as environmental limitations, not converted into successful measurements.

## Contents

- `test-summary.txt`: final full local pytest run, including the skip.
- `ruff-check.txt`: `ruff check` result and exit code.
- `ruff-format.txt`: `ruff format --check` result and exit code.
- `qualification-cpu/summary-cpu.json`: CPU qualification summary for all seven scenarios.
- `qualification-cpu/*-cpu.json`, `*-cpu.html`: CPU qualification reports for Lightning and Transformers.
- `qualification-cuda/summary-cuda.json`: CUDA qualification summary for all seven scenarios.
- `qualification-cuda/*-cuda.json`, `*-cuda.html`: CUDA qualification reports for Lightning and Transformers.
- `baseline-audit.md`: source-level baseline audit for v0.6.1.
- `benchmark-report.md`: benchmark and qualification report.
- `commands.md`: exact qualification and verification commands.
- `build-metadata.txt`: built distribution names, metadata, and checksums.
- `install-smoke.txt`: clean wheel installation and version checks.
- `manifest.json`: file metadata and SHA-256 checksums.
- `SHA256SUMS.txt`: checksum list for the bundle files.

## Results

The final full suite passed with 228 tests and one skip in 498.50 seconds. The skip was `tests/test_optimizer.py:188`, because no CUDA-only path was available to exercise. Ruff lint and format checks passed.

CPU and CUDA qualification accepted seven scenarios each with zero incidents:

- Lightning worker-bound and persistent-worker loading.
- Lightning controlled application.
- Transformers fixed-length and dynamic-padding loading.
- Transformers controlled application.
- Transformers column-removal negative control.

All changed and controlled loader scenarios reported `runtime_verified` under the expected runners. The column-removal negative control reported `expected_mismatch` on both devices, which is the required result for that control.

The CPU controlled scenarios did not require independent validation because the optimizer selected the initial configuration before the explicit controlled loader was applied. The CUDA qualification used `--rounds 2 --max-workers 1` because a larger repeated-worker search hung on Windows.

## Anonymization

The bundle contains aggregate benchmark metrics, environment details, commands, and checksums. It does not contain usernames, home-directory paths, credentials, raw datasets, model weights, or generated benchmark data.

## Interpretation limits

- The integration qualification uses controlled micro-workloads, not production workloads.
- The qualification demonstrates runtime application and detectability, not a throughput improvement.
- The adapters measure DataLoader behavior only. They do not measure framework training throughput.
- The adapters support one process and one device only.
- Distributed, streaming, custom-sampler, and non-isolatable loaders are rejected.
- Pipeline verification is structural or user-asserted. Arbitrary collate, dataset, and model-input semantics are not proven.
- Evaluation loaders are out of scope, and Transformers `dataloader_*` settings also affect evaluation loaders.
- The evidence is specific to the recorded hardware, PyTorch build, workload, memory pressure, and commands.

## Reproduction

Run the commands in `commands.md` from the repository root after installing development and integration dependencies. Generated result directories are ignored by git; this bundle preserves the summaries and qualification reports used in the release report.
